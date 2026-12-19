// lod-kld: compare Level-of-Detail attention with dense attention end to end.
//
// Loads a model once and runs two contexts over the same tokens in lockstep:
// one with dense attention and one with LoD (LLAMA_LOD, see src/llama-lod.h).
// For every scored position it computes the KL divergence KL(dense || LoD) of
// the next-token distributions, whether the top-1 tokens agree, and the
// negative log-likelihood of the actual next token under both, so the
// perplexities come for free.
//
// Environment:
//   LOD_KLD_SPEC   LoD settings for the LoD context (default "1": paper settings)
//   LOD_KLD_NTOK   number of tokens to evaluate (default: the context size)
//   LOD_KLD_DECODE_FROM  positions from here on are processed one token per batch (decode kernels)
//   LOD_KLD_START  first scored position (default: exact_decode_limit of the spec,
//                  i.e. where LoD starts to differ from dense attention)
//   LOD_KLD_EVERY  print running results every this many tokens (default 1024)
//   LOD_KLD_DUMP   write "pos kl nll_dense nll_lod top1_same" for every scored position to this file
//   LOD_KLD_ROLLBACK  position P (a multiple of the ubatch): the LoD context first runs the real tokens up to P,
//                  then other tokens after them, then cuts its cache back to P and goes on with the real tokens
//                  (tests that LoD rebuilds its state after a cache edit; scoring starts at P or later)
//   LOD_KLD_JUNK   number of other tokens for LOD_KLD_ROLLBACK (default: up to the context size)
//   LOD_KLD_ENV    NAME=VALUE: an environment variable set only while the LoD context is created
//                  (e.g. LLAMA_KV_SPARSE_HOST=1 with LOD_KLD_SPEC=0 compares a cache in host memory with the dense run)
//   LOD_KLD_DENSE_NOFA  if set, the dense context runs without flash attention;
//                  with LOD_KLD_SPEC=0 this measures the numeric noise between the
//                  two attention implementations as a baseline
//
// Use -c for the context size, -ub/-b for the ubatch (it must not cross a LoD
// chunk boundary: use the chunk size, 256 by default) and -fa on.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
static void set_env(const char * k, const char * v) { _putenv_s(k, v ? v : ""); }
#else
static void set_env(const char * k, const char * v) { if (v) { setenv(k, v, 1); } else { unsetenv(k); } }
#endif

struct log_softmax {
    std::vector<double> lp;
    void compute(const float * logits, int n) {
        lp.resize(n);
        double mx = -INFINITY;
        for (int i = 0; i < n; ++i) { mx = std::max(mx, (double) logits[i]); }
        double s = 0;
        for (int i = 0; i < n; ++i) { s += std::exp(logits[i] - mx); }
        const double lse = mx + std::log(s);
        for (int i = 0; i < n; ++i) { lp[i] = logits[i] - lse; }
    }
    int argmax() const { return (int) (std::max_element(lp.begin(), lp.end()) - lp.begin()); }
};

struct running {
    double n = 0, kl = 0, kl2 = 0, kl_max = 0, top1 = 0, nll_dense = 0, nll_lod = 0;
    std::vector<double> kls;
    void print(const char * tag) const {
        std::vector<double> s = kls;
        std::sort(s.begin(), s.end());
        auto q = [&](double f) { return s.empty() ? 0.0 : s[std::min(s.size() - 1, (size_t) (f * s.size()))]; };
        const double mean = kl / std::max(1.0, n);
        const double se   = std::sqrt(std::max(0.0, kl2 / std::max(1.0, n) - mean * mean) / std::max(1.0, n));
        LOG("%s n=%6.0f  KLD mean %.6f +- %.6f  median %.6f  p99 %.6f  max %.6f  top1 %.4f  "
            "PPL dense %.4f  LoD %.4f\n",
            tag, n, mean, se, q(0.5), q(0.99), kl_max, top1 / std::max(1.0, n),
            std::exp(nll_dense / std::max(1.0, n)), std::exp(nll_lod / std::max(1.0, n)));
    }
};

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    const char * spec_env  = std::getenv("LOD_KLD_SPEC");
    const std::string spec = spec_env ? spec_env : "1";

    llama_backend_init();
    llama_numa_init(params.numa);
    params.warmup = false;

    // dense context (and the model)
    const std::string saved = std::getenv("LLAMA_LOD") ? std::getenv("LLAMA_LOD") : "";
    set_env("LLAMA_LOD", nullptr);
    const auto fa_type = params.flash_attn_type;
    if (std::getenv("LOD_KLD_DENSE_NOFA")) {
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    auto init = common_init_from_params(params);
    params.flash_attn_type = fa_type;
    llama_model   * model     = init->model();
    llama_context * ctx_dense = init->context();
    if (!model || !ctx_dense) {
        LOG_ERR("failed to load the model\n");
        return 1;
    }

    // LoD context, sharing the model; LOD_KLD_CTK / LOD_KLD_CTV give it other cache types than the dense one
    set_env("LLAMA_LOD", spec.c_str());
    auto cparams_lod = common_context_params_to_llama(params);
    for (const char * name : { "LOD_KLD_CTK", "LOD_KLD_CTV" }) {
        const char * s = std::getenv(name);
        if (!s) {
            continue;
        }
        int t = 0;
        while (t < GGML_TYPE_COUNT && (!ggml_get_type_traits((ggml_type) t)->type_name || std::strcmp(ggml_type_name((ggml_type) t), s) != 0)) {
            t++;
        }
        if (t == GGML_TYPE_COUNT) {
            LOG_ERR("unknown cache type %s\n", s);
            return 1;
        }
        (std::strcmp(name, "LOD_KLD_CTK") == 0 ? cparams_lod.type_k : cparams_lod.type_v) = (ggml_type) t;
    }
    std::string env_name;
    if (const char * s = std::getenv("LOD_KLD_ENV"); s && std::strchr(s, '=')) {
        env_name = std::string(s, std::strchr(s, '=') - s);
        set_env(env_name.c_str(), std::strchr(s, '=') + 1);
    }
    llama_context * ctx_lod = llama_init_from_model(model, cparams_lod);
    if (!env_name.empty()) {
        set_env(env_name.c_str(), nullptr);
    }
    set_env("LLAMA_LOD", saved.empty() ? nullptr : saved.c_str());
    if (!ctx_lod) {
        LOG_ERR("failed to create the LoD context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tokens = common_tokenize(ctx_dense, params.prompt, llama_vocab_get_add_bos(vocab), true);
    const int n_ctx = (int) llama_n_ctx(ctx_dense);
    int n_tok = std::min<int>((int) tokens.size(), n_ctx);
    if (const char * s = std::getenv("LOD_KLD_NTOK")) {
        n_tok = std::min(n_tok, std::atoi(s));
    }
    tokens.resize(n_tok);

    int start = 2048; // paper exact_decode_limit
    {
        // honour exact_decode_limit= and scale= in the spec, like llama_lod_params::parse
        const auto p = spec.find("exact_decode_limit=");
        const auto ps = spec.find("scale=");
        if (p != std::string::npos) {
            start = std::atoi(spec.c_str() + p + 19);
        } else if (ps != std::string::npos) {
            start = (int) std::lround(2048 * std::atof(spec.c_str() + ps + 6));
        }
    }
    if (const char * s = std::getenv("LOD_KLD_START")) {
        start = std::atoi(s);
    }
    int every = 1024;
    if (const char * s = std::getenv("LOD_KLD_EVERY")) {
        every = std::max(1, std::atoi(s));
    }
    LOG("lod-kld: %d tokens, scoring positions %d..%d, LoD spec '%s'\n", n_tok, start, n_tok - 2, spec.c_str());

    const int n_batch = (int) llama_n_ubatch(ctx_dense);
    const int rb = std::getenv("LOD_KLD_ROLLBACK") ? std::atoi(std::getenv("LOD_KLD_ROLLBACK")) : -1;
    if (rb > 0) {
        if (rb % n_batch != 0 || rb >= n_tok - 1) {
            LOG_ERR("LOD_KLD_ROLLBACK must be a multiple of the ubatch and below the token count\n");
            return 1;
        }
        // the real prefix, then the following real tokens in reverse order, then back to rb
        const char * junk_env = std::getenv("LOD_KLD_JUNK");
        const int junk = std::min({ n_ctx - rb, n_tok - rb, junk_env ? std::atoi(junk_env) : n_ctx });
        for (int i0 = 0; i0 < rb + junk; i0 += n_batch) {
            const int n = std::min(n_batch, rb + junk - i0);
            common_batch batch(ctx_lod);
            for (int i = 0; i < n; ++i) {
                const int pos = i0 + i;
                batch.add(pos < rb ? tokens[pos] : tokens[rb + junk - 1 - (pos - rb)], pos, 0, false);
            }
            if (llama_process(ctx_lod, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("decode failed at %d\n", i0);
                return 1;
            }
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_lod), 0, rb, -1)) {
            LOG_ERR("cannot cut the LoD cache back to %d\n", rb);
            return 1;
        }
        start = std::max(start, rb);
        LOG("lod-kld: LoD context cut back from %d to %d tokens\n", rb + junk, rb);
    }
    running total;
    log_softmax a, b;
    int next_report = start + every;
    FILE * fdump = std::getenv("LOD_KLD_DUMP") ? std::fopen(std::getenv("LOD_KLD_DUMP"), "w") : nullptr;

    const int dec_from = std::getenv("LOD_KLD_DECODE_FROM") ? std::atoi(std::getenv("LOD_KLD_DECODE_FROM")) : n_tok;
    for (int i0 = 0, n = 0; i0 < n_tok - 1; i0 += n) {
        n = i0 >= dec_from ? 1 : std::min({ n_batch, n_tok - 1 - i0, dec_from - i0 });
        for (llama_context * ctx : { ctx_dense, ctx_lod }) {
            if (ctx == ctx_lod && i0 < rb) {
                continue;
            }
            common_batch batch(ctx);
            for (int i = 0; i < n; ++i) {
                batch.add(tokens[i0 + i], i0 + i, 0, i0 + i >= start);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("decode failed at %d\n", i0);
                return 1;
            }
        }
        for (int i = 0; i < n; ++i) {
            const int pos = i0 + i;
            if (pos < start) {
                continue;
            }
            a.compute(llama_get_logits_ith(ctx_dense, i), n_vocab);
            b.compute(llama_get_logits_ith(ctx_lod,   i), n_vocab);
            double kl = 0;
            for (int v = 0; v < n_vocab; ++v) {
                kl += std::exp(a.lp[v]) * (a.lp[v] - b.lp[v]);
            }
            kl = std::max(kl, 0.0);
            const llama_token next = tokens[pos + 1];
            total.n         += 1;
            total.kl        += kl;
            total.kl2       += kl * kl;
            total.kl_max     = std::max(total.kl_max, kl);
            total.top1      += a.argmax() == b.argmax();
            total.nll_dense -= a.lp[next];
            total.nll_lod   -= b.lp[next];
            total.kls.push_back(kl);
            if (fdump) {
                std::fprintf(fdump, "%d %.6g %.6g %.6g %d\n", pos, kl, -a.lp[next], -b.lp[next], (int) (a.argmax() == b.argmax()));
            }
        }
        if (i0 + n >= next_report) {
            total.print(("[" + std::to_string(i0 + n) + "]").c_str());
            next_report += every;
        }
    }
    total.print("final");
    if (fdump) {
        std::fclose(fdump);
    }

    llama_free(ctx_lod);
    init.reset();
    llama_backend_free();
    return 0;
}
