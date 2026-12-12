// lod-dump: run a prompt through a model and save each layer's post-RoPE
// Q, K and V tensors as raw float32, for offline Level-of-Detail attention
// experiments (see examples/lod/README.md).
//
// Output (in LOD_DUMP_DIR, default "lod-dump"):
//   meta.json                 model geometry and token count
//   tokens.i32                the evaluated token ids
//   {q,k,v}_<layer>.f32       [n_tokens, n_heads, head_dim], row-major float32
//
// Environment:
//   LOD_DUMP_DIR     output directory
//   LOD_DUMP_NTOK    truncate the tokenized prompt to this many tokens
//   LOD_DUMP_LAYERS  comma-separated layer indices to dump (default: all)
//   LOD_DUMP_Q_LAST  write Q only for the last N positions (meta.json: q_first)
//   LOD_DUMP_OUT     if set, also dump the attention output (o_<layer>.f32,
//                    [n_tokens, n_heads*head_dim]) to validate offline attention

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct lod_dump_state {
    std::string   dir;
    std::set<int> layers;      // empty = all
    int64_t       ubatch = -1; // index of the current ubatch
    int           q_layer0 = -1; // first layer whose Q is dumped
    std::vector<int64_t> v_ubatch; // last ubatch in which V of a layer was written
    std::vector<int64_t> o_ubatch; // same for the attention output
    std::vector<uint8_t> host;
    std::vector<float>   out;
    int64_t pos0   = 0; // position of the first token of the current batch
    int64_t q_first = 0; // Q rows before this position are not written
    // geometry observed from the dumped tensors (the model's n_embd/n_head is not
    // the head size for every architecture, e.g. Qwen3.5)
    int64_t q_heads = 0, kv_heads = 0, head_dim = 0;
};

static bool parse_name(const char * name, char & kind, int & il) {
    // names look like "Qcur-12" (possibly with a suffix such as " (reshaped)")
    if (std::strncmp(name, "Qcur-", 5) == 0) { kind = 'q'; }
    else if (std::strncmp(name, "Kcur-", 5) == 0) { kind = 'k'; }
    else if (std::strncmp(name, "Vcur-", 5) == 0) { kind = 'v'; }
    else if (std::strncmp(name, "kqv_out-", 8) == 0) { kind = 'o'; }
    else { return false; }
    const char * num = name + (kind == 'o' ? 8 : 5);
    char * end = nullptr;
    long v = std::strtol(num, &end, 10);
    if (end == num || *end != '\0') {
        return false;
    }
    il = (int) v;
    return true;
}

// Which of the several tensors named Qcur/Kcur/Vcur we keep: Q and K must be
// the RoPE outputs; V must be the 3-D [head_dim, n_head_kv, n_tokens] view.
static bool wanted(const ggml_tensor * t, char kind) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        return false;
    }
    if (kind == 'q' || kind == 'k') {
        return t->op == GGML_OP_ROPE;
    }
    if (kind == 'o') {
        // attention output before the output projection, [n_head*head_dim, n_tokens];
        // only dumped when LOD_DUMP_OUT is set, to validate offline attention
        return std::getenv("LOD_DUMP_OUT") != nullptr && ggml_n_dims(t) == 2;
    }
    return ggml_n_dims(t) == 3;
}

static bool cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (lod_dump_state *) user_data;
    char kind; int il;
    if (!parse_name(t->name, kind, il) || !wanted(t, kind)) {
        return false;
    }
    if (!st->layers.empty() && !st->layers.count(il)) {
        return false;
    }
    if (ask) {
        return true;
    }

    // a new ubatch starts at the first layer with attention (layer 0 can be recurrent)
    if (kind == 'q' && st->q_layer0 < 0) {
        st->q_layer0 = il;
    }
    if (kind == 'q' && il == st->q_layer0) {
        st->ubatch++;
    }
    if (kind == 'v' || kind == 'o') {
        auto & seen = kind == 'v' ? st->v_ubatch : st->o_ubatch;
        if ((int) seen.size() <= il) {
            seen.resize(il + 1, -1);
        }
        if (seen[il] == st->ubatch) {
            return true; // already written for this ubatch
        }
        seen[il] = st->ubatch;
    }

    const size_t nbytes = ggml_nbytes(t);
    const uint8_t * data;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        data = (const uint8_t *) t->data;
    } else {
        st->host.resize(nbytes);
        ggml_backend_tensor_get(t, st->host.data(), 0, nbytes);
        data = st->host.data();
    }

    const bool    two_d = ggml_n_dims(t) == 2;
    const int64_t d = t->ne[0], h = two_d ? 1 : t->ne[1], n = two_d ? t->ne[1] : t->ne[2];
    if (kind == 'q') { st->q_heads = h; st->head_dim = d; }
    if (kind == 'k') { st->kv_heads = h; }
    const size_t  nb1 = two_d ? 0 : t->nb[1], nb2 = two_d ? t->nb[1] : t->nb[2];
    const int64_t r0 = kind == 'q' ? std::min(n, std::max<int64_t>(0, st->q_first - st->pos0)) : 0;
    st->out.resize((size_t) d * h * (n - r0));
    size_t o = 0;
    for (int64_t i2 = r0; i2 < n; ++i2) {
        for (int64_t i1 = 0; i1 < h; ++i1) {
            for (int64_t i0 = 0; i0 < d; ++i0) {
                const uint8_t * p = data + i0 * t->nb[0] + i1 * nb1 + i2 * nb2;
                st->out[o++] = t->type == GGML_TYPE_F32
                    ? *(const float *) p
                    : ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
            }
        }
    }

    char path[1024];
    std::snprintf(path, sizeof(path), "%s/%c_%d.f32", st->dir.c_str(), kind, il);
    FILE * f = std::fopen(path, "ab");
    if (!f) {
        LOG_ERR("cannot open %s\n", path);
        return false;
    }
    std::fwrite(st->out.data(), sizeof(float), st->out.size(), f);
    std::fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    lod_dump_state st;
    st.dir = std::getenv("LOD_DUMP_DIR") ? std::getenv("LOD_DUMP_DIR") : "lod-dump";
    if (const char * s = std::getenv("LOD_DUMP_LAYERS")) {
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                st.layers.insert(std::stoi(item));
            }
        }
    }
    std::filesystem::create_directories(st.dir);
    for (const auto & e : std::filesystem::directory_iterator(st.dir)) {
        const auto ext = e.path().extension();
        if (ext == ".f32" || ext == ".i32") {
            std::filesystem::remove(e.path());
        }
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    params.cb_eval           = cb_eval;
    params.cb_eval_user_data = &st;
    params.warmup            = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: failed to init\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens =
        common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (const char * s = std::getenv("LOD_DUMP_NTOK")) {
        const size_t n = std::stoul(s);
        if (tokens.size() > n) {
            tokens.resize(n);
        }
    }
    if (tokens.empty()) {
        LOG_ERR("%s: empty prompt (use -p or -f)\n", __func__);
        return 1;
    }
    if ((int) tokens.size() > (int) llama_n_ctx(ctx)) {
        LOG_ERR("%s: %zu tokens exceed the context size %u (raise -c)\n",
                __func__, tokens.size(), llama_n_ctx(ctx));
        return 1;
    }
    LOG_INF("%s: evaluating %zu tokens\n", __func__, tokens.size());
    if (const char * s = std::getenv("LOD_DUMP_Q_LAST")) {
        st.q_first = std::max<int64_t>(0, (int64_t) tokens.size() - std::stoll(s));
    }

    const int n_batch = (int) llama_n_batch(ctx);
    if (st.q_first > 0 && llama_n_ubatch(ctx) != llama_n_batch(ctx)) {
        LOG_ERR("%s: LOD_DUMP_Q_LAST needs -ub equal to -b\n", __func__);
        return 1;
    }
    for (size_t i = 0; i < tokens.size(); i += n_batch) {
        const int n = (int) std::min<size_t>(n_batch, tokens.size() - i);
        common_batch batch = common_batch_get_one(ctx, tokens.data() + i, n);
        st.pos0 = (int64_t) i;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("%s: failed to eval\n", __func__);
            return 1;
        }
        LOG_INF("%s: %zu / %zu\n", __func__, i + n, tokens.size());
    }

    {
        FILE * f = std::fopen((st.dir + "/tokens.i32").c_str(), "wb");
        std::fwrite(tokens.data(), sizeof(llama_token), tokens.size(), f);
        std::fclose(f);
    }
    {
        FILE * f = std::fopen((st.dir + "/meta.json").c_str(), "w");
        std::fprintf(f,
            "{\"n_tokens\": %zu, \"n_layer\": %d, \"n_head\": %d, \"n_head_kv\": %d, "
            "\"head_dim\": %d, \"n_embd\": %d, \"q_first\": %lld}\n",
            tokens.size(), llama_model_n_layer(model),
            st.q_heads  ? (int) st.q_heads  : llama_model_n_head(model),
            st.kv_heads ? (int) st.kv_heads : llama_model_n_head_kv(model),
            st.head_dim ? (int) st.head_dim : llama_model_n_embd(model) / llama_model_n_head(model),
            llama_model_n_embd(model), (long long) st.q_first);
        std::fclose(f);
    }

    LOG_INF("%s: wrote dumps to %s\n", __func__, st.dir.c_str());
    llama_backend_free();
    return 0;
}
