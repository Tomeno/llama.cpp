// soft-prompt: the performance-critical parts of forward-only soft prompt tuning, as a C API for Python (ctypes)
//
// A soft prompt is K free input embeddings placed in front of every request:
//
//     [before tokens] [K soft embeddings] [post tokens (rest of the template + prompt)] [response]
//
// The library evaluates many soft prompts at once, one per sequence of a single context:
//   - sp_score:    log-probs of given responses (teacher forcing), every job with its own soft prompt
//   - sp_generate: sampled responses, every prompt with the same soft prompt
// Optionally the recurrent state after the prefix is replaced too (initial state tuning, see sp_get_state).
// Everything else (rewards, ES, Adam, data, training loops) lives in the Python scripts next to this file.

#include "soft-prompt.h"

#include "llama.h"
#include "llama-ext.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    define SP_API extern "C" __declspec(dllexport)
#else
#    define SP_API extern "C" __attribute__((visibility("default")))
#endif

struct sp_ctx {
    std::string         model_path;
    llama_model       * model = nullptr;
    llama_context     * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;

    int32_t n_vocab     = 0;
    int32_t n_embd      = 0;
    int32_t n_pos       = 1;  // positions per embedding row (4 for M-RoPE)
    int32_t n_seq       = 1;  // sequences of the context
    int32_t n_batch     = 0;
    int32_t n_threads   = 1;
    int32_t grad_seqs   = 1;  // sp_state_grad: sequences per decode
    int32_t grad_chunk  = 0;  // sp_state_grad: tokens per chunk of BPTT (0: a sequence is one chunk)
    bool    grad_carry  = true; // ... the gradient crosses the chunk boundaries (false: truncated BPTT)

    std::vector<llama_token> before;
    std::vector<float>       init; // recurrent state before the prefix (empty: zero)

    std::vector<std::pair<int32_t, int64_t>> state_layers; // (layer, floats) of the recurrent states
    // SP_FULL_STATE=1: the state of a layer is [token shift row (shift_n floats), recurrent state] (RWKV7: the exact
    // full sequence state); default: the recurrent state only, the token shift is not part of it
    bool                 full = false;
    std::vector<int64_t> shift_n;
    int64_t n_state = 0;

    llama_adapter_lora * lora = nullptr; // sp_lora_load
};

static std::string g_error;

// phase timing (SP_PROFILE=1): synchronizes after every phase and prints a summary after every sp_score call
struct sp_prof {
    enum { PREFIX, DECODE, LOGPROBS, SAMPLE, N };
    bool    on = getenv("SP_PROFILE") != nullptr;
    int64_t t[N] = {};
    int64_t n_dec = 0, n_tok = 0, n_out = 0;
    int64_t t0 = 0;
    void start(llama_context * ctx) { if (on) { llama_synchronize(ctx); t0 = ggml_time_us(); } }
    void stop(llama_context * ctx, int phase) { if (on) { llama_synchronize(ctx); const int64_t t1 = ggml_time_us(); t[phase] += t1 - t0; t0 = t1; } }
};
static sp_prof g_prof;

// per-op timing (SP_PROFILE=2): the scheduler synchronizes after every observed node (fusion is off, so totals are inflated)
struct sp_op_prof {
    std::map<std::string, std::pair<int64_t, int64_t>> t; // "op name" -> (us, count)
    int64_t t0 = 0;
};
static sp_op_prof g_op_prof;

static bool op_prof_cb(ggml_tensor * t, bool ask, void *) {
    const int64_t now = ggml_time_us();
    if (ask) {
        g_op_prof.t0 = now;
        return true;
    }
    std::string name = t->name;
    name.erase(std::find_if(name.begin(), name.end(), [](char ch) { return ch == '-' || ch == ' ' || ch == '('; }), name.end());
    while (!name.empty() && isdigit((unsigned char) name.back())) {
        name.pop_back();
    }
    for (const std::string & k : { std::string(ggml_op_desc(t)), std::string(ggml_op_desc(t)) + " " + name }) {
        auto & e = g_op_prof.t[k];
        e.first += now - g_op_prof.t0;
        e.second++;
    }
    return true;
}

static void op_prof_print() {
    std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> v(g_op_prof.t.begin(), g_op_prof.t.end());
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
    int64_t tot = 0;
    for (auto & x : v) {
        tot += x.first.find(' ') == std::string::npos ? x.second.first : 0;
    }
    fprintf(stderr, "ops: %.2f s total\n", tot*1e-6);
    for (size_t i = 0; i < std::min<size_t>(v.size(), 60); ++i) {
        fprintf(stderr, "  %6.2f s %5.1f%% %7lld x  %s\n", v[i].second.first*1e-6, 100.0*v[i].second.first/tot,
                (long long) v[i].second.second, v[i].first.c_str());
    }
    g_op_prof = sp_op_prof();
}

struct sp_item {
    llama_seq_id seq;
    llama_token  tok;
    llama_pos    pos;
    bool         output;
};

static void decode_items(sp_ctx * c, const std::vector<sp_item> & items) {
    llama_batch b = llama_batch_init((int32_t) items.size(), 0, 1);
    b.n_tokens = (int32_t) items.size();
    for (size_t k = 0; k < items.size(); ++k) {
        b.token[k]     = items[k].tok;
        b.pos[k]       = items[k].pos;
        b.n_seq_id[k]  = 1;
        b.seq_id[k][0] = items[k].seq;
        b.logits[k]    = items[k].output;
    }
    const int ret = llama_decode(c->ctx, b);
    llama_batch_free(b);
    if (ret != 0) {
        throw std::runtime_error("llama_decode failed: " + std::to_string(ret));
    }
}

// decode soft prompt embd[k] on sequence seqs[k]
static void decode_soft(sp_ctx * c, const std::vector<llama_seq_id> & seqs, const std::vector<const float *> & embd, int n_soft, llama_pos pos0) {
    const int ns = (int) embd.size();
    const int n  = n_soft * ns;
    llama_batch b = llama_batch_init(n, c->n_embd, 1);

    // embedding rows of M-RoPE models carry n_pos positions each, section-major;
    // [p, p, p, 0] is what a text token at position p gets
    std::vector<llama_pos> pos((size_t) n * c->n_pos);
    llama_pos * pos_own = b.pos;
    b.pos = pos.data();

    b.n_tokens = 0;
    for (int s = 0; s < ns; ++s) {
        for (int i = 0; i < n_soft; ++i) {
            const int k = b.n_tokens++;
            memcpy(b.embd + (size_t) k*c->n_embd, embd[s] + (size_t) i*c->n_embd, c->n_embd*sizeof(float));
            for (int j = 0; j < c->n_pos; ++j) {
                pos[(size_t) j*n + k] = c->n_pos == 1 || j < 3 ? pos0 + i : 0;
            }
            b.n_seq_id[k]  = 1;
            b.seq_id[k][0] = seqs[s];
            b.logits[k]    = false;
        }
    }
    const int ret = llama_decode(c->ctx, b);
    b.pos = pos_own;
    llama_batch_free(b);
    if (ret != 0) {
        throw std::runtime_error("llama_decode (embd) failed: " + std::to_string(ret));
    }
}

// replaces the recurrent state of sequence s ([n_state] floats, layer after layer)
static void set_state(sp_ctx * c, llama_seq_id s, const float * state) {
    for (size_t k = 0; k < c->state_layers.size(); ++k) {
        auto [il, n] = c->state_layers[k];
        if (c->full) {
            if (llama_memory_seq_shift_set(c->ctx, s, il, state) != c->shift_n[k]) {
                throw std::runtime_error("failed to set the token shift of layer " + std::to_string(il));
            }
            state += c->shift_n[k];
        }
        if (llama_memory_seq_state_set(c->ctx, s, il, state) != n) {
            throw std::runtime_error("failed to set the state of layer " + std::to_string(il));
        }
        state += n;
    }
}

// tokens per sequence that fit in one batch
static int chunk(const sp_ctx * c, int ns) {
    return std::max(1, c->n_batch / ns);
}

// clears the memory and processes the prefix (before + soft prompt embd[s]) on sequences s = 0 .. embd.size()-1, then
// replaces their recurrent states by states[s] (if not nullptr); returns the next position.
// Every distinct soft prompt is evaluated once and every distinct (soft prompt, state) set once, the other sequences
// get copies (seq_cp + unshare)
static llama_pos prefix(sp_ctx * c, const std::vector<const float *> & embd, const std::vector<const float *> & states, int n_soft) {
    llama_memory_t mem = llama_get_memory(c->ctx);
    llama_memory_clear(mem, true);

    const int    ns     = (int) embd.size();
    const size_t n_byte = (size_t) n_soft*c->n_embd*sizeof(float);
    auto same_theta = [&](int a, int b) {
        return embd[a] == embd[b] || (n_byte > 0 && memcmp(embd[a], embd[b], n_byte) == 0);
    };
    auto state_of = [&](int s) { return states.empty() ? nullptr : states[s]; };

    std::vector<int> rep_t(ns), rep_s(ns); // the first sequence with the same soft prompt / soft prompt and state
    std::vector<llama_seq_id> seqs;        // the distinct soft prompts
    for (int s = 0; s < ns; ++s) {
        rep_t[s] = s;
        rep_s[s] = s;
        for (int t = 0; t < s; ++t) {
            if (rep_t[t] == t && same_theta(t, s)) {
                rep_t[s] = t;
                break;
            }
        }
        for (int t = 0; t < s; ++t) {
            if (rep_s[t] == t && rep_t[t] == rep_t[s] && state_of(t) == state_of(s)) {
                rep_s[s] = t;
                break;
            }
        }
        if (rep_t[s] == s) {
            seqs.push_back(s);
        }
    }
    const int nu = (int) seqs.size();

    if (!c->init.empty() && (!c->before.empty() || n_soft > 0)) {
        for (llama_seq_id s : seqs) {
            if (!llama_memory_seq_seed(c->ctx, s)) {
                throw std::runtime_error("failed to seed sequence " + std::to_string(s));
            }
            set_state(c, s, c->init.data());
        }
    }

    llama_pos pos = 0;
    for (int i = 0; i < (int) c->before.size(); i += chunk(c, nu)) {
        const int n = std::min(chunk(c, nu), (int) c->before.size() - i);
        std::vector<sp_item> items;
        for (llama_seq_id s : seqs) {
            for (int k = 0; k < n; ++k) {
                items.push_back({ s, c->before[i + k], pos + k, false });
            }
        }
        decode_items(c, items);
        pos += n;
    }
    for (int i = 0; i < n_soft; i += chunk(c, nu)) {
        const int n = std::min(chunk(c, nu), n_soft - i);
        std::vector<const float *> part(nu);
        for (int u = 0; u < nu; ++u) {
            part[u] = embd[seqs[u]] + (size_t) i*c->n_embd;
        }
        decode_soft(c, seqs, part, n, pos);
        pos += n;
    }

    // copies get their own recurrent cells right away, so that their states can be replaced
    auto copy = [&](int src, int dst) {
        llama_memory_seq_cp(mem, src, dst, -1, -1);
        if (!llama_memory_seq_unshare(c->ctx, dst)) {
            throw std::runtime_error("failed to copy the prefix to sequence " + std::to_string(dst));
        }
    };
    const bool any = pos > 0;
    if (!any) {
        // no prefix: the sequences have no cell yet, the states go into seeded ones
        for (int s = 0; s < ns; ++s) {
            if (state_of(s)) {
                if (!llama_memory_seq_seed(c->ctx, s)) {
                    throw std::runtime_error("failed to seed sequence " + std::to_string(s));
                }
                set_state(c, s, state_of(s));
            }
        }
        return pos;
    }
    for (int s = 0; s < ns && any; ++s) {
        if (rep_s[s] == s && rep_t[s] != s) {
            copy(rep_t[s], s);
        }
    }
    for (int s = 0; s < ns; ++s) {
        if (rep_s[s] == s && state_of(s)) {
            set_state(c, s, state_of(s));
        }
    }
    for (int s = 0; s < ns && any; ++s) {
        if (rep_s[s] != s) {
            copy(rep_s[s], s);
        }
    }
    return pos;
}

// SP_CAPTURE=1: keeps the layer outputs (l_out-N) of the last ubatch, for sp_capture; one sequence per decode
static std::vector<std::vector<float>> g_capture;

static bool capture_cb(ggml_tensor * t, bool ask, void *) {
    if (strncmp(t->name, "l_out-", 6) != 0) {
        return false;
    }
    if (ask) {
        return true;
    }
    const size_t il = atoi(t->name + 6);
    if (g_capture.size() <= il) {
        g_capture.resize(il + 1);
    }
    g_capture[il].resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, g_capture[il].data(), 0, ggml_nbytes(t));
    return true;
}

struct sp_seq_job {
    const float       * theta;
    const float       * state; // nullptr: the state the prefix leaves
    const llama_token * post;
    int                 n_post;
    const llama_token * resp;
    int                 n_resp;
    float             * logp; // n_resp outputs
};

// one round: sequence s scores job s
static void score_round(sp_ctx * c, const std::vector<sp_seq_job> & jobs, int n_soft, float temp) {
    const int ns = (int) jobs.size();
    std::vector<const float *> embd(ns), states(ns);
    for (int s = 0; s < ns; ++s) {
        embd[s]   = jobs[s].theta;
        states[s] = jobs[s].state;
    }
    g_prof.start(c->ctx);
    const llama_pos pos = prefix(c, embd, states, n_soft);
    g_prof.stop(c->ctx, sp_prof::PREFIX);

    // logits at s0 .. n_dec-1 predict the response tokens; the last token is only a target
    std::vector<std::vector<llama_token>> toks(ns);
    std::vector<int> n_dec(ns), s0(ns), n_done(ns, 0);
    int n_max = 0;
    for (int s = 0; s < ns; ++s) {
        toks[s].assign(jobs[s].post, jobs[s].post + jobs[s].n_post);
        toks[s].insert(toks[s].end(), jobs[s].resp, jobs[s].resp + jobs[s].n_resp);
        n_dec[s] = (int) toks[s].size() - 1;
        s0[s]    = jobs[s].n_post - 1;
        n_max = std::max(n_max, n_dec[s]);
    }
    // the log-probs are computed on the device, one float per output, so every chunk is a full batch
    const int n = chunk(c, ns);
    llama_set_logprobs(c->ctx, temp);

    for (int i0 = 0; i0 < n_max; i0 += n) {
        struct row { int idx; float * dst; }; // idx: position in the batch
        std::vector<sp_item>     items;
        std::vector<llama_token> targets;
        std::vector<row>         rows;
        for (int s = 0; s < ns; ++s) {
            for (int i = i0; i < std::min(i0 + n, n_dec[s]); ++i) {
                const bool out = i >= s0[s];
                if (out) {
                    rows.push_back({ (int) items.size(), jobs[s].logp + n_done[s]++ });
                }
                items.push_back({ s, toks[s][i], pos + i, out });
                targets.push_back(out ? toks[s][i + 1] : 0);
            }
        }
        llama_set_logprob_targets(c->ctx, targets.data(), (int32_t) targets.size());
        g_prof.start(c->ctx);
        decode_items(c, items);
        g_prof.stop(c->ctx, sp_prof::DECODE);
        g_prof.n_dec++;
        g_prof.n_tok += (int64_t) items.size();
        g_prof.n_out += (int64_t) rows.size();

        for (const auto & r : rows) {
            *r.dst = llama_get_logprob_ith(c->ctx, r.idx);
        }
        g_prof.stop(c->ctx, sp_prof::LOGPROBS);
    }
}

//
// C API
//

SP_API const char * sp_last_error(void) {
    return g_error.c_str();
}

SP_API sp_ctx * sp_init(const char * model_path, int32_t n_gpu_layers, int32_t n_ctx, int32_t n_batch,
                        int32_t n_seq, int32_t n_threads) {
    try {
        llama_backend_init();
        auto * c = new sp_ctx();
        c->model_path  = model_path;
        c->n_seq       = std::max(1, n_seq);
        c->n_batch     = std::max(n_batch, c->n_seq); // every decode call carries at least one token per sequence
        c->n_threads   = n_threads > 0 ? n_threads : (int32_t) std::max(1u, std::thread::hardware_concurrency());

        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        // the state gradient multiplies weights with out_prod, which the repacked CPU weights do not support
        mparams.use_extra_bufts = getenv("SP_NO_REPACK") == nullptr;
        c->model = llama_model_load_from_file(model_path, mparams);
        if (!c->model) {
            throw std::runtime_error(std::string("failed to load ") + model_path);
        }
        c->vocab   = llama_model_get_vocab(c->model);
        c->n_vocab = llama_vocab_n_tokens(c->vocab);
        c->n_embd  = llama_model_n_embd_inp(c->model);

        const auto rope = llama_model_rope_type(c->model);
        c->n_pos = rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE ? 4 : 1;

        auto cparams = llama_context_default_params();
        cparams.n_ctx           = n_ctx;
        cparams.n_batch         = c->n_batch;
        cparams.n_ubatch        = c->n_batch;
        cparams.n_seq_max       = c->n_seq;
        cparams.kv_unified      = true;
        cparams.n_threads       = c->n_threads;
        cparams.n_threads_batch = c->n_threads;
        if (const char * e = getenv("SP_PROFILE"); e && atoi(e) >= 2) {
            cparams.cb_eval = op_prof_cb;
        }
        if (const char * e = getenv("SP_CAPTURE"); e && atoi(e) >= 1) {
            cparams.cb_eval = capture_cb;
        }
        c->ctx = llama_init_from_model(c->model, cparams);
        if (!c->ctx) {
            llama_model_free(c->model);
            throw std::runtime_error("failed to create the context");
        }
        for (int32_t il = 0; il < llama_model_n_layer(c->model); ++il) {
            const int64_t n = llama_model_layer_is_recr(c->model, il) ? llama_memory_seq_state_get(c->ctx, 0, il, nullptr) : 0;
            if (n > 0) {
                c->state_layers.emplace_back(il, n);
                c->n_state += n;
            }
        }
        if (const char * e = getenv("SP_FULL_STATE"); e && atoi(e) >= 1) {
            c->full = true;
            for (auto [il, n] : c->state_layers) {
                GGML_UNUSED(n);
                const int64_t nr = llama_memory_seq_shift_get(c->ctx, 0, il, nullptr);
                if (nr <= 0) {
                    throw std::runtime_error("SP_FULL_STATE: layer " + std::to_string(il) + " has no token shift");
                }
                c->shift_n.push_back(nr);
                c->n_state += nr;
            }
        }
        return c;
    } catch (const std::exception & e) {
        g_error = e.what();
        return nullptr;
    }
}

SP_API void sp_free(sp_ctx * c) {
    if (c) {
        if (c->lora) {
            llama_set_lora_grad(c->ctx, nullptr, false, false);
            llama_set_adapters_lora(c->ctx, nullptr, 0, nullptr);
            llama_adapter_lora_free(c->lora);
        }
        llama_free(c->ctx);
        llama_model_free(c->model);
        delete c;
    }
}

SP_API int32_t sp_n_embd (const sp_ctx * c) { return c->n_embd;  }
SP_API int32_t sp_n_vocab(const sp_ctx * c) { return c->n_vocab; }
SP_API int32_t sp_n_seq  (const sp_ctx * c) { return c->n_seq;   }
SP_API int64_t sp_n_state(const sp_ctx * c) { return c->n_state; }

// the recurrent state after the prefix (before + soft prompt theta): out [n_state]
SP_API int32_t sp_get_state(sp_ctx * c, const float * theta, int32_t n_soft, float * out) {
    try {
        if (prefix(c, { theta }, {}, n_soft) == 0) {
            // no prefix: the initial state is zero
            std::fill(out, out + c->n_state, 0.0f);
            return 0;
        }
        for (size_t k = 0; k < c->state_layers.size(); ++k) {
            auto [il, n] = c->state_layers[k];
            if (c->full) {
                if (llama_memory_seq_shift_get(c->ctx, 0, il, out) != c->shift_n[k]) {
                    throw std::runtime_error("failed to get the token shift of layer " + std::to_string(il));
                }
                out += c->shift_n[k];
            }
            if (llama_memory_seq_state_get(c->ctx, 0, il, out) != n) {
                throw std::runtime_error("failed to get the state of layer " + std::to_string(il));
            }
            out += n;
        }
        return 0;
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}

SP_API int32_t sp_is_eog(const sp_ctx * c, int32_t tok) {
    return llama_vocab_is_eog(c->vocab, tok);
}

// returns the number of tokens, or -(needed capacity)
SP_API int32_t sp_tokenize(const sp_ctx * c, const char * text, int32_t len, int32_t * out, int32_t cap) {
    return llama_tokenize(c->vocab, text, len, out, cap, false, true);
}

// text of the tokens, special tokens included; returns the length, or -(needed capacity)
SP_API int32_t sp_detokenize(const sp_ctx * c, const int32_t * toks, int32_t n, char * out, int32_t cap) {
    std::string s;
    char buf[256];
    for (int i = 0; i < n; ++i) {
        const int k = llama_token_to_piece(c->vocab, toks[i], buf, sizeof(buf), 0, true);
        s.append(buf, std::max(k, 0));
    }
    if ((int) s.size() > cap) {
        return -(int32_t) s.size();
    }
    memcpy(out, s.data(), s.size());
    return (int32_t) s.size();
}

// the fixed tokens before the soft prompt
SP_API void sp_set_before(sp_ctx * c, const int32_t * toks, int32_t n) {
    c->before.assign(toks, toks + n);
}

// the recurrent state [n_state] the prefix starts from, nullptr = zero (the default)
SP_API void sp_set_init_state(sp_ctx * c, const float * state) {
    if (state) {
        c->init.assign(state, state + c->n_state);
    } else {
        c->init.clear();
    }
}

// rows of token_embd.weight for the ids, dequantized, read from the model file: out [n][n_embd]
SP_API int32_t sp_token_embeddings(const sp_ctx * c, const int32_t * ids, int32_t n, float * out) {
    ggml_context * meta = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(c->model_path.c_str(), ip);
    if (!g) {
        g_error = "failed to read " + c->model_path;
        return -1;
    }
    const int64_t tid = gguf_find_tensor(g, "token_embd.weight");
    const ggml_tensor * t = tid >= 0 ? ggml_get_tensor(meta, "token_embd.weight") : nullptr;
    int32_t ret = 0;
    if (!t || t->ne[0] != c->n_embd) {
        g_error = "token_embd.weight not found (split models are not supported)";
        ret = -1;
    } else {
        const size_t row_size = ggml_row_size(t->type, c->n_embd);
        const size_t base     = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
        const auto * traits   = ggml_get_type_traits(t->type);
        std::vector<uint8_t> row(row_size);
        FILE * f = fopen(c->model_path.c_str(), "rb");
        for (int i = 0; i < n && ret == 0; ++i) {
            if (ids[i] < 0 || ids[i] >= t->ne[1] ||
                fseeko(f, (off_t) (base + (size_t) ids[i] * row_size), SEEK_SET) != 0 || fread(row.data(), 1, row_size, f) != row_size) {
                g_error = "failed to read token embeddings";
                ret = -1;
            } else if (t->type == GGML_TYPE_F32) {
                memcpy(out + (size_t) i*c->n_embd, row.data(), row_size);
            } else {
                traits->to_float(row.data(), out + (size_t) i*c->n_embd, c->n_embd);
            }
        }
        fclose(f);
    }
    gguf_free(g);
    ggml_free(meta);
    return ret;
}

// teacher-forced log-probs at temperature temp; job j uses soft prompt thetas[theta_idx[j]] ([n_soft][n_embd] each),
// prompt tokens post[post_off[j] .. + post_len[j]] and response tokens resp[resp_off[j] .. + resp_len[j]];
// writes resp_len[j] log-probs to out[resp_off[j] ..]. Jobs run n_seq at a time.
// states: nullptr, or one recurrent state per soft prompt ([n_state] each) that replaces the one after the prefix.
SP_API int32_t sp_score(sp_ctx * c, const float * thetas, const float * states, int32_t n_soft, const int32_t * theta_idx, int32_t n_jobs,
                        const int32_t * post, const int64_t * post_off, const int32_t * post_len,
                        const int32_t * resp, const int64_t * resp_off, const int32_t * resp_len,
                        float temp, float * out) {
    try {
        if (!(temp > 0.0f)) {
            throw std::runtime_error("sp_score needs temp > 0");
        }
        const size_t n_theta = (size_t) n_soft * c->n_embd;
        for (int j0 = 0; j0 < n_jobs; j0 += c->n_seq) {
            std::vector<sp_seq_job> jobs;
            for (int j = j0; j < std::min(n_jobs, j0 + c->n_seq); ++j) {
                if (post_len[j] < 1 || resp_len[j] < 1) {
                    throw std::runtime_error("every job needs at least one prompt and one response token");
                }
                jobs.push_back({ thetas + (size_t) theta_idx[j]*n_theta, states ? states + (size_t) theta_idx[j]*c->n_state : nullptr,
                                 post + post_off[j], post_len[j],
                                 resp + resp_off[j], resp_len[j], out + resp_off[j] });
            }
            score_round(c, jobs, n_soft, temp);
        }
        llama_set_logprobs(c->ctx, 0.0f);
        if (g_prof.on) {
            const auto & t = g_prof.t;
            fprintf(stderr, "sp_score: prefix and states %.2f s, decode %.2f s, log-probs %.2f s;"
                    " %lld decodes, %lld tokens, %lld outputs\n", t[0]*1e-6, t[1]*1e-6, t[2]*1e-6,
                    (long long) g_prof.n_dec, (long long) g_prof.n_tok, (long long) g_prof.n_out);
            g_prof = sp_prof();
            if (!g_op_prof.t.empty()) {
                op_prof_print();
            }
        }
        return 0;
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}

SP_API int32_t sp_capture(const sp_ctx * c, int32_t n_last, float * out) {
    // the last layer keeps only the output rows
    const int32_t n_layer = llama_model_n_layer(c->model) - 1;
    if ((int32_t) g_capture.size() < n_layer) {
        g_error = "nothing captured, SP_CAPTURE=1 has to be set before sp_init";
        return -1;
    }
    const size_t n = (size_t) n_last * c->n_embd;
    for (int32_t il = 0; il < n_layer; ++il) {
        if (g_capture[il].size() < n) {
            g_error = "fewer captured tokens than n_last";
            return -1;
        }
        memcpy(out + il*n, g_capture[il].data() + g_capture[il].size() - n, n*sizeof(float));
    }
    return 0;
}

SP_API void sp_set_grad_ckpt(sp_ctx * c, int32_t n_layers) {
    llama_set_state_grad_ckpt(c->ctx, n_layers);
}

SP_API int32_t sp_lora_load(sp_ctx * c, const char * path, float scale, int32_t train_a, int32_t train_b) {
    if (c->lora) {
        g_error = "an adapter is already loaded";
        return -1;
    }
    c->lora = llama_adapter_lora_init(c->model, path);
    if (!c->lora) {
        g_error = std::string("failed to load the adapter ") + path;
        return -1;
    }
    if (llama_set_adapters_lora(c->ctx, &c->lora, 1, &scale) != 0) {
        g_error = "failed to set the adapter";
        return -1;
    }
    llama_set_lora_grad(c->ctx, c->lora, train_a != 0, train_b != 0);
    return llama_adapter_lora_n_tensors(c->lora);
}

SP_API void sp_lora_scale(sp_ctx * c, float scale) {
    if (c->lora) {
        llama_set_adapters_lora(c->ctx, &c->lora, 1, &scale);
    }
}

SP_API const char * sp_lora_name(const sp_ctx * c, int32_t i) {
    return c->lora ? llama_adapter_lora_tensor_name(c->lora, i) : nullptr;
}

SP_API int64_t sp_lora_shape(const sp_ctx * c, int32_t i, int64_t * ne) {
    return c->lora ? llama_adapter_lora_tensor_shape(c->lora, i, ne) : -1;
}

SP_API int64_t sp_lora_get(const sp_ctx * c, int32_t i, float * dst) {
    return c->lora ? llama_adapter_lora_tensor_get(c->lora, i, dst) : -1;
}

SP_API int64_t sp_lora_set(sp_ctx * c, int32_t i, const float * src) {
    return c->lora ? llama_adapter_lora_tensor_set(c->lora, i, src) : -1;
}

SP_API int64_t sp_lora_grad(sp_ctx * c, int32_t i, float * dst) {
    return llama_get_lora_grad(c->ctx, i, dst);
}

SP_API void sp_lora_grad_clear(sp_ctx * c) {
    llama_clear_lora_grad(c->ctx);
}

SP_API void sp_set_grad_seqs(sp_ctx * c, int32_t n_seqs) {
    c->grad_seqs = std::max(1, n_seqs);
}

SP_API void sp_set_grad_chunk(sp_ctx * c, int32_t n_tokens, int32_t carry) {
    c->grad_chunk = std::max(0, n_tokens);
    c->grad_carry = carry != 0;
}

// the token shift rows of sequence s, layer after layer (the layers of state_layers)
static void get_shift(sp_ctx * c, llama_seq_id s, std::vector<float> & out) {
    out.clear();
    std::vector<float> row;
    for (auto [il, n] : c->state_layers) {
        GGML_UNUSED(n);
        const int64_t nr = llama_memory_seq_shift_get(c->ctx, s, il, nullptr);
        row.resize(std::max<int64_t>(nr, 0));
        if (nr > 0 && llama_memory_seq_shift_get(c->ctx, s, il, row.data()) != nr) {
            throw std::runtime_error("failed to get the token shift of layer " + std::to_string(il));
        }
        out.insert(out.end(), row.begin(), row.end());
    }
}

static void set_shift(sp_ctx * c, llama_seq_id s, const float * src) {
    for (auto [il, n] : c->state_layers) {
        GGML_UNUSED(n);
        const int64_t nr = llama_memory_seq_shift_get(c->ctx, s, il, nullptr);
        if (nr > 0 && llama_memory_seq_shift_set(c->ctx, s, il, src) != nr) {
            throw std::runtime_error("failed to set the token shift of layer " + std::to_string(il));
        }
        src += std::max<int64_t>(nr, 0);
    }
}

// Sequences longer than grad_chunk tokens: backpropagation through time over chunks. A forward pass (no gradient)
// keeps the state (wkv and token shift) at every chunk boundary; then the chunks are backpropagated from the last one,
// each from its boundary state, with the gradient of its initial state as the gradient of the final state of the
// chunk before (grad_carry; without it: truncated BPTT, the chunks are independent). Exact: the same gradients as one
// pass over the whole sequence, with the memory of one chunk.
SP_API int32_t sp_state_grad(sp_ctx * c, const float * states, const int32_t * state_idx, int32_t n_jobs,
                             const int32_t * post, const int64_t * post_off, const int32_t * post_len,
                             const int32_t * resp, const int64_t * resp_off, const int32_t * resp_len,
                             const float * w, float temp, float * logp, float * grad) {
    try {
        if (c->full) {
            throw std::runtime_error("sp_state_grad does not support SP_FULL_STATE yet");
        }
        if (!(temp > 0.0f)) {
            throw std::runtime_error("sp_state_grad needs temp > 0");
        }
        if (!c->before.empty() || !c->init.empty()) {
            throw std::runtime_error("sp_state_grad: the state is the initial one, no prefix");
        }
        llama_memory_t mem = llama_get_memory(c->ctx);
        std::vector<float> g;

        llama_set_logprobs(c->ctx, temp);
        llama_set_state_grad(c->ctx, true);
        llama_clear_state_grad_end(c->ctx);

        // every chunk of a sequence has to be in one ubatch: up to grad_seqs jobs of similar length per group, the
        // shorter ones padded at the end (no outputs, no weights) to the longest
        const int T = c->grad_chunk > 0 ? c->grad_chunk : c->n_batch;
        std::vector<int> len(n_jobs), order(n_jobs);
        for (int j = 0; j < n_jobs; ++j) {
            if (post_len[j] < 1 || resp_len[j] < 1) {
                throw std::runtime_error("every job needs at least one prompt and one response token");
            }
            len[j] = post_len[j] + resp_len[j] - 1; // the last response token is only a target
            if (c->grad_chunk <= 0 && len[j] > c->n_batch) {
                throw std::runtime_error("job " + std::to_string(j) + ": " + std::to_string(len[j]) +
                                         " tokens, more than the batch size (set a BPTT chunk length)");
            }
            order[j] = j;
        }
        if (T > c->n_batch) {
            throw std::runtime_error("the BPTT chunk (" + std::to_string(T) + " tokens) is longer than the batch size");
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return len[a] > len[b]; });

        int64_t n_shift = 0;
        for (auto [il, n] : c->state_layers) {
            GGML_UNUSED(n);
            n_shift += std::max<int64_t>(llama_memory_seq_shift_get(c->ctx, 0, il, nullptr), 0);
        }

        const int max_seqs = std::max(1, std::min(c->grad_seqs, c->n_seq));
        for (size_t g0 = 0; g0 < order.size(); ) {
            const int L  = len[order[g0]];
            const int TL = std::min(L, T); // tokens per sequence in one decode
            size_t g1 = g0 + 1;
            while (g1 < order.size() && (int) (g1 - g0) < max_seqs && (int64_t) (g1 - g0 + 1) * TL <= c->n_batch) {
                ++g1;
            }
            const int ns   = (int) (g1 - g0);
            const int n_ch = (L + T - 1) / T;

            // the padded tokens of every sequence
            std::vector<std::vector<llama_token>> toks(ns);
            for (int s = 0; s < ns; ++s) {
                const int j = order[g0 + s];
                toks[s].assign(post + post_off[j], post + post_off[j] + post_len[j]);
                toks[s].insert(toks[s].end(), resp + resp_off[j], resp + resp_off[j] + resp_len[j]);
            }
            auto seed = [&]() {
                llama_memory_clear(mem, true);
                for (int s = 0; s < ns; ++s) {
                    if (!llama_memory_seq_seed(c->ctx, s)) {
                        throw std::runtime_error("failed to seed sequence " + std::to_string(s));
                    }
                    set_state(c, s, states + (size_t) state_idx[order[g0 + s]]*c->n_state);
                }
            };

            // forward: the states at the chunk boundaries, [chunk][seq] wkv states and token shifts
            std::vector<std::vector<std::vector<float>>> bnd_s(n_ch), bnd_r(n_ch);
            if (n_ch > 1) {
                llama_set_state_grad(c->ctx, false);
                llama_set_logprobs(c->ctx, 0.0f);
                seed();
                for (int ch = 0; ch + 1 < n_ch; ++ch) {
                    std::vector<sp_item> items;
                    for (int s = 0; s < ns; ++s) {
                        const int j = order[g0 + s];
                        for (int i = ch*T; i < (ch + 1)*T; ++i) {
                            items.push_back({ s, toks[s][std::min(i, len[j] - 1)], i, false });
                        }
                    }
                    decode_items(c, items);
                    bnd_s[ch + 1].resize(ns);
                    bnd_r[ch + 1].resize(ns);
                    for (int s = 0; s < ns; ++s) {
                        auto & st = bnd_s[ch + 1][s];
                        st.resize(c->n_state);
                        float * dst = st.data();
                        for (auto [il, n] : c->state_layers) {
                            if (llama_memory_seq_state_get(c->ctx, s, il, dst) != n) {
                                throw std::runtime_error("failed to get the state of layer " + std::to_string(il));
                            }
                            dst += n;
                        }
                        get_shift(c, s, bnd_r[ch + 1][s]);
                    }
                }
                llama_set_logprobs(c->ctx, temp);
                llama_set_state_grad(c->ctx, true);
            }

            // backward, the last chunk first; gs/gr: the gradients of the initial state of the chunk after
            std::vector<std::vector<float>> gs(ns), gr(ns);
            for (int ch = n_ch - 1; ch >= 0; --ch) {
                seed();
                if (ch > 0) {
                    for (int s = 0; s < ns; ++s) {
                        set_state(c, s, bnd_s[ch][s].data());
                        set_shift(c, s, bnd_r[ch][s].data());
                    }
                }
                llama_clear_state_grad_end(c->ctx);
                if (ch + 1 < n_ch && c->grad_carry) {
                    for (int s = 0; s < ns; ++s) {
                        const float * ps = gs[s].data();
                        const float * pr = gr[s].data();
                        for (auto [il, n] : c->state_layers) {
                            const int64_t nr = std::max<int64_t>(llama_memory_seq_shift_get(c->ctx, s, il, nullptr), 0);
                            if (!llama_set_state_grad_end(c->ctx, s, il, ps, nr > 0 ? pr : nullptr)) {
                                throw std::runtime_error("failed to set the final state gradient of layer " + std::to_string(il));
                            }
                            ps += n;
                            pr += nr;
                        }
                    }
                }

                const int i0 = ch*T, i1 = std::min(L, (ch + 1)*T);
                std::vector<sp_item>     items;
                std::vector<llama_token> targets;
                std::vector<float>       weights;
                std::vector<int>         first(ns); // batch index of the first token of every sequence
                for (int s = 0; s < ns; ++s) {
                    const int j  = order[g0 + s];
                    const int s0 = post_len[j] - 1;
                    first[s] = (int) items.size();
                    bool any = false;
                    for (int i = i0; i < i1; ++i) {
                        const bool out = i >= s0 && i < len[j];
                        any = any || out;
                        items.push_back({ s, toks[s][std::min(i, len[j] - 1)], i - i0, out });
                        targets.push_back(out ? toks[s][i + 1] : 0);
                        weights.push_back(out ? w[resp_off[j] + i - s0] : 0.0f);
                    }
                    if (!any) {
                        // a chunk without outputs (the prompt, the padding): one with weight 0, the loss needs one
                        items.back().output = true;
                    }
                }
                llama_set_logprob_targets(c->ctx, targets.data(), (int32_t) targets.size());
                llama_set_state_grad_weights(c->ctx, weights.data(), (int32_t) weights.size());
                decode_items(c, items);

                for (int s = 0; s < ns; ++s) {
                    const int j  = order[g0 + s];
                    const int s0 = post_len[j] - 1;
                    for (int i = std::max(i0, s0); i < std::min(i1, len[j]); ++i) {
                        logp[resp_off[j] + i - s0] = llama_get_logprob_ith(c->ctx, first[s] + i - i0);
                    }
                    gs[s].resize(c->n_state);
                    gr[s].resize(n_shift);
                    float * ps = gs[s].data();
                    float * pr = gr[s].data();
                    for (auto [il, n] : c->state_layers) {
                        if (llama_get_state_grad(c->ctx, s, il, ps) != n) {
                            throw std::runtime_error("no state gradient for layer " + std::to_string(il));
                        }
                        ps += n;
                        if (n_shift > 0) {
                            const int64_t nr = llama_get_state_grad_shift(c->ctx, s, il, pr);
                            if (nr < 0) {
                                throw std::runtime_error("no token shift gradient for layer " + std::to_string(il));
                            }
                            pr += nr;
                        }
                    }
                }
            }
            llama_clear_state_grad_end(c->ctx);
            for (int s = 0; s < ns; ++s) {
                float * dst = grad + (size_t) state_idx[order[g0 + s]]*c->n_state;
                for (int64_t k = 0; k < c->n_state; ++k) {
                    dst[k] += gs[s][k];
                }
            }
            g0 = g1;
        }
        llama_set_state_grad(c->ctx, false);
        llama_set_logprobs(c->ctx, 0.0f);
        llama_memory_clear(mem, true);
        return 0;
    } catch (const std::exception & e) {
        llama_clear_state_grad_end(c->ctx);
        llama_set_state_grad(c->ctx, false);
        llama_set_logprobs(c->ctx, 0.0f);
        llama_memory_clear(llama_get_memory(c->ctx), true);
        g_error = e.what();
        return -1;
    }
}

// samples the tokens of the outputs idx[k] with the samplers smpl[k] on c->n_threads threads (as llama_sampler_sample on
// the CPU logits); buf[k]: the candidate buffer of sampler k
static std::vector<llama_token> sample_outputs(sp_ctx * c, const std::vector<llama_sampler *> & smpl, const std::vector<int32_t> & idx,
                                               std::vector<std::vector<llama_token_data>> & buf) {
    const size_t n = smpl.size();
    if (n == 0) {
        return {};
    }
    std::vector<const float *> logits(n);
    for (size_t k = 0; k < n; ++k) {
        logits[k] = llama_get_logits_ith(c->ctx, idx[k]); // not thread safe: may reorder the outputs on first access
        GGML_ASSERT(logits[k] != nullptr);
    }
    std::vector<llama_token> out(n);
    auto work = [&](size_t k0, size_t k1) {
        for (size_t k = k0; k < k1; ++k) {
            auto & cur = buf[k];
            cur.resize(c->n_vocab);
            for (llama_token t = 0; t < c->n_vocab; ++t) {
                cur[t] = llama_token_data{ t, logits[k][t], 0.0f };
            }
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(smpl[k], &cur_p);
            GGML_ASSERT(cur_p.selected >= 0 && cur_p.selected < (int64_t) cur_p.size);
            out[k] = cur_p.data[cur_p.selected].id;
            llama_sampler_accept(smpl[k], out[k]);
        }
    };
    const size_t nt = std::min<size_t>(std::max(1, c->n_threads), n);
    std::vector<std::thread> th;
    for (size_t i = 1; i < nt; ++i) {
        th.emplace_back(work, n*i/nt, n*(i + 1)/nt);
    }
    work(0, n/nt);
    for (auto & t : th) {
        t.join();
    }
    return out;
}

// samples a response for every prompt with the soft prompt theta (and the recurrent state, if not nullptr), n_seq sequences at a time;
// out_tok [n_prompts][max_new], out_len: tokens generated (the end-of-generation token included), out_finished: 1 if it ended
SP_API int32_t sp_generate(sp_ctx * c, const float * theta, const float * state, int32_t n_soft, int32_t n_prompts,
                           const int32_t * post, const int64_t * post_off, const int32_t * post_len,
                           int32_t max_new, float temp, float top_p, int32_t top_k, uint64_t seed,
                           int32_t * out_tok, int32_t * out_len, int32_t * out_finished) {
    try {
        llama_set_logprobs(c->ctx, 0.0f); // sampling needs the logits
        for (int w0 = 0; w0 < n_prompts; w0 += c->n_seq) {
            const int ns = std::min(c->n_seq, n_prompts - w0);
            const llama_pos pos0 = prefix(c, std::vector<const float *>(ns, theta), std::vector<const float *>(ns, state), n_soft);

            std::vector<llama_sampler *> smpl(ns);
            for (int s = 0; s < ns; ++s) {
                smpl[s] = llama_sampler_chain_init(llama_sampler_chain_default_params());
                if (temp <= 0.0f) {
                    llama_sampler_chain_add(smpl[s], llama_sampler_init_greedy());
                } else {
                    llama_sampler_chain_add(smpl[s], llama_sampler_init_top_k(top_k));
                    llama_sampler_chain_add(smpl[s], llama_sampler_init_top_p(top_p, 1));
                    llama_sampler_chain_add(smpl[s], llama_sampler_init_temp(temp));
                    llama_sampler_chain_add(smpl[s], llama_sampler_init_dist((uint32_t) (seed + w0 + s)));
                }
                out_len[w0 + s]      = 0;
                out_finished[w0 + s] = 0;
            }

            std::vector<std::vector<llama_token_data>> buf(ns);
            std::vector<llama_pos>   pos(ns);
            std::vector<llama_token> last(ns, -1);
            std::vector<bool>        active(ns, true);

            // the memory sequence of each sequence; a recurrent memory splits a batch at every gap in the sequence ids, so
            // a finished sequence hands its id to the active one with the highest id (the cell is relabeled, not copied)
            const bool compact = llama_model_is_recurrent(c->model);
            std::vector<llama_seq_id> mem(ns);
            std::iota(mem.begin(), mem.end(), 0);
            int n_act = ns;

            auto take = [&](int s, llama_token t) {
                const int k = w0 + s;
                out_tok[(size_t) k*max_new + out_len[k]++] = t;
                last[s] = t;
                if (llama_vocab_is_eog(c->vocab, t)) {
                    out_finished[k] = 1;
                    active[s] = false;
                } else if (out_len[k] >= max_new) {
                    active[s] = false;
                }
                if (!active[s] && compact) {
                    auto * m = llama_get_memory(c->ctx);
                    llama_memory_seq_rm(m, mem[s], -1, -1);
                    --n_act;
                    for (int u = 0; u < ns; ++u) {
                        if (active[u] && mem[u] == n_act) {
                            llama_memory_seq_cp(m, n_act, mem[s], -1, -1);
                            llama_memory_seq_rm(m, n_act, -1, -1);
                            mem[u] = mem[s];
                            break;
                        }
                    }
                }
            };

            // the prompts; the first token of a sequence is sampled right after its last prompt token
            int n_max = 0;
            for (int s = 0; s < ns; ++s) {
                n_max = std::max(n_max, post_len[w0 + s]);
            }
            for (int i0 = 0; i0 < n_max; i0 += chunk(c, ns)) {
                std::vector<sp_item> items;
                std::vector<std::pair<int, int>> outs; // (sequence, batch index)
                for (int s = 0; s < ns; ++s) {
                    const int32_t * pt = post + post_off[w0 + s];
                    const int       np = post_len[w0 + s];
                    for (int i = i0; i < std::min(i0 + chunk(c, ns), np); ++i) {
                        const bool o = i + 1 == np;
                        if (o) {
                            outs.emplace_back(s, (int) items.size());
                        }
                        items.push_back({ mem[s], pt[i], pos0 + i, o });
                    }
                }
                if (compact) { // increasing ids; outs follows the items
                    std::vector<int> ord(items.size());
                    std::iota(ord.begin(), ord.end(), 0);
                    std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return items[x].seq < items[y].seq; });
                    std::vector<int> at(items.size());
                    std::vector<sp_item> sorted;
                    for (size_t k = 0; k < ord.size(); ++k) {
                        at[ord[k]] = (int) k;
                        sorted.push_back(items[ord[k]]);
                    }
                    items.swap(sorted);
                    for (auto & o : outs) {
                        o.second = at[o.second];
                    }
                }
                decode_items(c, items);
                std::vector<llama_sampler *> sm;
                std::vector<int32_t>         ix;
                std::vector<std::vector<llama_token_data>> bo(outs.size());
                for (auto [s, idx] : outs) {
                    pos[s] = pos0 + post_len[w0 + s];
                    sm.push_back(smpl[s]);
                    ix.push_back(idx);
                }
                const auto toks = sample_outputs(c, sm, ix, bo);
                for (size_t k = 0; k < outs.size(); ++k) {
                    take(outs[k].first, toks[k]);
                }
            }

            // one token per active sequence and step
            while (true) {
                std::vector<sp_item> items;
                std::vector<int>     seqs;
                for (int s = 0; s < ns; ++s) {
                    if (active[s]) {
                        seqs.push_back(s);
                    }
                }
                std::sort(seqs.begin(), seqs.end(), [&](int x, int y) { return mem[x] < mem[y]; });
                for (int s : seqs) {
                    items.push_back({ mem[s], last[s], pos[s]++, true });
                }
                if (items.empty()) {
                    break;
                }
                g_prof.start(c->ctx);
                decode_items(c, items);
                g_prof.stop(c->ctx, sp_prof::DECODE);
                g_prof.n_dec++;
                g_prof.n_tok += (int64_t) items.size();
                std::vector<llama_sampler *> sm;
                std::vector<int32_t>         ix;
                std::vector<std::vector<llama_token_data>> bs;
                for (size_t k = 0; k < seqs.size(); ++k) {
                    sm.push_back(smpl[seqs[k]]);
                    ix.push_back((int32_t) k);
                    bs.push_back(std::move(buf[seqs[k]]));
                }
                const auto toks = sample_outputs(c, sm, ix, bs);
                for (size_t k = 0; k < seqs.size(); ++k) {
                    buf[seqs[k]] = std::move(bs[k]);
                    take(seqs[k], toks[k]);
                }
                g_prof.stop(c->ctx, sp_prof::SAMPLE);
            }
            for (auto * s : smpl) {
                llama_sampler_free(s);
            }
        }
        if (g_prof.on) {
            fprintf(stderr, "sp_generate: decode %.2f s, sampling %.2f s; %lld steps, %lld tokens\n",
                    g_prof.t[sp_prof::DECODE]*1e-6, g_prof.t[sp_prof::SAMPLE]*1e-6, (long long) g_prof.n_dec, (long long) g_prof.n_tok);
            g_prof = sp_prof();
            if (!g_op_prof.t.empty()) {
                op_prof_print();
            }
        }
        return 0;
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}
