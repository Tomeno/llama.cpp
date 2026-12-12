#include "llama-lod.h"

#include "llama-batch.h"
#include "llama-impl.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>

//
// parameters
//

bool llama_lod_params::parse(const std::string & spec, std::string & err) {
    if (spec.empty() || spec == "1" || spec == "on" || spec == "paper") {
        return true;
    }
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty() || item == "1" || item == "on" || item == "paper") {
            continue; // paper defaults
        }
        const auto eq = item.find('=');
        if (eq == std::string::npos) {
            err = "expected key=value, got '" + item + "'";
            return false;
        }
        const std::string key = item.substr(0, eq);
        const std::string val = item.substr(eq + 1);
        try {
            if      (key == "chunk_size")         { chunk_size         = std::stoi(val); }
            else if (key == "local_window")       { local_window       = std::stoi(val); }
            else if (key == "state_growth")       { state_growth       = std::stof(val); }
            else if (key == "state_min_size")     { state_min_size     = std::stoi(val); }
            else if (key == "route_count")        { route_count        = std::stoi(val); }
            else if (key == "max_region_size")    { max_region_size    = std::stoi(val); }
            else if (key == "exact_decode_limit") { exact_decode_limit = std::stoi(val); }
            else if (key == "route_norm_query")   { route_norm_query   = std::stoi(val) != 0; }
            else if (key == "open_all")           { open_all           = std::stoi(val) != 0; }
            else if (key == "stats")              { stats              = std::stoi(val) != 0; }
            else if (key == "trace")              { trace              = val; }
            else if (key == "trace_every")        { trace_every        = std::max(1, std::stoi(val)); }
            else if (key == "trace_near")         { trace_near         = std::max(0, std::stoi(val)); }
            else if (key == "summary") {
                if      (val == "mean" || val == "0") { summary = 0; }
                else if (val == "iso"  || val == "1") { summary = 1; }
                else if (val == "diag" || val == "2") { summary = 2; }
                else { err = "summary must be mean, iso or diag"; return false; }
            }
            else if (key == "summary_gamma")      { summary_gamma      = std::stof(val); }
            else if (key == "summary_soft")       { summary_soft       = std::stof(val); }
            else if (key == "summary_route")      { summary_route      = std::stoi(val) != 0; }
            else if (key == "scale") {
                // scale every context-length setting, and the growth factor by sqrt(scale)
                const float s = std::stof(val);
                chunk_size         = std::max(1, (int) std::lround(chunk_size * s));
                local_window       = std::max(1, (int) std::lround(local_window * s));
                state_min_size     = std::max(1, (int) std::lround(state_min_size * s));
                exact_decode_limit = std::max(0, (int) std::lround(exact_decode_limit * s));
                state_growth      *= std::sqrt(s);
            } else {
                err = "unknown key '" + key + "'";
                return false;
            }
        } catch (const std::exception &) {
            err = "bad value for '" + key + "': '" + val + "'";
            return false;
        }
    }
    if (chunk_size < 1 || local_window < chunk_size || state_min_size < 1 || route_count < 0) {
        err = "need chunk_size >= 1, local_window >= chunk_size, state_min_size >= 1, route_count >= 0";
        return false;
    }
    return true;
}

std::string llama_lod_params::to_string() const {
    std::ostringstream os;
    os << "chunk_size=" << chunk_size << ",local_window=" << local_window
       << ",state_growth=" << state_growth << ",state_min_size=" << state_min_size
       << ",route_count=" << route_count << ",max_region_size=" << max_region_size
       << ",exact_decode_limit=" << exact_decode_limit << ",route_norm_query=" << route_norm_query
       << ",open_all=" << open_all << ",summary=" << (summary == 0 ? "mean" : summary == 1 ? "iso" : "diag")
       << ",summary_gamma=" << summary_gamma << ",summary_soft=" << summary_soft << ",summary_route=" << summary_route;
    if (!trace.empty()) {
        os << ",trace=" << trace << ",trace_every=" << trace_every;
    }
    return os.str();
}

//
// state
//

namespace {

// one KV head of one layer: the online semantic regions over archived keys
struct lod_head {
    std::vector<float>   ksum;    // [R, dk]
    std::vector<float>   ksq;     // [R, dk] sums of squared keys
    std::vector<float>   kvar;    // [R, dk] per-dimension key variance, refreshed after each update
    std::vector<float>   vsum;    // [R, dv]
    std::vector<float>   count;   // [R]
    std::vector<std::vector<int32_t>> members; // region -> positions

    int n_regions() const { return (int) count.size(); }
};

struct lod_layer {
    std::vector<float> k;     // [n_pos, n_head_kv, dk] float copy of the cached keys
    std::vector<float> v;     // [n_pos, n_head_kv, dv]
    int64_t n_pos    = 0;     // positions copied so far
    int64_t coverage = 0;     // positions 1..coverage are assigned to regions
    bool    lod_ready = false; // the current ubatch uses the LoD frontier (else dense)
    std::vector<lod_head> heads;

};

struct lod_stats {
    double n_queries = 0;
    double n_lod     = 0; // (query, head) pairs that used the frontier
    double n_exact   = 0; // exact keys read by those
    double n_coarse  = 0; // summaries read by those
};

inline float dot(const float * a, const float * b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline float rms(const float * a, int n) {
    return std::sqrt(std::max(dot(a, a, n) / n, 1e-12f));
}

// read element row (i1, i2) of a [ne0, ne1, ne2] tensor as float
void read_row(const ggml_tensor * t, int64_t i1, int64_t i2, float * out) {
    const char * p = (const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2];
    const int64_t n = t->ne[0];
    switch (t->type) {
        case GGML_TYPE_F32:
            if (t->nb[0] == sizeof(float)) {
                std::memcpy(out, p, n * sizeof(float));
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    out[i] = *(const float *) (p + i * t->nb[0]);
                }
            }
            break;
        case GGML_TYPE_F16:
            for (int64_t i = 0; i < n; ++i) {
                out[i] = ggml_fp16_to_fp32(*(const ggml_fp16_t *) (p + i * t->nb[0]));
            }
            break;
        default:
            {
                const auto * traits = ggml_get_type_traits(t->type);
                GGML_ASSERT(traits->to_float && "LoD: unsupported KV cache type");
                traits->to_float(p, out, n);
            }
            break;
    }
}

} // namespace

struct llama_lod::impl {
    std::vector<lod_layer>          layers;
    std::vector<llama_lod_layer_op> ops;
    std::vector<lod_stats>          stats;
    std::mutex                      stats_mutex;
    FILE *                          trace = nullptr; // guarded by stats_mutex

    int64_t ubatch_pos0 = 0;
    int64_t ubatch_n    = 0;
};

llama_lod::llama_lod(const llama_lod_params & params, int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v)
    : params(params), n_layer(n_layer), n_head(n_head), n_head_kv(n_head_kv), dk(head_dim_k), dv(head_dim_v),
      pimpl(std::make_unique<impl>()) {
    pimpl->layers.resize(n_layer);
    pimpl->ops.resize(n_layer);
    pimpl->stats.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        pimpl->layers[il].heads.resize(n_head_kv);
        pimpl->ops[il].lod = this;
        pimpl->ops[il].il  = il;
    }
    if (!params.trace.empty()) {
        pimpl->trace = std::fopen(params.trace.c_str(), "wb");
        if (!pimpl->trace) {
            GGML_ABORT("LoD: cannot open trace file %s", params.trace.c_str());
        }
        // header: magic, version, n_layer, n_head, n_head_kv, chunk_size, local_window
        const int32_t hdr[8] = { 0x54444f4c /* "LODT" */, 3, n_layer, n_head, n_head_kv,
                                 params.chunk_size, params.local_window, params.route_count };
        std::fwrite(hdr, sizeof(hdr), 1, pimpl->trace);
    }
}

llama_lod::~llama_lod() {
    if (pimpl->trace) {
        std::fclose(pimpl->trace);
    }
    if (!params.stats) {
        return;
    }
    for (int il = 0; il < n_layer; ++il) {
        const auto & L  = pimpl->layers[il];
        const auto & st = pimpl->stats[il];
        int regions = 0;
        for (const auto & h : L.heads) {
            regions += h.n_regions();
        }
        LLAMA_LOG_INFO("%s: layer %2d: %8.0f queries, %5.1f%% LoD, regions/head %6.1f, "
                       "per LoD query: %7.1f exact keys, %7.1f summaries\n", __func__, il,
                       st.n_queries / n_head, 100.0 * st.n_lod / std::max(1.0, st.n_queries),
                       (double) regions / std::max(1, n_head_kv),
                       st.n_exact / std::max(1.0, st.n_lod), st.n_coarse / std::max(1.0, st.n_lod));
    }
}

void llama_lod::begin_ubatch(const llama_ubatch & ubatch) {
    // multi-section (M-RoPE) positions: the first n_tokens entries are the sequential positions
    GGML_ASSERT(ubatch.n_seqs_unq <= 1 && "LoD: one sequence per context");
    const int64_t pos0 = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        GGML_ASSERT(ubatch.pos[i] == pos0 + (int64_t) i && "LoD: positions must be consecutive");
    }
    if (pos0 == 0) {
        for (auto & L : pimpl->layers) {
            L = lod_layer();
            L.heads.resize(n_head_kv);
        }
    }
    pimpl->ubatch_pos0 = pos0;
    pimpl->ubatch_n    = ubatch.n_tokens;
}

//
// region construction (the paper's scheduled append-and-merge update)
//

// cosine similarity on rms-normalized vectors, as in the reference engine
static float assign_score(const float * k_dir, const lod_head & h, int r, int dk, std::vector<float> & tmp) {
    const float * s = h.ksum.data() + (size_t) r * dk;
    tmp.resize(dk);
    const float inv = 1.0f / h.count[r];
    for (int i = 0; i < dk; ++i) {
        tmp[i] = s[i] * inv;
    }
    const float r_c = rms(tmp.data(), dk);
    return dot(k_dir, tmp.data(), dk) / (r_c * dk);
}

// add archived positions [p0, p1) of one KV head to its regions
static void append_state(const llama_lod & lod, lod_layer & L, int kvh, int64_t p0, int64_t p1, int64_t context_length) {
    const int dk = lod.dk, dv = lod.dv, nkv = lod.n_head_kv;
    lod_head & h = L.heads[kvh];

    auto key = [&](int64_t p) { return L.k.data() + ((size_t) p * nkv + kvh) * dk; };
    auto val = [&](int64_t p) { return L.v.data() + ((size_t) p * nkv + kvh) * dv; };

    auto new_region = [&](int64_t p) {
        h.ksum.insert(h.ksum.end(), key(p), key(p) + dk);
        for (int d = 0; d < dk; ++d) {
            h.ksq.push_back(key(p)[d] * key(p)[d]);
        }
        h.vsum.insert(h.vsum.end(), val(p), val(p) + dv);
        h.count.push_back(1.0f);
        h.members.push_back({ (int32_t) p });
    };

    // first update: the first chunk_size entries seed singleton regions
    if (h.n_regions() == 0) {
        const int64_t n_seed = std::min<int64_t>(lod.params.chunk_size, p1 - p0);
        for (int64_t p = p0; p < p0 + n_seed; ++p) {
            new_region(p);
        }
        p0 += n_seed;
        if (p0 == p1) {
            return;
        }
    }

    const int64_t n = p1 - p0;
    const int64_t available = p1 - 1; // archive entries covered after this update (sink excluded)
    const int64_t scheduled = std::max<int64_t>(lod.params.state_min_size,
        (int64_t) std::floor(lod.params.state_growth * std::sqrt((double) context_length)));
    const int64_t target    = std::min(scheduled, available);
    const int64_t n_append  = std::min<int64_t>(std::max<int64_t>(target - h.n_regions(), 0), n);

    // directions of the new keys
    std::vector<float> dir((size_t) n * dk);
    for (int64_t i = 0; i < n; ++i) {
        const float * k = key(p0 + i);
        const float r = rms(k, dk);
        for (int d = 0; d < dk; ++d) {
            dir[i * dk + d] = k[d] / r;
        }
    }

    std::vector<float> tmp;
    std::vector<char> appended(n, 0);
    if (n_append > 0) {
        // the entries least similar to every existing region seed new regions
        const int R = h.n_regions();
        std::vector<std::pair<float, int64_t>> novelty(n);
        for (int64_t i = 0; i < n; ++i) {
            float best = -std::numeric_limits<float>::infinity();
            for (int r = 0; r < R; ++r) {
                best = std::max(best, assign_score(dir.data() + i * dk, h, r, dk, tmp));
            }
            novelty[i] = { best, i };
        }
        std::partial_sort(novelty.begin(), novelty.begin() + n_append, novelty.end());
        std::vector<int64_t> pick(n_append);
        for (int64_t j = 0; j < n_append; ++j) {
            pick[j] = novelty[j].second;
        }
        std::sort(pick.begin(), pick.end());
        for (int64_t i : pick) {
            appended[i] = 1;
            new_region(p0 + i);
        }
    }

    // the rest join their most similar region, against the state after the appends
    const int R = h.n_regions();
    std::vector<int> dest(n, -1);
    for (int64_t i = 0; i < n; ++i) {
        if (appended[i]) {
            continue;
        }
        float best = -std::numeric_limits<float>::infinity();
        int arg = 0;
        for (int r = 0; r < R; ++r) {
            const float s = assign_score(dir.data() + i * dk, h, r, dk, tmp);
            if (s > best) {
                best = s;
                arg  = r;
            }
        }
        dest[i] = arg;
    }
    for (int64_t i = 0; i < n; ++i) {
        if (dest[i] < 0) {
            continue;
        }
        const int r = dest[i];
        const float * k = key(p0 + i);
        const float * v = val(p0 + i);
        float * ks = h.ksum.data() + (size_t) r * dk;
        float * kq = h.ksq.data()  + (size_t) r * dk;
        float * vs = h.vsum.data() + (size_t) r * dv;
        for (int d = 0; d < dk; ++d) { ks[d] += k[d]; kq[d] += k[d] * k[d]; }
        for (int d = 0; d < dv; ++d) { vs[d] += v[d]; }
        h.count[r] += 1.0f;
        h.members[r].push_back((int32_t) (p0 + i));
    }
}

//
// ggml ops
//

// single-threaded: copy the ubatch's K/V from the cache and update the regions
static void lod_update_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * op = (llama_lod_layer_op *) userdata;
    llama_lod & lod = *op->lod;
    lod_layer & L = lod.pimpl->layers[op->il];
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    const int nkv = lod.n_head_kv, dk = lod.dk, dv = lod.dv;

    const int64_t pos0 = lod.pimpl->ubatch_pos0;
    const int64_t n    = lod.pimpl->ubatch_n;
    GGML_ASSERT(L.n_pos == pos0 && "LoD: ubatch does not continue the sequence");
    GGML_ASSERT(k->ne[2] >= pos0 + n && "LoD: KV cell for a position is missing (cell == position is assumed)");

    L.k.resize((size_t) (pos0 + n) * nkv * dk);
    L.v.resize((size_t) (pos0 + n) * nkv * dv);
    for (int64_t p = pos0; p < pos0 + n; ++p) {
        for (int h = 0; h < nkv; ++h) {
            read_row(k, h, p, L.k.data() + ((size_t) p * nkv + h) * dk);
            read_row(v, h, p, L.v.data() + ((size_t) p * nkv + h) * dv);
        }
    }
    L.n_pos = pos0 + n;

    // decode schedule of the reference engine: for a token at position t the regions cover
    // positions 1 .. round_up(t + 1, chunk) - local_window - 1, updated once per chunk
    const int64_t chunk = lod.params.chunk_size;
    const int64_t first_total = pos0 + 1;
    const int64_t last_total  = pos0 + n;
    auto target_of = [&](int64_t total) {
        const int64_t rounded = (total + chunk - 1) / chunk * chunk;
        return std::max<int64_t>(0, std::max<int64_t>(0, rounded - lod.params.local_window) - 1);
    };
    const int64_t target = target_of(first_total);
    GGML_ASSERT(target_of(last_total) == target &&
                "LoD: a ubatch must not cross a chunk boundary (use -ub <= chunk_size, aligned)");
    if (target > L.coverage) {
        for (int h = 0; h < nkv; ++h) {
            append_state(lod, L, h, L.coverage + 1, target + 1, first_total);
            if (lod.params.summary != 0) {
                lod_head & hs = L.heads[h];
                const int R = hs.n_regions();
                hs.kvar.resize((size_t) R * dk);
                for (int r = 0; r < R; ++r) {
                    const float inv = 1.0f / hs.count[r];
                    for (int d = 0; d < dk; ++d) {
                        const float mu = hs.ksum[(size_t) r * dk + d] * inv;
                        hs.kvar[(size_t) r * dk + d] = std::max(0.0f, hs.ksq[(size_t) r * dk + d] * inv - mu * mu);
                    }
                }
            }
        }
        L.coverage = target;
    }
    L.lod_ready = L.coverage > 0;

    ((float *) dst->data)[0] = 0.0f;
}

// multi-threaded: attention of every (token, head) pair over the LoD frontier
static void lod_attn_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * op = (llama_lod_layer_op *) userdata;
    llama_lod & lod = *op->lod;
    const lod_layer & L = lod.pimpl->layers[op->il];
    const ggml_tensor * q = dst->src[0];
    const int H = lod.n_head, nkv = lod.n_head_kv, dk = lod.dk, dv = lod.dv;
    const int gqa = H / nkv;
    const float scale = op->scale;
    const auto & P = lod.params;

    const int64_t pos0 = lod.pimpl->ubatch_pos0;
    const int64_t n    = lod.pimpl->ubatch_n;
    GGML_ASSERT(q->ne[2] == n);

    std::vector<float> qv(dk), acc(dv), coarse, route, mean_v(dv), q2;
    std::vector<int> order;
    std::vector<char> opened;

    double n_jobs = 0, n_lod = 0, n_exact = 0, n_coarse = 0;

    // trace records of this thread, written under the mutex at the end
    std::vector<uint8_t> trace_buf;
    std::vector<float>   reg_m, reg_s; // per opened region: running max and sum of exp(logit - max)
    std::vector<int>     open_list;

    for (int64_t job = ith; job < n * H; job += nth) {
        const int64_t t = job / H;
        const int     h = (int) (job % H);
        const int     kvh = h / gqa;
        const int64_t pos = pos0 + t;
        read_row(q, h, t, qv.data());
        n_jobs += 1;

        // online softmax
        float m = -std::numeric_limits<float>::infinity(), s = 0.0f;
        std::fill(acc.begin(), acc.end(), 0.0f);
        // logsumexp of the closed summaries and of sink + local window, for the trace
        float closed_m = -std::numeric_limits<float>::infinity(), closed_s = 0.0f;
        float local_m  = -std::numeric_limits<float>::infinity(), local_s  = 0.0f;
        auto lse_add = [](float & lm, float & ls, float x) {
            if (x > lm) { ls = ls * std::exp(lm - x) + 1.0f; lm = x; } else { ls += std::exp(x - lm); }
        };
        // adds exp(logit) * value (a summary's count is folded into its logit)
        auto add = [&](float logit, const float * value) {
            if (logit > m) {
                const float c = std::exp(m - logit);
                s *= c;
                for (int d = 0; d < dv; ++d) { acc[d] *= c; }
                m = logit;
            }
            const float w = std::exp(logit - m);
            s += w;
            for (int d = 0; d < dv; ++d) { acc[d] += w * value[d]; }
        };
        auto add_key = [&](int64_t p) {
            const float * kp = L.k.data() + ((size_t) p * nkv + kvh) * dk;
            const float * vp = L.v.data() + ((size_t) p * nkv + kvh) * dv;
            const float logit = dot(qv.data(), kp, dk) * scale;
            add(logit, vp);
            return logit;
        };

        const bool dense = !L.lod_ready || pos + 1 <= P.exact_decode_limit;
        if (dense) {
            for (int64_t p = 0; p <= pos; ++p) {
                add_key(p);
            }
        } else {
            const lod_head & hs = L.heads[kvh];
            const int R = hs.n_regions();

            // coarse logits and routing scores
            coarse.resize(R);
            route.resize(R);
            const float qr = P.route_norm_query ? rms(qv.data(), dk) : 1.0f;
            if (P.summary != 0) {
                q2.resize(dk);
                for (int d = 0; d < dk; ++d) { q2[d] = qv[d] * qv[d]; }
            }
            const float q2_mean = P.summary == 1 ? dot(qv.data(), qv.data(), dk) / dk : 0.0f;
            for (int r = 0; r < R; ++r) {
                const float logn = std::log(hs.count[r]);
                const float d = dot(qv.data(), hs.ksum.data() + (size_t) r * dk, dk) / hs.count[r] * scale;
                float corr = 0.0f;
                if (P.summary != 0 && hs.count[r] > 1.0f) {
                    const float * kv = hs.kvar.data() + (size_t) r * dk;
                    float spread;
                    if (P.summary == 2) {
                        spread = dot(q2.data(), kv, dk);
                    } else {
                        float tr = 0.0f;
                        for (int i = 0; i < dk; ++i) { tr += kv[i]; }
                        spread = q2_mean * tr;
                    }
                    float v = 0.5f * scale * scale * spread;
                    if (P.summary_soft > 0.0f) {
                        v = v / (1.0f + v / P.summary_soft);
                    }
                    corr = P.summary_gamma * v;
                }
                coarse[r] = d + logn + corr;
                route[r]  = d / qr + logn + (P.summary_route ? corr / qr : 0.0f);
            }
            opened.assign(R, 0);
            int n_ranked = 0;
            if (P.open_all) {
                std::fill(opened.begin(), opened.end(), 1);
            } else {
                const int K = std::min(P.route_count, R);
                // with a trace, also rank the next trace_near regions (near misses)
                n_ranked = lod.pimpl->trace ? std::min(R, K + P.trace_near) : K;
                order.resize(R);
                for (int r = 0; r < R; ++r) { order[r] = r; }
                std::partial_sort(order.begin(), order.begin() + n_ranked, order.end(),
                    [&](int a, int b) { return route[a] > route[b]; });
                for (int i = 0; i < K; ++i) {
                    if (hs.count[order[i]] <= P.max_region_size) {
                        opened[order[i]] = 1;
                    }
                }
            }

            const bool tracing = lod.pimpl->trace && pos % P.trace_every == 0;
            open_list.clear(); reg_m.clear(); reg_s.clear();
            for (int r = 0; r < R; ++r) {
                if (opened[r]) {
                    float rm = -std::numeric_limits<float>::infinity(), rs = 0.0f;
                    for (int32_t p : hs.members[r]) {
                        const float logit = add_key(p);
                        if (tracing) { lse_add(rm, rs, logit); }
                    }
                    n_exact += hs.members[r].size();
                    if (tracing) { open_list.push_back(r); reg_m.push_back(rm); reg_s.push_back(rs); }
                } else {
                    const float inv = 1.0f / hs.count[r];
                    const float * vs = hs.vsum.data() + (size_t) r * dv;
                    for (int d = 0; d < dv; ++d) { mean_v[d] = vs[d] * inv; }
                    add(coarse[r], mean_v.data());
                    if (tracing) { lse_add(closed_m, closed_s, coarse[r]); }
                    n_coarse += 1;
                }
            }
            // sink and local window
            {
                const float logit = add_key(0);
                if (tracing) { lse_add(local_m, local_s, logit); }
            }
            for (int64_t p = L.coverage + 1; p <= pos; ++p) {
                const float logit = add_key(p);
                if (tracing) { lse_add(local_m, local_s, logit); }
            }
            if (tracing) {
                // record: int32 pos, int16 layer, int16 head, int32 n_regions, int32 coverage,
                // int32 n_open, float closed_share, float local_share,
                // then n_open x { int32 region, int32 count, float share, float est_share }
                // shares are fractions of this query's (LoD) attention mass; est_share is what the
                // region's summary (its coarse logit) predicts it would have carried, i.e. the
                // estimate a runtime has before reading the region's exact keys
                const float inv_s = 1.0f / s;
                const float closed_share = closed_s * std::exp(closed_m - m) * inv_s;
                const float local_share  = local_s  * std::exp(local_m  - m) * inv_s;
                const int32_t hdr_i[2] = { (int32_t) pos, (int32_t) ((op->il & 0xffff) | (h << 16)) };
                const int32_t hdr_j[3] = { R, (int32_t) L.coverage, (int32_t) open_list.size() };
                const float   hdr_f[2] = { closed_share, local_share };
                auto put = [&](const void * p, size_t nb) {
                    const uint8_t * b = (const uint8_t *) p;
                    trace_buf.insert(trace_buf.end(), b, b + nb);
                };
                put(hdr_i, sizeof(hdr_i)); put(hdr_j, sizeof(hdr_j)); put(hdr_f, sizeof(hdr_f));
                for (size_t i = 0; i < open_list.size(); ++i) {
                    const int r = open_list[i];
                    const int32_t rc[2] = { r, (int32_t) hs.members[r].size() };
                    const float sh[2] = { reg_s[i] * std::exp(reg_m[i] - m) * inv_s,
                                          std::exp(coarse[r] - m) * inv_s };
                    put(rc, sizeof(rc)); put(sh, sizeof(sh));
                }
                // v3: near misses, the regions ranked right after the routed ones (not opened):
                // int32 n_near, then n_near x { int32 region, int32 count }
                std::vector<int32_t> near;
                for (int i = std::min(P.route_count, R); i < n_ranked; ++i) {
                    const int r = order[i];
                    if (!opened[r]) { near.push_back(r); near.push_back((int32_t) hs.members[r].size()); }
                }
                const int32_t n_near = (int32_t) near.size() / 2;
                put(&n_near, sizeof(n_near));
                if (n_near) { put(near.data(), near.size() * sizeof(int32_t)); }
            }
            n_exact += 1 + (pos - L.coverage);
            n_lod += 1;
        }

        float * out = (float *) dst->data + t * (H * dv) + (int64_t) h * dv;
        const float inv = 1.0f / s;
        for (int d = 0; d < dv; ++d) {
            out[d] = acc[d] * inv;
        }
    }

    if (!trace_buf.empty()) {
        std::lock_guard<std::mutex> lock(lod.pimpl->stats_mutex);
        std::fwrite(trace_buf.data(), 1, trace_buf.size(), lod.pimpl->trace);
    }
    if (P.stats) {
        std::lock_guard<std::mutex> lock(lod.pimpl->stats_mutex);
        auto & st = lod.pimpl->stats[op->il];
        st.n_queries += n_jobs;
        st.n_lod     += n_lod;
        st.n_exact   += n_exact;
        st.n_coarse  += n_coarse;
    }
}

ggml_tensor * llama_lod::build_attn(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                    ggml_tensor * k_cpy, ggml_tensor * v_cpy, float scale, int il) {
    GGML_ASSERT(q->ne[0] == dk && q->ne[1] == n_head);
    GGML_ASSERT(k->ne[0] == dk && k->ne[1] == n_head_kv);
    GGML_ASSERT(v->ne[0] == dv && v->ne[1] == n_head_kv && "LoD: requires a non-transposed V cache (flash attention)");

    auto & op = pimpl->ops[il];
    op.scale = scale;

    ggml_tensor * upd_args[] = { k, v, k_cpy, v_cpy };
    ggml_tensor * upd = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, upd_args, 4, lod_update_op, 1, &op);

    ggml_tensor * attn_args[] = { q, upd };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, (int64_t) dv * n_head, q->ne[2], 1, 1, attn_args, 2,
                          lod_attn_op, GGML_N_TASKS_MAX, &op);
}

std::unique_ptr<llama_lod> llama_lod_from_env(int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v) {
    const char * env = std::getenv("LLAMA_LOD");
    if (env == nullptr || std::strcmp(env, "0") == 0 || std::strcmp(env, "") == 0) {
        return nullptr;
    }
    llama_lod_params params;
    std::string err;
    if (!params.parse(env, err)) {
        LLAMA_LOG_ERROR("%s: LLAMA_LOD: %s\n", __func__, err.c_str());
        GGML_ABORT("invalid LLAMA_LOD");
    }
    LLAMA_LOG_INFO("%s: LoD attention enabled: %s\n", __func__, params.to_string().c_str());
    return std::make_unique<llama_lod>(params, n_layer, n_head, n_head_kv, head_dim_k, head_dim_v);
}
