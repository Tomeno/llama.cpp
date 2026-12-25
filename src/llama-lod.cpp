#include "llama-lod.h"
#include "llama-hparams.h"

#include "llama-batch.h"
#include "llama-impl.h"

#include "ggml-cpu.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <atomic>
#include <thread>
#include <unordered_map>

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
            else if (key == "dense_first")        { dense_first        = std::stoi(val); }
            else if (key == "dense_f16")          { dense_f16          = std::stoi(val) != 0; }
            else if (key == "exact_decode_limit") { exact_decode_limit = std::stoi(val); }
            else if (key == "route_norm_query")   { route_norm_query   = std::stoi(val) != 0; }
            else if (key == "open_all")           { open_all           = std::stoi(val) != 0; }
            else if (key == "tile")               { tile               = std::stoi(val) != 0; }
            else if (key == "prefill") {
                if (val != "lod" && val != "dense") { err = "prefill must be lod or dense"; return false; }
                prefill_dense = val == "dense";
            }
            else if (key == "stats")              { stats              = std::stoi(val) != 0; }
            else if (key == "trace")              { trace              = val; }
            else if (key == "summary_file")       { summary_file       = val; }
            else if (key == "open_trace")         { open_trace         = val; }
            else if (key == "summary_pages")      { summary_pages      = std::stoi(val) != 0; }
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
            else if (key == "route_err")          { route_err          = std::stoi(val) != 0; }
            else if (key == "pages")              { pages              = std::stoi(val); }
            else if (key == "group_union")        { group_union        = std::stoi(val) != 0; }
            else if (key == "table_q8")           { table_q8           = std::stoi(val) != 0; }
            else if (key == "tile_union")         { tile_union         = std::stoi(val) != 0; }
            else if (key == "prefill_route")      { prefill_route      = std::stoi(val); }
            else if (key == "prefill_pages")      { prefill_pages      = std::stof(val); }
            else if (key == "cache")              { cache              = std::stoi(val); }
            else if (key == "cache_every")        { cache_every        = std::max(1, std::stoi(val)); }
            else if (key == "kv_old")             { kv_old             = std::stof(val); }
            else if (key == "kv_old_type")        { kv_old_type        = val; }
            else if (key == "kv_old_skip")        { kv_old_skip        = std::max(0, std::stoi(val)); }
            else if (key == "kv_old_promote")     { kv_old_promote     = std::stoi(val); }
            else if (key == "kv_imp")             { kv_imp             = std::stof(val); }
            else if (key == "kv_imp_every")       { kv_imp_every       = std::max(1, std::stoi(val)); }
            else if (key == "route_gamma")        { route_gamma        = std::stof(val); }
            else if (key == "rebalance")          { rebalance          = std::max(0, std::stoi(val)); }
            else if (key == "rebalance_min")      { rebalance_min      = std::max(1, std::stoi(val)); }
            else if (key == "rebalance_grow")     { rebalance_grow     = std::max(0.0f, std::stof(val)); }
            else if (key == "layers") {
                layers.clear();
                std::stringstream ls(val);
                std::string r;
                while (std::getline(ls, r, ':')) {
                    const auto dash = r.find('-');
                    const int a = std::stoi(r.substr(0, dash));
                    const int b = dash == std::string::npos ? a : std::stoi(r.substr(dash + 1));
                    layers.push_back({ a, b });
                }
            }
            else if (key == "rc_layers" || key == "pr_layers") {
                auto & dst = key == "rc_layers" ? rc_layers : pr_layers;
                dst.clear();
                std::stringstream ls(val);
                std::string r;
                while (std::getline(ls, r, ':')) {
                    const auto slash = r.find('/');
                    if (slash == std::string::npos) { err = key + ": expected a-b/N"; return false; }
                    const std::string range = r.substr(0, slash);
                    const auto dash = range.find('-');
                    const int a = std::stoi(range.substr(0, dash));
                    const int b = dash == std::string::npos ? a : std::stoi(range.substr(dash + 1));
                    dst.push_back({ a, b, std::stoi(r.substr(slash + 1)) });
                }
            }
            else if (key == "kv") {
                if      (val == "gpu")  { kv = 0; }
                else if (val == "host") { kv = 1; }
                else { err = "kv must be gpu or host"; return false; }
            }
            else if (key == "archive") {
                if      (val == "gpu"  || val == "0") { archive = 0; }
                else if (val == "host" || val == "1") { archive = 1; }
                else { err = "archive must be gpu or host"; return false; }
            }
            else if (key == "impl") {
                if      (val == "auto") { impl = -1; }
                else if (val == "cpu")  { impl = 0; }
                else if (val == "gpu")  { impl = 1; }
                else { err = "impl must be auto, cpu or gpu"; return false; }
            }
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
       << ",route_count=" << route_count << ",max_region_size=" << max_region_size << ",dense_first=" << dense_first
       << ",dense_f16=" << (dense_f16 ? 1 : 0) << (summary_file.empty() ? std::string() : ",summary_file=" + summary_file + ",summary_pages=" + std::to_string(summary_pages ? 1 : 0)) << ",exact_decode_limit=" << exact_decode_limit << ",route_norm_query=" << route_norm_query
       << ",open_all=" << open_all << ",tile=" << tile << ",prefill=" << (prefill_dense ? "dense" : "lod") << ",summary=" << (summary == 0 ? "mean" : summary == 1 ? "iso" : "diag")
       << ",summary_gamma=" << summary_gamma << ",summary_soft=" << summary_soft << ",summary_route=" << summary_route
       << ",route_gamma=" << route_gamma_eff() << ",route_err=" << route_err << ",pages=" << pages << ",group_union=" << group_union << ",table_q8=" << table_q8
       << ",tile_union=" << tile_union << ",prefill_route=" << prefill_route << ",prefill_pages=" << prefill_pages
       << ",rebalance=" << rebalance << ",rebalance_min=" << rebalance_min << ",rebalance_grow=" << rebalance_grow
       << ",impl=" << (impl < 0 ? "auto" : impl == 0 ? "cpu" : "gpu") << ",archive=" << (archive ? "host" : "gpu") << ",kv=" << (kv ? "host" : "gpu") << ",cache=" << cache
       << (kv_old > 0.0f ? ",kv_old=" + std::to_string(kv_old) + ",kv_old_type=" + kv_old_type : std::string());
    if (!rc_layers.empty()) {
        os << ",rc_layers=";
        for (size_t i = 0; i < rc_layers.size(); ++i) {
            os << (i ? ":" : "") << rc_layers[i].a << "-" << rc_layers[i].b << "/" << rc_layers[i].rc;
        }
    }
    if (!pr_layers.empty()) {
        os << ",pr_layers=";
        for (size_t i = 0; i < pr_layers.size(); ++i) {
            os << (i ? ":" : "") << pr_layers[i].a << "-" << pr_layers[i].b << "/" << pr_layers[i].rc;
        }
    }
    if (!layers.empty()) {
        os << ",layers=";
        for (size_t i = 0; i < layers.size(); ++i) {
            os << (i ? ":" : "") << layers[i].first << "-" << layers[i].second;
        }
    }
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
#define LOD_PAGE 16
#define LOD_DYN  32 // ints of a layer's dyn

struct lod_head {
    std::vector<ggml_fp16_t> kmu; // [R, dk] mean key
    std::vector<ggml_fp16_t> kvr; // [R, dk] per-dimension key variance
    std::vector<ggml_fp16_t> vmu; // [R, dv] mean value
    std::vector<float>   kvar;    // [R, dk] float copy of kvr, refreshed after each update (CPU path only)
    std::vector<float>   count;   // [R]
    std::vector<std::vector<int32_t>> members; // region -> positions

    // pages: a region with more than LOD_PAGE members is split, in member order, into pages of LOD_PAGE members
    std::vector<ggml_fp16_t> lk, lq, lv;        // [R, dk/dk/dv] mean key, key variance, mean value of the last page of a paged region
    std::vector<std::vector<int32_t>> pages;    // region -> page ids (empty: one page, or no room in the page table)
    std::vector<char> nopage;                   // the page table was full when the region needed a page
    int32_t n_pages = 0;
    int64_t r_cap   = 0; // region count to reserve for at once (0: grow by 1/4)

    int n_regions() const { return (int) count.size(); }
};

// add a key and value to f16 mean / variance / mean rows (Welford); n: count after the add (n = 1 resets the rows)
static void lod_moments_add(ggml_fp16_t * mu, ggml_fp16_t * var, ggml_fp16_t * vm, const float * k, const float * v, float n, int dk, int dv) {
    const float w = 1.0f / n;
    for (int d = 0; d < dk; ++d) {
        const float m0 = ggml_fp16_to_fp32(mu[d]);
        const float m1 = m0 + (k[d] - m0) * w;
        const float s  = ggml_fp16_to_fp32(var[d]);
        mu[d]  = ggml_fp32_to_fp16(m1);
        var[d] = ggml_fp32_to_fp16(std::min(std::max(0.0f, s + ((k[d] - m0) * (k[d] - m1) - s) * w), 65504.0f));
    }
    for (int d = 0; d < dv; ++d) {
        const float m0 = ggml_fp16_to_fp32(vm[d]);
        vm[d] = ggml_fp32_to_fp16(m0 + (v[d] - m0) * w);
    }
}

// f16 mean / variance / mean rows of n keys and values from their sums
static void lod_moments_set(ggml_fp16_t * mu, ggml_fp16_t * var, ggml_fp16_t * vm, const float * ks, const float * kq, const float * vs, float n, int dk, int dv) {
    const float inv = n > 0.0f ? 1.0f / n : 0.0f;
    for (int d = 0; d < dk; ++d) {
        const float m = ks[d] * inv;
        mu[d]  = ggml_fp32_to_fp16(m);
        var[d] = ggml_fp32_to_fp16(std::min(std::max(0.0f, kq[d] * inv - m * m), 65504.0f));
    }
    for (int d = 0; d < dv; ++d) {
        vm[d] = ggml_fp32_to_fp16(vs[d] * inv);
    }
}

// page table row: mean key, mean value, key variance
static void lod_page_row(const ggml_fp16_t * mu, const ggml_fp16_t * var, const ggml_fp16_t * vm, int dk, int dv, std::vector<float> & out) {
    const size_t o = out.size();
    out.resize(o + 2 * dk + dv);
    float * x = out.data() + o;
    ggml_fp16_to_fp32_row(mu, x, dk);
    ggml_fp16_to_fp32_row(vm, x + dk, dv);
    ggml_fp16_to_fp32_row(var, x + dk + dv, dk);
}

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

// kv=host prompt: copy plan of a layer's host cache into the VRAM staging buffer
// same layout as lod_kv_stage in ggml/src/ggml-cuda/lod-attn.cu
struct lod_kv_stage {
    uint32_t       magic = 0x4c4f4453u;
    int32_t        state = 0; // 1: copy issued
    const void   * k_host = nullptr, * v_host = nullptr;
    void         * k_dev  = nullptr, * v_dev  = nullptr;
    size_t         k_bytes = 0, v_bytes = 0;
    lod_kv_stage * next = nullptr; // the next layer that uses the staging buffer
};

// GPU implementation: the per-layer state on the device, and where the layer's KV cache is
struct lod_gpu_layer {
    bool active = false;
    ggml_tensor * kc   = nullptr; // F16 [dk, R_max, n_kv_head] region mean keys
    ggml_tensor * vct  = nullptr; // F16 [R_max, dv, n_kv_head] region mean values, transposed
    ggml_tensor * kvar = nullptr; // F32 [dk, R_max, n_kv_head] per-dimension key variance (summary=diag)
    ggml_tensor * meta = nullptr; // I32 [R_max + 1 + n_ctx (+ R_max + 1 + P_max), n_kv_head] CSR offsets, the members (, page CSR offsets, page ids)
    ggml_tensor * pk = nullptr, * pv = nullptr, * pvar = nullptr; // pages: like kc, kvar with P_max rows; pv: F16 [dv, P_max, n_kv_head] mean values
    ggml_tensor * dyn  = nullptr; // I32 [12] pos0, coverage, R, ready, host pointers of K and V (or 0), ring size W (or 0)
    ggml_tensor * ring_k = nullptr, * ring_v = nullptr; // kv=host: [n_embd_kv_gqa, W] of the cache types
    std::vector<float> vscale; // [dk, n_kv_head] weights of the key variance (summary_file), empty: 1

    // archive=host: pinned host copies of the archived K/V rows (same row layout as the cache)
    ggml_backend_buffer_type_t host_buft = nullptr;
    ggml_backend_buffer_t ak = nullptr, av = nullptr;

    // the layer's KV cache tensors, recorded when the graph is built
    const ggml_tensor * k_src = nullptr, * v_src = nullptr;
    size_t  k_offs = 0, v_offs = 0, k_nb1 = 0, k_nb2 = 0, v_nb1 = 0, v_nb2 = 0;
    ggml_type k_type = GGML_TYPE_F16, v_type = GGML_TYPE_F16;

    lod_layer host; // regions on the host (no K/V copies)
    lod_kv_stage stage;

    // kv=host VRAM cache of opened regions' members
    // I32 [3*R_max (+ 2*P_max), n_kv_head]: first slot, cached members, open count of each region; with pages
    // slot + 1 and open count of each page
    ggml_tensor * ctab  = nullptr;
    ggml_tensor * arena = nullptr; // I8 [n_kv_head * slots * slot_bytes]: K row + V row per slot
    ggml_tensor * otrace = nullptr; // I32 [n_kv_head, n_ctx]: exact reads of each key (open_trace)
    std::vector<char>    kv_orig[2]; // kv_old_promote: K/V rows before rounding
    std::vector<int32_t> ot_prev;    // kv_old_promote: otrace at the last call
    std::vector<int32_t> last;       // kv_old_promote: [n_ctx, n_kv_head] decoded token of the last exact read (-1: none)
    std::vector<uint8_t> cold;       // kv_imp: [n_ctx, n_kv_head] row rounded for good
    std::vector<std::vector<float>>                score;  // per kv head: decayed open count of each region
    std::vector<std::vector<float>>                pscore; // per kv head: decayed open count of each page
    struct cslot { int r, n, s; }; // region, cached members, first slot
    std::vector<std::vector<cslot>> cached; // per kv head
};

struct llama_lod::impl {
    std::vector<lod_layer>          layers;
    std::vector<lod_gpu_layer>      gpu_layers;
    std::vector<ggml_context *>     gpu_ctxs;
    std::vector<ggml_backend_buffer_t> gpu_bufs;
    int64_t R_max = 0;
    int64_t P_max = 0;                  // pages: rows of the page tables
    int64_t n_ctx = 0;
    int64_t W     = 0;                  // kv=host: ring size
    int64_t n_written = 0;              // kv=host: positions < n_written are in the ring or the host cache
    int64_t n_stored  = 0;              // kv=host: positions < n_stored are in the host cache
    int64_t n_old     = 0;              // kv_old: positions < n_old are rounded through kv_old_type
    int64_t n_promoted = 0, n_promote_calls = 0; // kv_old_promote: restored key rows, decoded tokens
    int64_t n_hot = 0;                  // kv_old_promote: rounded rows that are hot now
    int64_t imp_pos = 0;                // kv_imp: position of the last ranking
    double  hot_sum = 0.0;              // kv_old_promote: sum of n_hot over decoded tokens
    int64_t slots     = 0;              // VRAM cache: slots per kv head and layer
    int64_t slot_b    = 0;              // VRAM cache: bytes of a slot (K row + V row of one head)
    int64_t cache_pos = 0;              // VRAM cache: position of the last refresh
    int     n_refresh = 0;              // VRAM cache: refreshes since the prompt
    // region assignment scores on the GPU: a backend of the state's device and an allocator for small graphs
    ggml_backend_t sbk    = nullptr;
    ggml_gallocr_t salloc = nullptr;
    ggml_tensor * ring_idx = nullptr;  // kv=host: I32 ring slots of the ubatch's tokens
    // kv=host prompt: one VRAM staging buffer for the old positions of all layers, filled one layer ahead by the op
    ggml_context *        stage_ctx = nullptr;
    ggml_backend_buffer_t stage_buf = nullptr;
    ggml_tensor *  stage_k = nullptr, * stage_v = nullptr;
    lod_kv_stage * stage_prev = nullptr;
    int            stage_last_il = -1;
    std::vector<ggml_tensor *> dyn_all; // per state buffer: I32 [LOD_DYN * n_layer], the layers' dyn are views (one upload per ubatch)
    // GPU: host time of the updates (us): fetch, region update, upload, and their count
    int64_t t_fetch = 0, t_assign = 0, n_update = 0;
    int64_t t_rebalance = 0, rebalanced_cov = 0;
    std::vector<llama_lod_layer_op> ops;
    std::vector<lod_stats>          stats;
    std::mutex                      stats_mutex;
    FILE *                          trace = nullptr; // guarded by stats_mutex

    int64_t ubatch_pos0 = 0;
    int64_t ubatch_n    = 0;
    int64_t next_pos    = 0; // position after the last ubatch
    bool    replay      = false; // rebuilding the state after a rollback: the ring does not hold the rows
    bool    loaded      = false; // the KV cache was loaded from a saved state: the host cache holds all rows
    bool    changed     = false; // the loaded cache differs in the positions the regions cover
    uint64_t load_hash  = 0;     // hash of the covered K rows before the load

    // prefill=dense: the region update of a prompt ubatch runs on this thread while the GPU computes
    std::thread updater;
    bool        async_update = false;
    void wait() {
        if (updater.joinable()) {
            updater.join();
        }
        async_update = false;
    }
};

// the grouped kernels take at most 8 query heads per kv head (LOD_GMAX of lod-attn.cu)
static const int LOD_MAX_GROUP = 8;

static llama_lod_params lod_fit_params(llama_lod_params params, int n_head, int n_head_kv, bool gpu) {
    if (gpu && n_head > LOD_MAX_GROUP * n_head_kv && (params.group_union || params.tile_union || params.pages > 0)) {
        LLAMA_LOG_WARN("%s: LoD gpu: %d query heads per kv head (max %d), group_union, tile_union and pages are off\n",
                       __func__, n_head / n_head_kv, LOD_MAX_GROUP);
        params.group_union = false;
        params.tile_union  = false;
        params.pages       = 0;
    }
    return params;
}

llama_lod::llama_lod(const llama_lod_params & params_in, int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v,
                     int64_t n_ctx, const std::vector<ggml_backend_buffer_type_t> & layer_buft, ggml_type type_k, ggml_type type_v)
    : params(lod_fit_params(params_in, n_head, n_head_kv, !layer_buft.empty())), n_layer(n_layer), n_head(n_head), n_head_kv(n_head_kv), dk(head_dim_k), dv(head_dim_v),
      pimpl(std::make_unique<impl>()) {
    if (!layer_buft.empty()) {
        // GPU implementation: persistent state tensors, one buffer per buffer type
        GGML_ASSERT(dk == dv && "LoD gpu: K and V head sizes must match");
        GGML_ASSERT(params.summary != 1 && "LoD gpu: summary=iso is not supported, use diag");
        GGML_ASSERT(params.trace.empty() && "LoD gpu: trace is only supported by impl=cpu");
        use_gpu = true;
        pimpl->n_ctx = n_ctx;
        pimpl->R_max = std::max<int64_t>({ (int64_t) params.state_min_size, (int64_t) params.chunk_size,
            (int64_t) std::floor(params.state_growth * std::sqrt((double) n_ctx)) + 1 });
        pimpl->R_max = (pimpl->R_max + 31) / 32 * 32;
        if (params.pages > 0) {
            GGML_ASSERT(params.rebalance == 0 && params.group_union && dk == dv && "LoD: pages need group_union, no rebalance, dk == dv");
            pimpl->P_max = (n_ctx / LOD_PAGE + 32 + 31) / 32 * 32;
        }
        if (params.kv) {
            const int64_t need = std::max<int64_t>(params.exact_decode_limit, params.local_window + params.chunk_size) + params.chunk_size;
            pimpl->W = 1;
            while (pimpl->W < need) { pimpl->W *= 2; }
        }
        pimpl->gpu_layers.resize(n_layer);
        if (params.kv && params.cache > 0 && params.group_union) {
            int n_active = 0;
            for (int il = 0; il < n_layer; ++il) {
                n_active += il < (int) layer_buft.size() && layer_buft[il] ? 1 : 0;
            }
            pimpl->slot_b = (int64_t) (ggml_row_size(type_k, dk) + ggml_row_size(type_v, dv));
            pimpl->slots  = std::max<int64_t>(0, ((int64_t) params.cache << 20) / std::max(1, n_active * n_head_kv) / pimpl->slot_b);
        }
        std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context *>> ctxs;
        for (int il = 0; il < n_layer; ++il) {
            if (il >= (int) layer_buft.size() || !layer_buft[il]) {
                continue;
            }
            ggml_context * ctx = nullptr;
            for (auto & c : ctxs) {
                if (c.first == layer_buft[il]) { ctx = c.second; }
            }
            if (!ctx) {
                ggml_init_params ip = { (20 * (size_t) n_layer + 1) * ggml_tensor_overhead(), nullptr, true };
                ctx = ggml_init(ip);
                ctxs.push_back({ layer_buft[il], ctx });
                pimpl->gpu_ctxs.push_back(ctx);
                pimpl->dyn_all.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, LOD_DYN * (int64_t) n_layer));
            }
            ggml_tensor * dyn_all = nullptr;
            for (size_t c = 0; c < ctxs.size(); ++c) {
                if (ctxs[c].second == ctx) { dyn_all = pimpl->dyn_all[c]; }
            }
            auto & G = pimpl->gpu_layers[il];
            G.active = true;
            const ggml_type ttype = params.table_q8 && dk % ggml_blck_size(GGML_TYPE_Q8_0) == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            G.kc   = ggml_new_tensor_3d(ctx, ttype, dk, pimpl->R_max, n_head_kv);
            G.vct  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, pimpl->R_max, dv, n_head_kv);
            G.kvar = params.summary == 2 ? ggml_new_tensor_3d(ctx, ttype, dk, pimpl->R_max, n_head_kv) : nullptr;
            G.meta = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, pimpl->R_max + 1 + n_ctx + (pimpl->P_max > 0 ? pimpl->R_max + 1 + pimpl->P_max : 0), n_head_kv);
            if (pimpl->P_max > 0) {
                G.pk   = ggml_new_tensor_3d(ctx, ttype, dk, pimpl->P_max, n_head_kv);
                G.pv   = ggml_new_tensor_3d(ctx, ttype, dv, pimpl->P_max, n_head_kv);
                G.pvar = params.summary == 2 ? ggml_new_tensor_3d(ctx, ttype, dk, pimpl->P_max, n_head_kv) : nullptr;
            }
            G.dyn  = ggml_view_1d(ctx, dyn_all, LOD_DYN, (size_t) il * LOD_DYN * sizeof(int32_t));
            if (pimpl->slots > 0) {
                G.ctab  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3 * pimpl->R_max + 2 * pimpl->P_max, n_head_kv);
                G.arena = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n_head_kv * pimpl->slots * pimpl->slot_b);
                G.score.assign(n_head_kv, std::vector<float>());
                G.pscore.assign(n_head_kv, std::vector<float>(pimpl->P_max, 0.0f));
                G.cached.assign(n_head_kv, {});
            }
            if (!params.open_trace.empty() || params.kv_old_promote || params.kv_imp > 0.0f) {
                G.otrace = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_head_kv, n_ctx);
            }
            if (params.kv) {
                G.ring_k = ggml_new_tensor_2d(ctx, type_k, (int64_t) dk * n_head_kv, pimpl->W);
                G.ring_v = ggml_new_tensor_2d(ctx, type_v, (int64_t) dv * n_head_kv, pimpl->W);
                if (!pimpl->ring_idx) {
                    pimpl->ring_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16384);
                }
            }
            if (params.archive) {
                G.host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_buft_get_device(layer_buft[il]));
                GGML_ASSERT(G.host_buft && "LoD: archive=host needs a device with a pinned host buffer type");
            }
            G.host.heads.resize(n_head_kv);
            for (auto & hs : G.host.heads) { hs.r_cap = pimpl->R_max; }
        }
        size_t total = 0;
        for (auto & c : ctxs) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c.second, c.first);
            GGML_ASSERT(buf && "LoD gpu: cannot allocate the state");
            ggml_backend_buffer_clear(buf, 0);
            total += ggml_backend_buffer_get_size(buf);
            pimpl->gpu_bufs.push_back(buf);
        }
        if (!ctxs.empty() && !std::getenv("LLAMA_LOD_CPU_ASSIGN")) {
            pimpl->sbk = ggml_backend_dev_init(ggml_backend_buft_get_device(ctxs[0].first), nullptr);
            if (pimpl->sbk) {
                pimpl->salloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pimpl->sbk));
            }
        }
        if (!params.summary_file.empty()) {
            // "LODS", version 1, dk, count, then count x (layer, kv head, dk weights)
            FILE * f = std::fopen(params.summary_file.c_str(), "rb");
            GGML_ASSERT(f && "LoD: cannot open summary_file");
            char magic[4];
            int32_t hdr[3];
            GGML_ASSERT(std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "LODS", 4) == 0 && "LoD: summary_file: bad magic");
            GGML_ASSERT(std::fread(hdr, sizeof(int32_t), 3, f) == 3 && hdr[0] == 1 && hdr[1] == dk && "LoD: summary_file: bad version or head size");
            const float g = params.summary_gamma > 0.0f ? params.summary_gamma : 1.0f;
            int n_used = 0;
            std::vector<float> w(dk);
            for (int i = 0; i < hdr[2]; ++i) {
                int32_t lh[2];
                GGML_ASSERT(std::fread(lh, sizeof(int32_t), 2, f) == 2 && std::fread(w.data(), sizeof(float), dk, f) == (size_t) dk && "LoD: summary_file: truncated");
                if (lh[0] < 0 || lh[0] >= n_layer || lh[1] < 0 || lh[1] >= n_head_kv || !pimpl->gpu_layers[lh[0]].active) {
                    continue;
                }
                auto & G = pimpl->gpu_layers[lh[0]];
                G.vscale.resize((size_t) dk * n_head_kv, 1.0f);
                for (int d = 0; d < dk; ++d) {
                    // the kernels multiply the variance by summary_gamma
                    G.vscale[(size_t) lh[1] * dk + d] = w[d] / g;
                }
                n_used++;
            }
            std::fclose(f);
            LLAMA_LOG_INFO("%s: LoD: %d of %d summary weight sets from %s\n", __func__, n_used, hdr[2], params.summary_file.c_str());
        }
        LLAMA_LOG_INFO("%s: LoD gpu: R_max = %lld, state %.1f MiB%s\n", __func__, (long long) pimpl->R_max, total / 1048576.0,
                       params.kv ? (", kv=host, ring " + std::to_string(pimpl->W)).c_str() : "");
    }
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

// "LODO", version 1, n_layer, n_head_kv, n_ctx, LOD_PAGE; then per traced layer: layer, n_pos, the counts
// [n_ctx, n_head_kv], and per kv head: region count, then per region: member count and the positions in member order
void llama_lod::write_open_trace() const {
    FILE * f = std::fopen(params.open_trace.c_str(), "wb");
    if (!f) {
        LLAMA_LOG_ERROR("%s: LoD: cannot open %s\n", __func__, params.open_trace.c_str());
        return;
    }
    int32_t hdr[6] = { 0x4f444f4c, 1, n_layer, n_head_kv, 0, LOD_PAGE };
    for (const auto & G : pimpl->gpu_layers) {
        if (G.otrace) { hdr[4] = (int32_t) G.otrace->ne[1]; break; }
    }
    std::fwrite(hdr, sizeof(hdr), 1, f);
    std::vector<int32_t> cnt;
    for (int il = 0; il < n_layer; ++il) {
        const auto & G = pimpl->gpu_layers[il];
        if (!G.otrace) {
            continue;
        }
        const int32_t lh[2] = { il, (int32_t) G.host.n_pos };
        std::fwrite(lh, sizeof(lh), 1, f);
        cnt.resize(ggml_nelements(G.otrace));
        ggml_backend_tensor_get(G.otrace, cnt.data(), 0, ggml_nbytes(G.otrace));
        std::fwrite(cnt.data(), sizeof(int32_t), cnt.size(), f);
        for (const auto & hs : G.host.heads) {
            const int32_t R = hs.n_regions();
            std::fwrite(&R, sizeof(R), 1, f);
            for (const auto & m : hs.members) {
                const int32_t n = (int32_t) m.size();
                std::fwrite(&n, sizeof(n), 1, f);
                std::fwrite(m.data(), sizeof(int32_t), m.size(), f);
            }
        }
    }
    std::fclose(f);
    LLAMA_LOG_INFO("%s: LoD: open trace written to %s\n", __func__, params.open_trace.c_str());
}

llama_lod::~llama_lod() {
    pimpl->wait();
    if (!params.open_trace.empty()) {
        write_open_trace();
    }
    if (params.kv_old_promote) {
        int64_t n_rows = 0;
        for (const auto & G : pimpl->gpu_layers) {
            if (!G.last.empty()) {
                n_rows += (pimpl->n_old - params.kv_old_skip) * n_head_kv;
            }
        }
        // the common logger may be stopped when the context is freed
        fprintf(stderr, "%s: LoD kv_old_promote: %lld key rows restored over %lld decoded tokens (%.1f per token), hot share of the rounded rows: mean %.4f, end %.4f\n",
                       __func__, (long long) pimpl->n_promoted, (long long) pimpl->n_promote_calls,
                       (double) pimpl->n_promoted / std::max<int64_t>(1, pimpl->n_promote_calls),
                       pimpl->hot_sum / std::max<int64_t>(1, pimpl->n_promote_calls) / std::max<int64_t>(1, n_rows), (double) pimpl->n_hot / std::max<int64_t>(1, n_rows));
    }
    if (pimpl->salloc) { ggml_gallocr_free(pimpl->salloc); }
    if (pimpl->sbk)    { ggml_backend_free(pimpl->sbk); }
    if (pimpl->stage_buf) { ggml_backend_buffer_free(pimpl->stage_buf); }
    if (pimpl->stage_ctx) { ggml_free(pimpl->stage_ctx); }
    for (auto & G : pimpl->gpu_layers) {
        if (G.ak) { ggml_backend_buffer_free(G.ak); }
        if (G.av) { ggml_backend_buffer_free(G.av); }
    }
    for (auto * b : pimpl->gpu_bufs) {
        ggml_backend_buffer_free(b);
    }
    for (auto * c : pimpl->gpu_ctxs) {
        ggml_free(c);
    }
    if (pimpl->trace) {
        std::fclose(pimpl->trace);
    }
    if (!params.stats) {
        return;
    }
    if (use_gpu) {
        LLAMA_LOG_INFO("%s: LoD gpu: %lld updates, host time fetch %.1f ms, regions + upload %.1f ms\n", __func__,
                       (long long) pimpl->n_update, pimpl->t_fetch / 1e3, pimpl->t_assign / 1e3);
    }
    for (int il = 0; il < n_layer; ++il) {
        const auto & L  = use_gpu ? pimpl->gpu_layers[il].host : pimpl->layers[il];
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

//
// region construction (the paper's scheduled append-and-merge update)
//

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
__attribute__((target("avx2,fma")))
static float dot_avx2(const float * a, const float * b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float r = _mm_cvtss_f32(h);
    for (; i < n; ++i) { r += a[i] * b[i]; }
    return r;
}
__attribute__((target("avx2,fma")))
static float hsum_avx2(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}
// out[i*nb + j] = a_i . b_j for 4 rows of a and 2 rows of b, n % 8 == 0
__attribute__((target("avx2,fma")))
static void dots_4x2_avx2(const float * a, const float * b, int n, float * out, int nb) {
    __m256 c[4][2];
    for (int i = 0; i < 4; ++i) { c[i][0] = c[i][1] = _mm256_setzero_ps(); }
    for (int d = 0; d < n; d += 8) {
        const __m256 b0 = _mm256_loadu_ps(b + d), b1 = _mm256_loadu_ps(b + n + d);
        for (int i = 0; i < 4; ++i) {
            const __m256 x = _mm256_loadu_ps(a + (size_t) i * n + d);
            c[i][0] = _mm256_fmadd_ps(x, b0, c[i][0]);
            c[i][1] = _mm256_fmadd_ps(x, b1, c[i][1]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        out[(size_t) i * nb + 0] = hsum_avx2(c[i][0]);
        out[(size_t) i * nb + 1] = hsum_avx2(c[i][1]);
    }
}
static const bool lod_have_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
static float fast_dot(const float * a, const float * b, int n) {
    return lod_have_avx2 ? dot_avx2(a, b, n) : dot(a, b, n);
}
#else
static float fast_dot(const float * a, const float * b, int n) { return dot(a, b, n); }
#endif

// out[i*nb + j] = a_i . b_j for na rows of a and nb rows of b (rows of n floats)
static void fast_dots(const float * a, int na, const float * b, int nb, int n, float * out) {
    int i = 0;
#if defined(__x86_64__) || defined(__i386__)
    if (lod_have_avx2 && n % 8 == 0) {
        for (; i + 4 <= na; i += 4) {
            int j = 0;
            for (; j + 2 <= nb; j += 2) {
                dots_4x2_avx2(a + (size_t) i * n, b + (size_t) j * n, n, out + (size_t) i * nb + j, nb);
            }
            for (; j < nb; ++j) {
                for (int ii = i; ii < i + 4; ++ii) { out[(size_t) ii * nb + j] = fast_dot(a + (size_t) ii * n, b + (size_t) j * n, n); }
            }
        }
    }
#endif
    for (; i < na; ++i) {
        for (int j = 0; j < nb; ++j) { out[(size_t) i * nb + j] = fast_dot(a + (size_t) i * n, b + (size_t) j * n, n); }
    }
}

// add archived positions [p0, p1) of one KV head to its regions (the paper's scheduled append-and-merge
// update); key(p)/val(p) return the float key/value of position p. Similarity is the cosine on
// rms-normalized vectors, as in the reference engine: dot(k / rms(k), mean / rms(mean)) / dk.
template <typename KF, typename VF>
static void append_state(const llama_lod_params & P, int dk, int dv, lod_head & h, int64_t p0, int64_t p1,
                         int64_t context_length, KF key, VF val, const int32_t * hint = nullptr, int64_t hint_stride = 1,
                         std::vector<int32_t> * dirty = nullptr, int32_t p_max = 0,
                         std::vector<int32_t> * pdirty = nullptr, std::vector<float> * prows = nullptr,
                         const std::function<void(int64_t, float *, float *)> * old_kv = nullptr) {
    // moments of the last page of a region (mean key, key variance, mean value): kept in h.lk/lq/lv, or with old_kv
    // rebuilt from the page's members when the update first touches the region (old_kv reads positions before p0)
    std::unordered_map<int, std::vector<ggml_fp16_t>> lsum;
    std::vector<float> kt(dk), vt(dv);
    auto last = [&](int r) -> ggml_fp16_t * {
        if (!old_kv) {
            return nullptr;
        }
        auto it = lsum.find(r);
        if (it != lsum.end()) {
            return it->second.data();
        }
        std::vector<float> x((size_t) 2 * dk + dv, 0.0f);
        const auto & mem = h.members[r];
        for (size_t i = (h.pages[r].size() - 1) * LOD_PAGE; i < mem.size(); ++i) {
            const int64_t q = mem[i];
            const float * k = kt.data();
            const float * v = vt.data();
            if (q >= p0) {
                k = key(q);
                v = val(q);
            } else {
                (*old_kv)(q, kt.data(), vt.data());
            }
            for (int d = 0; d < dk; ++d) { x[d] += k[d]; x[dk + d] += k[d] * k[d]; }
            for (int d = 0; d < dv; ++d) { x[2 * dk + d] += v[d]; }
        }
        std::vector<ggml_fp16_t> m((size_t) 2 * dk + dv);
        const float n = (float) (mem.size() - (h.pages[r].size() - 1) * LOD_PAGE);
        lod_moments_set(m.data(), m.data() + dk, m.data() + 2 * dk, x.data(), x.data() + dk, x.data() + 2 * dk, n, dk, dv);
        return lsum.emplace(r, std::move(m)).first->second.data();
    };
    auto lk = [&](int r) { ggml_fp16_t * x = last(r); return x ? x : h.lk.data() + (size_t) r * dk; };
    auto lq = [&](int r) { ggml_fp16_t * x = last(r); return x ? x + dk : h.lq.data() + (size_t) r * dk; };
    auto lv = [&](int r) { ggml_fp16_t * x = last(r); return x ? x + 2 * dk : h.lv.data() + (size_t) r * dv; };
    auto new_region = [&](int64_t p) {
        if (dirty) {
            dirty->push_back(h.n_regions());
        }
        // reserve for r_cap regions (pages are only touched when used), else grow by 1/4: doubling leaves up to
        // half of these large arrays unused
        if (h.kmu.size() + dk > h.kmu.capacity()) {
            const size_t n = (size_t) h.r_cap > h.count.size() ? (size_t) h.r_cap : h.count.size() + h.count.size() / 4 + 64;
            h.kmu.reserve(n * dk);
            h.kvr.reserve(n * dk);
            h.vmu.reserve(n * dv);
            if (p_max > 0 && !old_kv) {
                h.lk.reserve(n * dk);
                h.lq.reserve(n * dk);
                h.lv.reserve(n * dv);
            }
        }
        const float * k = key(p);
        const float * v = val(p);
        for (int d = 0; d < dk; ++d) {
            h.kmu.push_back(ggml_fp32_to_fp16(k[d]));
            h.kvr.push_back(ggml_fp32_to_fp16(0.0f));
        }
        for (int d = 0; d < dv; ++d) {
            h.vmu.push_back(ggml_fp32_to_fp16(v[d]));
        }
        h.count.push_back(1.0f);
        h.members.push_back({ (int32_t) p });
        if (p_max > 0) {
            if (!old_kv) {
                h.lk.resize(h.kmu.size());
                h.lq.resize(h.kmu.size());
                h.lv.resize(h.vmu.size());
            }
            h.pages.emplace_back();
            h.nopage.push_back(0);
        }
    };

    // first update: the first chunk_size entries seed singleton regions
    if (h.n_regions() == 0) {
        const int64_t n_seed = std::min<int64_t>(P.chunk_size, p1 - p0);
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
    const int64_t scheduled = std::max<int64_t>(P.state_min_size,
        (int64_t) std::floor(P.state_growth * std::sqrt((double) context_length)));
    const int64_t target    = std::min(scheduled, available);
    const int64_t n_append  = std::min<int64_t>(std::max<int64_t>(target - h.n_regions(), 0), n);

    // directions of the new keys and of the existing region means
    std::vector<float> dir((size_t) n * dk);
    for (int64_t i = 0; i < n; ++i) {
        const float * k = key(p0 + i);
        const float r = rms(k, dk);
        for (int d = 0; d < dk; ++d) {
            dir[i * dk + d] = k[d] / r;
        }
    }
    const int R0 = h.n_regions();
    // best existing region of every new key (hint: computed on the GPU, see llama_lod::update_gpu)
    // the direction of region r is mean_r / rms(mean_r)
    std::vector<float> best0(n);
    std::vector<int>   arg0(n);
    std::vector<float> ks(dk);
    if (hint) {
        for (int64_t i = 0; i < n; ++i) {
            const int r = std::min(std::max(0, (int) hint[i * hint_stride]), R0 - 1);
            ggml_fp16_to_fp32_row(h.kmu.data() + (size_t) r * dk, ks.data(), dk);
            best0[i] = fast_dot(dir.data() + i * dk, ks.data(), dk) / rms(ks.data(), dk) / dk;
            arg0[i]  = r;
        }
    } else {
        std::vector<float> cdir((size_t) R0 * dk);
        for (int r = 0; r < R0; ++r) {
            ggml_fp16_to_fp32_row(h.kmu.data() + (size_t) r * dk, ks.data(), dk);
            const float inv = 1.0f / rms(ks.data(), dk);
            for (int d = 0; d < dk; ++d) {
                cdir[(size_t) r * dk + d] = ks[d] * inv;
            }
        }
        for (int64_t i = 0; i < n; ++i) {
            float best = -std::numeric_limits<float>::infinity();
            int arg = 0;
            const float * di = dir.data() + i * dk;
            for (int r = 0; r < R0; ++r) {
                const float sc = fast_dot(di, cdir.data() + (size_t) r * dk, dk) / dk;
                if (sc > best) {
                    best = sc;
                    arg  = r;
                }
            }
            best0[i] = best;
            arg0[i]  = arg;
        }
    }

    std::vector<char> appended(n, 0);
    std::vector<int64_t> pick;
    if (n_append > 0) {
        // the entries least similar to every existing region seed new regions
        std::vector<std::pair<float, int64_t>> novelty(n);
        for (int64_t i = 0; i < n; ++i) {
            novelty[i] = { best0[i], i };
        }
        std::partial_sort(novelty.begin(), novelty.begin() + n_append, novelty.end());
        pick.resize(n_append);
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
    // (an appended singleton's direction is its key's direction)
    std::vector<int> dest(n, -1);
    const int m = (int) pick.size();
    std::vector<float> pdir((size_t) m * dk);
    for (int j = 0; j < m; ++j) {
        std::copy_n(dir.data() + pick[j] * dk, dk, pdir.data() + (size_t) j * dk);
    }
    constexpr int64_t BI = 64;
    std::vector<float> sc((size_t) BI * m);
    for (int64_t i0 = 0; i0 < n; i0 += BI) {
        const int64_t ni = std::min<int64_t>(BI, n - i0);
        fast_dots(dir.data() + i0 * dk, (int) ni, pdir.data(), m, dk, sc.data());
        for (int64_t i = i0; i < i0 + ni; ++i) {
            if (appended[i]) {
                continue;
            }
            float best = best0[i];
            int arg = arg0[i];
            const float * si = sc.data() + (i - i0) * m;
            for (int j = 0; j < m; ++j) {
                const float x = si[j] / dk;
                if (x > best) {
                    best = x;
                    arg  = R0 + j;
                }
            }
            dest[i] = arg;
        }
    }
    std::vector<int32_t> plast; // regions whose last page changed
    for (int64_t i = 0; i < n; ++i) {
        if (dest[i] < 0) {
            continue;
        }
        const int r = dest[i];
        const float * k = key(p0 + i);
        const float * v = val(p0 + i);
        if (p_max > 0 && !h.nopage[r]) {
            const size_t m = h.members[r].size();
            auto & pg = h.pages[r];
            const int need = m == LOD_PAGE && pg.empty() ? 2 : (m > LOD_PAGE && m % LOD_PAGE == 0 ? 1 : 0);
            if (need > 0 && h.n_pages + need > p_max) {
                // no room: the region stays one page
                h.nopage[r] = 1;
                pg.clear();
            } else if (need > 0) {
                if (need == 2) {
                    // the first page is the region so far
                    pg.push_back(h.n_pages++);
                    pdirty->push_back(pg.back());
                    lod_page_row(h.kmu.data() + (size_t) r * dk, h.kvr.data() + (size_t) r * dk, h.vmu.data() + (size_t) r * dv, dk, dv, *prows);
                } else {
                    // the last page is full
                    pdirty->push_back(pg.back());
                    lod_page_row(lk(r), lq(r), lv(r), dk, dv, *prows);
                }
                // the new page starts with this key (count 1 below resets its moments)
                pg.push_back(h.n_pages++);
            }
            if (!pg.empty()) {
                lod_moments_add(lk(r), lq(r), lv(r), k, v, (float) (m - (pg.size() - 1) * LOD_PAGE + 1), dk, dv);
                plast.push_back(r);
            }
        }
        lod_moments_add(h.kmu.data() + (size_t) r * dk, h.kvr.data() + (size_t) r * dk, h.vmu.data() + (size_t) r * dv, k, v, h.count[r] + 1.0f, dk, dv);
        h.count[r] += 1.0f;
        h.members[r].push_back((int32_t) (p0 + i));
        if (dirty) {
            dirty->push_back(r);
        }
    }
    if (dirty) {
        std::sort(dirty->begin(), dirty->end());
        dirty->erase(std::unique(dirty->begin(), dirty->end()), dirty->end());
    }
    std::sort(plast.begin(), plast.end());
    plast.erase(std::unique(plast.begin(), plast.end()), plast.end());
    for (int r : plast) {
        if (h.pages[r].empty()) {
            continue;
        }
        pdirty->push_back(h.pages[r].back());
        lod_page_row(lk(r), lq(r), lv(r), dk, dv, *prows);
    }
}

static void refresh_kvar(lod_head & hs, int dk) {
    const int R = hs.n_regions();
    hs.kvar.resize((size_t) R * dk);
    ggml_fp16_to_fp32_row(hs.kvr.data(), hs.kvar.data(), (int64_t) R * dk);
}

void llama_lod::begin_ubatch(const llama_ubatch & ubatch) {
    pimpl->wait();
    // multi-section (M-RoPE) positions: the first n_tokens entries are the sequential positions
    GGML_ASSERT(ubatch.n_seqs_unq <= 1 && "LoD: one sequence per context");
    const int64_t pos0 = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        GGML_ASSERT(ubatch.pos[i] == pos0 + (int64_t) i && "LoD: positions must be consecutive");
    }
    GGML_ASSERT((pos0 <= pimpl->next_pos || pimpl->loaded) && "LoD: positions must continue the cache");
    // the cache was cut back (e.g. a server reusing a prompt prefix) or loaded
    // the regions stay valid if they cover only kept positions, else rebuild them from the kept positions
    const bool loaded   = pimpl->loaded;
    const bool cut      = pos0 > 0 && (pos0 < pimpl->next_pos || loaded);
    const bool rollback = cut && needs_rebuild(pos0);
    pimpl->loaded  = false;
    pimpl->changed = false;
    GGML_ASSERT((!rollback || use_gpu) && "LoD: impl=cpu does not support KV cache edits");
    pimpl->next_pos = pos0 + ubatch.n_tokens;
    if (pos0 == 0 || rollback) {
        reset_state();
    }
    pimpl->ubatch_pos0 = pos0;
    pimpl->ubatch_n    = ubatch.n_tokens;
    for (auto & G : pimpl->gpu_layers) {
        G.stage.state = 0;
    }
    if (use_gpu) {
        if (params.kv) {
            if (pos0 == 0) {
                pimpl->n_written = pimpl->n_stored = 0;
            }
            if (loaded) {
                pimpl->n_written = pimpl->n_stored = pos0;
            }
            pimpl->n_written = std::min(pimpl->n_written, pos0);
            pimpl->n_stored  = std::min(pimpl->n_stored,  pos0);
            if (cut) {
                if (!loaded) {
                    flush();
                }
                // the ring may hold rows of the removed positions: reload the last W kept rows from the host cache
                const int64_t a = std::max<int64_t>(0, pos0 - pimpl->W);
                for (auto & G : pimpl->gpu_layers) {
                    if (!G.ring_k || !G.k_src) {
                        continue;
                    }
                    for (int kv = 0; kv < 2; ++kv) {
                        ggml_tensor * ring = kv == 0 ? G.ring_k : G.ring_v;
                        const uint8_t * src = (const uint8_t *) (kv == 0 ? G.k_src : G.v_src)->data + (kv == 0 ? G.k_offs : G.v_offs);
                        const size_t nb2 = kv == 0 ? G.k_nb2 : G.v_nb2;
                        GGML_ASSERT(ring->nb[1] == nb2);
                        for (int64_t p = a; p < pos0; ) {
                            const int64_t len = std::min(pos0 - p, pimpl->W - p % pimpl->W);
                            ggml_backend_tensor_set(ring, src + p * nb2, (size_t) (p % pimpl->W) * nb2, (size_t) len * nb2);
                            p += len;
                        }
                    }
                }
            }
            // the region update and multi-token ubatches read the host cache
            if (ubatch.n_tokens > 1 || pos0 - pimpl->n_stored >= params.chunk_size) {
                flush();
            }
            if (ubatch.n_tokens > 1 && ubatch.n_tokens + params.chunk_size > pimpl->W) {
                pimpl->n_stored = pos0 + ubatch.n_tokens; // stored by the graph
            }
            pimpl->n_written = pos0 + ubatch.n_tokens;
            if (params.kv_old_promote && ubatch.n_tokens == 1) {
                promote_hot();
            }
            if (params.kv_imp > 0.0f && pos0 - pimpl->imp_pos >= params.kv_imp_every) {
                round_cold(pos0);
                pimpl->imp_pos = pos0;
            }
            if (params.kv_old > 0.0f) {
                pimpl->n_old = std::max<int64_t>(std::min(pimpl->n_old, pos0), params.kv_old_skip);
                const int64_t e = std::min({ (int64_t) (params.kv_old * pos0), pimpl->n_stored, pos0 - pimpl->W });
                if (e > pimpl->n_old) {
                    round_old(pimpl->n_old, e);
                    pimpl->n_old = e;
                }
            }
        }
        if (pimpl->ring_idx) {
            const int64_t n = ubatch.n_tokens;
            GGML_ASSERT(n <= pimpl->ring_idx->ne[0]);
            std::vector<int32_t> idx(n);
            for (int64_t i = 0; i < n; ++i) {
                idx[i] = (int32_t) ((pos0 + i) % pimpl->W);
            }
            ggml_backend_tensor_set(pimpl->ring_idx, idx.data(), 0, n * sizeof(int32_t));
        }
        if (rollback) {
            replay_to(pos0);
            pimpl->ubatch_pos0 = pos0;
            pimpl->ubatch_n    = ubatch.n_tokens;
        }
        if (params.prefill_dense && ubatch.n_tokens >= 16) {
            // this ubatch uses dense attention: nothing reads the regions until the next ubatch starts
            pimpl->async_update = true;
            pimpl->updater = std::thread([this]() { update_gpu(); });
        } else {
            update_gpu();
        }
        if (pimpl->slots > 0) {
            if (ubatch.n_tokens > 1) {
                pimpl->cache_pos = pos0 + ubatch.n_tokens;
                pimpl->n_refresh = 0;
            } else if (pos0 - pimpl->cache_pos >= std::min<int64_t>(params.cache_every, (int64_t) 4 << std::min(pimpl->n_refresh, 10))) {
                refresh_cache();
                pimpl->cache_pos = pos0;
                pimpl->n_refresh++;
            }
        }
    }
}

static void lod_parallel_for(size_t n, const std::function<void(size_t)> & fn) {
    const size_t n_hw = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next{ 0 };
    auto worker = [&]() {
        for (size_t j; (j = next.fetch_add(1)) < n; ) {
            fn(j);
        }
    };
    std::vector<std::thread> threads;
    for (size_t i = 1; i < std::min(n, n_hw); ++i) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto & t : threads) {
        t.join();
    }
}

// convert cnt cache rows (row stride nb2, head stride nb1) to float [cnt][nkv][d]
static void lod_rows_to_float(const uint8_t * raw, int64_t cnt, int nkv, int d, size_t nb1, size_t nb2, ggml_type type, float * out) {
    const auto * traits = ggml_get_type_traits(type);
    for (int64_t i = 0; i < cnt; ++i) {
        for (int h = 0; h < nkv; ++h) {
            const uint8_t * row = raw + i * nb2 + h * nb1;
            float * o = out + ((size_t) i * nkv + h) * d;
            if (type == GGML_TYPE_F32) {
                std::memcpy(o, row, d * sizeof(float));
            } else if (type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) row, o, d);
            } else {
                GGML_ASSERT(traits->to_float && "LoD: unsupported KV cache type");
                traits->to_float(row, o, d);
            }
        }
    }
}

// upload the region state of KV head h: mean keys, transposed mean values, key variance, CSR members
static void lod_upload_head(const lod_gpu_layer & G, int h, const lod_head & hs, int64_t R_max, int dk, int dv, int64_t n_ctx, bool tables = true) {
            const int R = hs.n_regions();
            GGML_ASSERT(R <= R_max);
            if (tables) {
            std::vector<float>       f32((size_t) R * std::max(dk, dv));
            std::vector<ggml_fp16_t> f16(f32.size());
            std::vector<uint8_t>     tq;
            // R rows of dk values to a table of type G.kc->type (F16 or Q8_0)
            auto set_table = [&](ggml_tensor * t, const float * x) {
                const size_t nb = (size_t) R * t->nb[1];
                tq.resize(nb);
                if (t->type == GGML_TYPE_F16) {
                    ggml_fp32_to_fp16_row(x, (ggml_fp16_t *) tq.data(), (int64_t) R * dk);
                } else {
                    ggml_get_type_traits_cpu(t->type)->from_float(x, tq.data(), (int64_t) R * dk);
                }
                ggml_backend_tensor_set(t, tq.data(), (size_t) h * t->nb[2], nb);
            };
            ggml_fp16_to_fp32_row(hs.kmu.data(), f32.data(), (int64_t) R * dk);
            set_table(G.kc, f32.data());
            f32.assign((size_t) R_max * dv, 0.0f);
            f16.resize(f32.size());
            for (int r = 0; r < R; ++r) {
                for (int d = 0; d < dv; ++d) { f32[(size_t) d * R_max + r] = ggml_fp16_to_fp32(hs.vmu[(size_t) r * dv + d]); }
            }
            ggml_fp32_to_fp16_row(f32.data(), f16.data(), (int64_t) R_max * dv);
            ggml_backend_tensor_set(G.vct, f16.data(), (size_t) h * G.vct->nb[2], (size_t) R_max * dv * sizeof(ggml_fp16_t));
            if (G.kvar) {
                f32.resize((size_t) R * dk);
                for (int r = 0; r < R; ++r) {
                    for (int d = 0; d < dk; ++d) {
                        const float w = G.vscale.empty() ? 1.0f : G.vscale[(size_t) h * dk + d];
                        f32[(size_t) r * dk + d] = std::min(w * ggml_fp16_to_fp32(hs.kvr[(size_t) r * dk + d]), 65504.0f);
                    }
                }
                set_table(G.kvar, f32.data());
            }
            }
            // CSR: offsets [R_max + 1] (padded with the total), then the members
            std::vector<int32_t> meta(R_max + 1, 0);
            size_t tot = 0;
            for (int r = 0; r < R; ++r) {
                meta[r] = (int32_t) tot;
                tot += hs.members[r].size();
            }
            for (int64_t r = R; r <= R_max; ++r) {
                meta[r] = (int32_t) tot;
            }
            meta.reserve(R_max + 1 + tot);
            for (int r = 0; r < R; ++r) {
                meta.insert(meta.end(), hs.members[r].begin(), hs.members[r].end());
            }
            GGML_ASSERT((int64_t) tot <= n_ctx);
            ggml_backend_tensor_set(G.meta, meta.data(), (size_t) h * G.meta->nb[1], meta.size() * sizeof(int32_t));
            if (G.pk) {
                // page CSR: offsets [R_max + 1], then the page ids of every region (none: the region is one page)
                std::vector<int32_t> pm(R_max + 1, 0);
                int32_t pt = 0;
                for (int r = 0; r < R; ++r) {
                    pm[r] = pt;
                    pt += (int32_t) hs.pages[r].size();
                }
                for (int64_t r = R; r <= R_max; ++r) {
                    pm[r] = pt;
                }
                for (int r = 0; r < R; ++r) {
                    pm.insert(pm.end(), hs.pages[r].begin(), hs.pages[r].end());
                }
                ggml_backend_tensor_set(G.meta, pm.data(), (size_t) h * G.meta->nb[1] + (size_t) (R_max + 1 + n_ctx) * sizeof(int32_t), pm.size() * sizeof(int32_t));
            }
}

// k-means passes over all archived keys of every LoD layer, keeping the region count: the GPU assigns each
// key to its most similar region mean (cosine on rms-normalized vectors, as in append_state), the host
// recomputes the means; a region left empty takes the key that fits its own region worst
void llama_lod::rebalance_gpu() {
    const int nkv = n_head_kv;
    const int64_t R_max = pimpl->R_max;
    const int64_t t0 = ggml_time_us();
    int64_t cov_done = 0;
    for (int il = 0; il < n_layer; ++il) {
        auto & G = pimpl->gpu_layers[il];
        if (!G.active || G.host.coverage <= 0 || G.host.heads.empty()) {
            continue;
        }
        const int64_t cov = G.host.coverage;
        const int R = G.host.heads[0].n_regions();
        for (const auto & hs : G.host.heads) {
            GGML_ASSERT(hs.n_regions() == R);
        }
        cov_done = cov;

        // archived positions 1..cov as float [cov][nkv][d], and their directions
        std::vector<float> kf((size_t) cov * nkv * dk), vf((size_t) cov * nkv * dv), dir(kf.size());
        {
            std::vector<uint8_t> kraw(cov * G.k_nb2), vraw(cov * G.v_nb2);
            ggml_backend_tensor_get(G.k_src, kraw.data(), G.k_offs + G.k_nb2, cov * G.k_nb2);
            ggml_backend_tensor_get(G.v_src, vraw.data(), G.v_offs + G.v_nb2, cov * G.v_nb2);
            const int64_t blk = 2048, n_blk = (cov + blk - 1) / blk;
            lod_parallel_for(2 * n_blk, [&](size_t j) {
                const bool isv = j % 2 == 1;
                const int64_t b0 = (int64_t) (j / 2) * blk, n = std::min(blk, cov - b0);
                const int d = isv ? dv : dk;
                const size_t nb1 = isv ? G.v_nb1 : G.k_nb1, nb2 = isv ? G.v_nb2 : G.k_nb2;
                lod_rows_to_float((isv ? vraw : kraw).data() + b0 * nb2, n, nkv, d, nb1, nb2, isv ? G.v_type : G.k_type,
                                  (isv ? vf : kf).data() + (size_t) b0 * nkv * d);
                if (!isv) {
                    for (int64_t i = b0 * nkv; i < (b0 + n) * nkv; ++i) {
                        const float * k = kf.data() + i * dk;
                        const float inv = 1.0f / rms(k, dk);
                        for (int e = 0; e < dk; ++e) { dir[i * dk + e] = k[e] * inv; }
                    }
                }
            });
        }
        // own[h][i]: region of position i + 1
        std::vector<int32_t> own((size_t) nkv * cov, 0);
        for (int h = 0; h < nkv; ++h) {
            const auto & hs = G.host.heads[h];
            for (int r = 0; r < R; ++r) {
                for (int32_t p : hs.members[r]) {
                    own[(size_t) h * cov + p - 1] = r;
                }
            }
        }

        // score chunk: about 512 MiB of [R, n, nkv] float scores
        const int64_t C = std::max<int64_t>(256, std::min<int64_t>(cov, (int64_t) (512u << 20) / ((int64_t) R * nkv * 4)));
        const bool keys_on_host = ggml_backend_buffer_is_host(G.k_src->buffer);
        std::vector<float> cen((size_t) nkv * R * dk);
        std::vector<int32_t> am;
        for (int pass = 0; pass < params.rebalance; ++pass) {
            lod_parallel_for(nkv, [&](size_t h) {
                float * c = cen.data() + h * R * dk;
                std::fill(c, c + (size_t) R * dk, 0.0f);
                for (int64_t i = 0; i < cov; ++i) {
                    const float * d = dir.data() + ((size_t) i * nkv + h) * dk;
                    float * ci = c + (size_t) own[h * cov + i] * dk;
                    for (int e = 0; e < dk; ++e) { ci[e] += d[e]; }
                }
                for (int r = 0; r < R; ++r) {
                    float * ci = c + (size_t) r * dk;
                    const float inv = 1.0f / rms(ci, dk);
                    for (int e = 0; e < dk; ++e) { ci[e] *= inv; }
                }
            });

            const int64_t n_chunk = (cov + C - 1) / C;
            const size_t n_nodes = 8 * n_chunk + 8;
            ggml_init_params ip = { ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
            ggml_context * sctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(sctx, n_nodes, false);
            ggml_tensor * tc = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, dk, R, nkv);
            ggml_set_input(tc);
            std::vector<ggml_tensor *> ins(n_chunk, nullptr), outs(n_chunk, nullptr);
            for (int64_t c = 0; c < n_chunk; ++c) {
                const int64_t c0 = c * C, n = std::min(C, cov - c0);
                ggml_tensor * kn;
                if (keys_on_host) {
                    kn = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, dk, nkv, n);
                    ggml_set_input(kn);
                    ins[c] = kn;
                } else {
                    kn = ggml_cast(sctx, ggml_view_3d(sctx, const_cast<ggml_tensor *>(G.k_src), dk, nkv, n, G.k_nb1, G.k_nb2,
                                                      G.k_offs + (1 + c0) * G.k_nb2), GGML_TYPE_F32);
                }
                ggml_tensor * knp = ggml_permute(sctx, ggml_rms_norm(sctx, kn, 1e-12f), 0, 2, 1, 3); // [dk, n, nkv]
                ggml_tensor * sc  = ggml_mul_mat(sctx, tc, knp);                                    // [R, n, nkv]
                outs[c] = ggml_argmax(sctx, ggml_reshape_2d(sctx, sc, R, n * nkv));
                ggml_set_output(outs[c]);
                ggml_build_forward_expand(gf, outs[c]);
            }
            bool ok = ggml_gallocr_alloc_graph(pimpl->salloc, gf);
            if (ok) {
                ggml_backend_tensor_set(tc, cen.data(), 0, ggml_nbytes(tc));
                for (int64_t c = 0; c < n_chunk; ++c) {
                    if (ins[c]) {
                        ggml_backend_tensor_set(ins[c], kf.data() + (size_t) c * C * nkv * dk, 0, ggml_nbytes(ins[c]));
                    }
                }
                ok = ggml_backend_graph_compute(pimpl->sbk, gf) == GGML_STATUS_SUCCESS;
            }
            if (ok) {
                for (int64_t c = 0; c < n_chunk; ++c) {
                    const int64_t c0 = c * C, n = std::min(C, cov - c0);
                    am.resize(n * nkv);
                    ggml_backend_tensor_get(outs[c], am.data(), 0, am.size() * sizeof(int32_t));
                    for (int h = 0; h < nkv; ++h) {
                        std::memcpy(own.data() + (size_t) h * cov + c0, am.data() + (size_t) h * n, n * sizeof(int32_t));
                    }
                }
            }
            ggml_free(sctx);
            if (!ok) {
                LLAMA_LOG_WARN("%s: LoD gpu: rebalance of layer %d failed, regions kept\n", __func__, il);
                break;
            }

            // reseed empty regions with the worst-fitting keys of regions that keep at least one key
            lod_parallel_for(nkv, [&](size_t h) {
                int32_t * o = own.data() + h * cov;
                std::vector<int64_t> n_of(R, 0);
                for (int64_t i = 0; i < cov; ++i) { n_of[o[i]]++; }
                std::vector<int> empty;
                for (int r = 0; r < R; ++r) { if (n_of[r] == 0) { empty.push_back(r); } }
                if (empty.empty()) {
                    return;
                }
                const float * c = cen.data() + h * R * dk;
                std::vector<std::pair<float, int64_t>> fit(cov);
                for (int64_t i = 0; i < cov; ++i) {
                    fit[i] = { dot(dir.data() + ((size_t) i * nkv + h) * dk, c + (size_t) o[i] * dk, dk), i };
                }
                std::sort(fit.begin(), fit.end());
                size_t k = 0;
                for (int r : empty) {
                    while (k < fit.size() && n_of[o[fit[k].second]] < 2) { k++; }
                    if (k == fit.size()) {
                        break;
                    }
                    const int64_t i = fit[k++].second;
                    n_of[o[i]]--;
                    o[i] = r;
                    n_of[r] = 1;
                }
            });
        }

        // rebuild the regions from the assignment and upload them
        lod_parallel_for(nkv, [&](size_t h) {
            lod_head & hs = G.host.heads[h];
            std::vector<float> ksum((size_t) R * dk, 0.0f), ksq((size_t) R * dk, 0.0f), vsum((size_t) R * dv, 0.0f);
            hs.count.assign(R, 0.0f);
            for (auto & m : hs.members) { m.clear(); }
            hs.members.resize(R);
            for (int64_t i = 0; i < cov; ++i) {
                const int r = own[h * cov + i];
                const float * k = kf.data() + ((size_t) i * nkv + h) * dk;
                const float * v = vf.data() + ((size_t) i * nkv + h) * dv;
                float * ks = ksum.data() + (size_t) r * dk;
                float * kq = ksq.data()  + (size_t) r * dk;
                float * vs = vsum.data() + (size_t) r * dv;
                for (int e = 0; e < dk; ++e) { ks[e] += k[e]; kq[e] += k[e] * k[e]; }
                for (int e = 0; e < dv; ++e) { vs[e] += v[e]; }
                hs.count[r] += 1.0f;
                hs.members[r].push_back((int32_t) (i + 1));
            }
            hs.kmu.resize((size_t) R * dk);
            hs.kvr.resize((size_t) R * dk);
            hs.vmu.resize((size_t) R * dv);
            for (int r = 0; r < R; ++r) {
                GGML_ASSERT(hs.count[r] > 0.0f && "LoD: rebalance left an empty region");
                lod_moments_set(hs.kmu.data() + (size_t) r * dk, hs.kvr.data() + (size_t) r * dk, hs.vmu.data() + (size_t) r * dv,
                                ksum.data() + (size_t) r * dk, ksq.data() + (size_t) r * dk, vsum.data() + (size_t) r * dv, hs.count[r], dk, dv);
            }
            lod_upload_head(G, (int) h, hs, R_max, dk, dv, pimpl->n_ctx);
        });
    }
    // the member lists changed: the VRAM cache starts over
    for (auto & G : pimpl->gpu_layers) {
        if (G.ctab) {
            for (auto & v : G.cached) { v.clear(); }
                for (auto & v : G.pscore) { std::fill(v.begin(), v.end(), 0.0f); }
            std::vector<int32_t> zero(ggml_nelements(G.ctab), 0);
            ggml_backend_tensor_set(G.ctab, zero.data(), 0, ggml_nbytes(G.ctab));
        }
    }
    pimpl->rebalanced_cov = cov_done;
    pimpl->t_rebalance += ggml_time_us() - t0;
    if (params.stats) {
        LLAMA_LOG_INFO("%s: LoD gpu: rebalanced %lld positions (%d passes) in %.1f ms, total %.1f ms\n", __func__,
                       (long long) cov_done, params.rebalance, (ggml_time_us() - t0) / 1e3, pimpl->t_rebalance / 1e3);
    }
}

// GPU implementation: bring the regions up to this ubatch's coverage on the host and upload the state
void llama_lod::update_gpu() {
    const int64_t pos0  = pimpl->ubatch_pos0;
    const int64_t n     = pimpl->ubatch_n;
    const int64_t chunk = params.chunk_size;
    auto target_of = [&](int64_t total) {
        const int64_t rounded = (total + chunk - 1) / chunk * chunk;
        return std::max<int64_t>(0, std::max<int64_t>(0, rounded - params.local_window) - 1);
    };
    // a ubatch that crosses chunk boundaries uses the coverage of its first token for all its tokens:
    // the later tokens see a wider exact window (like the paper's block prefill)
    const int64_t target = target_of(pos0 + 1);
    GGML_ASSERT(pos0 + n <= pimpl->n_ctx);
    const int nkv = n_head_kv;
    const int64_t R_max = pimpl->R_max;

    std::vector<int> todo;
    for (int il = 0; il < n_layer; ++il) {
        auto & G = pimpl->gpu_layers[il];
        if (G.active && target > G.host.coverage) {
            GGML_ASSERT(G.k_src && G.v_src && "LoD gpu: the KV cache of the layer is unknown");
            todo.push_back(il);
        }
    }

    if (!todo.empty()) {
        pimpl->n_update++;
        int64_t t0 = ggml_time_us();
        const auto & parallel_for = lod_parallel_for;

        // fetch the newly archived K/V rows of every layer (one copy each), then convert them to float [pos][kvh][d]
        const int64_t first = pimpl->gpu_layers[todo[0]].host.coverage + 1;
        const int64_t cnt   = target + 1 - first;
        std::vector<std::vector<float>>   kf(n_layer), vf(n_layer);
        std::vector<std::vector<uint8_t>> kraw(n_layer), vraw(n_layer);
        std::vector<const uint8_t *>      kp(n_layer), vp(n_layer);
        for (int il : todo) {
            auto & G = pimpl->gpu_layers[il];
            GGML_ASSERT(G.host.coverage + 1 == first);
            if (ggml_backend_buffer_is_host(G.k_src->buffer) && ggml_backend_buffer_is_host(G.v_src->buffer)) {
                // kv=host: read the rows in place
                kp[il] = (const uint8_t *) G.k_src->data + G.k_offs + first * G.k_nb2;
                vp[il] = (const uint8_t *) G.v_src->data + G.v_offs + first * G.v_nb2;
            } else {
                kraw[il].resize(cnt * G.k_nb2);
                vraw[il].resize(cnt * G.v_nb2);
                ggml_backend_tensor_get(G.k_src, kraw[il].data(), G.k_offs + first * G.k_nb2, cnt * G.k_nb2);
                ggml_backend_tensor_get(G.v_src, vraw[il].data(), G.v_offs + first * G.v_nb2, cnt * G.v_nb2);
                kp[il] = kraw[il].data();
                vp[il] = vraw[il].data();
            }
            for (int kv = 0; kv < 2; ++kv) {
                ggml_backend_buffer_t & arch = kv == 0 ? G.ak : G.av;
                if (G.host_buft && !arch) {
                    arch = ggml_backend_buft_alloc_buffer(G.host_buft, (size_t) pimpl->n_ctx * (kv == 0 ? G.k_nb2 : G.v_nb2));
                    GGML_ASSERT(arch && "LoD: cannot allocate the host archive");
                }
            }
        }
        parallel_for(2 * todo.size(), [&](size_t j) {
            const int il = todo[j / 2];
            const bool isv = j % 2 == 1;
            auto & G = pimpl->gpu_layers[il];
            const uint8_t * raw = isv ? vp[il] : kp[il];
            const size_t nb1 = isv ? G.v_nb1 : G.k_nb1, nb2 = isv ? G.v_nb2 : G.k_nb2;
            const ggml_type type = isv ? G.v_type : G.k_type;
            const int d = isv ? dv : dk;
            if (G.host_buft) {
                std::memcpy((uint8_t *) ggml_backend_buffer_get_base(isv ? G.av : G.ak) + first * nb2, raw, cnt * nb2);
            }
            std::vector<float> & out = isv ? vf[il] : kf[il];
            out.resize((size_t) cnt * nkv * d);
            lod_rows_to_float(raw, cnt, nkv, d, nb1, nb2, type, out.data());
        });

        // best existing region of every new key, on the GPU: argmax_r rms_norm(mean_r) . rms_norm(k)
        // (all heads have the same schedule; the first update seeds regions on the host)
        std::vector<std::vector<int32_t>> hint(n_layer);
        bool use_hint = pimpl->sbk != nullptr;
        const int R_cur = pimpl->gpu_layers[todo[0]].host.heads[0].n_regions();
        for (int il : todo) {
            for (const auto & hs : pimpl->gpu_layers[il].host.heads) {
                use_hint = use_hint && hs.n_regions() == R_cur && R_cur > 0;
            }
        }
        if (use_hint) {
            const size_t n_nodes = 16 * todo.size() + 16;
            ggml_init_params ip = { ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
            ggml_context * sctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(sctx, n_nodes, false);
            std::vector<ggml_tensor *> ins(n_layer, nullptr), outs(n_layer, nullptr);
            // kv=host: the new keys are still in the VRAM ring
            const bool from_ring = pimpl->W > 0 && pos0 - first <= pimpl->W && !pimpl->async_update && !pimpl->replay; // async: the next ubatch writes the ring
            ggml_tensor * ring_rows = nullptr;
            if (from_ring) {
                ring_rows = ggml_new_tensor_1d(sctx, GGML_TYPE_I32, cnt);
                ggml_set_input(ring_rows);
            }
            for (int il : todo) {
                auto & G = pimpl->gpu_layers[il];
                ggml_tensor * kn;
                if (from_ring) {
                    kn = ggml_reshape_3d(sctx, ggml_get_rows(sctx, G.ring_k, ring_rows), dk, nkv, cnt);
                } else if (ggml_backend_buffer_is_host(G.k_src->buffer)) {
                    kn = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, dk, nkv, cnt);
                    ggml_set_input(kn);
                    ins[il] = kn;
                } else {
                    // the new keys are still in the VRAM cache
                    ggml_tensor * kv = ggml_view_3d(sctx, const_cast<ggml_tensor *>(G.k_src), dk, nkv, cnt, G.k_nb1, G.k_nb2, G.k_offs + first * G.k_nb2);
                    kn = ggml_cast(sctx, kv, GGML_TYPE_F32);
                }
                ggml_tensor * am;
                if (!std::getenv("LOD_NO_ASSIGN_OP")) {
                    ggml_tensor * args[] = { G.kc, kn };
                    am = ggml_custom_4d(sctx, GGML_TYPE_I32, cnt * nkv, 1, 1, 1, args, 2, nullptr, 1, (void *) "ggml_internal_lod_assign");
                    am->op_params[GGML_INTERNAL_OP_PARAMS + 0] = R_cur;
                } else {
                    ggml_tensor * knp = ggml_permute(sctx, ggml_rms_norm(sctx, kn, 1e-12f), 0, 2, 1, 3); // [dk, cnt, nkv]
                    ggml_tensor * kc  = ggml_view_3d(sctx, G.kc, dk, R_cur, nkv, G.kc->nb[1], G.kc->nb[2], 0);
                    ggml_tensor * kcn = ggml_rms_norm(sctx, ggml_cast(sctx, kc, GGML_TYPE_F32), 1e-12f);
                    ggml_tensor * sc  = ggml_mul_mat(sctx, kcn, knp);                                    // [R, cnt, nkv]
                    am = ggml_argmax(sctx, ggml_reshape_2d(sctx, sc, R_cur, cnt * nkv)); // [cnt * nkv]
                }
                ggml_set_output(am);
                ggml_build_forward_expand(gf, am);
                outs[il] = am;
            }
            if (ggml_gallocr_alloc_graph(pimpl->salloc, gf)) {
                if (ring_rows) {
                    std::vector<int32_t> rr(cnt);
                    for (int64_t i = 0; i < cnt; ++i) {
                        rr[i] = (int32_t) ((first + i) % pimpl->W);
                    }
                    ggml_backend_tensor_set(ring_rows, rr.data(), 0, rr.size() * sizeof(int32_t));
                }
                for (int il : todo) {
                    if (ins[il]) {
                        ggml_backend_tensor_set(ins[il], kf[il].data(), 0, ggml_nbytes(ins[il]));
                    }
                }
                if (ggml_backend_graph_compute(pimpl->sbk, gf) == GGML_STATUS_SUCCESS) {
                    for (int il : todo) {
                        hint[il].resize(cnt * nkv);
                        ggml_backend_tensor_get(outs[il], hint[il].data(), 0, hint[il].size() * sizeof(int32_t));
                    }
                } else {
                    use_hint = false;
                }
            } else {
                use_hint = false;
            }
            ggml_free(sctx);
        }

        int64_t t1 = ggml_time_us();
        pimpl->t_fetch += t1 - t0;
        // region updates and their upload, one job per (layer, KV head)
        std::vector<std::pair<int, int>> jobs;
        for (int il : todo) {
            for (int h = 0; h < nkv; ++h) {
                jobs.push_back({ il, h });
            }
        }
        // the changed regions' rows (mean key, mean value, key variance) go to the GPU tables with one scatter
        // op per layer; without a GPU backend for small graphs every head uploads its whole tables
        const bool scatter = pimpl->sbk != nullptr && dk == dv;
        std::vector<std::vector<int32_t>> dirty(jobs.size());
        std::vector<std::vector<ggml_fp16_t>> packed(jobs.size());
        std::vector<std::vector<int32_t>> pdirty(jobs.size());
        std::vector<std::vector<float>>   prows(jobs.size());
        GGML_ASSERT((pimpl->P_max == 0 || scatter) && "LoD gpu: pages need the GPU table scatter");
        parallel_for(jobs.size(), [&](size_t j) {
            const int il = jobs[j].first, h = jobs[j].second;
            auto & G = pimpl->gpu_layers[il];
            lod_head & hs = G.host.heads[h];
            const float * kb = kf[il].data();
            const float * vb = vf[il].data();
            // kv=host: the last page of a region is summed again from the cache rows (no per-region page sums)
            std::function<void(int64_t, float *, float *)> old_kv;
            if (pimpl->P_max > 0 && ggml_backend_buffer_is_host(G.k_src->buffer) && ggml_backend_buffer_is_host(G.v_src->buffer)) {
                const uint8_t * k0 = (const uint8_t *) G.k_src->data + G.k_offs + h * G.k_nb1;
                const uint8_t * v0 = (const uint8_t *) G.v_src->data + G.v_offs + h * G.v_nb1;
                const auto * tk = ggml_get_type_traits(G.k_type);
                const auto * tv = ggml_get_type_traits(G.v_type);
                old_kv = [=, &G](int64_t p, float * k, float * v) {
                    tk->to_float(k0 + p * G.k_nb2, k, dk);
                    tv->to_float(v0 + p * G.v_nb2, v, dv);
                };
            }
            append_state(params, dk, dv, hs, first, target + 1, pos0 + 1,
                [&](int64_t p) { return kb + ((size_t) (p - first) * nkv + h) * dk; },
                [&](int64_t p) { return vb + ((size_t) (p - first) * nkv + h) * dv; },
                use_hint ? hint[il].data() + (size_t) h * cnt : nullptr, 1, &dirty[j], (int32_t) pimpl->P_max, &pdirty[j], &prows[j],
                old_kv ? &old_kv : nullptr);
            if (!G.vscale.empty() && params.summary_pages) {
                for (size_t o = 0; o + 2 * dk + dv <= prows[j].size(); o += 2 * dk + dv) {
                    for (int d = 0; d < dk; ++d) {
                        prows[j][o + dk + dv + d] *= G.vscale[(size_t) h * dk + d];
                    }
                }
            }
            if (!scatter) {
                lod_upload_head(G, h, hs, R_max, dk, dv, pimpl->n_ctx);
                return;
            }
            auto & out = packed[j];
            out.resize(dirty[j].size() * 3 * dk);
            for (size_t i = 0; i < dirty[j].size(); ++i) {
                const int r = dirty[j][i];
                ggml_fp16_t * o = out.data() + i * 3 * dk;
                for (int d = 0; d < dk; ++d) {
                    const float w = G.vscale.empty() ? 1.0f : G.vscale[(size_t) h * dk + d];
                    o[d]          = hs.kmu[(size_t) r * dk + d];
                    o[dk + d]     = hs.vmu[(size_t) r * dv + d];
                    o[2 * dk + d] = G.vscale.empty() ? hs.kvr[(size_t) r * dk + d] : ggml_fp32_to_fp16(std::min(w * ggml_fp16_to_fp32(hs.kvr[(size_t) r * dk + d]), 65504.0f));
                }
            }
            lod_upload_head(G, h, hs, R_max, dk, dv, pimpl->n_ctx, false);
        });
        if (scatter) {
            const size_t n_nodes = 16 * todo.size() + 16;
            ggml_init_params ip = { ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
            ggml_context * sctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(sctx, n_nodes, false);
            std::vector<ggml_tensor *> rows(n_layer, nullptr), idx(n_layer, nullptr), prow_t(n_layer, nullptr), pidx(n_layer, nullptr);
            std::vector<int64_t> n_rows(n_layer, 0), n_prows(n_layer, 0);
            for (size_t j = 0; j < jobs.size(); ++j) {
                n_rows[jobs[j].first] += (int64_t) dirty[j].size();
                n_prows[jobs[j].first] += (int64_t) pdirty[j].size();
            }
            for (int il : todo) {
                auto & G = pimpl->gpu_layers[il];
                const int64_t n = std::max<int64_t>(1, n_rows[il]);
                rows[il] = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, 3 * dk, n);
                idx[il]  = ggml_new_tensor_1d(sctx, GGML_TYPE_I32, n_rows[il]);
                ggml_set_input(rows[il]);
                ggml_set_input(idx[il]);
                ggml_tensor * args[] = { G.kc, G.vct, G.kvar, rows[il], idx[il], nullptr };
                ggml_tensor * op = ggml_custom_4d(sctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 6, nullptr, 1, (void *) "ggml_internal_lod_scatter");
                ggml_build_forward_expand(gf, op);
                if (G.pk && n_prows[il] > 0) {
                    prow_t[il] = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, 3 * dk, n_prows[il]);
                    pidx[il]   = ggml_new_tensor_1d(sctx, GGML_TYPE_I32, n_prows[il]);
                    ggml_set_input(prow_t[il]);
                    ggml_set_input(pidx[il]);
                    ggml_tensor * pargs[] = { G.pk, nullptr, G.pvar, prow_t[il], pidx[il], G.pv };
                    ggml_tensor * pop = ggml_custom_4d(sctx, GGML_TYPE_F32, 1, 1, 1, 1, pargs, 6, nullptr, 1, (void *) "ggml_internal_lod_scatter");
                    ggml_build_forward_expand(gf, pop);
                }
            }
            bool ok = ggml_gallocr_alloc_graph(pimpl->salloc, gf);
            if (ok) {
                std::vector<int32_t>     ids;
                std::vector<ggml_fp16_t> buf;
                for (int il : todo) {
                    ids.clear();
                    buf.clear();
                    for (size_t j = 0; j < jobs.size(); ++j) {
                        if (jobs[j].first != il) {
                            continue;
                        }
                        for (int32_t r : dirty[j]) {
                            ids.push_back((int32_t) (jobs[j].second * R_max + r));
                        }
                        buf.insert(buf.end(), packed[j].begin(), packed[j].end());
                    }
                    if (!ids.empty()) {
                        ggml_backend_tensor_set(rows[il], buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                        ggml_backend_tensor_set(idx[il], ids.data(), 0, ids.size() * sizeof(int32_t));
                    }
                    if (prow_t[il]) {
                        ids.clear();
                        buf.clear();
                        for (size_t j = 0; j < jobs.size(); ++j) {
                            if (jobs[j].first != il) {
                                continue;
                            }
                            for (int32_t pg : pdirty[j]) {
                                ids.push_back((int32_t) (jobs[j].second * pimpl->P_max + pg));
                            }
                            const size_t o = buf.size();
                            buf.resize(o + prows[j].size());
                            ggml_fp32_to_fp16_row(prows[j].data(), buf.data() + o, (int64_t) prows[j].size());
                        }
                        // large variances overflow F16
                        for (size_t i = 0; i < buf.size(); ++i) {
                            if (!std::isfinite(ggml_fp16_to_fp32(buf[i]))) { buf[i] = ggml_fp32_to_fp16(65504.0f); }
                        }
                        ggml_backend_tensor_set(prow_t[il], buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                        ggml_backend_tensor_set(pidx[il], ids.data(), 0, ids.size() * sizeof(int32_t));
                    }
                }
                ok = ggml_backend_graph_compute(pimpl->sbk, gf) == GGML_STATUS_SUCCESS;
            }
            ggml_free(sctx);
            if (!ok) {
                parallel_for(jobs.size(), [&](size_t j) {
                    auto & G = pimpl->gpu_layers[jobs[j].first];
                    lod_upload_head(G, jobs[j].second, G.host.heads[jobs[j].second], R_max, dk, dv, pimpl->n_ctx);
                });
            }
        }
        for (int il : todo) {
            pimpl->gpu_layers[il].host.coverage = target;
        }

        int64_t t2 = ggml_time_us();
        pimpl->t_assign += t2 - t1;
        if (params.stats && (pimpl->n_update % 16 == 0 || t2 - t0 > 20000)) {
            LLAMA_LOG_INFO("%s: LoD gpu: pos %lld, R %d, %lld updates, host time fetch %.1f ms, regions + upload %.1f ms (this one %.1f + %.1f ms)\n",
                           __func__, (long long) pos0, pimpl->gpu_layers[todo[0]].host.heads[0].n_regions(), (long long) pimpl->n_update,
                           pimpl->t_fetch / 1e3, pimpl->t_assign / 1e3, (t1 - t0) / 1e3, (t2 - t1) / 1e3);
        }
        const int64_t cov = pimpl->gpu_layers[todo[0]].host.coverage;
        if (params.rebalance > 0 && cov >= params.rebalance_min && cov >= (int64_t) ((1.0f + params.rebalance_grow) * pimpl->rebalanced_cov)) {
            rebalance_gpu();
        }
    }

    std::vector<std::vector<int32_t>> dyn_host(pimpl->dyn_all.size());
    for (size_t c = 0; c < dyn_host.size(); ++c) {
        dyn_host[c].assign(ggml_nelements(pimpl->dyn_all[c]), 0);
    }
    for (int il = 0; il < n_layer; ++il) {
        auto & G = pimpl->gpu_layers[il];
        if (!G.active) {
            continue;
        }
        G.host.n_pos = pos0 + n;
        int32_t dyn[LOD_DYN] = { (int32_t) pos0, (int32_t) G.host.coverage, G.host.heads[0].n_regions(),
                                 G.host.coverage > 0 ? 1 : 0, 0, 0, 0, 0, (int32_t) pimpl->W };
        if (G.pk) {
            const uint64_t a = (uint64_t) (uintptr_t) G.pk->data, b = G.pvar ? (uint64_t) (uintptr_t) G.pvar->data : 0,
                           c = (uint64_t) (uintptr_t) G.pv->data;
            std::memcpy(dyn + 18, &a, sizeof(a));
            std::memcpy(dyn + 20, &b, sizeof(b));
            std::memcpy(dyn + 22, &c, sizeof(c));
            dyn[26] = (int32_t) pimpl->P_max;
            dyn[27] = params.pages;
            dyn[28] = G.pk->type == GGML_TYPE_Q8_0 ? 1 : 0;
            std::memcpy(dyn + 29, &params.prefill_pages, sizeof(float));
        }
        const uint64_t vct = (uint64_t) (uintptr_t) G.vct->data;
        std::memcpy(dyn + 16, &vct, sizeof(vct));
        if (G.otrace) {
            const uint64_t ot = (uint64_t) (uintptr_t) G.otrace->data;
            std::memcpy(dyn + 30, &ot, sizeof(ot));
        }
        if (G.ctab) {
            const uint64_t ct = (uint64_t) (uintptr_t) G.ctab->data, ar = (uint64_t) (uintptr_t) G.arena->data;
            std::memcpy(dyn + 10, &ct, sizeof(ct));
            std::memcpy(dyn + 12, &ar, sizeof(ar));
            dyn[14] = (int32_t) pimpl->slots;
            dyn[15] = (int32_t) pimpl->slot_b;
        }
        uint64_t pk = 0, pv = 0;
        if (params.kv && n == 1) {
            // decode: the cache itself is in pinned host memory, read zero-copy
            // (prompt ubatches get a VRAM copy of the cache from the scheduler, see build_attn_gpu)
            GGML_ASSERT(G.k_src && G.v_src);
            pk = (uint64_t) (uintptr_t) ((const char *) G.k_src->data + G.k_offs);
            pv = (uint64_t) (uintptr_t) ((const char *) G.v_src->data + G.v_offs);
        } else if (n == 1) {
            // archive=host: zero-copy reads for decode only (a prompt ubatch would read the same pages once per query)
            pk = G.ak ? (uint64_t) (uintptr_t) ggml_backend_buffer_get_base(G.ak) : 0;
            pv = G.av ? (uint64_t) (uintptr_t) ggml_backend_buffer_get_base(G.av) : 0;
        }
        std::memcpy(dyn + 4, &pk, sizeof(pk));
        std::memcpy(dyn + 6, &pv, sizeof(pv));
        for (size_t c = 0; c < dyn_host.size(); ++c) {
            if (G.dyn->view_src == pimpl->dyn_all[c]) {
                std::memcpy(dyn_host[c].data() + (size_t) il * LOD_DYN, dyn, sizeof(dyn));
            }
        }
    }
    for (size_t c = 0; c < dyn_host.size(); ++c) {
        ggml_backend_tensor_set(pimpl->dyn_all[c], dyn_host[c].data(), 0, ggml_nbytes(pimpl->dyn_all[c]));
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
            append_state(lod.params, dk, dv, L.heads[h], L.coverage + 1, target + 1, first_total,
                [&](int64_t p) { return L.k.data() + ((size_t) p * nkv + h) * dk; },
                [&](int64_t p) { return L.v.data() + ((size_t) p * nkv + h) * dv; });
            if (lod.params.summary != 0) {
                refresh_kvar(L.heads[h], dk);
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

    std::vector<float> qv(dk), acc(dv), coarse, route, mean_v(dv), kmean(dk), q2;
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
                ggml_fp16_to_fp32_row(hs.kmu.data() + (size_t) r * dk, kmean.data(), dk);
                const float d = dot(qv.data(), kmean.data(), dk) * scale;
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
                const float rcorr = P.summary_gamma != 0.0f ? corr * (P.route_gamma_eff() / P.summary_gamma) : 0.0f;
                route[r]  = P.route_err ? coarse[r] + std::log(corr + 0.5f) : d / qr + logn + (P.summary_route ? rcorr / qr : 0.0f);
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
                    ggml_fp16_to_fp32_row(hs.vmu.data() + (size_t) r * dv, mean_v.data(), dv);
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
                                    ggml_tensor * k_cpy, ggml_tensor * v_cpy, float scale, int il,
                                    ggml_tensor * k_cur, ggml_tensor * v_cur, ggml_cgraph * gf) {
    GGML_ASSERT(q->ne[0] == dk && q->ne[1] == n_head);
    GGML_ASSERT(k->ne[0] == dk && k->ne[1] == n_head_kv);
    GGML_ASSERT(v->ne[0] == dv && v->ne[1] == n_head_kv && "LoD: requires a non-transposed V cache (flash attention)");

    if (use_gpu) {
        return build_attn_gpu(ctx, q, k, v, k_cpy, v_cpy, scale, il, k_cur, v_cur, gf);
    }

    auto & op = pimpl->ops[il];
    op.scale = scale;

    ggml_tensor * upd_args[] = { k, v, k_cpy, v_cpy };
    ggml_tensor * upd = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, upd_args, 4, lod_update_op, 1, &op);

    ggml_tensor * attn_args[] = { q, upd };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, (int64_t) dv * n_head, q->ne[2], 1, 1, attn_args, 2,
                          lod_attn_op, GGML_N_TASKS_MAX, &op);
}

// VRAM cache with pages: the units are full pages and regions without pages (at most LOD_PAGE members), one block of
// LOD_PAGE slots each; rank them by decayed open counts, the cached units that stay keep their blocks
void llama_lod::refresh_cache_pages(int il, int h, int32_t * slot, std::vector<int32_t> & fl) {
    auto & G = pimpl->gpu_layers[il];
    const lod_head & hs = G.host.heads[h];
    const int64_t R_max = pimpl->R_max, P_max = pimpl->P_max, NB = pimpl->slots / LOD_PAGE;
    const int R = hs.n_regions();
    int32_t * cn    = slot + R_max;
    int32_t * hits  = slot + 2 * R_max;
    int32_t * pslot = slot + 3 * R_max;
    int32_t * phits = pslot + P_max;
    auto & score  = G.score[h];
    auto & pscore = G.pscore[h];
    score.resize(R, 0.0f);

    // unit id: region r >= 0, page p as -1 - p; the page's region and index for the fill
    struct unit { int id, r, i; float s; };
    std::vector<unit> units;
    for (int r = 0; r < R; ++r) {
        const int n = (int) hs.members[r].size();
        score[r] = 0.5f * score[r] + (float) hits[r];
        if (hs.pages[r].empty()) {
            if (score[r] > 0.0f && n > 0 && n <= LOD_PAGE) {
                units.push_back({ r, r, 0, score[r] });
            }
            continue;
        }
        for (int i = 0; i < (int) hs.pages[r].size(); ++i) {
            const int pid = hs.pages[r][i];
            pscore[pid] = 0.5f * pscore[pid] + (float) phits[pid];
            if (pscore[pid] > 0.0f && LOD_PAGE * (i + 1) <= n) {
                units.push_back({ -1 - pid, r, i, pscore[pid] });
            }
        }
    }
    std::sort(units.begin(), units.end(), [](const unit & a, const unit & b) { return a.s > b.s || (a.s == b.s && a.id < b.id); });
    if ((int64_t) units.size() > NB) {
        units.resize(NB);
    }
    std::unordered_map<int, size_t> want;
    for (size_t u = 0; u < units.size(); ++u) {
        want[units[u].id] = u;
    }
    // keep the wanted units (a region must still have no pages and the same member count)
    auto & old = G.cached[h];
    std::vector<lod_gpu_layer::cslot> keep;
    std::vector<char> used(NB, 0);
    std::unordered_map<int, char> kept;
    for (const auto & c : old) {
        auto it = want.find(c.r);
        if (it == want.end()) {
            continue;
        }
        if (c.r >= 0 && (c.r >= R || !hs.pages[c.r].empty() || (int) hs.members[c.r].size() != c.n)) {
            continue;
        }
        keep.push_back(c);
        kept[c.r] = 1;
        used[c.s / LOD_PAGE] = 1;
    }
    int64_t nb = 0;
    for (const auto & u : units) {
        if (kept.count(u.id)) {
            continue;
        }
        while (nb < NB && used[nb]) { nb++; }
        if (nb >= NB) {
            break;
        }
        used[nb] = 1;
        const int s0 = (int) (nb * LOD_PAGE);
        const int m0 = u.id >= 0 ? 0 : LOD_PAGE * u.i;
        const int n  = u.id >= 0 ? (int) hs.members[u.r].size() : LOD_PAGE;
        keep.push_back({ u.id, n, s0 });
        for (int i = 0; i < n; ++i) {
            fl.push_back(h);
            fl.push_back(s0 + i);
            fl.push_back(hs.members[u.r][m0 + i]);
        }
    }
    old = keep;
    std::fill(slot, slot + 3 * R_max + 2 * P_max, 0);
    for (const auto & c : old) {
        if (c.r >= 0) {
            slot[c.r] = c.s;
            cn[c.r]   = c.n;
        } else {
            pslot[-1 - c.r] = c.s + 1;
        }
    }
}

// VRAM cache: rank the regions of every (layer, kv head) by their decayed open count, fill the slots in that
// rank the regions by decayed open counts; the cached regions that stay keep their slots, the new ones go to free
// slot ranges (first fit) and their rows are copied from the host cache on the GPU
void llama_lod::refresh_cache() {
    const int64_t t0 = ggml_time_us();
    const int nkv = n_head_kv;
    const int64_t R_max = pimpl->R_max, P_max = pimpl->P_max, B = pimpl->slots, CT = 3 * R_max + 2 * P_max;
    std::vector<int> todo;
    for (int il = 0; il < n_layer; ++il) {
        if (pimpl->gpu_layers[il].ctab && pimpl->gpu_layers[il].k_src) {
            todo.push_back(il);
        }
    }
    std::vector<std::vector<int32_t>> fills(todo.size()); // (kv head, slot, position) triplets
    lod_parallel_for(todo.size(), [&](size_t j) {
        auto & G = pimpl->gpu_layers[todo[j]];
        std::vector<int32_t> tab((size_t) CT * nkv);
        ggml_backend_tensor_get(G.ctab, tab.data(), 0, tab.size() * sizeof(int32_t));
        for (int h = 0; h < nkv; ++h) {
            const lod_head & hs = G.host.heads[h];
            const int R = hs.n_regions();
            int32_t * slot = tab.data() + (size_t) h * CT;
            if (P_max > 0) {
                refresh_cache_pages(todo[j], h, slot, fills[j]);
                continue;
            }
            int32_t * cn   = slot + R_max;
            int32_t * hits = slot + 2 * R_max;
            auto & score = G.score[h];
            score.resize(R, 0.0f);
            std::vector<int> order;
            for (int r = 0; r < R; ++r) {
                score[r] = 0.5f * score[r] + (float) hits[r];
                const int n = (int) hs.members[r].size();
                if (score[r] > 0.0f && n > 0 && n <= params.max_region_size) {
                    order.push_back(r);
                }
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
            std::vector<char> want(R, 0);
            int64_t used = 0;
            for (int r : order) {
                const int n = (int) hs.members[r].size();
                if (used + n <= B) {
                    want[r] = 1;
                    used += n;
                }
            }
            // keep the wanted cached regions that did not grow much
            auto & old = G.cached[h];
            std::vector<lod_gpu_layer::cslot> keep;
            std::vector<char> kept(R, 0);
            for (const auto & c : old) {
                if (c.r < R && want[c.r] && 2 * c.n >= (int) hs.members[c.r].size()) {
                    keep.push_back(c);
                    kept[c.r] = 1;
                }
            }
            std::sort(keep.begin(), keep.end(), [](const auto & a, const auto & b) { return a.s < b.s; });
            std::vector<std::pair<int64_t, int64_t>> gaps; // free slot ranges [a, b)
            int64_t at = 0;
            for (const auto & c : keep) {
                if (c.s > at) { gaps.push_back({ at, c.s }); }
                at = c.s + c.n;
            }
            if (B > at) { gaps.push_back({ at, B }); }
            auto & fl = fills[j];
            for (int r : order) {
                if (!want[r] || kept[r]) {
                    continue;
                }
                const int n = (int) hs.members[r].size();
                for (auto & g : gaps) {
                    if (g.second - g.first >= n) {
                        keep.push_back({ r, n, (int) g.first });
                        for (int i = 0; i < n; ++i) {
                            fl.push_back(h);
                            fl.push_back((int32_t) (g.first + i));
                            fl.push_back(hs.members[r][i]);
                        }
                        g.first += n;
                        break;
                    }
                }
            }
            old = keep;
            std::fill(slot, slot + 3 * R_max, 0);
            for (const auto & c : old) {
                slot[c.r] = c.s;
                cn[c.r]   = c.n;
            }
        }
        ggml_backend_tensor_set(G.ctab, tab.data(), 0, tab.size() * sizeof(int32_t));
    });

    int64_t n_rows = 0;
    for (const auto & f : fills) { n_rows += (int64_t) f.size() / 3; }
    if (n_rows > 0) {
        const size_t n_nodes = 2 * todo.size() + 16;
        ggml_init_params ip = { ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
        ggml_context * sctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(sctx, n_nodes, false);
        std::vector<ggml_tensor *> lists(todo.size(), nullptr);
        for (size_t j = 0; j < todo.size(); ++j) {
            if (fills[j].empty()) {
                continue;
            }
            auto & G = pimpl->gpu_layers[todo[j]];
            lists[j] = ggml_new_tensor_2d(sctx, GGML_TYPE_I32, 3, (int64_t) fills[j].size() / 3);
            ggml_set_input(lists[j]);
            ggml_tensor * args[] = { G.arena, lists[j] };
            ggml_tensor * op = ggml_custom_4d(sctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 2, nullptr, 1, (void *) "ggml_internal_lod_fill");
            int32_t * pp = op->op_params + GGML_INTERNAL_OP_PARAMS;
            const uint64_t kh = (uint64_t) (uintptr_t) ((const char *) G.k_src->data + G.k_offs);
            const uint64_t vh = (uint64_t) (uintptr_t) ((const char *) G.v_src->data + G.v_offs);
            std::memcpy(pp + 0, &kh, sizeof(kh));
            std::memcpy(pp + 2, &vh, sizeof(vh));
            pp[4] = (int32_t) G.k_nb1;
            pp[5] = (int32_t) G.v_nb1;
            pp[6] = (int32_t) nkv; // position stride: nkv rows (op params hold 8 ints)
            pp[7] = (int32_t) B;
            ggml_build_forward_expand(gf, op);
        }
        bool ok = ggml_gallocr_alloc_graph(pimpl->salloc, gf);
        if (ok) {
            for (size_t j = 0; j < todo.size(); ++j) {
                if (lists[j]) {
                    ggml_backend_tensor_set(lists[j], fills[j].data(), 0, fills[j].size() * sizeof(int32_t));
                }
            }
            ok = ggml_backend_graph_compute(pimpl->sbk, gf) == GGML_STATUS_SUCCESS;
        }
        ggml_free(sctx);
        GGML_ASSERT(ok && "LoD gpu: VRAM cache fill failed");
    }
    if (params.stats) {
        LLAMA_LOG_INFO("%s: LoD gpu: cache refresh %.1f ms, %.1f MiB copied\n", __func__, (ggml_time_us() - t0) / 1000.0,
                       n_rows * (double) pimpl->slot_b / 1048576.0);
    }
}

bool llama_lod::skip_store(int il, int64_t n_tokens) const {
    // the ring must keep the ubatch's rows until the next flush (a decode flushes after chunk_size tokens)
    return use_gpu && params.kv && n_tokens + params.chunk_size <= pimpl->W &&
           il < (int) pimpl->gpu_layers.size() && pimpl->gpu_layers[il].active;
}

// hash of the K rows [0, coverage] of the first LoD layer, 0 if there are none
static uint64_t lod_cover_hash(const llama_lod::impl & I) {
    for (const auto & G : I.gpu_layers) {
        if (!G.active || !G.k_src || G.host.coverage < 0) {
            continue;
        }
        const size_t n = (size_t) (G.host.coverage + 1) * G.k_nb2;
        std::vector<uint8_t> buf;
        const uint8_t * p;
        if (ggml_backend_buffer_is_host(G.k_src->buffer)) {
            p = (const uint8_t *) G.k_src->data + G.k_offs;
        } else {
            buf.resize(n);
            ggml_backend_tensor_get(G.k_src, buf.data(), G.k_offs, n);
            p = buf.data();
        }
        uint64_t h = 1469598103934665603ull ^ n;
        for (size_t i = 0; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 1099511628211ull;
            h ^= h >> 29;
        }
        return h;
    }
    return 0;
}

void llama_lod::state_load_begin() {
    flush();
    pimpl->load_hash = lod_cover_hash(*pimpl);
}

void llama_lod::state_load_end(int64_t n_pos) {
    pimpl->loaded  = true;
    pimpl->changed = pimpl->changed || lod_cover_hash(*pimpl) != pimpl->load_hash;
    if (use_gpu && n_pos > 0 && needs_rebuild(n_pos)) {
        // rebuild now: the load is the slow step, not the next ubatch
        reset_state();
        replay_to(n_pos);
        pimpl->changed  = false;
        pimpl->next_pos = n_pos;
    }
}

bool llama_lod::needs_rebuild(int64_t pos0) const {
    if (pimpl->changed || !use_gpu) {
        return true;
    }
    int64_t coverage = -1;
    for (const auto & G : pimpl->gpu_layers) {
        if (G.active) {
            coverage = std::max(coverage, G.host.coverage);
        }
    }
    // a removed position is in the regions, or the regions lag far behind the cache (e.g. after a load)
    return pos0 <= coverage || pos0 - coverage > 2 * 2048 + params.local_window + params.chunk_size;
}

void llama_lod::reset_state() {
    pimpl->wait();
    pimpl->rebalanced_cov = 0;
    for (auto & L : pimpl->layers) {
        L = lod_layer();
        L.heads.resize(n_head_kv);
    }
    for (auto & G : pimpl->gpu_layers) {
        G.host = lod_layer();
        G.host.heads.resize(n_head_kv);
        for (auto & hs : G.host.heads) { hs.r_cap = pimpl->R_max; }
        if (G.ctab) {
            ggml_backend_tensor_memset(G.ctab, 0, 0, ggml_nbytes(G.ctab));
            for (auto & v : G.score)  { v.clear(); }
            for (auto & v : G.cached) { v.clear(); }
            for (auto & v : G.pscore) { std::fill(v.begin(), v.end(), 0.0f); }
        }
    }
}

void llama_lod::replay_to(int64_t pos0) {
    LLAMA_LOG_INFO("%s: LoD: the KV cache changed, rebuilding the state from %lld positions\n", __func__, (long long) pos0);
    pimpl->replay = true;
    for (int64_t p = 2048; p < pos0; p += 2048) {
        pimpl->ubatch_pos0 = p;
        pimpl->ubatch_n    = 1;
        update_gpu();
    }
    pimpl->replay = false;
    if (pimpl->slots > 0) {
        pimpl->cache_pos = pos0;
        pimpl->n_refresh = 0;
    }
}

void llama_lod::round_old(int64_t p0, int64_t p1) {
    ggml_type t2 = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && params.kv_old_type == name) {
            t2 = (ggml_type) t;
        }
    }
    GGML_ASSERT(t2 != GGML_TYPE_COUNT && ggml_get_type_traits_cpu(t2)->from_float && "LoD: kv_old_type: unknown type");
    // hot rows that age into the rounded range stay as they are
    std::vector<int64_t> n_skip(pimpl->gpu_layers.size(), 0);
    lod_parallel_for(pimpl->gpu_layers.size(), [&](size_t il) {
        auto & G = pimpl->gpu_layers[il];
        if (!G.active || !G.k_src) {
            return;
        }
        std::vector<float> f;
        std::vector<char> q;
        for (int kv = 0; kv < 2; ++kv) {
            const ggml_type t = kv == 0 ? G.k_type : G.v_type;
            const size_t nb1 = kv == 0 ? G.k_nb1 : G.v_nb1;
            const size_t nb2 = kv == 0 ? G.k_nb2 : G.v_nb2;
            const int64_t d = kv == 0 ? dk : dv;
            char * base = (char *) (kv == 0 ? G.k_src : G.v_src)->data + (kv == 0 ? G.k_offs : G.v_offs);
            if (params.kv_old_promote) {
                auto & o = G.kv_orig[kv];
                o.resize((size_t) pimpl->n_ctx * nb2);
                std::memcpy(o.data() + p0 * nb2, base + p0 * nb2, (size_t) (p1 - p0) * nb2);
            }
            f.resize(d);
            q.resize(ggml_row_size(t2, d));
            for (int64_t p = p0; p < p1; ++p) {
                for (int h = 0; h < n_head_kv; ++h) {
                    if (!G.last.empty() && G.last[p * n_head_kv + h] >= 0) {
                        n_skip[il] += kv == 0;
                        continue;
                    }
                    char * row = base + p * nb2 + h * nb1;
                    ggml_get_type_traits(t)->to_float(row, f.data(), d);
                    ggml_get_type_traits_cpu(t2)->from_float(f.data(), q.data(), d);
                    ggml_get_type_traits(t2)->to_float(q.data(), f.data(), d);
                    ggml_get_type_traits_cpu(t)->from_float(f.data(), row, d);
                }
            }
        }
    });
    for (int64_t n : n_skip) {
        pimpl->n_hot += n;
    }
}

void llama_lod::promote_hot() {
    ggml_type t2 = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && params.kv_old_type == name) {
            t2 = (ggml_type) t;
        }
    }
    GGML_ASSERT(t2 != GGML_TYPE_COUNT);
    const int32_t tok = (int32_t) pimpl->n_promote_calls++;
    const int32_t T = params.kv_old_promote;
    std::vector<int32_t> cnt;
    std::vector<float> f;
    std::vector<char> q;
    for (auto & G : pimpl->gpu_layers) {
        if (!G.active || !G.k_src || !G.otrace) {
            continue;
        }
        const size_t ne = ggml_nelements(G.otrace);
        cnt.resize(ne);
        ggml_backend_tensor_get(G.otrace, cnt.data(), 0, ggml_nbytes(G.otrace));
        if (G.ot_prev.size() != ne) {
            // first decoded token: reads of the prompt do not count
            G.ot_prev = cnt;
            G.last.assign(ne, -1);
            continue;
        }
        // copy a row from the originals (restore) or round it again (demote)
        auto set_row = [&](int64_t p, int h, bool restore) {
            for (int kv = 0; kv < 2; ++kv) {
                const ggml_type t = kv == 0 ? G.k_type : G.v_type;
                const size_t nb1 = kv == 0 ? G.k_nb1 : G.v_nb1;
                const size_t nb2 = kv == 0 ? G.k_nb2 : G.v_nb2;
                const int64_t d = kv == 0 ? dk : dv;
                char * row = (char *) (kv == 0 ? G.k_src : G.v_src)->data + (kv == 0 ? G.k_offs : G.v_offs) + p * nb2 + h * nb1;
                const char * orig = G.kv_orig[kv].data() + p * nb2 + h * nb1;
                if (restore) {
                    std::memcpy(row, orig, nb1);
                } else {
                    f.resize(d);
                    q.resize(ggml_row_size(t2, d));
                    ggml_get_type_traits(t)->to_float(orig, f.data(), d);
                    ggml_get_type_traits_cpu(t2)->from_float(f.data(), q.data(), d);
                    ggml_get_type_traits(t2)->to_float(q.data(), f.data(), d);
                    ggml_get_type_traits_cpu(t)->from_float(f.data(), row, d);
                }
            }
        };
        for (size_t i = 0; i < ne; ++i) {
            const int64_t p = (int64_t) i / n_head_kv;
            const bool rounded = p >= params.kv_old_skip && p < pimpl->n_old && !G.kv_orig[0].empty();
            if (cnt[i] != G.ot_prev[i]) {
                if (G.last[i] < 0 && rounded) {
                    set_row(p, (int) (i % n_head_kv), true);
                    pimpl->n_promoted++;
                    pimpl->n_hot++;
                }
                G.last[i] = tok;
            } else if (G.last[i] >= 0 && tok - G.last[i] >= T) {
                G.last[i] = -1;
                if (rounded) {
                    set_row(p, (int) (i % n_head_kv), false);
                    pimpl->n_hot--;
                }
            }
        }
        G.ot_prev.swap(cnt);
    }
    pimpl->hot_sum += (double) pimpl->n_hot;
}

void llama_lod::round_cold(int64_t pos0) {
    ggml_type t2 = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && params.kv_old_type == name) {
            t2 = (ggml_type) t;
        }
    }
    GGML_ASSERT(t2 != GGML_TYPE_COUNT);
    const int64_t p0 = params.kv_old_skip;
    const int64_t p1 = std::min(pos0 - pimpl->W, pimpl->n_stored);
    if (p1 <= p0) {
        return;
    }
    lod_parallel_for(pimpl->gpu_layers.size(), [&](size_t il) {
        auto & G = pimpl->gpu_layers[il];
        if (!G.active || !G.k_src || !G.otrace) {
            return;
        }
        std::vector<int32_t> cnt(ggml_nelements(G.otrace));
        ggml_backend_tensor_get(G.otrace, cnt.data(), 0, ggml_nbytes(G.otrace));
        G.cold.resize(cnt.size(), 0);
        std::vector<float> f;
        std::vector<char> q;
        for (int h = 0; h < n_head_kv; ++h) {
            // read rate of each old row: exact reads per query since the key was written
            std::vector<std::pair<float, int64_t>> cand;
            int64_t n_cold = 0;
            for (int64_t p = p0; p < p1; ++p) {
                const size_t i = (size_t) p * n_head_kv + h;
                if (G.cold[i]) {
                    n_cold++;
                } else {
                    cand.push_back({ (float) cnt[i] / (float) (pos0 - p), p });
                }
            }
            const int64_t want = (int64_t) (params.kv_imp * (p1 - p0)) - n_cold;
            if (want <= 0) {
                continue;
            }
            std::partial_sort(cand.begin(), cand.begin() + std::min<int64_t>(want, cand.size()), cand.end());
            for (int64_t j = 0; j < std::min<int64_t>(want, cand.size()); ++j) {
                const int64_t p = cand[j].second;
                G.cold[(size_t) p * n_head_kv + h] = 1;
                for (int kv = 0; kv < 2; ++kv) {
                    const ggml_type t = kv == 0 ? G.k_type : G.v_type;
                    const size_t nb1 = kv == 0 ? G.k_nb1 : G.v_nb1;
                    const size_t nb2 = kv == 0 ? G.k_nb2 : G.v_nb2;
                    const int64_t d = kv == 0 ? dk : dv;
                    char * row = (char *) (kv == 0 ? G.k_src : G.v_src)->data + (kv == 0 ? G.k_offs : G.v_offs) + p * nb2 + h * nb1;
                    f.resize(d);
                    q.resize(ggml_row_size(t2, d));
                    ggml_get_type_traits(t)->to_float(row, f.data(), d);
                    ggml_get_type_traits_cpu(t2)->from_float(f.data(), q.data(), d);
                    ggml_get_type_traits(t2)->to_float(q.data(), f.data(), d);
                    ggml_get_type_traits_cpu(t)->from_float(f.data(), row, d);
                }
            }
        }
    });
}

void llama_lod::flush() {
    pimpl->wait();
    if (!use_gpu || !params.kv) {
        return;
    }
    const int64_t W = pimpl->W;
    const int64_t a = std::max(pimpl->n_stored, pimpl->n_written - W);
    const int64_t b = pimpl->n_written;
    if (b <= a) {
        return;
    }
    for (auto & G : pimpl->gpu_layers) {
        if (!G.active || !G.k_src) {
            continue;
        }
        GGML_ASSERT(ggml_backend_buffer_is_host(G.k_src->buffer) && ggml_backend_buffer_is_host(G.v_src->buffer));
        for (int64_t p = a; p < b;) {
            const int64_t n = std::min(b - p, W - p % W); // rows up to the end of the ring
            ggml_backend_tensor_get(G.ring_k, (char *) G.k_src->data + G.k_offs + p * G.k_nb2, (p % W) * G.k_nb2, n * G.k_nb2);
            ggml_backend_tensor_get(G.ring_v, (char *) G.v_src->data + G.v_offs + p * G.v_nb2, (p % W) * G.v_nb2, n * G.v_nb2);
            p += n;
        }
    }
    pimpl->n_stored = b;
}

bool llama_lod::applies(int il) const {
    if (params.layers.empty()) {
        return true;
    }
    for (const auto & r : params.layers) {
        if (il >= r.first && il <= r.second) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_lod::build_attn_gpu(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                        ggml_tensor * k_cpy, ggml_tensor * v_cpy, float scale, int il,
                                        ggml_tensor * k_cur, ggml_tensor * v_cur, ggml_cgraph * gf) {
    auto & G = pimpl->gpu_layers[il];
    GGML_ASSERT(G.active && "LoD gpu: not a LoD layer");
    GGML_ASSERT(k->view_src && v->view_src);
    G.k_src  = k->view_src; G.k_offs = k->view_offs; G.k_nb1 = k->nb[1]; G.k_nb2 = k->nb[2]; G.k_type = k->type;
    G.v_src  = v->view_src; G.v_offs = v->view_offs; G.v_nb1 = v->nb[1]; G.v_nb2 = v->nb[2]; G.v_type = v->type;
    GGML_ASSERT(G.k_nb2 == (size_t) n_head_kv * G.k_nb1 && G.v_nb2 == (size_t) n_head_kv * G.v_nb1);
    // kv=host: write this ubatch's K/V into the VRAM ring that decode reads for recent positions
    ggml_tensor * kr = nullptr, * vr = nullptr;
    if (G.ring_k) {
        GGML_ASSERT(k_cur && v_cur && "LoD: kv=host needs k_cur/v_cur");
        const int64_t n_tok = k_cur->ne[2];
        GGML_ASSERT(n_tok <= pimpl->ring_idx->ne[0]);
        ggml_tensor * idx = ggml_view_1d(ctx, pimpl->ring_idx, n_tok, 0);
        kr = ggml_set_rows(ctx, G.ring_k, ggml_reshape_2d(ctx, ggml_cont(ctx, k_cur), dk * n_head_kv, n_tok), idx);
        vr = ggml_set_rows(ctx, G.ring_v, ggml_reshape_2d(ctx, ggml_cont(ctx, v_cur), dv * n_head_kv, n_tok), idx);
    }
    if (params.prefill_dense && q->ne[2] >= 16) {
        if (kr) {
            GGML_ASSERT(gf && "LoD: kv=host with prefill=dense needs the graph");
            ggml_build_forward_expand(gf, kr);
            ggml_build_forward_expand(gf, vr);
        }
        return nullptr;
    }

    const int64_t R_max = pimpl->R_max;
    const int64_t n_q   = q->ne[2];
    const int64_t H     = q->ne[1];

    // q . mean key and q^2 . key variance of every region: [R_max, n_q, H]
    // the query heads of a kv group are columns of one product, so each kv head's table is read once
    const int64_t n_g = H / n_head_kv;
    // splits of the exact keys per query: enough blocks to fill the GPU in decode
    // group_union: one block per kv head and split; a split takes a fixed key count, so the kv heads with many keys get more of them
    const int64_t n_blk   = params.group_union ? n_head_kv : H;
    const int64_t n_want  = params.group_union ? 1024 : 384;
    const int64_t n_split = std::max<int64_t>(1, std::min<int64_t>(params.group_union ? 128 : 32, (n_want + n_q * n_blk - 1) / (n_q * n_blk)));

    // decode with group_union: the op scores the regions itself from the tables (cv goes to the partial slots)
    const bool scores = n_q == 1 && params.group_union && dk == dv && dk <= 128 && (n_split + 1) * (dv + 2) >= R_max;
    // prompt: the op routes from the tables and adds the closed summaries itself (no score tensors)
    const int  rc_p = n_q >= 16 && params.prefill_route > 0 ? params.prefill_route_of(il) : params.route_count_of(il);
    const bool psum = n_q >= 16 && params.tile && (params.group_union || n_g == 1) && params.summary != 1 &&
                      dk == dv && dk % 16 == 0 && dk <= 256 && rc_p <= 32 && std::getenv("LOD_NO_PSUM") == nullptr;
    ggml_tensor * c  = G.kc;
    ggml_tensor * cv = G.kvar;
    if (!scores && !psum) {
        ggml_tensor * qg = ggml_reshape_4d(ctx, ggml_is_contiguous(q) ? q : ggml_cont(ctx, q), dk, n_g, n_head_kv, n_q);
        qg = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, qg, 0, 2, 3, 1)), dk, n_q * n_g, n_head_kv); // [dk, n_q*n_g, n_kv]
        c  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, G.kc, qg), R_max, n_q, H);
        cv = G.kvar ? ggml_reshape_3d(ctx, ggml_mul_mat(ctx, G.kvar, ggml_sqr(ctx, qg)), R_max, n_q, H) : nullptr;
    }
    // row: weights [R_max] (none on the fused prompt path), numerator [dv], denominator + pad [4], routed regions [8 + 2*512], splits x [dv + 2]
    // the extra partial slot holds the tiled sink + local window
    // decode, three tiers: the page kernel replaces the union kernel and adds a partial slot and its scratch
    const bool pages = G.pk && n_q == 1 && params.group_union && n_g <= 8 && !psum;
    GGML_ASSERT((!pages || n_g * params.pages <= 1024) && "LoD: n_head/n_head_kv * pages must be <= 1024");
    const int64_t rw = psum ? 0 : R_max; // the fused prompt path keeps no region weights in the row
    // prompt, three tiers: the tile lists of the page kernel, LOD_PPG_S of lod-attn.cu per row
    const bool ppage = psum && G.pk && params.prefill_pages > 0.0f && params.tile_union;
    int64_t row = rw + dv + 4 + (8 + 2 * 512) + (n_split + 1 + (pages ? 16 : psum ? 1 : 0)) * (dv + 2) + (ppage ? 128 : 0);
    if (pages) {
        row += 5 * 8192 + 4 * 1024 + 16 + 8192 / 32; // LOD_PG_EXTRA of lod-attn.cu
    }
    row = (row + 3) / 4 * 4;

    ggml_tensor * ka = k, * va = v, * kord = k_cpy, * vord = v_cpy;
    if (kr) {
        // kv=host: the op reads the ring for recent positions
        // and the host cache (by pointer, not as a source: that would copy it) for older ones
        const int64_t n_tok = k_cur->ne[2];
        ka = ggml_view_3d(ctx, kr, dk, n_head_kv, pimpl->W, ggml_row_size(kr->type, dk), kr->nb[1], 0);
        va = ggml_view_3d(ctx, vr, dv, n_head_kv, pimpl->W, ggml_row_size(vr->type, dv), vr->nb[1], 0);
        GGML_ASSERT(ka->nb[2] == G.k_nb2 && va->nb[2] == G.v_nb2 && "LoD: ring and cache row layouts differ");
        if (n_tok == 1) {
            kord = kr; // decode: old positions are read zero-copy from the host cache
            vord = vr;
        } else if (std::getenv("LOD_NO_STAGE")) {
            kord = k;  // prompt: the scheduler copies the host cache views to VRAM, the op reads old positions there
            vord = v;
        } else {
            // prompt: the op copies the host cache views to the staging buffer, one layer ahead on a side stream
            auto & I = *pimpl;
            if (!I.stage_k) {
                ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
                I.stage_ctx = ggml_init(ip);
                I.stage_k = ggml_new_tensor_3d(I.stage_ctx, k->type, dk, n_head_kv, I.n_ctx);
                I.stage_v = ggml_new_tensor_3d(I.stage_ctx, v->type, dv, n_head_kv, I.n_ctx);
                I.stage_buf = ggml_backend_alloc_ctx_tensors_from_buft(I.stage_ctx, ggml_backend_buffer_get_type(G.ring_k->buffer));
                GGML_ASSERT(I.stage_buf && "LoD: cannot allocate the kv=host staging buffer");
            }
            GGML_ASSERT(k->type == I.stage_k->type && v->type == I.stage_v->type && k->nb[2] == I.stage_k->nb[2] && v->nb[2] == I.stage_v->nb[2] && k->nb[2] == G.k_nb2 && v->nb[2] == G.v_nb2 && k->nb[1] == ggml_row_size(k->type, dk) && v->nb[1] == ggml_row_size(v->type, dv) &&
                        (size_t) (k->ne[2] * G.k_nb2) <= ggml_nbytes(I.stage_k) && (size_t) (v->ne[2] * G.v_nb2) <= ggml_nbytes(I.stage_v) &&
                        "LoD: kv=host staging needs contiguous cache rows");
            kord = ggml_view_3d(ctx, I.stage_k, dk, n_head_kv, k->ne[2], k->nb[1], k->nb[2], 0);
            vord = ggml_view_3d(ctx, I.stage_v, dv, n_head_kv, v->ne[2], v->nb[1], v->nb[2], 0);
            auto & S = G.stage;
            S = lod_kv_stage();
            S.k_host  = k->data;
            S.v_host  = v->data;
            S.k_dev   = I.stage_k->data;
            S.v_dev   = I.stage_v->data;
            S.k_bytes = (size_t) k->ne[2] * k->nb[2];
            S.v_bytes = (size_t) v->ne[2] * v->nb[2];
            GGML_ASSERT(S.k_host && S.v_host && "LoD: kv=host cache is not allocated");
            if (il <= I.stage_last_il) {
                I.stage_prev = nullptr; // a new graph
            }
            if (I.stage_prev) {
                I.stage_prev->next = &S;
            }
            I.stage_prev    = &S;
            I.stage_last_il = il;
            kord->extra = &S;
        }
    }
    // decode: the op adds the closed summaries' values itself (one read of the mean values per kv group)
    const bool sumv = n_q == 1 && dv % 32 == 0 && n_g <= LOD_MAX_GROUP;
    ggml_tensor * args[] = { q, ka, va, c, cv, G.meta, G.dyn, kord, vord };
    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, row, n_q, H, 1, args, 9, nullptr, 1,
                                       (void *) "ggml_internal_lod_attn");
    int32_t * op = out->op_params + GGML_INTERNAL_OP_PARAMS;
    std::memcpy(op + 0, &scale, sizeof(float));
    op[1] = rc_p;
    op[2] = params.max_region_size;
    op[3] = params.exact_decode_limit;
    op[4] = (params.route_norm_query ? 1 : 0) | (params.summary == 2 ? 2 : 0) | (params.summary_route ? 4 : 0) |
            (params.open_all ? 8 : 0) | (params.tile ? 16 : 0) | (params.route_err ? 32 : 0) | (params.group_union ? 64 : 0) |
            (sumv ? 128 : 0) | (scores ? 256 : 0) | (params.tile_union ? 512 : 0) | (psum ? 1024 : 0) | (pages ? 2048 : 0) | ((int32_t) n_split << 12) | (ppage ? 1 << 24 : 0);
    const float route_gamma = params.route_gamma_eff();
    std::memcpy(op + 5, &params.summary_gamma, sizeof(float));
    std::memcpy(op + 6, &params.summary_soft, sizeof(float));
    std::memcpy(op + 7, &route_gamma, sizeof(float));
    ggml_set_name(out, "lod_attn");

    // closed summaries: mean_v^T . weights, then (exact + summaries) / denominator
    ggml_tensor * acc   = ggml_view_3d(ctx, out, dv, n_q, H, out->nb[1], out->nb[2], rw * sizeof(float));
    ggml_tensor * den   = ggml_view_3d(ctx, out, 1,  n_q, H, out->nb[1], out->nb[2], (rw + dv) * sizeof(float));
    if (!sumv && !psum) {
        ggml_tensor * w     = ggml_view_3d(ctx, out, R_max, n_q * n_g, n_head_kv, out->nb[1], out->nb[1] * n_q * n_g, 0);
        ggml_tensor * numer = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, G.vct, w), dv, n_q, H); // [dv, n_q, H]
        acc = ggml_add(ctx, numer, acc);
    }
    ggml_tensor * res   = ggml_div(ctx, acc, den); // [dv, n_q, H]
    res = ggml_cont(ctx, ggml_permute(ctx, res, 0, 2, 1, 3));           // [dv, H, n_q]
    return ggml_reshape_2d(ctx, res, dv * H, n_q);
}

bool llama_lod_layer_ok(const llama_hparams & hparams, uint32_t il) {
    return hparams.n_head_kv(il) > 0 && !hparams.is_recr(il) && !hparams.is_swa(il) && hparams.has_kv(il) && hparams.indexer_top_k == 0;
}

std::vector<bool> llama_lod_layers_on(const llama_lod_params & params, const std::vector<bool> & attn) {
    const int n_attn = (int) std::count(attn.begin(), attn.end(), true);
    const int n_dense = params.dense_first >= 0 ? params.dense_first : n_attn / 12;
    std::vector<bool> on(attn.size(), false);
    int i_attn = 0;
    for (size_t il = 0; il < attn.size(); ++il) {
        if (!attn[il]) {
            continue;
        }
        bool in = params.layers.empty();
        for (const auto & r : params.layers) {
            in = in || ((int) il >= r.first && (int) il <= r.second);
        }
        on[il] = in && i_attn >= n_dense;
        i_attn++;
    }
    return on;
}

std::unique_ptr<llama_lod> llama_lod_from_env(int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v,
                                              int64_t n_ctx, const std::vector<ggml_backend_buffer_type_t> & layer_buft,
                                              ggml_type type_k, ggml_type type_v) {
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
    std::vector<ggml_backend_buffer_type_t> bufts = layer_buft;
    std::vector<bool> attn(bufts.size());
    for (size_t il = 0; il < bufts.size(); ++il) {
        attn[il] = bufts[il] != nullptr;
    }
    const std::vector<bool> on = llama_lod_layers_on(params, attn);
    if (std::count(on.begin(), on.end(), true) == 0) {
        LLAMA_LOG_WARN("%s: LLAMA_LOD: no layer uses LoD (only dense attention layers can)\n", __func__);
        return nullptr;
    }
    params.layers.clear();
    for (size_t il = 0; il < bufts.size(); ++il) {
        if (!on[il]) {
            bufts[il] = nullptr;
        } else if (!params.layers.empty() && params.layers.back().second == (int) il - 1) {
            params.layers.back().second = il;
        } else {
            params.layers.push_back({ (int) il, (int) il });
        }
    }
    bool gpu = false;
    if (params.impl != 0) {
        for (auto * b : bufts) {
            if (b && !ggml_backend_buft_is_host(b)) {
                gpu = true;
            }
        }
        if (params.impl == 1 && !gpu) {
            GGML_ABORT("LoD: impl=gpu needs the KV cache on a GPU");
        }
    }
    LLAMA_LOG_INFO("%s: LoD attention enabled (%s): %s\n", __func__, gpu ? "gpu" : "cpu reference", params.to_string().c_str());
    return std::make_unique<llama_lod>(params, n_layer, n_head, n_head_kv, head_dim_k, head_dim_v,
                                       n_ctx, gpu ? bufts : std::vector<ggml_backend_buffer_type_t>(), type_k, type_v);
}
