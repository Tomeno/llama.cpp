#pragma once

// Level-of-Detail (LoD) attention: a CPU reference implementation of the
// two-tier frontier of "Level of Detail Attention: Allocating Resolution
// Instead of Sparsity" (Goldstein et al., arXiv:2612.06330), following the
// decode schedule of the paper's PyTorch reference engine.
//
// Every query attends exactly to the sink (position 0) and to a local window;
// older keys are grouped online into semantic regions, each summarized by a
// count and key/value sums. A query opens its top-K regions (scored by
// population-corrected coarse mass) to their exact keys, and represents every
// other region by one summary with logit s(q, mean k) + log n. Everything is
// normalized by one softmax.
//
// Two implementations:
//   - CPU reference (impl=cpu): ggml custom ops that read the KV cache
//   - GPU (impl=gpu, the default when the KV cache is offloaded): the regions are updated on the host
//     between ubatches from the newly archived K/V rows, their means/variances/member lists are uploaded
//     to persistent tensors, cuBLAS matmuls score the region means, and the CUDA internal op
//     ggml_internal_lod_attn does routing + exact attention (F16, Q8_0 or F32 KV cache)
// Common limits:
//   - one sequence per context, positions 0, 1, 2, ... in order; the state resets whenever a ubatch
//     starts at position 0. GPU: a cut of the cache end (seq_rm) or a state load rebuilds the regions
//     from the kept positions when needed; impl=cpu does not support KV cache edits
//   - requires flash attention (non-transposed V cache)
//
// Enabled with the LLAMA_LOD environment variable when a context is created:
//   LLAMA_LOD=1                          paper settings
//   LLAMA_LOD="local_window=32,chunk_size=16,..."  overrides (see llama_lod_params)

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_ubatch;
struct llama_hparams;

struct llama_lod_params {
    int32_t chunk_size         = 256;   // state update interval
    int32_t local_window       = 512;   // exact local window
    float   state_growth       = 16.0f; // regions grow as state_growth * sqrt(T)
    int32_t state_min_size     = 256;   // minimum number of regions
    int32_t route_count        = 64;     // regions opened per query
    int32_t max_region_size    = 1024;  // larger regions are never opened
    int32_t exact_decode_limit = 2048;  // dense attention up to this many tokens
    // the first N attention layers keep dense attention (with kv=host their KV stays in VRAM)
    // -1: auto, one per 12 attention layers (early layers attend broadly and LoD error there is amplified)
    int32_t dense_first        = -1;
    // the dense attention layers keep an f16 cache when the cache type is quantized
    // (the GPU flash attention reads an f16 cache once per kv group, a quantized one once per query head)
    bool    dense_f16          = true;
    bool    route_norm_query   = true;  // rank regions by query direction
    bool    open_all           = false; // open every region (must equal dense attention)
    bool    tile               = true;  // gpu: prompt ubatches compute the sink + local window in query tiles (tensor cores)
    bool    prefill_dense      = false; // gpu: ubatches of >= 16 tokens use dense attention, the regions are still built

    // closed-region mass estimate: the paper's s(q, mean k) + log n is a Jensen lower bound on the
    // region's log-mass; add the second-order term v = scale^2 q^T Cov(k) q / 2, with Cov(k)
    // approximated per region by its diagonal (summary=2) or by its trace (summary=1, isotropic),
    // applied as summary_gamma * v / (1 + v / summary_soft) (no saturation when summary_soft = 0)
    int32_t summary            = 2;
    float   summary_gamma      = 0.75f;
    float   summary_soft       = 0.0f;
    bool    summary_route      = false; // also use the corrected mass for routing
    float   route_gamma        = -1.0f; // gamma of the correction used for routing (< 0: summary_gamma)
    float   route_gamma_eff() const { return route_gamma < 0.0f ? summary_gamma : route_gamma; }
    bool    group_union        = true;  // gpu: every query head of a kv group opens the union of the group's routed regions
    bool    tile_union         = true;  // gpu prompt: a query opens the union of the routed regions of its 16-query tile
    int32_t prefill_route      = 16;     // gpu prompt: route count of ubatches of >= 16 tokens (0: route_count)
    float   prefill_pages      = 3.0f;  // gpu prompt, three tiers (needs pages > 0, tile_union): a query tile opens the pages within this of a row's best page logit (0: whole regions)
    bool    table_q8           = false; // gpu: mean key and key variance tables in Q8_0 (half the bytes of the region scores)
    // gpu decode, three tiers: a region of more than 16 keys is split into pages of 16 keys; every query head opens
    // its `pages` best pages of the group's routed regions, the other pages of those regions are page summaries
    int32_t pages              = 128;
    bool    route_err          = true;  // rank regions by the expected summary error: coarse logit + log(correction + 0.5)
    // gpu: k-means passes over all archived keys (same region count) once the coverage reaches rebalance_min
    // and grew by rebalance_grow since the last rebalance; fixes the order dependence of the streaming assignment
    int32_t rebalance          = 0;
    int32_t rebalance_min      = 8192;
    float   rebalance_grow     = 0.25f;
    bool    stats              = false; // print per-layer statistics when the context is freed
    // route trace for paging/cache simulation (examples/lod/lod_cache_sim.py): every LoD query
    // whose position is a multiple of trace_every writes one record to the file named by trace
    std::string trace;
    // gpu: per key position and kv head, count the queries that read the key exactly (prompt and decode);
    // written with the region members to this file when the context is freed (examples/lod/lod_open_trace.py)
    std::string open_trace;
    // trained per-dimension weights of the key variance in the closed summaries (examples/lod/lod_adapt.py --out-bin)
    std::string summary_file;
    bool        summary_pages = true; // the weights also apply to the page summaries
    int32_t     trace_every    = 1;
    int32_t     trace_near     = 8;     // also log the regions ranked just after the routed ones
    int32_t     impl           = -1;    // -1 auto, 0 cpu reference, 1 gpu
    // gpu: where the exact kernel reads the opened regions' members: 0 the KV cache in VRAM, 1 a copy of the
    // archived K/V rows in pinned host memory (zero-copy over PCIe; the sink and local window stay in VRAM)
    int32_t     archive        = 0;
    // gpu: 1 = the LoD layers' KV cache lives in pinned host memory (kv=host, read by the KV cache
    // constructor); the GPU keeps a ring of the most recent positions (written from k_cur/v_cur) and
    // reads older positions zero-copy
    int32_t     kv             = 0;
    // gpu, kv=host with group_union: MiB of VRAM that cache the members of the most often opened regions
    // (refreshed from the host cache after 4, 8, 16, ... decoded tokens, then every cache_every; 0: off)
    int32_t     cache          = 0;
    int32_t     cache_every    = 256;
    // kv=host, accuracy test of a low-precision tier: K/V rows older than the ring and below this share of the
    // context are rounded through kv_old_type in the host cache
    float       kv_old         = 0.0f;
    std::string kv_old_type    = "q4_0";
    int32_t     kv_old_skip    = 0; // the first positions stay at the cache type
    // T > 0: after each single-token ubatch, the rounded rows of keys read exactly since the last one get their
    // original values back (promoted); a key not read for T decoded tokens is rounded again (a hot set with a window)
    int32_t     kv_old_promote = 0;
    // share of the K/V rows older than the ring (after kv_old_skip) that are rounded through kv_old_type for good,
    // least read first (exact reads per query since the key was written); re-ranked every kv_imp_every positions
    float       kv_imp         = 0.0f;
    int32_t     kv_imp_every   = 64;
    // layers using LoD (the others keep dense attention), e.g. "layers=0-9:20-21"; empty: all
    std::vector<std::pair<int, int>> layers;
    // per-layer route_count overrides, e.g. "rc_layers=0-21/32:22-43/8" (gpu implementation)
    struct rc_range { int a, b, rc; };
    std::vector<rc_range> rc_layers;
    int route_count_of(int il) const {
        for (const auto & r : rc_layers) {
            if (il >= r.a && il <= r.b) {
                return r.rc;
            }
        }
        return route_count;
    }
    // per-layer prefill_route overrides, same syntax as rc_layers
    std::vector<rc_range> pr_layers;
    int prefill_route_of(int il) const {
        for (const auto & r : pr_layers) {
            if (il >= r.a && il <= r.b) {
                return r.rc;
            }
        }
        return prefill_route;
    }

    // parse "key=value,key=value"; returns false and sets err on failure
    bool parse(const std::string & spec, std::string & err);
    std::string to_string() const;
};

struct llama_lod;

// one per layer, used as the userdata of the layer's custom ops
struct llama_lod_layer_op {
    llama_lod * lod   = nullptr;
    int         il    = 0;
    float       scale = 1.0f;
};

struct llama_lod {
    // layer_buft: for the GPU implementation, the buffer type of each LoD layer's state (nullptr: not a LoD layer);
    // empty for the CPU reference
    llama_lod(const llama_lod_params & params, int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v,
              int64_t n_ctx = 0, const std::vector<ggml_backend_buffer_type_t> & layer_buft = {},
              ggml_type type_k = GGML_TYPE_F16, ggml_type type_v = GGML_TYPE_F16);
    ~llama_lod();

    const llama_lod_params params;
    const int n_layer;
    const int n_head;
    const int n_head_kv;
    const int dk;
    const int dv;

    bool gpu() const { return use_gpu; }

    // whether layer il uses LoD (see llama_lod_params::layers)
    bool applies(int il) const;

    // kv=host: ubatches that fit the VRAM ring skip the store into the host KV cache; their K/V go only to the ring,
    // and flush() copies the ring rows to the host cache later (the host rows are then the same bytes as the ring rows)
    bool skip_store(int il, int64_t n_tokens) const;

    // kv=host: copy the ring rows of positions not yet in the host KV cache there (call before reading the cache)
    void flush();
    void round_old(int64_t p0, int64_t p1); // kv_old: round host K/V rows of positions [p0, p1) through kv_old_type
    void promote_hot();                     // kv_old_promote: restore the rows of keys read since the last call
    void round_cold(int64_t pos0);          // kv_imp: round the least read rows up to the kv_imp share
    // around a load of the KV cache from a saved state with n_pos positions: rebuilds the state if the loaded cache differs
    void state_load_begin();
    void state_load_end(int64_t n_pos);

    // called by llama_context before the graph of each ubatch is built (GPU: after the backends are synchronized);
    // the GPU implementation updates and uploads the region state here
    void begin_ubatch(const llama_ubatch & ubatch);

private:
    void reset_state();
    void write_open_trace() const;
    void replay_to(int64_t pos0); // rebuilds the regions from the cache rows before pos0, as a prompt in 2048-token ubatches would
    bool needs_rebuild(int64_t pos0) const;
    void refresh_cache();
    void refresh_cache_pages(int il, int h, int32_t * slot, std::vector<int32_t> & fl);
public:

    // builds the attention of layer il; q: [dk, n_head, n_tokens], k/v: the layer's KV cache
    // views; k_cpy/v_cpy: the nodes that store the ubatch into the cache (for ordering).
    // returns [dv * n_head, n_tokens], or nullptr when the caller must use dense attention (prefill=dense)
    ggml_tensor * build_attn(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                             ggml_tensor * k_cpy, ggml_tensor * v_cpy, float scale, int il,
                             ggml_tensor * k_cur = nullptr, ggml_tensor * v_cur = nullptr, ggml_cgraph * gf = nullptr);

    struct impl;
    std::unique_ptr<impl> pimpl;

private:
    bool use_gpu = false;
    ggml_tensor * build_attn_gpu(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                 ggml_tensor * k_cpy, ggml_tensor * v_cpy, float scale, int il,
                                 ggml_tensor * k_cur, ggml_tensor * v_cur, ggml_cgraph * gf);
    void update_gpu();
    void rebalance_gpu();
};

// whether layer il can use LoD: attention with its own KV cache (not recurrent, not SWA)
// models with a sparse attention indexer select the keys themselves, their layers are left alone
bool llama_lod_layer_ok(const llama_hparams & hparams, uint32_t il);

// returns nullptr when LLAMA_LOD is not set
// layer_buft: see llama_lod::llama_lod; used when impl resolves to gpu (auto: any LoD layer has a non-host buffer type)
// LoD layers from the LLAMA_LOD spec: attn[il] marks the attention layers with their own KV cache
std::vector<bool> llama_lod_layers_on(const llama_lod_params & params, const std::vector<bool> & attn);

std::unique_ptr<llama_lod> llama_lod_from_env(int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v,
                                              int64_t n_ctx = 0, const std::vector<ggml_backend_buffer_type_t> & layer_buft = {},
              ggml_type type_k = GGML_TYPE_F16, ggml_type type_v = GGML_TYPE_F16);
