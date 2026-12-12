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
// This is a reference for correctness experiments, not a fast kernel:
//   - CPU only; it runs as ggml custom ops that read the KV cache
//   - one sequence per context, positions 0, 1, 2, ... in order, and no KV
//     cache edits (the state resets whenever a ubatch starts at position 0)
//   - requires flash attention (non-transposed V cache)
//
// Enabled with the LLAMA_LOD environment variable when a context is created:
//   LLAMA_LOD=1                          paper settings
//   LLAMA_LOD="local_window=32,chunk_size=16,..."  overrides (see llama_lod_params)

#include "ggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_ubatch;

struct llama_lod_params {
    int32_t chunk_size         = 256;   // state update interval
    int32_t local_window       = 512;   // exact local window
    float   state_growth       = 16.0f; // regions grow as state_growth * sqrt(T)
    int32_t state_min_size     = 256;   // minimum number of regions
    int32_t route_count        = 8;     // regions opened per query
    int32_t max_region_size    = 1024;  // larger regions are never opened
    int32_t exact_decode_limit = 2048;  // dense attention up to this many tokens
    bool    route_norm_query   = true;  // rank regions by query direction
    bool    open_all           = false; // open every region (must equal dense attention)

    // closed-region mass estimate: the paper's s(q, mean k) + log n is a Jensen lower bound on the
    // region's log-mass; add the second-order term v = scale^2 q^T Cov(k) q / 2, with Cov(k)
    // approximated per region by its diagonal (summary=2) or by its trace (summary=1, isotropic),
    // applied as summary_gamma * v / (1 + v / summary_soft) (no saturation when summary_soft = 0)
    int32_t summary            = 0;
    float   summary_gamma      = 1.0f;
    float   summary_soft       = 0.0f;
    bool    summary_route      = false; // also use the corrected mass for routing
    bool    stats              = false; // print per-layer statistics when the context is freed
    // route trace for paging/cache simulation (examples/lod/lod_cache_sim.py): every LoD query
    // whose position is a multiple of trace_every writes one record to the file named by trace
    std::string trace;
    int32_t     trace_every    = 1;
    int32_t     trace_near     = 8;     // also log the regions ranked just after the routed ones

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
    llama_lod(const llama_lod_params & params, int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v);
    ~llama_lod();

    const llama_lod_params params;
    const int n_layer;
    const int n_head;
    const int n_head_kv;
    const int dk;
    const int dv;

    // set by llama_context before each ubatch is computed
    void begin_ubatch(const llama_ubatch & ubatch);

    // builds the attention of layer il; q: [dk, n_head, n_tokens], k/v: the layer's KV cache
    // views; k_cpy/v_cpy: the nodes that store the ubatch into the cache (for ordering).
    // returns [dv * n_head, n_tokens]
    ggml_tensor * build_attn(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                             ggml_tensor * k_cpy, ggml_tensor * v_cpy, float scale, int il);

    struct impl;
    std::unique_ptr<impl> pimpl;
};

// returns nullptr when LLAMA_LOD is not set
std::unique_ptr<llama_lod> llama_lod_from_env(int n_layer, int n_head, int n_head_kv, int head_dim_k, int head_dim_v);
