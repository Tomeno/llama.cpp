#include "lod-attn.cuh"
#include "common.cuh"
#include "common-arch.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "cp-async.cuh"
#include "internal-ops.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <mma.h>
#endif

// Level-of-Detail attention: the per-(token, head) part of the GPU path of src/llama-lod.cpp.
//
// srcs:
//   0 q     F32 [D, H, n_q]
//   1 k     the layer's K cache view [D, n_kv_head, n_kv] (F32, F16, BF16, Q8_0, Q5_1, Q5_0, Q4_0, Q4_1 or IQ4_NL); cell index == position
//   2 v     the layer's V cache view [D, n_kv_head, n_kv]
//   3 c     F32 [R_max, n_q, H]: q . (mean key of region r), unscaled
//   4 cv    F32 [R_max, n_q, H]: q^2 . (key variance of region r), or NULL (no summary correction)
//   5 meta  I32 [R_max + 1 + n_mem, n_kv_head]: CSR offsets of the regions' members, then the members (positions)
//   6 dyn   I32 [12]: pos0 of the ubatch, coverage (positions 1..coverage are in regions), R, LoD ready, then two
//           64-bit pointers (0 if none) to K and V rows in pinned host memory, then the ring size W:
//           W == 0: k/v are the full cache; opened members are read from the host rows if there are any
//           W >  0: k/v are a ring of the last W positions (row p % W); older positions come from the host rows
//           (the whole cache lives there, kv=host)
//           then (kv=host with a VRAM cache, else 0) a 64-bit pointer to the cache table I32 [3*R_max (+ 2*P_max with pages), n_kv_head]
//           (per region: arena slot of its first cached member, cached member count, open count), a 64-bit
//           pointer to the arena (per kv head: slots of K row + V row), the slots per kv head, and the slot bytes,
//           then (flag 128) a 64-bit pointer to the mean values F16 [R_max, D, n_kv_head] (transposed)
//   7, 8    the K/V cache stores of this ubatch (ordering only); with a ring (W > 0) and no host pointers:
//           the full K/V cache views (in VRAM, same row layout), read for positions outside the ring
// dst F32 [row, n_q, H], row = lod_attn_row(R_max, D, n_split) (see below), per (token, head):
//   [0, R_max)        weight exp(coarse_r - M) of every closed region (0 for opened and unused regions)
//   [R_max, R_max+D)  exact part of the attention numerator, scaled by exp(-M)
//   R_max + D         the full denominator (exact + closed summaries), scaled by exp(-M)
//   then scratch: the routed regions, and the partial softmax of every split of the exact keys
// The graph adds mean_v^T . weights and divides by the denominator (flag 128: the op adds it to the numerator).
//
// op params after GGML_INTERNAL_OP_PARAMS: scale, route_count, max_region_size, exact_decode_limit, flags,
// summary_gamma, summary_soft, route_gamma; flags: 1 route_norm_query, 2 diag summary, 4 summary_route, 8 open_all,
// 16 tile (prompt ubatches: sink + local window in query tiles), 32 route_err, 64 group_union, 128 summary values,
// 256 region scores (srcs 3, 4: tables F16 or Q8_0 [D, R_max, n_kv_head]; c, cv go to the row scratch), bits 12+: n_split
//
// Kernels: route (coarse scores, top-K), exact (the sink, local window and opened members, split over n_split
// blocks per query, 4 keys per warp in flight), combine (merge the splits, closed summaries).
// With tiling (prompt ubatches, Ampere or newer): a tile kernel computes the sink + local window (or 0..pos when
// dense) for LOD_T_Q consecutive queries of one head with mma.sync, into partial slot n_split, and a members
// kernel does the opened members, one warp per (token, head).

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define LOD_MMA
#endif

#define LOD_NW 8
#define LOD_NT (LOD_NW*WARP_SIZE)
#define LOD_X_NW 4                 // warps per block of the exact kernel
#define LOD_X_NT (LOD_X_NW*WARP_SIZE)
#define LOD_ILP 4                  // keys per warp in flight
#define LOD_MAXOPEN 128            // max routed regions per query
#define LOD_MAXSEL 512             // max opened regions per query (group union: n_head/n_kv_head * route_count)
#define LOD_SEL (8 + 2*LOD_MAXSEL)  // scratch: n_open, dense, pad, pad, region ids [LOD_MAXSEL], member prefix sums [LOD_MAXSEL + 1], pad

enum {
    LOD_F_ROUTE_NORM = 1,
    LOD_F_DIAG       = 2,
    LOD_F_SROUTE     = 4,
    LOD_F_OPEN_ALL   = 8,
    LOD_F_TILE       = 16,
    LOD_F_RERR       = 32, // route by the expected summary error: coarse logit + log(correction + 0.5)
    LOD_F_UNION      = 64, // every query head of a kv group opens the union of the group's routed regions
    LOD_F_SUMV       = 128, // the op adds the closed summaries' values to the numerator
    LOD_F_SCORES     = 256, // the op scores the regions itself: srcs 3, 4 are the mean key and key variance tables
    LOD_F_TUNION     = 512, // prompt: a query opens the union of the opened regions of its query tile (mtile kernel)
    LOD_F_PSUM       = 1024, // prompt: no score tensors, srcs 3, 4 are the tables; the op routes and adds the summaries itself
    LOD_F_PAGES      = 2048, // decode, three tiers: the routed regions open their best pages (lod_page_kernel)
    LOD_F_PPAGE      = 4096, // prompt, three tiers: a tile opens the best pages of its routed regions (lod_ppg_kernel); op bit 24
};

// pages: scratch past the partial slots of every row (off_pg): the head's candidate logits [LOD_PG_CMAX], then in the
// first row of a kv group: candidate key start, key count, page id (or -1), region [LOD_PG_CMAX each], then the opened
// segments: key start [LOD_MAXSEG], prefix sums [LOD_MAXSEG + 1], VRAM cache slot and cached keys [LOD_MAXSEG each], count
#define LOD_PAGE     16
#define LOD_PG_CMAX  8192
#define LOD_MAXSEG   1024
#define LOD_PG_EXTRA (5*LOD_PG_CMAX + 4*LOD_MAXSEG + 16 + LOD_PG_CMAX/32)
#define LOD_PG_ZS    64 // blocks per kv head of the page score kernel
#define LOD_PG_NZ    16 // chunks (and partial slots) of the closed candidates' summaries
// dyn: page key and key variance tables, page and region mean values (row-major), P_max, pages per query, Q8_0 tables
#define LOD_DYN_PK   18
#define LOD_DYN_PVAR 20
#define LOD_DYN_PV   22
#define LOD_DYN_PMAX 26
#define LOD_DYN_PB   27
#define LOD_DYN_PQ8  28

#define LOD_T_NW 4                 // warps per block of the tile kernel, 16 query rows each
#define LOD_T_NT (LOD_T_NW*WARP_SIZE)
#define LOD_T_Q  (16*LOD_T_NW)     // queries per block
#define LOD_T_MIN_Q 16             // smallest ubatch that uses the tile kernel

template <int D> static constexpr __host__ __device__ int lod_tile_kt() { return D <= 128 ? 64 : 32; } // keys per step

// K and V tiles, plus a Q buffer when Q does not stay in registers (D > 128; else Q is staged in the K tile)
template <int D> static constexpr size_t lod_tile_smem() {
    return (size_t) ((D <= 128 ? 0 : LOD_T_Q) + 2*lod_tile_kt<D>()) * (D + 8) * sizeof(half);
}

struct lod_attn_params {
    float   scale;
    float   gamma;
    float   soft;
    float   rgamma;   // gamma of the correction used for routing
    int     route_count;
    int     max_region;
    int     edl;
    int     flags;
    int     n_split;
    int     tiled;    // 1: the tile kernel did the sink + local window into partial slot n_split
    int     gmma;     // 1: group exact keys on tensor cores
    int     R_max;
    int     rw;       // length of the weights part of a dst row: R_max, or 0 with LOD_F_PSUM
    int     D;
    int     n_q;
    int     H;
    int     n_kv_head;
    int64_t meta_ne0;
    int64_t row;      // dst row length
    int64_t off_sel;  // scratch offsets in the row
    int64_t off_part;
    int64_t off_pg;
    int64_t off_ppg;  // prompt pages: scratch of LOD_PPG_S ints per row
    int64_t nbq1, nbq2;
    int64_t nbk1, nbk2;
    int64_t nbv1, nbv2;
};

// value j of one 32-value block of a 4/5-bit type, or of a BF16 row
template <ggml_type T>
static __device__ __forceinline__ float lod_qval(const char * blk, const int j) {
    if constexpr (T == GGML_TYPE_BF16) {
        return __bfloat162float(((const nv_bfloat16 *) blk)[j]);
    } else if constexpr (T == GGML_TYPE_Q4_0) {
        const block_q4_0 * b = (const block_q4_0 *) blk;
        const int q = j < 16 ? (b->qs[j] & 0x0F) : (b->qs[j - 16] >> 4);
        return __half2float(b->d) * (float) (q - 8);
    } else if constexpr (T == GGML_TYPE_Q4_1) {
        const block_q4_1 * b = (const block_q4_1 *) blk;
        const int q = j < 16 ? (b->qs[j] & 0x0F) : (b->qs[j - 16] >> 4);
        const float2 dm = __half22float2(b->dm);
        return dm.x * (float) q + dm.y;
    } else if constexpr (T == GGML_TYPE_Q5_0) {
        const block_q5_0 * b = (const block_q5_0 *) blk;
        uint32_t qh;
        memcpy(&qh, b->qh, sizeof(qh));
        const int lo = j < 16 ? (b->qs[j] & 0x0F) : (b->qs[j - 16] >> 4);
        return __half2float(b->d) * (float) ((lo | (int) (((qh >> j) & 1) << 4)) - 16);
    } else if constexpr (T == GGML_TYPE_Q5_1) {
        const block_q5_1 * b = (const block_q5_1 *) blk;
        uint32_t qh;
        memcpy(&qh, b->qh, sizeof(qh));
        const int lo = j < 16 ? (b->qs[j] & 0x0F) : (b->qs[j - 16] >> 4);
        const float2 dm = __half22float2(b->dm);
        return dm.x * (float) (lo | (((qh >> j) & 1) << 4)) + dm.y;
    } else {
        static_assert(T == GGML_TYPE_IQ4_NL, "unsupported type");
        const block_iq4_nl * b = (const block_iq4_nl *) blk;
        const int q = j < 16 ? (b->qs[j] & 0x0F) : (b->qs[j - 16] >> 4);
        return __half2float(b->d) * (float) kvalues_iq4nl[q];
    }
}

template <ggml_type T>
static constexpr __host__ __device__ int lod_blk_bytes() {
    return T == GGML_TYPE_BF16 ? 64 : T == GGML_TYPE_Q4_0 ? sizeof(block_q4_0) : T == GGML_TYPE_Q4_1 ? sizeof(block_q4_1) :
           T == GGML_TYPE_Q5_0 ? sizeof(block_q5_0) : T == GGML_TYPE_Q5_1 ? sizeof(block_q5_1) : sizeof(block_iq4_nl);
}

template <ggml_type T>
static __device__ __forceinline__ float lod_load(const char * row, const int d) {
    if constexpr (T == GGML_TYPE_F32) {
        return ((const float *) row)[d];
    } else if constexpr (T == GGML_TYPE_F16) {
        return __half2float(((const half *) row)[d]);
    } else if constexpr (T == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + d/QK8_0;
        return __half2float(b->d) * (float) b->qs[d % QK8_0];
    } else {
        return lod_qval<T>(row + d/32*lod_blk_bytes<T>(), d % 32);
    }
}

// values d, d+1 of a row as half2 (d even)
template <ggml_type T>
static __device__ __forceinline__ half2 lod_pair(const char * row, const int d) {
    if constexpr (T == GGML_TYPE_F16) {
        return *(const half2 *) (row + 2*d);
    } else if constexpr (T == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + d/QK8_0;
        const char2 c = *(const char2 *) (b->qs + d % QK8_0);
        return __hmul2(__half2half2(b->d), __floats2half2_rn((float) c.x, (float) c.y));
    } else {
        return __floats2half2_rn(lod_load<T>(row, d), lod_load<T>(row, d + 1));
    }
}

// 32 values starting at 32*blk of a row, as half
template <ggml_type T>
static __device__ __forceinline__ void lod_load32(const char * row, const int blk, half2 * out) {
    if constexpr (T == GGML_TYPE_F32) {
        const float2 * x = (const float2 *) row + 16*blk;
#pragma unroll
        for (int i = 0; i < 16; ++i) { out[i] = __float22half2_rn(x[i]); }
    } else if constexpr (T == GGML_TYPE_F16) {
        const half2 * x = (const half2 *) row + 16*blk;
#pragma unroll
        for (int i = 0; i < 16; ++i) { out[i] = x[i]; }
    } else if constexpr (T == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + blk;
        const half2 d = __half2half2(b->d);
        const char2 * qs = (const char2 *) b->qs;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const char2 c = qs[i];
            out[i] = __hmul2(d, __floats2half2_rn((float) c.x, (float) c.y));
        }
    } else {
        const char * b = row + blk*lod_blk_bytes<T>();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __floats2half2_rn(lod_qval<T>(b, 2*i), lod_qval<T>(b, 2*i + 1));
        }
    }
}

template <int NW>
static __device__ __forceinline__ float lod_block_sum(float x, float * red) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    x = warp_reduce_sum(x);
    __syncthreads();
    if (lane == 0) { red[warp] = x; }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) { s += red[w]; }
    return s;
}

template <int NW>
static __device__ __forceinline__ float lod_block_max(float x, float * red) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    x = warp_reduce_max(x);
    __syncthreads();
    if (lane == 0) { red[warp] = x; }
    __syncthreads();
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w) { m = fmaxf(m, red[w]); }
    return m;
}

// exclusive prefix sum over the block's threads (LOD_NT threads); *total gets the sum
static __device__ __forceinline__ int lod_block_scan(int x, int * tmp, int * total) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    int inc = x;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, inc, off);
        if (lane >= off) { inc += y; }
    }
    __syncthreads();
    if (lane == WARP_SIZE - 1) { tmp[warp] = inc; }
    __syncthreads();
    int base = 0, all = 0;
#pragma unroll
    for (int w = 0; w < LOD_NW; ++w) {
        base += w < warp ? tmp[w] : 0;
        all  += tmp[w];
    }
    *total = all;
    return base + inc - x;
}

// last segment j with pre[j] <= li (pre ascending, n >= 1)
static __device__ __forceinline__ int lod_seg_find(const int * pre, const int n, const int64_t li) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (pre[mid] <= li) { lo = mid; } else { hi = mid - 1; }
    }
    return lo;
}

// cache table of one kv head: first slot, cached members, open count of each region [3*R_max], then with pages
// slot + 1 (0: not cached) and open count of each page [2*P_max]
static __device__ __forceinline__ int64_t lod_ct_stride(const int32_t * dyn, const int R_max) {
    return 3*(int64_t) R_max + 2*(int64_t) dyn[LOD_DYN_PMAX];
}

struct lod_pos_info {
    int64_t pos, coverage;
    int     R;
    bool    dense;
};

static __device__ __forceinline__ lod_pos_info lod_pos(const int32_t * dyn, const lod_attn_params & p, int t) {
    lod_pos_info i;
    i.pos      = (int64_t) dyn[0] + t;
    i.coverage = dyn[1];
    i.R        = dyn[2];
    i.dense    = dyn[3] == 0 || i.pos + 1 <= p.edl || i.R == 0 || (p.flags & LOD_F_OPEN_ALL);
    return i;
}

// float -> uint32 with the same order
static __device__ __forceinline__ uint32_t lod_fkey(const float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// coarse scores and routing of one (token, head) by a block of LOD_NT threads, for a non-dense token:
// the coarse logits go to orow[0, R), sel gets n_open, dense = 0, then the opened regions and their member prefix sums
static __device__ void lod_route_dev(
        const char * __restrict__ q, const float * crow, const float * cvrow,
        const int32_t * __restrict__ meta, const lod_attn_params & p, const int t, const int h, const int R,
        float * orow, int32_t * __restrict__ sel, float * __restrict__ route) {
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int kvh = h / (p.H / p.n_kv_head);

    __shared__ float red[LOD_NW];
    __shared__ int   red_i[LOD_NW];
    __shared__ int   n_open;

    const float   * qrow  = (const float *) (q + (int64_t) t*p.nbq2 + (int64_t) h*p.nbq1);
    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;

    float qr = 1.0f;
    if (p.flags & LOD_F_ROUTE_NORM) {
        float sq = 0.0f;
        for (int d = tid; d < p.D; d += LOD_NT) { sq += qrow[d]*qrow[d]; }
        sq = lod_block_sum<LOD_NW>(sq, red);
        qr = sqrtf(fmaxf(sq / p.D, 1e-12f));
    }
    for (int r = tid; r < R; r += LOD_NT) {
        const int   n    = offs[r + 1] - offs[r];
        const float logn = logf((float) n);
        const float dd   = crow[r] * p.scale;
        float corr = 0.0f;
        if (cvrow && n > 1) {
            float vv = 0.5f * p.scale * p.scale * cvrow[r];
            if (p.soft > 0.0f) {
                vv = vv / (1.0f + vv / p.soft);
            }
            corr = p.gamma * vv;
        }
        orow[r]  = dd + logn + corr; // coarse logit, replaced by the weight in the combine kernel
        const float rcorr = p.gamma != 0.0f ? corr * (p.rgamma / p.gamma) : 0.0f;
        route[r] = (p.flags & LOD_F_RERR) ? orow[r] + logf(corr + 0.5f) : dd / qr + logn + ((p.flags & LOD_F_SROUTE) ? rcorr / qr : 0.0f);
    }
    __shared__ int      hist[256];
    __shared__ int      cand[2*LOD_MAXOPEN];
    __shared__ int      ord[LOD_MAXOPEN];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_need, s_nc;

    const int K = min(p.route_count, R);
    if (tid == 0) { n_open = 0; s_prefix = 0; s_need = K; s_nc = 0; }
    __syncthreads();

    // radix select of the K-th largest route key, 8 bits per pass
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += LOD_NT) { hist[i] = 0; }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t hmask  = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int r = tid; r < R; r += LOD_NT) {
            const uint32_t key = lod_fkey(route[r]);
            if ((key & hmask) == prefix) { atomicAdd(&hist[(key >> shift) & 0xff], 1); }
        }
        __syncthreads();
        if (warp == 0) {
            const int need = s_need;
            int c[256/WARP_SIZE], sum = 0;
#pragma unroll
            for (int j = 0; j < 256/WARP_SIZE; ++j) { c[j] = hist[255 - (256/WARP_SIZE)*lane - j]; sum += c[j]; }
            int inc = sum;
#pragma unroll
            for (int off = 1; off < WARP_SIZE; off <<= 1) {
                const int o = __shfl_up_sync(0xffffffff, inc, off);
                if (lane >= off) { inc += o; }
            }
            int acc = inc - sum;
            if (acc < need && inc >= need) {
                int j = 0;
                while (acc + c[j] < need) { acc += c[j]; ++j; }
                s_need   = need - acc;
                s_prefix = prefix | ((uint32_t) (255 - (256/WARP_SIZE)*lane - j) << shift);
            }
        }
        __syncthreads();
    }

    // candidates >= the K-th key, ranked by (route desc, index asc)
    const uint32_t thr = s_prefix;
    for (int r = tid; r < R; r += LOD_NT) {
        if (lod_fkey(route[r]) >= thr) {
            const int i = atomicAdd(&s_nc, 1);
            if (i < 2*LOD_MAXOPEN) { cand[i] = r; }
        }
    }
    __syncthreads();
    const int nc = s_nc;
    if (nc <= 2*LOD_MAXOPEN) {
        for (int i = tid; i < nc; i += LOD_NT) {
            const int      r  = cand[i];
            const uint32_t kr = lod_fkey(route[r]);
            int rank = 0;
            for (int j = 0; j < nc; ++j) {
                const int      o  = cand[j];
                const uint32_t ko = lod_fkey(route[o]);
                rank += ko > kr || (ko == kr && o < r);
            }
            if (rank < K) { ord[rank] = r; }
        }
        __syncthreads();
        // keep the ranked regions that are not too large, in rank order: warp 0, 32 at a time
        if (warp == 0) {
            int base = 0;
            for (int j0 = 0; j0 < K; j0 += WARP_SIZE) {
                const int j = j0 + lane;
                const int r = j < K ? ord[j] : 0;
                const bool ok = j < K && offs[r + 1] - offs[r] <= p.max_region;
                const uint32_t bal = __ballot_sync(0xffffffff, ok);
                if (ok) { sel[4 + base + __popc(bal & ((1u << lane) - 1))] = r; }
                base += __popc(bal);
            }
            if (lane == 0) { n_open = base; }
        }
        __syncthreads();
    } else {
        // many ties: one argmax pass per region
        for (int i = 0; i < K; ++i) {
            float best = -INFINITY;
            int   arg  = -1;
            for (int r = tid; r < R; r += LOD_NT) {
                if (route[r] > best) { best = route[r]; arg = r; }
            }
#pragma unroll
            for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffff, best, off);
                const int   oa = __shfl_xor_sync(0xffffffff, arg,  off);
                if (ob > best || (ob == best && oa >= 0 && (arg < 0 || oa < arg))) { best = ob; arg = oa; }
            }
            if (lane == 0) { red[warp] = best; red_i[warp] = arg; }
            __syncthreads();
            if (tid == 0) {
                float bb = red[0];
                int   ba = red_i[0];
                for (int w = 1; w < LOD_NW; ++w) {
                    if (red[w] > bb || (red[w] == bb && red_i[w] >= 0 && (ba < 0 || red_i[w] < ba))) { bb = red[w]; ba = red_i[w]; }
                }
                if (ba >= 0) {
                    route[ba] = -INFINITY;
                    if (offs[ba + 1] - offs[ba] <= p.max_region) {
                        sel[4 + n_open] = ba;
                        n_open++;
                    }
                }
            }
            __syncthreads();
        }
    }
    // member prefix sums of the opened regions (the union kernel writes its own)
    __shared__ int tmp[LOD_NW];
    const int no = n_open;
    int32_t * pre = sel + 4 + LOD_MAXSEL;
    if (!(p.flags & LOD_F_UNION)) {
        const int sz = tid < no ? offs[sel[4 + tid] + 1] - offs[sel[4 + tid]] : 0;
        int tot;
        const int pf = lod_block_scan(sz, tmp, &tot);
        if (tid < no) { pre[tid] = pf; }
        if (tid == 0) { pre[no] = tot; }
    }
    if (tid == 0) {
        sel[0] = no;
        sel[1] = 0;
    }
    __syncthreads();
}

// coarse scores and routing: one block per (token, head)
static __global__ void __launch_bounds__(LOD_NT) lod_route_kernel(
        const char * __restrict__ q, const float * __restrict__ c, const float * __restrict__ cv,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, h = blockIdx.y;
    const lod_pos_info pi = lod_pos(dyn, p, t);

    float   * orow = dst + ((int64_t) h*p.n_q + t)*p.row;
    int32_t * sel  = (int32_t *) (orow + p.off_sel);
    if (pi.dense) {
        if (threadIdx.x == 0) { sel[0] = 0; sel[1] = 1; }
        return;
    }
    extern __shared__ float route[]; // [R_max]
    // with LOD_F_SCORES the scores kernel put c in orow[0, R) and cv in the partial slots
    const bool sc = p.flags & LOD_F_SCORES;
    const float * crow  = sc ? orow : c + ((int64_t) h*p.n_q + t)*p.R_max;
    const float * cvrow = sc ? (cv ? orow + p.off_part : nullptr) : (cv ? cv + ((int64_t) h*p.n_q + t)*p.R_max : nullptr);
    lod_route_dev(q, crow, cvrow, meta, p, t, h, pi.R, orow, sel, route);
}

// union of the routed regions of the query heads of one kv group, in region order, written to every head's sel:
// grid (n_q, n_kv_head), dynamic shared memory: a bitmap of R_max bits
static __global__ void __launch_bounds__(LOD_NT) lod_union_kernel(
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    if (pi.dense) {
        return;
    }
    const int G = p.H / p.n_kv_head;
    const int W = (pi.R + 31) / 32;
    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;

    extern __shared__ uint32_t bits[];
    __shared__ int u_ids[LOD_MAXSEL];
    __shared__ int u_pre[LOD_MAXSEL + 1];
    __shared__ int n_u;

    for (int w = tid; w < W; w += LOD_NT) { bits[w] = 0; }
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        const int32_t * sel = (const int32_t *) (dst + ((int64_t) (kvh*G + g)*p.n_q + t)*p.row + p.off_sel);
        for (int j = tid; j < sel[0]; j += LOD_NT) {
            const int r = sel[4 + j];
            atomicOr(&bits[r / 32], 1u << (r % 32));
        }
    }
    __syncthreads();
    // compact the bitmap in region order: every thread takes a contiguous chunk of words
    __shared__ int tmp[LOD_NW];
    const int per = (W + LOD_NT - 1) / LOD_NT;
    const int w0 = min(W, tid*per), w1 = min(W, w0 + per);
    int cnt = 0;
    for (int w = w0; w < w1; ++w) { cnt += __popc(bits[w]); }
    int n_all;
    int o = lod_block_scan(cnt, tmp, &n_all);
    for (int w = w0; w < w1; ++w) {
        uint32_t b = bits[w];
        while (b) {
            u_ids[o++] = 32*w + __ffs(b) - 1;
            b &= b - 1;
        }
    }
    __syncthreads();
    // member prefix sums, two regions per thread (n_all <= LOD_MAXSEL = 2*LOD_NT)
    const int ja = 2*tid, jb = 2*tid + 1;
    const int sa = ja < n_all ? offs[u_ids[ja] + 1] - offs[u_ids[ja]] : 0;
    const int sb = jb < n_all ? offs[u_ids[jb] + 1] - offs[u_ids[jb]] : 0;
    int tot;
    const int pa = lod_block_scan(sa + sb, tmp, &tot);
    if (ja < n_all) { u_pre[ja] = pa; }
    if (jb < n_all) { u_pre[jb] = pa + sa; }
    if (tid == 0) {
        u_pre[n_all] = tot;
        n_u = n_all;
    }
    __syncthreads();
    unsigned long long ctp;
    memcpy(&ctp, dyn + 10, sizeof(ctp));
    // the VRAM cache follows decode: prompt queries are not counted
    if (ctp && p.n_q == 1) {
        int32_t * hits = (int32_t *) ctp + kvh*lod_ct_stride(dyn, p.R_max) + 2*p.R_max;
        for (int j = tid; j < n_u; j += LOD_NT) {
            atomicAdd(&hits[u_ids[j]], 1);
        }
    }
    for (int g = 0; g < G; ++g) {
        int32_t * sel = (int32_t *) (dst + ((int64_t) (kvh*G + g)*p.n_q + t)*p.row + p.off_sel);
        for (int j = tid; j < n_u; j += LOD_NT) {
            sel[4 + j] = u_ids[j];
        }
        for (int j = tid; j <= n_u; j += LOD_NT) {
            sel[4 + LOD_MAXSEL + j] = u_pre[j];
        }
        if (tid == 0) {
            sel[0] = n_u;
        }
    }
}

// exact keys: grid (n_q, H, n_split), each block takes a slice of the query's flattened key list
// [sink, local window | opened regions' members], or of 0..pos when dense
template <int D, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(LOD_X_NT) lod_exact_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const char * __restrict__ k_old, const char * __restrict__ v_old,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    constexpr int DL = D / WARP_SIZE;
    const int t = blockIdx.x, h = blockIdx.y, split = blockIdx.z, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int kvh = h / (p.H / p.n_kv_head);
    const lod_pos_info pi = lod_pos(dyn, p, t);

    float         * orow = dst + ((int64_t) h*p.n_q + t)*p.row;
    const int32_t * sel  = (const int32_t *) (orow + p.off_sel);
    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * mem  = offs + p.R_max + 1;

    __shared__ float q_s[D];
    __shared__ int   s_ids[LOD_MAXSEL];
    __shared__ int   s_pre[LOD_MAXSEL + 1];
    __shared__ float w_m[LOD_X_NW], w_s[LOD_X_NW];
    __shared__ float w_acc[LOD_X_NW][D];

    const float * qrow = (const float *) (q + (int64_t) t*p.nbq2 + (int64_t) h*p.nbq1);
    for (int d = tid; d < D; d += LOD_X_NT) {
        q_s[d] = qrow[d];
    }
    const int n_open = pi.dense ? 0 : sel[0];
    for (int j = tid; j < n_open; j += LOD_X_NT) {
        s_ids[j] = offs[sel[4 + j]];   // first member index of the region
    }
    for (int j = tid; j <= n_open; j += LOD_X_NT) {
        s_pre[j] = sel[4 + LOD_MAXSEL + j];
    }
    __syncthreads();

    const int64_t n_loc = pi.dense ? pi.pos + 1 : 1 + pi.pos - pi.coverage;
    const int64_t total = n_loc + (n_open > 0 ? s_pre[n_open] : 0);
    const int64_t b = total * split / p.n_split;
    const int64_t e = total * (split + 1) / p.n_split;

    const char * kbase = k + (int64_t) kvh*p.nbk1;
    const char * vbase = v + (int64_t) kvh*p.nbv1;
    // opened members: from the host archive if there is one (zero-copy), else from the cache
    unsigned long long ak, av;
    memcpy(&ak, dyn + 4, sizeof(ak));
    memcpy(&av, dyn + 6, sizeof(av));
    const int64_t W      = dyn[8];
    const char * kmem = ak ? (const char *) ak + (int64_t) kvh*p.nbk1 : (W > 0 ? k_old + (int64_t) kvh*p.nbk1 : kbase);
    const char * vmem = av ? (const char *) av + (int64_t) kvh*p.nbv1 : (W > 0 ? v_old + (int64_t) kvh*p.nbv1 : vbase);
    const int64_t ring_lo = (int64_t) dyn[0] + p.n_q - W; // the ring holds positions >= ring_lo

    float m = -INFINITY, s = 0.0f;
    float acc[DL];
#pragma unroll
    for (int j = 0; j < DL; ++j) { acc[j] = 0.0f; }

    int cur = 0; // segment cursor of this warp (indices only increase)
    for (int64_t base = b + (int64_t) warp*LOD_ILP; base < e; base += (int64_t) LOD_X_NW*LOD_ILP) {
        int64_t ps[LOD_ILP];
        bool    arch[LOD_ILP];
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            const int64_t i = base + j;
            arch[j] = false;
            if (i >= e) {
                ps[j] = -1;
            } else if (i < n_loc) {
                ps[j] = pi.dense ? i : (i == 0 ? 0 : pi.coverage + i);
            } else {
                const int64_t li = i - n_loc;
                while (cur + 1 < n_open && li >= s_pre[cur + 1]) { cur++; }
                ps[j] = mem[s_ids[cur] + (li - s_pre[cur])];
                arch[j] = true;
            }
        }
        float kr[LOD_ILP][DL], vr[LOD_ILP][DL];
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            const int64_t pj = ps[j] < 0 ? (W > 0 ? ring_lo + W - 1 : 0) : ps[j];
            const char * krow;
            const char * vrow;
            if (W > 0) {
                const bool in_ring = pj >= ring_lo;
                krow = in_ring ? kbase + (pj % W)*p.nbk2 : kmem + pj*p.nbk2;
                vrow = in_ring ? vbase + (pj % W)*p.nbv2 : vmem + pj*p.nbv2;
            } else {
                krow = (arch[j] ? kmem : kbase) + pj*p.nbk2;
                vrow = (arch[j] ? vmem : vbase) + pj*p.nbv2;
            }
#pragma unroll
            for (int x = 0; x < DL; ++x) {
                kr[j][x] = lod_load<TK>(krow, lane + WARP_SIZE*x);
                vr[j][x] = lod_load<TV>(vrow, lane + WARP_SIZE*x);
            }
        }
        float lg[LOD_ILP];
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            float part = 0.0f;
#pragma unroll
            for (int x = 0; x < DL; ++x) {
                part += q_s[lane + WARP_SIZE*x] * kr[j][x];
            }
            lg[j] = part;
        }
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < LOD_ILP; ++j) {
                lg[j] += __shfl_xor_sync(0xffffffff, lg[j], off);
            }
        }
        float mx = m;
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            lg[j] = ps[j] < 0 ? -INFINITY : lg[j] * p.scale;
            mx = fmaxf(mx, lg[j]);
        }
        if (mx > m) {
            const float cf = expf(m - mx);
            s *= cf;
#pragma unroll
            for (int x = 0; x < DL; ++x) { acc[x] *= cf; }
            m = mx;
        }
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            const float w = ps[j] < 0 ? 0.0f : expf(lg[j] - m);
            s += w;
#pragma unroll
            for (int x = 0; x < DL; ++x) { acc[x] += w * vr[j][x]; }
        }
    }

    if (lane == 0) { w_m[warp] = m; w_s[warp] = s; }
#pragma unroll
    for (int x = 0; x < DL; ++x) { w_acc[warp][lane + WARP_SIZE*x] = acc[x]; }
    __syncthreads();

    float me = -INFINITY;
#pragma unroll
    for (int w = 0; w < LOD_X_NW; ++w) { me = fmaxf(me, w_m[w]); }
    float f[LOD_X_NW], se = 0.0f;
#pragma unroll
    for (int w = 0; w < LOD_X_NW; ++w) {
        f[w] = w_s[w] > 0.0f ? expf(w_m[w] - me) : 0.0f;
        se += w_s[w] * f[w];
    }
    float * part = orow + p.off_part + (int64_t) split*(D + 2);
    for (int d = tid; d < D; d += LOD_X_NT) {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < LOD_X_NW; ++w) { a += w_acc[w][d] * f[w]; }
        part[2 + d] = a;
    }
    if (tid == 0) {
        part[0] = se > 0.0f ? me : -INFINITY;
        part[1] = se;
    }
}

// exact keys of a kv group (group_union decode): grid (n_q, n_kv_head, n_split), every key of the group's
// flattened list [sink, local window | union members] is read once and scored for all query heads of the group
#define LOD_GMAX 8 // max query heads per kv head
#define LOD_GCH 64 // min keys per split
#define LOD_GILP 4 // keys per warp in flight
template <int D, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(LOD_X_NT) lod_gexact_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const char * __restrict__ k_old, const char * __restrict__ v_old,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    constexpr int DL = D / WARP_SIZE;
    const int t = blockIdx.x, kvh = blockIdx.y, split = blockIdx.z, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);

    float         * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const int32_t * sel   = (const int32_t *) (orow0 + p.off_sel);
    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * mem   = offs + p.R_max + 1;

    // fixed-size chunks of the group's keys: the splits past the end only mark their partials empty
    // pages: the exact list is the page kernel's segments
    const bool      pg   = p.flags & LOD_F_PAGES;
    const int32_t * g_st = (const int32_t *) (orow0 + p.off_pg) + 5*LOD_PG_CMAX;
    const int32_t * g_pre = g_st + LOD_MAXSEG;
    const int32_t * g_cs  = g_pre + LOD_MAXSEG + 1;
    const int32_t * g_cn  = g_cs + LOD_MAXSEG;
    const int     n_open = pi.dense ? 0 : (pg ? g_cn[LOD_MAXSEG] : sel[0]);
    const int64_t n_loc  = pi.dense ? pi.pos + 1 : 1 + pi.pos - pi.coverage;
    const int64_t total  = n_loc + (n_open > 0 ? (pg ? g_pre[n_open] : sel[4 + LOD_MAXSEL + n_open]) : 0);
    const int64_t ch     = max((int64_t) LOD_GCH, (total + p.n_split - 1) / p.n_split);
    const int64_t b      = split*ch;
    const int64_t e      = min(total, b + ch);
    if (b >= total) {
        if (tid < G) {
            float * part = orow0 + (int64_t) tid*p.n_q*p.row + p.off_part + (int64_t) split*(D + 2);
            part[0] = -INFINITY;
            part[1] = 0.0f;
        }
        return;
    }

    __shared__ float q_s[LOD_GMAX][D];
    __shared__ int   s_ids[LOD_MAXSEG];
    __shared__ int   s_pre[LOD_MAXSEG + 1];
    __shared__ int   s_cs[LOD_MAXSEG], s_cn[LOD_MAXSEG]; // VRAM cache: first slot and cached members of each region
    __shared__ float w_m[LOD_X_NW][LOD_GMAX], w_s[LOD_X_NW][LOD_GMAX];
    __shared__ float w_acc[LOD_X_NW][D];

    unsigned long long otp;
    memcpy(&otp, dyn + 30, sizeof(otp));
    int32_t * otr = (int32_t *) otp; // open trace: exact reads per (key position, kv head)
    unsigned long long ctp, arp;
    memcpy(&ctp, dyn + 10, sizeof(ctp));
    memcpy(&arp, dyn + 12, sizeof(arp));
    const int32_t * ctab = ctp ? (const int32_t *) ctp + kvh*lod_ct_stride(dyn, p.R_max) : nullptr;
    const int64_t slot_b = dyn[15];
    const char * arena = arp ? (const char *) arp + (int64_t) kvh*dyn[14]*slot_b : nullptr;

    for (int i = tid; i < G*D; i += LOD_X_NT) {
        const int g = i / D, d = i % D;
        q_s[g][d] = ((const float *) (q + (int64_t) t*p.nbq2 + (int64_t) (kvh*G + g)*p.nbq1))[d];
    }
    for (int j = tid; j < n_open; j += LOD_X_NT) {
        if (pg) {
            s_ids[j] = g_st[j];
            s_cs[j]  = g_cs[j];
            s_cn[j]  = g_cn[j];
        } else {
            const int r = sel[4 + j];
            s_ids[j] = offs[r];
            s_cs[j]  = ctab ? ctab[r] : 0;
            s_cn[j]  = ctab ? ctab[p.R_max + r] : 0;
        }
    }
    for (int j = tid; j <= n_open; j += LOD_X_NT) {
        s_pre[j] = pg ? g_pre[j] : sel[4 + LOD_MAXSEL + j];
    }
    __syncthreads();


    const char * kbase = k + (int64_t) kvh*p.nbk1;
    const char * vbase = v + (int64_t) kvh*p.nbv1;
    unsigned long long ak, av;
    memcpy(&ak, dyn + 4, sizeof(ak));
    memcpy(&av, dyn + 6, sizeof(av));
    const int64_t W      = dyn[8];
    const char * kmem = ak ? (const char *) ak + (int64_t) kvh*p.nbk1 : (W > 0 ? k_old + (int64_t) kvh*p.nbk1 : kbase);
    const char * vmem = av ? (const char *) av + (int64_t) kvh*p.nbv1 : (W > 0 ? v_old + (int64_t) kvh*p.nbv1 : vbase);
    const int64_t ring_lo = (int64_t) dyn[0] + p.n_q - W;

    float m[LOD_GMAX], s[LOD_GMAX], acc[LOD_GMAX][DL];
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) {
        m[g] = -INFINITY; s[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < DL; ++j) { acc[g][j] = 0.0f; }
    }

    int cur = n_open > 0 ? lod_seg_find(s_pre, n_open, b + (int64_t) warp*LOD_GILP - n_loc) : 0;
    for (int64_t base = b + (int64_t) warp*LOD_GILP; base < e; base += (int64_t) LOD_X_NW*LOD_GILP) {
        int64_t ps[LOD_GILP];
        bool    arch[LOD_GILP];
        int     slot[LOD_GILP];
#pragma unroll
        for (int j = 0; j < LOD_GILP; ++j) {
            const int64_t i = base + j;
            arch[j] = false;
            slot[j] = -1;
            if (i >= e) {
                ps[j] = -1;
            } else if (i < n_loc) {
                ps[j] = pi.dense ? i : (i == 0 ? 0 : pi.coverage + i);
            } else {
                const int64_t li = i - n_loc;
                while (cur + 1 < n_open && li >= s_pre[cur + 1]) { cur++; }
                const int jr = (int) (li - s_pre[cur]);
                ps[j] = mem[s_ids[cur] + jr];
                arch[j] = true;
                if (jr < s_cn[cur]) {
                    slot[j] = s_cs[cur] + jr;
                }
            }
        }
        if (otr && lane == 0) {
#pragma unroll
            for (int j = 0; j < LOD_GILP; ++j) {
                if (arch[j]) { atomicAdd(otr + ps[j]*p.n_kv_head + kvh, 1); }
            }
        }
        float kr[LOD_GILP][DL], vr[LOD_GILP][DL];
#pragma unroll
        for (int j = 0; j < LOD_GILP; ++j) {
            const int64_t pj = ps[j] < 0 ? (W > 0 ? ring_lo + W - 1 : 0) : ps[j];
            const char * krow;
            const char * vrow;
            if (slot[j] >= 0) {
                krow = arena + (int64_t) slot[j]*slot_b;
                vrow = krow + p.nbk1;
            } else if (W > 0) {
                const bool in_ring = pj >= ring_lo;
                krow = in_ring ? kbase + (pj % W)*p.nbk2 : kmem + pj*p.nbk2;
                vrow = in_ring ? vbase + (pj % W)*p.nbv2 : vmem + pj*p.nbv2;
            } else {
                krow = (arch[j] ? kmem : kbase) + pj*p.nbk2;
                vrow = (arch[j] ? vmem : vbase) + pj*p.nbv2;
            }
#pragma unroll
            for (int x = 0; x < DL; ++x) {
                kr[j][x] = lod_load<TK>(krow, lane + WARP_SIZE*x);
                vr[j][x] = lod_load<TV>(vrow, lane + WARP_SIZE*x);
            }
        }
#pragma unroll
        for (int g = 0; g < LOD_GMAX; ++g) {
            if (g >= G) {
                break;
            }
            float lg[LOD_GILP];
#pragma unroll
            for (int j = 0; j < LOD_GILP; ++j) {
                float part = 0.0f;
#pragma unroll
                for (int x = 0; x < DL; ++x) {
                    part += q_s[g][lane + WARP_SIZE*x] * kr[j][x];
                }
                lg[j] = part;
            }
#pragma unroll
            for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
#pragma unroll
                for (int j = 0; j < LOD_GILP; ++j) {
                    lg[j] += __shfl_xor_sync(0xffffffff, lg[j], off);
                }
            }
            float mx = m[g];
#pragma unroll
            for (int j = 0; j < LOD_GILP; ++j) {
                lg[j] = ps[j] < 0 ? -INFINITY : lg[j] * p.scale;
                mx = fmaxf(mx, lg[j]);
            }
            if (mx > m[g]) {
                const float cf = expf(m[g] - mx);
                s[g] *= cf;
#pragma unroll
                for (int x = 0; x < DL; ++x) { acc[g][x] *= cf; }
                m[g] = mx;
            }
#pragma unroll
            for (int j = 0; j < LOD_GILP; ++j) {
                const float w = ps[j] < 0 ? 0.0f : expf(lg[j] - m[g]);
                s[g] += w;
#pragma unroll
                for (int x = 0; x < DL; ++x) { acc[g][x] += w * vr[j][x]; }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < LOD_GMAX; ++g) { w_m[warp][g] = m[g]; w_s[warp][g] = s[g]; }
    }
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) {
        if (g >= G) {
            break;
        }
#pragma unroll
        for (int x = 0; x < DL; ++x) { w_acc[warp][lane + WARP_SIZE*x] = acc[g][x]; }
        __syncthreads();
        float me = -INFINITY;
#pragma unroll
        for (int w = 0; w < LOD_X_NW; ++w) { me = fmaxf(me, w_m[w][g]); }
        float f[LOD_X_NW], se = 0.0f;
#pragma unroll
        for (int w = 0; w < LOD_X_NW; ++w) {
            f[w] = w_s[w][g] > 0.0f ? expf(w_m[w][g] - me) : 0.0f;
            se += w_s[w][g] * f[w];
        }
        float * part = orow0 + (int64_t) g*p.n_q*p.row + p.off_part + (int64_t) split*(D + 2);
        for (int d = tid; d < D; d += LOD_X_NT) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < LOD_X_NW; ++w) { a += w_acc[w][d] * f[w]; }
            part[2 + d] = a;
        }
        if (tid == 0) {
            part[0] = se > 0.0f ? me : -INFINITY;
            part[1] = se;
        }
        __syncthreads();
    }
}

#ifdef LOD_MMA
static __device__ __forceinline__ void lod_mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

template <bool trans>
static __device__ __forceinline__ void lod_ldsm_x4(uint32_t (&r)[4], const half * ptr) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(ptr);
    if constexpr (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    }
#else
    GGML_UNUSED_VARS(r, ptr);
    NO_DEVICE_CODE;
#endif
}
#endif // LOD_MMA

// lod_gexact_kernel on tensor cores: every warp takes 16 keys at a time, the rows are the query heads of the group
// (rows >= G are zero); the raw K and V rows of the 16 keys are copied to the warp's own shared memory,
// the mma fragments are converted from there
#define LOD_GM_KT 16
template <ggml_type T, int D>
static constexpr __host__ __device__ int lod_row_bytes() {
    return T == GGML_TYPE_Q8_0 ? D/32*34 : T == GGML_TYPE_F16 ? 2*D : T == GGML_TYPE_F32 ? 4*D : D/32*lod_blk_bytes<T>();
}
template <int D, ggml_type TK, ggml_type TV>
static constexpr size_t lod_gmma_smem() {
    constexpr size_t stage = (size_t) LOD_X_NW*LOD_GM_KT*(lod_row_bytes<TK, D>() + lod_row_bytes<TV, D>());
    constexpr size_t qs    = (size_t) 16*(D + 8)*sizeof(half);
    constexpr size_t wacc  = (size_t) LOD_X_NW*LOD_GMAX*D*sizeof(float);
    return stage > qs ? (stage > wacc ? stage : wacc) : (qs > wacc ? qs : wacc);
}

template <int D, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(LOD_X_NT) lod_gexact_mma_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const char * __restrict__ k_old, const char * __restrict__ v_old,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int KT = LOD_GM_KT, LQ = D + 8;
    constexpr int RK = lod_row_bytes<TK, D>(), RV = lod_row_bytes<TV, D>();
    constexpr int WK = RK/8, WV = RV/8, NW8 = KT*(WK + WV), NIT = (NW8 + WARP_SIZE - 1)/WARP_SIZE;
    const int t = blockIdx.x, kvh = blockIdx.y, split = blockIdx.z, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int gr = lane / 4, c = lane % 4;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);

    float         * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const int32_t * sel   = (const int32_t *) (orow0 + p.off_sel);
    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * mem   = offs + p.R_max + 1;

    // pages: the exact list is the page kernel's segments
    const bool      pg   = p.flags & LOD_F_PAGES;
    const int32_t * g_st = (const int32_t *) (orow0 + p.off_pg) + 5*LOD_PG_CMAX;
    const int32_t * g_pre = g_st + LOD_MAXSEG;
    const int32_t * g_cs  = g_pre + LOD_MAXSEG + 1;
    const int32_t * g_cn  = g_cs + LOD_MAXSEG;
    const int     n_open = pi.dense ? 0 : (pg ? g_cn[LOD_MAXSEG] : sel[0]);
    const int64_t n_loc  = pi.dense ? pi.pos + 1 : 1 + pi.pos - pi.coverage;
    const int64_t total  = n_loc + (n_open > 0 ? (pg ? g_pre[n_open] : sel[4 + LOD_MAXSEL + n_open]) : 0);
    const int64_t ch     = max((int64_t) LOD_GCH, (total + p.n_split - 1) / p.n_split);
    const int64_t b      = split*ch;
    const int64_t e      = min(total, b + ch);
    if (b >= total) {
        if (tid < G) {
            float * part = orow0 + (int64_t) tid*p.n_q*p.row + p.off_part + (int64_t) split*(D + 2);
            part[0] = -INFINITY;
            part[1] = 0.0f;
        }
        return;
    }

    extern __shared__ __align__(16) char lod_gmma_buf[];
    char  * Kr    = lod_gmma_buf + warp*KT*(RK + RV);
    char  * Vr    = Kr + KT*RK;
    half  * Qs    = (half *) lod_gmma_buf;  // before the main loop
    float * w_acc = (float *) lod_gmma_buf; // after the main loop: [LOD_X_NW][LOD_GMAX][D]
    __shared__ int   s_ids[LOD_MAXSEG];
    __shared__ int   s_pre[LOD_MAXSEG + 1];
    __shared__ int   s_cs[LOD_MAXSEG], s_cn[LOD_MAXSEG];
    __shared__ float w_m[LOD_X_NW][LOD_GMAX], w_s[LOD_X_NW][LOD_GMAX];
    __shared__ const char * s_kp[LOD_X_NW][KT];
    __shared__ const char * s_vp[LOD_X_NW][KT];

    unsigned long long otp;
    memcpy(&otp, dyn + 30, sizeof(otp));
    int32_t * otr = (int32_t *) otp; // open trace: exact reads per (key position, kv head)
    unsigned long long ctp, arp;
    memcpy(&ctp, dyn + 10, sizeof(ctp));
    memcpy(&arp, dyn + 12, sizeof(arp));
    const int32_t * ctab = ctp ? (const int32_t *) ctp + kvh*lod_ct_stride(dyn, p.R_max) : nullptr;
    const int64_t slot_b = dyn[15];
    const char * arena = arp ? (const char *) arp + (int64_t) kvh*dyn[14]*slot_b : nullptr;

    for (int i = tid; i < 16*D; i += LOD_X_NT) {
        const int g = i / D, d = i % D;
        const float x = g < G ? ((const float *) (q + (int64_t) t*p.nbq2 + (int64_t) (kvh*G + g)*p.nbq1))[d] * p.scale : 0.0f;
        Qs[g*LQ + d] = __float2half(x);
    }
    for (int j = tid; j < n_open; j += LOD_X_NT) {
        if (pg) {
            s_ids[j] = g_st[j];
            s_cs[j]  = g_cs[j];
            s_cn[j]  = g_cn[j];
        } else {
            const int r = sel[4 + j];
            s_ids[j] = offs[r];
            s_cs[j]  = ctab ? ctab[r] : 0;
            s_cn[j]  = ctab ? ctab[p.R_max + r] : 0;
        }
    }
    for (int j = tid; j <= n_open; j += LOD_X_NT) {
        s_pre[j] = pg ? g_pre[j] : sel[4 + LOD_MAXSEL + j];
    }
    __syncthreads();
    uint32_t qa[D/16][4];
#pragma unroll
    for (int kk = 0; kk < D/16; ++kk) {
        lod_ldsm_x4<false>(qa[kk], Qs + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
    }
    __syncthreads(); // the staging overwrites Qs

    const char * kbase = k + (int64_t) kvh*p.nbk1;
    const char * vbase = v + (int64_t) kvh*p.nbv1;
    unsigned long long ak, av;
    memcpy(&ak, dyn + 4, sizeof(ak));
    memcpy(&av, dyn + 6, sizeof(av));
    const int64_t W = dyn[8];
    const char * kmem = ak ? (const char *) ak + (int64_t) kvh*p.nbk1 : (W > 0 ? k_old + (int64_t) kvh*p.nbk1 : kbase);
    const char * vmem = av ? (const char *) av + (int64_t) kvh*p.nbv1 : (W > 0 ? v_old + (int64_t) kvh*p.nbv1 : vbase);
    const int64_t ring_lo = (int64_t) dyn[0] + p.n_q - W;

    float o[D/8][2];
#pragma unroll
    for (int j = 0; j < D/8; ++j) { o[j][0] = o[j][1] = 0.0f; }
    float m = -INFINITY, l = 0.0f; // row gr

    int cur = n_open > 0 ? lod_seg_find(s_pre, n_open, b + (int64_t) warp*KT - n_loc) : 0;
    for (int64_t base = b + (int64_t) warp*KT; base < e; base += (int64_t) LOD_X_NW*KT) {
        // row addresses of the 16 keys: lane j < 16 takes key base + j
        if (lane < KT) {
            const int64_t i = base + lane;
            const char * krow = nullptr;
            const char * vrow = nullptr;
            if (i < e) {
                int64_t pj;
                int sl = -1;
                bool arch = false;
                if (i < n_loc) {
                    pj = pi.dense ? i : (i == 0 ? 0 : pi.coverage + i);
                } else {
                    const int64_t li = i - n_loc;
                    while (cur + 1 < n_open && li >= s_pre[cur + 1]) { cur++; }
                    const int jr = (int) (li - s_pre[cur]);
                    pj = mem[s_ids[cur] + jr];
                    arch = true;
                    if (jr < s_cn[cur]) { sl = s_cs[cur] + jr; }
                    if (otr) { atomicAdd(otr + pj*p.n_kv_head + kvh, 1); }
                }
                if (sl >= 0) {
                    krow = arena + (int64_t) sl*slot_b;
                    vrow = krow + p.nbk1;
                } else if (W > 0) {
                    const bool in_ring = pj >= ring_lo;
                    krow = in_ring ? kbase + (pj % W)*p.nbk2 : kmem + pj*p.nbk2;
                    vrow = in_ring ? vbase + (pj % W)*p.nbv2 : vmem + pj*p.nbv2;
                } else {
                    krow = (arch ? kmem : kbase) + pj*p.nbk2;
                    vrow = (arch ? vmem : vbase) + pj*p.nbv2;
                }
            }
            s_kp[warp][lane] = krow;
            s_vp[warp][lane] = vrow;
        }
        __syncwarp();
        // copy the raw rows, 8 bytes per lane and step; the keys past the end get zero rows
        {
            uint2 val[NIT];
#pragma unroll
            for (int it = 0; it < NIT; ++it) {
                const int f = it*WARP_SIZE + lane;
                val[it] = make_uint2(0u, 0u);
                if (f < NW8) {
                    const bool isv = f >= KT*WK;
                    const int  ff  = isv ? f - KT*WK : f;
                    const int  row = isv ? ff / WV : ff / WK;
                    const int  w   = isv ? ff % WV : ff % WK;
                    const char * src = isv ? s_vp[warp][row] : s_kp[warp][row];
                    if (src) { val[it] = ((const uint2 *) src)[w]; }
                }
            }
#pragma unroll
            for (int it = 0; it < NIT; ++it) {
                const int f = it*WARP_SIZE + lane;
                if (f < NW8) { ((uint2 *) Kr)[f] = val[it]; } // Vr follows Kr
            }
        }
        __syncwarp();

        // S = Q K^T: rows = heads, 16 keys in two n-tiles; B regs: (dim 2c, key gr), (dim 2c+8, key gr)
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < D/16; ++kk) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const char * row = Kr + (nt*8 + gr)*RK;
                const int d0 = kk*16 + 2*c;
                const half2 b0 = lod_pair<TK>(row, d0);
                const half2 b1 = lod_pair<TK>(row, d0 + 8);
                lod_mma(sc[nt], qa[kk], *(const uint32_t *) &b0, *(const uint32_t *) &b1);
            }
        }

        // online softmax of row gr (elements 0, 1; rows gr+8 are padding)
        float x = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                const bool ok = base + j*8 + 2*c + e2 < e;
                sc[j][e2] = ok ? sc[j][e2] : -INFINITY;
                x = fmaxf(x, sc[j][e2]);
            }
        }
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
        const float nm = fmaxf(m, x);
        const float f  = nm == -INFINITY ? 1.0f : expf(m - nm);
        m = nm;
        l *= f;
#pragma unroll
        for (int j = 0; j < D/8; ++j) { o[j][0] *= f; o[j][1] *= f; }

        uint32_t pf[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float p0 = sc[j][0] == -INFINITY ? 0.0f : expf(sc[j][0] - m);
            const float p1 = sc[j][1] == -INFINITY ? 0.0f : expf(sc[j][1] - m);
            l += p0 + p1;
            const half2 h01 = __floats2half2_rn(p0, p1);
            pf[2*j + 0] = *(const uint32_t *) &h01;
            pf[2*j + 1] = 0u;
        }

        // O += P V; B regs: (key 2c, dim gr), (key 2c+8, dim gr)
        const char * v0 = Vr + (2*c)*RV;
#pragma unroll
        for (int nd = 0; nd < D/8; ++nd) {
            const int d = nd*8 + gr;
            const half2 b0 = __floats2half2_rn(lod_load<TV>(v0, d),        lod_load<TV>(v0 + RV, d));
            const half2 b1 = __floats2half2_rn(lod_load<TV>(v0 + 8*RV, d), lod_load<TV>(v0 + 9*RV, d));
            float cc[4] = {o[nd][0], o[nd][1], 0.0f, 0.0f};
            lod_mma(cc, pf, *(const uint32_t *) &b0, *(const uint32_t *) &b1);
            o[nd][0] = cc[0];
            o[nd][1] = cc[1];
        }
        __syncwarp();
    }

    l += __shfl_xor_sync(0xffffffff, l, 1);
    l += __shfl_xor_sync(0xffffffff, l, 2);
    __syncthreads(); // w_acc overwrites the staging
    if (gr < G) {
        float * wa = w_acc + (warp*LOD_GMAX + gr)*D;
#pragma unroll
        for (int j = 0; j < D/8; ++j) {
            wa[j*8 + 2*c]     = o[j][0];
            wa[j*8 + 2*c + 1] = o[j][1];
        }
        if (c == 0) { w_m[warp][gr] = m; w_s[warp][gr] = l; }
    }
    __syncthreads();

    for (int i = tid; i < G*(D + 1); i += LOD_X_NT) {
        const int g = i / (D + 1), d = i % (D + 1);
        float me = -INFINITY;
#pragma unroll
        for (int w = 0; w < LOD_X_NW; ++w) { me = fmaxf(me, w_m[w][g]); }
        float * part = orow0 + (int64_t) g*p.n_q*p.row + p.off_part + (int64_t) split*(D + 2);
        float a = 0.0f, se = 0.0f;
#pragma unroll
        for (int w = 0; w < LOD_X_NW; ++w) {
            const float fw = w_s[w][g] > 0.0f ? expf(w_m[w][g] - me) : 0.0f;
            se += w_s[w][g] * fw;
            if (d < D) { a += w_acc[(w*LOD_GMAX + g)*D + d] * fw; }
        }
        if (d < D) {
            part[2 + d] = a;
        } else {
            part[0] = se > 0.0f ? me : -INFINITY;
            part[1] = se;
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, k_old, v_old, meta, dyn, dst, p);
    NO_DEVICE_CODE;
#endif
}

// region scores of decode for the heads of one kv group on tensor cores (heads as rows):
// c[g][r] = q_g . mean_k[r] into orow[r], cv[g][r] = q_g^2 . var_k[r] into orow[off_part + r];
// grid (n_q, n_kv_head, chunks of rc regions), every warp takes 16 regions at a time, copied raw to shared memory
// (the 16 rows are contiguous in the table)
template <int D, ggml_type TT>
static constexpr size_t lod_scores_smem() {
    return (size_t) LOD_X_NW*2*16*lod_row_bytes<TT, D>() > (size_t) 2*16*(D + 8)*sizeof(half) ?
        (size_t) LOD_X_NW*2*16*lod_row_bytes<TT, D>() : (size_t) 2*16*(D + 8)*sizeof(half);
}

template <int D, ggml_type TT>
static __global__ void __launch_bounds__(LOD_X_NT) lod_scores_kernel(
        const char * __restrict__ q, const char * __restrict__ kc, const char * __restrict__ kvar,
        const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p, const int64_t nb2, const int rc) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int LQ = D + 8, RB = lod_row_bytes<TT, D>(), NV = 16*RB/16; // uint4 per 16 rows
    constexpr float QS = 0.125f; // q is scaled down in half precision, q^2 by QS^2
    const int t = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int gr = lane / 4, c = lane % 4;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    const int R  = pi.dense ? 0 : pi.R;
    const int b0 = blockIdx.z*rc;
    if (b0 >= R) {
        return;
    }
    const int b1 = min(R, b0 + rc);

    extern __shared__ __align__(16) char lod_sc_buf[];
    half * Qs  = (half *) lod_sc_buf;
    half * Q2s = Qs + 16*LQ;
    char * Ks  = lod_sc_buf + warp*2*16*RB;
    char * Vs  = Ks + 16*RB;

    for (int i = tid; i < 16*D; i += LOD_X_NT) {
        const int g = i / D, d = i % D;
        const float x = g < G ? ((const float *) (q + (int64_t) t*p.nbq2 + (int64_t) (kvh*G + g)*p.nbq1))[d] * QS : 0.0f;
        Qs [g*LQ + d] = __float2half(x);
        Q2s[g*LQ + d] = __float2half(x*x);
    }
    __syncthreads();
    uint32_t qa[D/16][4], q2a[D/16][4];
#pragma unroll
    for (int kk = 0; kk < D/16; ++kk) {
        lod_ldsm_x4<false>(qa[kk],  Qs  + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
        lod_ldsm_x4<false>(q2a[kk], Q2s + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
    }
    __syncthreads();

    const char * kt = kc + (int64_t) kvh*nb2;
    const char * vt = kvar ? kvar + (int64_t) kvh*nb2 : nullptr;
    for (int r0 = b0 + warp*16; r0 < b1; r0 += LOD_X_NW*16) {
        // R_max is a multiple of 32: the 16 rows are inside the table
        const uint4 * ks = (const uint4 *) (kt + (int64_t) r0*RB);
        const uint4 * vs = vt ? (const uint4 *) (vt + (int64_t) r0*RB) : nullptr;
#pragma unroll
        for (int i = lane; i < NV; i += WARP_SIZE) {
            ((uint4 *) Ks)[i] = ks[i];
            if (vs) { ((uint4 *) Vs)[i] = vs[i]; }
        }
        __syncwarp();
        float s1[2][4] = {}, s2[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < D/16; ++kk) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int d0 = kk*16 + 2*c;
                const char * kr = Ks + (nt*8 + gr)*RB;
                const half2 x0 = lod_pair<TT>(kr, d0);
                const half2 x1 = lod_pair<TT>(kr, d0 + 8);
                lod_mma(s1[nt], qa[kk], *(const uint32_t *) &x0, *(const uint32_t *) &x1);
                if (vs) {
                    const char * vr = Vs + (nt*8 + gr)*RB;
                    const half2 y0 = lod_pair<TT>(vr, d0);
                    const half2 y1 = lod_pair<TT>(vr, d0 + 8);
                    lod_mma(s2[nt], q2a[kk], *(const uint32_t *) &y0, *(const uint32_t *) &y1);
                }
            }
        }
        if (gr < G) {
            float * orow = dst + ((int64_t) (kvh*G + gr)*p.n_q + t)*p.row;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int r = r0 + nt*8 + 2*c + e;
                    if (r < b1) {
                        orow[r] = s1[nt][e] * (1.0f/QS);
                        if (vs) { orow[p.off_part + r] = s2[nt][e] * (1.0f/(QS*QS)); }
                    }
                }
            }
        }
        __syncwarp();
    }
#else
    GGML_UNUSED_VARS(q, kc, kvar, dyn, dst, p, nb2, rc);
    NO_DEVICE_CODE;
#endif
}

// sink + local window for LOD_T_Q consecutive queries of one head: grid (ceil(n_q/LOD_T_Q), H)
// the queries share the key range [sink, coverage+1 .. last pos] (or 0 .. last pos when the first query is dense),
// each query masks the keys it must not see; result in partial slot n_split
// mma m16n8k16 layouts: g = lane/4, c = lane%4; A regs: (g, 2c), (g+8, 2c), (g, 2c+8), (g+8, 2c+8);
// B regs: (k 2c, n g), (k 2c+8, n g); C: (g, 2c), (g, 2c+1), (g+8, 2c), (g+8, 2c+1)
template <int D, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(LOD_T_NT) lod_tile_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const char * __restrict__ k_old, const char * __restrict__ v_old,
        const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int  QT = LOD_T_Q, KT = lod_tile_kt<D>(), LQ = D + 8;
    constexpr bool QREG = D <= 128;
    const int t0 = blockIdx.x*QT, h = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int g = lane / 4, c = lane % 4;
    const int kvh = h / (p.H / p.n_kv_head);
    const int nt  = min(QT, p.n_q - t0);

    extern __shared__ __align__(16) char lod_tile_smem_buf[];
    half * Ks = (half *) lod_tile_smem_buf;
    half * Vs = Ks + KT*LQ;
    half * Qs = QREG ? Ks : Vs + KT*LQ;

    // dense is monotone in the position: only the first queries of a tile can be dense
    const lod_pos_info pi0 = lod_pos(dyn, p, t0);
    const int64_t pos_last = pi0.pos + nt - 1;
    const int64_t lo       = pi0.dense ? 0 : pi0.coverage + 1;
    const bool    has_sink = lo > 0;
    const int64_t n_keys   = max((int64_t) 0, pos_last - lo + 1) + (has_sink ? 1 : 0);

    const char * kbase = k + (int64_t) kvh*p.nbk1;
    const char * vbase = v + (int64_t) kvh*p.nbv1;
    unsigned long long ak, av;
    memcpy(&ak, dyn + 4, sizeof(ak));
    memcpy(&av, dyn + 6, sizeof(av));
    const int64_t W = dyn[8];
    const char * kold = ak ? (const char *) ak + (int64_t) kvh*p.nbk1 : (k_old ? k_old + (int64_t) kvh*p.nbk1 : kbase);
    const char * vold = av ? (const char *) av + (int64_t) kvh*p.nbv1 : (v_old ? v_old + (int64_t) kvh*p.nbv1 : vbase);
    const int64_t ring_lo = (int64_t) dyn[0] + p.n_q - W;

    // the two rows of this thread
    const int  ra = warp*16 + g, rb = ra + 8;
    const lod_pos_info pa = lod_pos(dyn, p, t0 + ra), pb = lod_pos(dyn, p, t0 + rb);
    const bool va = ra < nt, vb = rb < nt;

    for (int i = tid; i < QT*D; i += LOD_T_NT) {
        const int r = i / D, d = i % D;
        float x = 0.0f;
        if (r < nt) {
            x = ((const float *) (q + (int64_t) (t0 + r)*p.nbq2 + (int64_t) h*p.nbq1))[d] * p.scale;
        }
        Qs[r*LQ + d] = __float2half(x);
    }
    __syncthreads();
    uint32_t qa[QREG ? D/16 : 1][4];
    if constexpr (QREG) {
#pragma unroll
        for (int kk = 0; kk < D/16; ++kk) {
            lod_ldsm_x4<false>(qa[kk], Qs + (warp*16 + lane % 16)*LQ + kk*16 + (lane / 16)*8);
        }
        __syncthreads(); // the K tile overwrites the staged Q
    }

    float o[D/8][4];
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    for (int64_t kb = 0; kb < n_keys; kb += KT) {
        // one thread per 32 values: K blocks, then V blocks
        for (int i = tid; i < 2*KT*(D/32); i += LOD_T_NT) {
            const bool isv = i >= KT*(D/32);
            const int  ii  = isv ? i - KT*(D/32) : i;
            const int  j   = ii / (D/32), blk = ii % (D/32);
            const int64_t ki = kb + j;
            half2 * out = (half2 *) ((isv ? Vs : Ks) + j*LQ + 32*blk);
            if (ki < n_keys) {
                const int64_t pk  = has_sink ? (ki == 0 ? 0 : lo + ki - 1) : ki;
                const bool   ring = W > 0 && pk >= ring_lo;
                const int64_t rp  = ring ? pk % W : pk;
                const char * base = W > 0 && !ring ? (isv ? vold : kold) : (isv ? vbase : kbase);
                if (isv) {
                    lod_load32<TV>(base + rp*p.nbv2, blk, out);
                } else {
                    lod_load32<TK>(base + rp*p.nbk2, blk, out);
                }
            } else {
#pragma unroll
                for (int x = 0; x < 16; ++x) { out[x] = __float2half2_rn(0.0f); }
            }
        }
        __syncthreads();

        // S = Q K^T for the warp's 16 rows
        float sc[KT/8][4];
#pragma unroll
        for (int j = 0; j < KT/8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
        }
#pragma unroll
        for (int kk = 0; kk < D/16; ++kk) {
            uint32_t a[4];
            if constexpr (QREG) {
#pragma unroll
                for (int x = 0; x < 4; ++x) { a[x] = qa[kk][x]; }
            } else {
                lod_ldsm_x4<false>(a, Qs + (warp*16 + lane % 16)*LQ + kk*16 + (lane / 16)*8);
            }
#pragma unroll
            for (int nb = 0; nb < KT/16; ++nb) {
                uint32_t b[4];
                lod_ldsm_x4<false>(b, Ks + (nb*16 + (lane / 16)*8 + lane % 8)*LQ + kk*16 + ((lane / 8) % 2)*8);
                lod_mma(sc[2*nb + 0], a, b[0], b[1]);
                lod_mma(sc[2*nb + 1], a, b[2], b[3]);
            }
        }

        // mask, online softmax (rows ra: elements 0,1; rb: elements 2,3; a row spans the 4 lanes of a group)
        float xa = -INFINITY, xb = -INFINITY;
#pragma unroll
        for (int j = 0; j < KT/8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int64_t ki = kb + j*8 + 2*c + (e & 1);
                const int64_t pk = has_sink ? (ki == 0 ? 0 : lo + ki - 1) : ki;
                const lod_pos_info & pr = e < 2 ? pa : pb;
                const bool ok = (e < 2 ? va : vb) && ki < n_keys && pk <= pr.pos && (pr.dense || pk == 0 || pk > pr.coverage);
                sc[j][e] = ok ? sc[j][e] : -INFINITY;
            }
            xa = fmaxf(xa, fmaxf(sc[j][0], sc[j][1]));
            xb = fmaxf(xb, fmaxf(sc[j][2], sc[j][3]));
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            xa = fmaxf(xa, __shfl_xor_sync(0xffffffff, xa, off));
            xb = fmaxf(xb, __shfl_xor_sync(0xffffffff, xb, off));
        }
        const float na = fmaxf(ma, xa), nb_ = fmaxf(mb, xb);
        const float fa = na  == -INFINITY ? 1.0f : expf(ma - na);
        const float fb = nb_ == -INFINITY ? 1.0f : expf(mb - nb_);
        ma = na;
        mb = nb_;
        la *= fa;
        lb *= fb;
#pragma unroll
        for (int j = 0; j < D/8; ++j) {
            o[j][0] *= fa; o[j][1] *= fa;
            o[j][2] *= fb; o[j][3] *= fb;
        }

        uint32_t pf[KT/16][4];
#pragma unroll
        for (int j = 0; j < KT/8; ++j) {
            float pv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float m = e < 2 ? ma : mb;
                pv[e] = sc[j][e] == -INFINITY ? 0.0f : expf(sc[j][e] - m);
            }
            la += pv[0] + pv[1];
            lb += pv[2] + pv[3];
            const half2 h01 = __floats2half2_rn(pv[0], pv[1]);
            const half2 h23 = __floats2half2_rn(pv[2], pv[3]);
            pf[j/2][(j % 2)*2 + 0] = *(const uint32_t *) &h01;
            pf[j/2][(j % 2)*2 + 1] = *(const uint32_t *) &h23;
        }

        // O += P V
#pragma unroll
        for (int kk = 0; kk < KT/16; ++kk) {
#pragma unroll
            for (int nd = 0; nd < D/16; ++nd) {
                uint32_t b[4];
                lod_ldsm_x4<true>(b, Vs + (kk*16 + lane % 16)*LQ + nd*16 + (lane / 16)*8);
                lod_mma(o[2*nd + 0], pf[kk], b[0], b[1]);
                lod_mma(o[2*nd + 1], pf[kk], b[2], b[3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        la += __shfl_xor_sync(0xffffffff, la, off);
        lb += __shfl_xor_sync(0xffffffff, lb, off);
    }
    float * parta = dst + ((int64_t) h*p.n_q + t0 + ra)*p.row + p.off_part + (int64_t) p.n_split*(D + 2);
    float * partb = dst + ((int64_t) h*p.n_q + t0 + rb)*p.row + p.off_part + (int64_t) p.n_split*(D + 2);
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        if (va) { parta[2 + j*8 + 2*c] = o[j][0]; parta[2 + j*8 + 2*c + 1] = o[j][1]; }
        if (vb) { partb[2 + j*8 + 2*c] = o[j][2]; partb[2 + j*8 + 2*c + 1] = o[j][3]; }
    }
    if (c == 0) {
        if (va) { parta[0] = la > 0.0f ? ma : -INFINITY; parta[1] = la; }
        if (vb) { partb[0] = lb > 0.0f ? mb : -INFINITY; partb[1] = lb; }
    }
#else
    GGML_UNUSED_VARS(q, k, v, k_old, v_old, dyn, dst, p);
    NO_DEVICE_CODE;
#endif
}

// tiled prompt path: the opened members of one (token, head) per warp, into partial slot 0 (n_split == 1)
template <int D, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(LOD_NT) lod_members_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const char * __restrict__ k_old, const char * __restrict__ v_old,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    constexpr int DL = D / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE, t = blockIdx.x*LOD_NW + threadIdx.x / WARP_SIZE, h = blockIdx.y;
    if (t >= p.n_q) {
        return;
    }
    const int kvh = h / (p.H / p.n_kv_head);
    const lod_pos_info pi = lod_pos(dyn, p, t);

    float         * orow = dst + ((int64_t) h*p.n_q + t)*p.row;
    const int32_t * sel  = (const int32_t *) (orow + p.off_sel);
    const int32_t * pre  = sel + 4 + LOD_MAXSEL;
    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * mem  = offs + p.R_max + 1;

    const int n_open = pi.dense ? 0 : sel[0];
    const int total  = n_open > 0 ? pre[n_open] : 0;

    const float * qrow = (const float *) (q + (int64_t) t*p.nbq2 + (int64_t) h*p.nbq1);
    float qv[DL];
#pragma unroll
    for (int x = 0; x < DL; ++x) { qv[x] = qrow[lane + WARP_SIZE*x]; }

    const char * kbase = k + (int64_t) kvh*p.nbk1;
    const char * vbase = v + (int64_t) kvh*p.nbv1;
    unsigned long long ak, av;
    memcpy(&ak, dyn + 4, sizeof(ak));
    memcpy(&av, dyn + 6, sizeof(av));
    const int64_t W = dyn[8];
    const char * kmem = ak ? (const char *) ak + (int64_t) kvh*p.nbk1 : (W > 0 ? k_old + (int64_t) kvh*p.nbk1 : kbase);
    const char * vmem = av ? (const char *) av + (int64_t) kvh*p.nbv1 : (W > 0 ? v_old + (int64_t) kvh*p.nbv1 : vbase);
    const int64_t ring_lo = (int64_t) dyn[0] + p.n_q - W;

    float m = -INFINITY, s = 0.0f;
    float acc[DL];
#pragma unroll
    for (int j = 0; j < DL; ++j) { acc[j] = 0.0f; }

    int cur = 0;
    for (int base = 0; base < total; base += LOD_ILP) {
        int64_t ps[LOD_ILP];
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            const int i = base + j;
            if (i >= total) {
                ps[j] = -1;
            } else {
                while (cur + 1 < n_open && i >= pre[cur + 1]) { cur++; }
                ps[j] = mem[offs[sel[4 + cur]] + (i - pre[cur])];
            }
        }
        float kr[LOD_ILP][DL], vr[LOD_ILP][DL];
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            const int64_t pj = ps[j] < 0 ? 0 : ps[j];
            const bool in_ring = W > 0 && pj >= ring_lo;
            const char * krow = in_ring ? kbase + (pj % W)*p.nbk2 : kmem + pj*p.nbk2;
            const char * vrow = in_ring ? vbase + (pj % W)*p.nbv2 : vmem + pj*p.nbv2;
#pragma unroll
            for (int x = 0; x < DL; ++x) {
                kr[j][x] = lod_load<TK>(krow, lane + WARP_SIZE*x);
                vr[j][x] = lod_load<TV>(vrow, lane + WARP_SIZE*x);
            }
        }
        float lg[LOD_ILP];
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            float part = 0.0f;
#pragma unroll
            for (int x = 0; x < DL; ++x) {
                part += qv[x] * kr[j][x];
            }
            lg[j] = part;
        }
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < LOD_ILP; ++j) {
                lg[j] += __shfl_xor_sync(0xffffffff, lg[j], off);
            }
        }
        float mx = m;
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            lg[j] = ps[j] < 0 ? -INFINITY : lg[j] * p.scale;
            mx = fmaxf(mx, lg[j]);
        }
        if (mx > m) {
            const float cf = expf(m - mx);
            s *= cf;
#pragma unroll
            for (int x = 0; x < DL; ++x) { acc[x] *= cf; }
            m = mx;
        }
#pragma unroll
        for (int j = 0; j < LOD_ILP; ++j) {
            const float w = ps[j] < 0 ? 0.0f : expf(lg[j] - m);
            s += w;
#pragma unroll
            for (int x = 0; x < DL; ++x) { acc[x] += w * vr[j][x]; }
        }
    }

    float * part = orow + p.off_part;
#pragma unroll
    for (int x = 0; x < DL; ++x) { part[2 + lane + WARP_SIZE*x] = acc[x]; }
    if (lane == 0) {
        part[0] = s > 0.0f ? m : -INFINITY;
        part[1] = s;
    }
}

// 8-byte asynchronous copy from global to shared memory
static __device__ __forceinline__ void lod_cp_async_4(void * dst, const void * src) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(ggml_cuda_cvta_generic_to_shared(dst)), "l"(src));
#else
    GGML_UNUSED_VARS(dst, src);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void lod_cp_async_8(void * dst, const void * src) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" : : "r"(ggml_cuda_cvta_generic_to_shared(dst)), "l"(src));
#else
    GGML_UNUSED_VARS(dst, src);
    NO_DEVICE_CODE;
#endif
}

// opened regions of the queries t0 .. t0 + nt of a block: bit i of qmask[r] is set when query t0 + i opens region r
// (group_union: all query heads of a query open the same regions); tile_union: every non-dense query of the block
// opens the union, mark_closed: the union regions also get coarse logit -inf, so the combine kernel does not count them
template <int QM>
static __device__ void lod_tile_qmask(std::conditional_t<QM <= 16, uint16_t, uint32_t> * qmask, float * dst, const int32_t * dyn,
        const lod_attn_params & p, const int t0, const int nt, const int kvh, const int G, const int R, const int NT, const bool mark_closed) {
    using mask_t = std::conditional_t<QM <= 16, uint16_t, uint32_t>;
    const int tid = threadIdx.x;
    for (int r = tid; r < (R + 1)/2*2; r += NT) { qmask[r] = 0; }
    __syncthreads();
    for (int i = 0; i < nt; ++i) {
        const int32_t * sel = (const int32_t *) (dst + ((int64_t) (kvh*G)*p.n_q + t0 + i)*p.row + p.off_sel);
        const int n = sel[0];
        for (int j = tid; j < n; j += NT) {
            const int r = sel[4 + j];
            if constexpr (QM <= 16) {
                atomicOr((uint32_t *) (qmask + (r & ~1)), 1u << (i + 16*(r & 1)));
            } else {
                atomicOr((uint32_t *) &qmask[r], 1u << i);
            }
        }
    }
    __syncthreads();
    if (p.flags & LOD_F_TUNION) {
        uint32_t tmask = 0;
        for (int i = 0; i < nt; ++i) {
            if (!lod_pos(dyn, p, t0 + i).dense) { tmask |= 1u << i; }
        }
        for (int r = tid; r < R; r += NT) {
            if (qmask[r]) {
                qmask[r] = (mask_t) tmask;
                if (mark_closed) {
                    for (int i = 0; i < nt*G; ++i) {
                        if ((tmask >> (i % nt)) & 1u) {
                            dst[((int64_t) (kvh*G + i / nt)*p.n_q + t0 + i % nt)*p.row + r] = -INFINITY;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// prompt pages: the lists of a query tile live in the scratch of its rows (LOD_PPG_S ints per (head, query) row):
// [0] open count (-1: overflow, the tile opens whole regions), [1] closed count, [2] first closed entry,
// then the open segments (member index, key count) and the closed pages (page id, key count)
#define LOD_PPG_S    128
#define LOD_PPG_UMAX 1024 // max routed regions of a tile
static __device__ __forceinline__ int32_t * lod_ppg_at(float * dst, const lod_attn_params & p, const int kvh, const int G, const int t0,
        const int nt, const int i) {
    const int j = i / LOD_PPG_S;
    return (int32_t *) (dst + ((int64_t) (kvh*G + j / nt)*p.n_q + t0 + j % nt)*p.row + p.off_ppg) + i % LOD_PPG_S;
}

// exclusive prefix sum of x over the block, *tot: the block total
static __device__ __forceinline__ int lod_scan_block(const int x, int * s_ws, int * tot, const int NT) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    int inc = x;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, inc, off);
        if (lane >= off) { inc += y; }
    }
    __syncthreads();
    if (lane == WARP_SIZE - 1) { s_ws[warp] = inc; }
    __syncthreads();
    int pre = inc - x, t = 0;
    for (int w = 0; w < NT/WARP_SIZE; ++w) {
        if (w < warp) { pre += s_ws[w]; }
        t += s_ws[w];
    }
    *tot = t;
    return pre;
}

// tiled prompt path, opened members on tensor cores: grid (ceil(n_q/QM), n_kv_head), G*QM/16 warps,
// warp w takes query head w / (QM/16) and 16 queries of the block
// the QM queries of a block walk the union of their opened regions; a key counts for a query only if its region
// is opened for that query (bit i of qmask[region] for query t0 + i); result in partial slot 0 (n_split == 1)
// needs group_union or one query head per kv head (all heads of a query then open the same regions)
// K/V rows are copied raw (8-byte loads, coalesced) to shared memory, then converted to half tiles
// keys per chunk: the pipelined path (RAW) double-buffers the half tiles, so it takes 32
template <int D, bool RAW> static constexpr __host__ __device__ int lod_mtile_kt() { return RAW || D > 128 ? 32 : 64; }
#define LOD_M32_NT 384 // max threads of a 32-query block (12 warps: up to 6 query heads per kv head)
#define LOD_MT_CAP 256 // opened regions per pass of the members tile
#define LOD_MT_STATIC 3072 // static shared memory of the members tile (upper bound)

template <int D, ggml_type TK, ggml_type TV>
static size_t lod_mtile_smem(const int G, const int QM, const bool raw_rows, const int R_max) {
    const int    KT    = raw_rows ? lod_mtile_kt<D, true>() : lod_mtile_kt<D, false>();
    const size_t tiles = (size_t) (raw_rows ? 2 : 1)*2*KT*(D + 8)*sizeof(half);
    const size_t qs    = D <= 128 ? 0 : (size_t) G*QM*(D + 8)*sizeof(half);
    const size_t raw   = raw_rows ? (size_t) 2*KT*(lod_row_bytes<TK, D>() + lod_row_bytes<TV, D>()) : 0;
    const size_t qm    = ((size_t) (R_max + 2)/2*2)*(QM <= 16 ? sizeof(uint16_t) : sizeof(uint32_t));
    return tiles + qs + raw + qm + (size_t) (3*LOD_MT_CAP + 1)*sizeof(int32_t);
}

template <int D, ggml_type TK, ggml_type TV, int QM, bool RAW>
static __global__ void __launch_bounds__(QM == 16 ? LOD_GMAX*WARP_SIZE : LOD_M32_NT) lod_mtile_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const char * __restrict__ k_old, const char * __restrict__ v_old,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int  KT = lod_mtile_kt<D, RAW>(), LQ = D + 8, NQB = QM/16, NH = RAW ? 2 : 1;
    constexpr int  RK = lod_row_bytes<TK, D>(), RV = lod_row_bytes<TV, D>(), WK = RK/8, WV = RV/8;
    constexpr bool QREG = D <= 128;
    static_assert(QM <= 32, "mtile: qmask has 32 bits");
    using mask_t = std::conditional_t<QM <= 16, uint16_t, uint32_t>;
    static_assert(QREG || QM == 16, "mtile: D > 128 keeps Q in shared memory, 16 queries per block");
    const int G  = p.H / p.n_kv_head, NT = G*NQB*WARP_SIZE;
    const int t0 = blockIdx.x*QM, kvh = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int g = lane / 4, c = lane % 4;
    const int h  = kvh*G + warp / NQB;
    const int q0 = (warp % NQB)*16; // first query of the warp in the block
    const int nt = min(QM, p.n_q - t0);
    const int R  = lod_pos(dyn, p, t0).R;
    unsigned long long otp;
    memcpy(&otp, dyn + 30, sizeof(otp));
    int32_t * otr = (int32_t *) otp; // open trace: exact reads per (key position, kv head)

    extern __shared__ __align__(16) char lod_mtile_smem_buf[];
    half * Ks = (half *) lod_mtile_smem_buf; // NH buffers of [K KT rows | V KT rows]
    half * Qs = Ks + NH*2*KT*LQ; // D > 128 only
    char * Kr = (char *) (Qs + (QREG ? 0 : G*QM*LQ));
    char * Vr = Kr + 2*KT*RK; // RAW: 2 buffers each
    mask_t * qmask = (mask_t *) (RAW ? Vr + 2*KT*RV : Kr); // bit i: query t0 + i opened the region
    // opened regions of the current pass: member start, query mask, first key index (ol_pre[n] = keys of the pass)
    int32_t  * ol_st  = (int32_t *) (qmask + (p.R_max + 2)/2*2);
    uint32_t * ol_m   = (uint32_t *) (ol_st + LOD_MT_CAP);
    int32_t  * ol_pre = (int32_t *) (ol_m + LOD_MT_CAP);
    __shared__ int      s_wc[LOD_M32_NT/WARP_SIZE], s_ws[LOD_M32_NT/WARP_SIZE];
    __shared__ int      s_ol[3]; // regions in the list, keys in the pass, first region of the next pass
    __shared__ uint32_t s_km[4][KT];
    __shared__ int32_t  s_pos[2][KT];
    __shared__ int      s_n[4];

    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * mem  = offs + p.R_max + 1;

    // prompt pages: the tile reads the open segments of lod_ppg_kernel instead of whole regions
    const int pg_n = (p.flags & LOD_F_PPAGE) ? *lod_ppg_at(dst, p, kvh, G, t0, nt, 0) : -1;
    uint32_t pg_tmask = 0;
    if (pg_n >= 0) {
        for (int i = 0; i < nt; ++i) {
            if (!lod_pos(dyn, p, t0 + i).dense) { pg_tmask |= 1u << i; }
        }
    } else {
        lod_tile_qmask<QM>(qmask, dst, dyn, p, t0, nt, kvh, G, R, NT, !(p.flags & LOD_F_PSUM));
    }
    const int RL = pg_n >= 0 ? pg_n : R;

    const char * kbase = k + (int64_t) kvh*p.nbk1;
    const char * vbase = v + (int64_t) kvh*p.nbv1;
    unsigned long long ak, av;
    memcpy(&ak, dyn + 4, sizeof(ak));
    memcpy(&av, dyn + 6, sizeof(av));
    const int64_t W = dyn[8];
    const char * kold = ak ? (const char *) ak + (int64_t) kvh*p.nbk1 : (k_old ? k_old + (int64_t) kvh*p.nbk1 : kbase);
    const char * vold = av ? (const char *) av + (int64_t) kvh*p.nbv1 : (v_old ? v_old + (int64_t) kvh*p.nbv1 : vbase);
    const int64_t ring_lo = (int64_t) dyn[0] + p.n_q - W;

    const int  ra = q0 + g, rb = q0 + g + 8;
    const bool va = ra < nt, vb = rb < nt;

    // Q of this warp: 16 query rows of head h (D <= 128: staged in the K/V tiles, 128 rows per pass, then kept in registers)
    uint32_t qa[QREG ? D/16 : 1][4];
    if constexpr (QREG) {
        constexpr int PW = NH*2*KT/16; // warps per pass
        for (int w0 = 0; w0 < G*NQB; w0 += PW) {
            if (warp >= w0 && warp < w0 + PW) {
                half * Qw = Ks + (warp - w0)*16*LQ;
                for (int i = lane; i < 16*D; i += WARP_SIZE) {
                    const int r = i / D, d = i % D;
                    const float x = q0 + r < nt ? ((const float *) (q + (int64_t) (t0 + q0 + r)*p.nbq2 + (int64_t) h*p.nbq1))[d] * p.scale : 0.0f;
                    Qw[r*LQ + d] = __float2half(x);
                }
                __syncwarp();
#pragma unroll
                for (int kk = 0; kk < D/16; ++kk) {
                    lod_ldsm_x4<false>(qa[kk], Qw + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
                }
            }
            __syncthreads();
        }
    } else {
        half * Qw = Qs + warp*16*LQ;
        for (int i = lane; i < 16*D; i += WARP_SIZE) {
            const int r = i / D, d = i % D;
            const float x = q0 + r < nt ? ((const float *) (q + (int64_t) (t0 + q0 + r)*p.nbq2 + (int64_t) h*p.nbq1))[d] * p.scale : 0.0f;
            Qw[r*LQ + d] = __float2half(x);
        }
        __syncthreads();
    }
    const half * Qw = Qs + warp*16*LQ;

    float o[D/8][4];
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    // compact(): all threads put the next opened regions (up to LOD_MT_CAP) into the list
    // fill(pb, cs): all threads call it; threads tid < KT put the positions of the next KT keys into buffer pb
    // (RAW: cp.async, one commit group), query masks and count into chunk slot cs & 3
    int r_next = 0, n_keys = 0, kx = 0;
    auto compact = [&]() {
        int n = 0, keys = 0;
        if (tid == 0) { s_ol[2] = RL; }
        for (int r0 = r_next; r0 < RL; r0 += NT) {
            const int r = r0 + tid;
            uint32_t msk;
            int st, sz;
            if (pg_n >= 0) {
                const int32_t * e = r < RL ? lod_ppg_at(dst, p, kvh, G, t0, nt, 4 + 2*r) : nullptr;
                msk = e ? pg_tmask : 0u;
                st  = msk ? e[0] : 0;
                sz  = msk ? e[1] : 0;
            } else {
                msk = r < R ? (uint32_t) qmask[r] : 0u;
                st  = msk ? offs[r] : 0;
                sz  = msk ? offs[r + 1] - st : 0;
            }
            const bool     f   = sz > 0;
            const uint32_t bal = __ballot_sync(0xffffffff, f);
            int inc = sz;
#pragma unroll
            for (int off = 1; off < WARP_SIZE; off <<= 1) {
                const int y = __shfl_up_sync(0xffffffff, inc, off);
                if (lane >= off) { inc += y; }
            }
            if (lane == WARP_SIZE - 1) { s_wc[warp] = __popc(bal); s_ws[warp] = inc; }
            __syncthreads();
            int rk = n + __popc(bal & ((1u << lane) - 1)), kp = keys + inc - sz, rn = n, kn = keys;
            for (int w = 0; w < NT/WARP_SIZE; ++w) {
                if (w < warp) { rk += s_wc[w]; kp += s_ws[w]; }
                rn += s_wc[w];
                kn += s_ws[w];
            }
            if (f && rk < LOD_MT_CAP) { ol_st[rk] = st; ol_m[rk] = msk; ol_pre[rk] = kp; }
            if (f && rk == LOD_MT_CAP) { s_ol[2] = r; s_ol[1] = kp; }
            __syncthreads();
            if (rn > LOD_MT_CAP) {
                n    = LOD_MT_CAP;
                keys = s_ol[1];
                break;
            }
            n    = rn;
            keys = kn;
        }
        r_next = s_ol[2];
        n_keys = keys;
        kx     = 0;
        if (tid == 0) { ol_pre[n] = keys; s_ol[0] = n; }
        __syncthreads();
    };
    auto fill = [&](const int pb, const int cs) {
        while (kx >= n_keys && r_next < RL) {
            compact();
        }
        const int nf = min(KT, n_keys - kx);
        if (tid < nf) {
            const int x = kx + tid;
            int lo = 0, hi = s_ol[0] - 1; // last i with ol_pre[i] <= x
            while (lo < hi) {
                const int mid = (lo + hi + 1)/2;
                if (ol_pre[mid] <= x) { lo = mid; } else { hi = mid - 1; }
            }
            const int32_t * src = mem + ol_st[lo] + x - ol_pre[lo];
            if (otr) { atomicAdd(otr + (int64_t) *src*p.n_kv_head + kvh, __popc((uint32_t) ol_m[lo])); }
            if constexpr (RAW) {
                lod_cp_async_4(&s_pos[pb][tid], src);
            } else {
                s_pos[pb][tid] = *src;
            }
            s_km[cs & 3][tid] = ol_m[lo];
        }
        if constexpr (RAW) {
            cp_async_commit_group();
        }
        if (tid == 0) { s_n[cs & 3] = nf; }
        kx += nf;
    };
    // K or V row of the key at position pk
    auto rowp = [&](const int64_t pk, const bool isv) {
        const bool    ring = W > 0 && pk >= ring_lo;
        const int64_t rp   = ring ? pk % W : pk;
        return isv ? (W > 0 && !ring ? vold : vbase) + rp*p.nbv2 : (W > 0 && !ring ? kold : kbase) + rp*p.nbk2;
    };
    // QK, mask, online softmax and PV of one chunk of n_k keys
    auto compute = [&](const half * Kt, const half * Vt, const int n_k, const uint32_t * km) {
            float sc[KT/8][4];
#pragma unroll
            for (int j = 0; j < KT/8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < D/16; ++kk) {
                uint32_t a[4];
                if constexpr (QREG) {
#pragma unroll
                    for (int x = 0; x < 4; ++x) { a[x] = qa[kk][x]; }
                } else {
                    lod_ldsm_x4<false>(a, Qw + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
                }
#pragma unroll
                for (int nb = 0; nb < KT/16; ++nb) {
                    uint32_t b[4];
                    lod_ldsm_x4<false>(b, Kt + (nb*16 + (lane / 16)*8 + lane % 8)*LQ + kk*16 + ((lane / 8) % 2)*8);
                    lod_mma(sc[2*nb + 0], a, b[0], b[1]);
                    lod_mma(sc[2*nb + 1], a, b[2], b[3]);
                }
            }

            float xa = -INFINITY, xb = -INFINITY;
            if (p.flags & LOD_F_TUNION) {
                // all opened regions of the tile carry the same query mask
                const uint32_t km0 = km[0];
                const bool oka = (km0 >> ra) & 1u, okb = (km0 >> rb) & 1u;
#pragma unroll
                for (int j = 0; j < KT/8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int  kj = j*8 + 2*c + (e & 1);
                        const bool ok = kj < n_k && (e < 2 ? oka : okb);
                        sc[j][e] = ok ? sc[j][e] : -INFINITY;
                    }
                    xa = fmaxf(xa, fmaxf(sc[j][0], sc[j][1]));
                    xb = fmaxf(xb, fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
#pragma unroll
                for (int j = 0; j < KT/8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int  kj = j*8 + 2*c + (e & 1);
                        const bool ok = kj < n_k && ((km[kj] >> (e < 2 ? ra : rb)) & 1u);
                        sc[j][e] = ok ? sc[j][e] : -INFINITY;
                    }
                    xa = fmaxf(xa, fmaxf(sc[j][0], sc[j][1]));
                    xb = fmaxf(xb, fmaxf(sc[j][2], sc[j][3]));
                }
            }
#pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffff, xa, off));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffff, xb, off));
            }
            const float na = fmaxf(ma, xa), nb_ = fmaxf(mb, xb);
            const float fa = na  == -INFINITY ? 1.0f : expf(ma - na);
            const float fb = nb_ == -INFINITY ? 1.0f : expf(mb - nb_);
            ma = na;
            mb = nb_;
            la *= fa;
            lb *= fb;
            if (__any_sync(0xffffffff, fa != 1.0f || fb != 1.0f)) {
#pragma unroll
                for (int j = 0; j < D/8; ++j) {
                    o[j][0] *= fa; o[j][1] *= fa;
                    o[j][2] *= fb; o[j][3] *= fb;
                }
            }

            uint32_t pf[KT/16][4];
#pragma unroll
            for (int j = 0; j < KT/8; ++j) {
                float pv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float m = e < 2 ? ma : mb;
                    pv[e] = sc[j][e] == -INFINITY ? 0.0f : expf(sc[j][e] - m);
                }
                la += pv[0] + pv[1];
                lb += pv[2] + pv[3];
                const half2 h01 = __floats2half2_rn(pv[0], pv[1]);
                const half2 h23 = __floats2half2_rn(pv[2], pv[3]);
                pf[j/2][(j % 2)*2 + 0] = *(const uint32_t *) &h01;
                pf[j/2][(j % 2)*2 + 1] = *(const uint32_t *) &h23;
            }

#pragma unroll
            for (int kk = 0; kk < KT/16; ++kk) {
#pragma unroll
                for (int nd = 0; nd < D/16; ++nd) {
                    uint32_t b[4];
                    lod_ldsm_x4<true>(b, Vt + (kk*16 + lane % 16)*LQ + nd*16 + (lane / 16)*8);
                    lod_mma(o[2*nd + 0], pf[kk], b[0], b[1]);
                    lod_mma(o[2*nd + 1], pf[kk], b[2], b[3]);
                }
            }
    };
    // convert chunk cs (n rows, raw rows or row pointers of buffer pb) to the half tiles Kt, Vt; rows from n on are zero
    auto convert = [&](half * Kt, half * Vt, const int n, const int cs, const int pb) {
        for (int i = tid; i < 2*KT*(D/32); i += NT) {
            const bool isv = i >= KT*(D/32);
            const int  ii  = isv ? i - KT*(D/32) : i;
            const int  j   = ii / (D/32), blk = ii % (D/32);
            half2 * out = (half2 *) ((isv ? Vt : Kt) + j*LQ + 32*blk);
            if (j < n) {
                if (isv) {
                    lod_load32<TV>(RAW ? Vr + (cs & 1)*KT*RV + j*RV : rowp(s_pos[pb][j], true), blk, out);
                } else {
                    lod_load32<TK>(RAW ? Kr + (cs & 1)*KT*RK + j*RK : rowp(s_pos[pb][j], false), blk, out);
                }
            } else {
#pragma unroll
                for (int x = 0; x < 16; ++x) { out[x] = __float2half2_rn(0.0f); }
            }
        }
    };
    if constexpr (RAW) {
        // raw rows of chunk cs (pointers in buffer pb) to raw buffer cs & 1: cp.async, 8 bytes, consecutive threads take
        // consecutive words
        auto issue = [&](const int pb, const int cs) {
            const int n = s_n[cs & 3];
            char * kr = Kr + (cs & 1)*KT*RK;
            char * vr = Vr + (cs & 1)*KT*RV;
            for (int i = tid; i < n*(WK + WV); i += NT) {
                const bool isv = i >= n*WK;
                const int  ii  = isv ? i - n*WK : i;
                const int  j   = isv ? ii / WV : ii / WK, w = isv ? ii % WV : ii % WK;
                lod_cp_async_8(isv ? vr + j*RV + 8*w : kr + j*RK + 8*w, rowp(s_pos[pb][j], isv) + 8*w);
            }
            cp_async_commit_group();
        };
        // chunk c: pointers at iteration c - 3, raw copy at c - 2, half tiles at c - 1, product at c; one barrier per chunk
        fill(0, 0);
        cp_async_wait_group<0>();
        __syncthreads();
        issue(0, 0);
        fill(1, 1);
        cp_async_wait_group<0>();
        __syncthreads();
        issue(1, 1);
        fill(0, 2);
        convert(Ks, Ks + KT*LQ, s_n[0], 0, 0);
        cp_async_wait_group<0>();
        __syncthreads();
        for (int b = 0;; ++b) {
            const int n_k = s_n[b & 3];
            if (n_k == 0) {
                break;
            }
            issue(b & 1, b + 2);
            fill((b + 1) & 1, b + 3);
            half * Kn = Ks + ((b + 1) & 1)*2*KT*LQ;
            convert(Kn, Kn + KT*LQ, s_n[(b + 1) & 3], b + 1, 0);
            const half * Kt = Ks + (b & 1)*2*KT*LQ;
            compute(Kt, Kt + KT*LQ, n_k, s_km[b & 3]);
            cp_async_wait_group<0>();
            __syncthreads();
        }
    } else {
        for (;;) {
            fill(0, 0);
            __syncthreads();
            const int n_k = s_n[0];
            if (n_k == 0) {
                break;
            }
            convert(Ks, Ks + KT*LQ, n_k, 0, 0);
            __syncthreads();
            compute(Ks, Ks + KT*LQ, n_k, s_km[0]);
            __syncthreads();
        }
    }

#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        la += __shfl_xor_sync(0xffffffff, la, off);
        lb += __shfl_xor_sync(0xffffffff, lb, off);
    }
    float * parta = dst + ((int64_t) h*p.n_q + t0 + ra)*p.row + p.off_part;
    float * partb = dst + ((int64_t) h*p.n_q + t0 + rb)*p.row + p.off_part;
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        if (va) { parta[2 + j*8 + 2*c] = o[j][0]; parta[2 + j*8 + 2*c + 1] = o[j][1]; }
        if (vb) { partb[2 + j*8 + 2*c] = o[j][2]; partb[2 + j*8 + 2*c + 1] = o[j][3]; }
    }
    if (c == 0) {
        if (va) { parta[0] = la > 0.0f ? ma : -INFINITY; parta[1] = la; }
        if (vb) { partb[0] = lb > 0.0f ? mb : -INFINITY; partb[1] = lb; }
    }
#else
    GGML_UNUSED_VARS(q, k, v, k_old, v_old, meta, dyn, dst, p);
    NO_DEVICE_CODE;
#endif
}

// prompt path without score tensors (LOD_F_PSUM): lod_psel_kernel scores the regions on tensor cores and keeps
// the top route_count per (query, head) in shared memory; lod_psum_kernel scores them again and adds the closed
// regions' mean values flash-style into partial slot n_split + tiled. grid (ceil(n_q/QM), n_kv_head), G*QM/16 warps,
// warp w takes query head w / (QM/16) and 16 queries of the block (the same blocks as lod_mtile_kernel)
template <int D> static constexpr __host__ __device__ int lod_p_rt() { return D <= 128 ? 32 : 16; } // regions per step
// bytes of the raw buffers of the pipelined path: 2 x [K rows | V rows] and 2 x (RT + 1) offsets
template <int D> static constexpr __host__ __device__ size_t lod_p_raw_bytes() {
    return (size_t) 2*2*lod_p_rt<D>()*lod_row_bytes<GGML_TYPE_Q8_0, D>() + (size_t) 2*(lod_p_rt<D>() + 1)*sizeof(int32_t);
}

#define LOD_P_QS 0.125f // q is scaled down in half precision, q^2 by LOD_P_QS^2
#define LOD_P_MAXK 32   // max route_count of the fused prompt path
#define LOD_P_MAXW 12   // max warps of a block

// table chunks are double-buffered (cp.async) except the mean values of D > 128 (shared memory)
template <int D> static constexpr __host__ __device__ int lod_psum_nbuf() { return D <= 128 ? 2 : 1; }
template <int D> static size_t lod_psel_smem(const int G, const int QM, const int K) {
    constexpr int RT = lod_p_rt<D>();
    return (size_t) (2*2*RT + (D <= 128 ? 0 : G*QM))*(D + 8)*sizeof(half) + (size_t) G*QM*K*(sizeof(float) + sizeof(int)) +
           (D <= 128 ? lod_p_raw_bytes<D>() : 0);
}
template <int D> static size_t lod_psum_smem(const int G, const int QM, const int R_max) {
    constexpr int RT = lod_p_rt<D>(), NB = lod_psum_nbuf<D>();
    return (size_t) (NB*2*RT + (D <= 128 ? 0 : G*QM))*(D + 8)*sizeof(half) + (size_t) NB*D*(RT + 8)*sizeof(half) +
           (size_t) (R_max + 2)*(QM <= 16 ? sizeof(uint16_t) : sizeof(uint32_t));
}

// Q of a warp's 16 query rows of head h, scaled by qs: registers (D <= 128, staged in stage[] 2*RT rows at a time) or Qs
template <int D, int RT>
static __device__ __forceinline__ void lod_p_load_q(uint32_t (&qa)[D <= 128 ? D/16 : 1][4], half * stage, half * Qs,
        const char * __restrict__ q, const lod_attn_params & p, const int t0, const int nt, const int h, const int q0, const int NW) {
    constexpr int LQ = D + 8;
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    if constexpr (D <= 128) {
        constexpr int PW = 2*RT/16;
        for (int w0 = 0; w0 < NW; w0 += PW) {
            if (warp >= w0 && warp < w0 + PW) {
                half * Qw = stage + (warp - w0)*16*LQ;
                for (int i = lane; i < 16*D; i += WARP_SIZE) {
                    const int r = i / D, d = i % D;
                    const float x = q0 + r < nt ? ((const float *) (q + (int64_t) (t0 + q0 + r)*p.nbq2 + (int64_t) h*p.nbq1))[d] * LOD_P_QS : 0.0f;
                    Qw[r*LQ + d] = __float2half(x);
                }
                __syncwarp();
#pragma unroll
                for (int kk = 0; kk < D/16; ++kk) {
                    lod_ldsm_x4<false>(qa[kk], Qw + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
                }
            }
            __syncthreads();
        }
    } else {
        half * Qw = Qs + warp*16*LQ;
        for (int i = lane; i < 16*D; i += WARP_SIZE) {
            const int r = i / D, d = i % D;
            const float x = q0 + r < nt ? ((const float *) (q + (int64_t) (t0 + q0 + r)*p.nbq2 + (int64_t) h*p.nbq1))[d] * LOD_P_QS : 0.0f;
            Qw[r*LQ + d] = __float2half(x);
        }
        __syncthreads();
    }
}

// rows r0 .. r0 + RT of the mean key and key variance tables (and the mean values: Ms [D][RT + 8]) to shared memory,
// one commit group (R_max is a multiple of 32); F16 tables are copied asynchronously, Q8_0 tables are converted here
template <int D, int RT, ggml_type TT>
static __device__ __forceinline__ void lod_p_load_tables(half * Kt, half * Vt, half * Ms, const char * kt, const char * vt,
        const half * mv, const int64_t R_max, const int r0, const int NT) {
    constexpr int LQ = D + 8, U = D/8, LV = RT + 8, RB = lod_row_bytes<TT, D>();
    if constexpr (TT == GGML_TYPE_F16) {
        for (int i = threadIdx.x; i < RT*U; i += NT) {
            const int j = i / U, u = i % U;
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(Kt + j*LQ + 8*u), kt + ((int64_t) r0 + j)*RB + 16*u);
            if (vt) { cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(Vt + j*LQ + 8*u), vt + ((int64_t) r0 + j)*RB + 16*u); }
        }
    } else {
        for (int i = threadIdx.x; i < RT*(D/32); i += NT) {
            const int j = i / (D/32), blk = i % (D/32);
            lod_load32<TT>(kt + ((int64_t) r0 + j)*RB, blk, (half2 *) (Kt + j*LQ + 32*blk));
            if (vt) { lod_load32<TT>(vt + ((int64_t) r0 + j)*RB, blk, (half2 *) (Vt + j*LQ + 32*blk)); }
        }
    }
    if (Ms) {
        for (int i = threadIdx.x; i < D*RT/8; i += NT) {
            const int d = i / (RT/8), u = i % (RT/8);
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(Ms + d*LV + 8*u), mv + (int64_t) d*R_max + r0 + 8*u);
        }
    }
    cp_async_commit_group();
}

// pipelined prompt path (Q8_0 tables): raw rows r0 .. r0 + RT of the mean key and key variance tables to kr, vr and
// offs[r0 .. r0 + RT] to so, with cp.async (no commit); rows are contiguous, so this is one linear copy per table
template <int D, int RT>
static __device__ __forceinline__ void lod_p_issue_raw(char * kr, char * vr, int32_t * so, const char * kt, const char * vt,
        const int32_t * offs, const int r0, const int NT) {
    constexpr int RB = lod_row_bytes<GGML_TYPE_Q8_0, D>(), WB = RT*RB/8;
    for (int i = threadIdx.x; i < (vt ? 2 : 1)*WB; i += NT) {
        const bool isv = i >= WB;
        const int  w   = isv ? i - WB : i;
        lod_cp_async_8((isv ? vr : kr) + 8*w, (isv ? vt : kt) + (int64_t) r0*RB + 8*w);
    }
    for (int i = threadIdx.x; i <= RT; i += NT) {
        lod_cp_async_4(so + i, offs + r0 + i);
    }
}

// raw rows of lod_p_issue_raw to the half tiles Kt, Vt; region sizes and their logs (0 from R on) to sn, slogn
template <int D, int RT>
static __device__ __forceinline__ void lod_p_convert_raw(half * Kt, half * Vt, int * sn, float * slogn, const char * kr,
        const char * vr, const int32_t * so, const int r0, const int R, const int NT) {
    constexpr int LQ = D + 8, RB = lod_row_bytes<GGML_TYPE_Q8_0, D>(), NB = RT*(D/32);
    for (int i = threadIdx.x; i < (vr ? 2 : 1)*NB; i += NT) {
        const bool isv = i >= NB;
        const int  ii  = isv ? i - NB : i;
        const int  j   = ii / (D/32), blk = ii % (D/32);
        lod_load32<GGML_TYPE_Q8_0>((isv ? vr : kr) + j*RB, blk, (half2 *) ((isv ? Vt : Kt) + j*LQ + 32*blk));
    }
    for (int i = threadIdx.x; i < RT; i += NT) {
        const int n = r0 + i < R ? so[i + 1] - so[i] : 0;
        sn[i]    = n;
        slogn[i] = n > 0 ? logf((float) n) : 0.0f;
    }
}

// mean values of regions r0 .. r0 + RT to Ms [D][RT + 8], cp.async (no commit)
template <int D, int RT>
static __device__ __forceinline__ void lod_p_issue_means(half * Ms, const half * mv, const int64_t R_max, const int r0, const int NT) {
    constexpr int LV = RT + 8;
    for (int i = threadIdx.x; i < D*RT/8; i += NT) {
        const int d = i / (RT/8), u = i % (RT/8);
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(Ms + d*LV + 8*u), mv + (int64_t) d*R_max + r0 + 8*u);
    }
}

// s1 = (q qs) . mean_k, s2 = (q qs)^2 . var_k for the warp's 16 rows and RT regions
template <int D, int RT>
static __device__ __forceinline__ void lod_p_scores(float (&s1)[RT/8][4], float (&s2)[RT/8][4],
        const uint32_t (&qa)[D <= 128 ? D/16 : 1][4], const half * Qw, const half * Kt, const half * Vt, const bool var) {
    constexpr int LQ = D + 8;
    const int lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int j = 0; j < RT/8; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { s1[j][e] = 0.0f; s2[j][e] = 0.0f; }
    }
#pragma unroll
    for (int kk = 0; kk < D/16; ++kk) {
        uint32_t a[4], a2[4];
        if constexpr (D <= 128) {
#pragma unroll
            for (int x = 0; x < 4; ++x) { a[x] = qa[kk][x]; }
        } else {
            lod_ldsm_x4<false>(a, Qw + (lane % 16)*LQ + kk*16 + (lane / 16)*8);
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const half2 y = __hmul2(*(const half2 *) &a[x], *(const half2 *) &a[x]);
            a2[x] = *(const uint32_t *) &y;
        }
#pragma unroll
        for (int nb = 0; nb < RT/16; ++nb) {
            uint32_t b[4];
            lod_ldsm_x4<false>(b, Kt + (nb*16 + (lane / 16)*8 + lane % 8)*LQ + kk*16 + ((lane / 8) % 2)*8);
            lod_mma(s1[2*nb + 0], a, b[0], b[1]);
            lod_mma(s1[2*nb + 1], a, b[2], b[3]);
            if (var) {
                lod_ldsm_x4<false>(b, Vt + (nb*16 + (lane / 16)*8 + lane % 8)*LQ + kk*16 + ((lane / 8) % 2)*8);
                lod_mma(s2[2*nb + 0], a2, b[0], b[1]);
                lod_mma(s2[2*nb + 1], a2, b[2], b[3]);
            }
        }
    }
}

// coarse logit (dd + log n + corr) and the correction of one region
static __device__ __forceinline__ float lod_p_logit(const float s1, const float s2, const int n, const float logn, const bool var,
        const lod_attn_params & p, float * dd_out, float * corr_out) {
    const float dd = s1 * (p.scale / LOD_P_QS);
    float corr = 0.0f;
    if (var && n > 1) {
        float vv = 0.5f * p.scale * p.scale * s2 * (1.0f / (LOD_P_QS*LOD_P_QS));
        if (p.soft > 0.0f) {
            vv = vv / (1.0f + vv / p.soft);
        }
        corr = p.gamma * vv;
    }
    *dd_out = dd;
    *corr_out = corr;
    return dd + logn + corr;
}

// a ranks before b: larger key, then smaller index
static __device__ __forceinline__ bool lod_p_better(const float ka, const int ia, const float kb, const int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

template <int D, int QM, ggml_type TT>
static __global__ void __launch_bounds__(QM == 16 ? LOD_GMAX*WARP_SIZE : LOD_M32_NT) lod_psel_kernel(
        const char * __restrict__ q, const char * __restrict__ kc, const char * __restrict__ kvar,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p, const int64_t nb2) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int RT = lod_p_rt<D>(), LQ = D + 8;
    constexpr int NQB = QM/16;
    const int G  = p.H / p.n_kv_head, NW = G*NQB, NT = NW*WARP_SIZE;
    const int t0 = blockIdx.x*QM, kvh = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int g = lane / 4, c = lane % 4;
    const int h  = kvh*G + warp / NQB;
    const int q0 = (warp % NQB)*16;
    const int nt = min(QM, p.n_q - t0);
    const int R  = lod_pos(dyn, p, t0).R;
    const int K  = p.route_count;
    const bool var = kvar != nullptr;

    extern __shared__ __align__(16) char lod_psel_buf[];
    half  * Tb   = (half *) lod_psel_buf; // 2 buffers of [Kt RT rows | Vt RT rows]
    half  * Qs   = Tb + 2*2*RT*LQ; // D > 128
    float * tk_k = (float *) (Qs + (D <= 128 ? 0 : NW*16*LQ));
    int   * tk_i = (int *) (tk_k + NW*16*K);
    __shared__ float s_qr[LOD_P_MAXW*16];
    __shared__ int   s_n[2][RT];
    __shared__ float s_logn[2][RT];
    __shared__ int   s_ord[LOD_P_MAXW][LOD_P_MAXK];

    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;

    // route_norm: rms of the query rows
    for (int r = 0; r < 16; ++r) {
        float sq = 0.0f;
        if (q0 + r < nt) {
            const float * qrow = (const float *) (q + (int64_t) (t0 + q0 + r)*p.nbq2 + (int64_t) h*p.nbq1);
            for (int d = lane; d < D; d += WARP_SIZE) { sq += qrow[d]*qrow[d]; }
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) {
            s_qr[warp*16 + r] = (p.flags & LOD_F_ROUTE_NORM) ? sqrtf(fmaxf(sq / D, 1e-12f)) : 1.0f;
        }
    }
    for (int i = tid; i < NW*16*K; i += NT) {
        tk_k[i] = -INFINITY;
        tk_i[i] = INT_MAX;
    }
    uint32_t qa[D <= 128 ? D/16 : 1][4];
    lod_p_load_q<D, RT>(qa, Tb, Qs, q, p, t0, nt, h, q0, NW);
    const half * Qw = Qs + warp*16*LQ;

    const int ra = g, rb = g + 8;
    const float qra = s_qr[warp*16 + ra], qrb = s_qr[warp*16 + rb];
    const char * kt = kc + (int64_t) kvh*nb2;
    const char * vt = var ? kvar + (int64_t) kvh*nb2 : nullptr;
    const float rg = p.gamma != 0.0f ? p.rgamma / p.gamma : 0.0f;
    float wka = -INFINITY, wkb = -INFINITY; // K-th best of rows ra, rb: key, index, slot
    int   wia = INT_MAX, wib = INT_MAX, wsa = 0, wsb = 0;

    // scores, keys and top-K insertion of regions r0 .. r0 + RT
    auto step = [&](const half * Kt, const half * Vt, const int * sn, const float * slogn, const int r0) {
            float s1[RT/8][4], s2[RT/8][4];
            lod_p_scores<D, RT>(s1, s2, qa, Qw, Kt, Vt, var);
            float key[RT/8][4];
#pragma unroll
            for (int j = 0; j < RT/8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int rr = j*8 + 2*c + (e & 1);
                    float dd, corr;
                    const float L = lod_p_logit(s1[j][e], s2[j][e], sn[rr], slogn[rr], var, p, &dd, &corr);
                    const float qr = e < 2 ? qra : qrb;
                    key[j][e] = (p.flags & LOD_F_RERR) ? L + logf(corr + 0.5f) :
                        dd / qr + slogn[rr] + ((p.flags & LOD_F_SROUTE) ? corr * rg / qr : 0.0f);
                }
            }
            // insert into the rows' top K: the 4 lanes of a row take turns (8 independent rows per turn); every lane keeps the
            // K-th best of its two rows in registers, it only rises, so a candidate below it is never inserted
            uint32_t cand = 0;
#pragma unroll
            for (int j = 0; j < RT/8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = r0 + j*8 + 2*c + (e & 1);
                    const bool ok = r < R && lod_p_better(key[j][e], r, e < 2 ? wka : wkb, e < 2 ? wia : wib);
                    cand |= (ok ? 1u : 0u) << (j*4 + e);
                }
            }
            if (__any_sync(0xffffffff, cand != 0)) {
                for (int cc = 0; cc < 4; ++cc) {
                    if (c == cc) {
                        uint32_t m = cand;
                        while (m) {
                            const int bit = __ffs(m) - 1;
                            m &= m - 1;
                            const int j = bit / 4, e = bit % 4;
                            const int r = r0 + j*8 + 2*c + (e & 1);
                            float kx = 0.0f;
#pragma unroll
                            for (int jj = 0; jj < RT/8; ++jj) {
#pragma unroll
                                for (int ee = 0; ee < 4; ++ee) {
                                    kx = jj == j && ee == e ? key[jj][ee] : kx;
                                }
                            }
                            const bool  ia  = e < 2;
                            const int   ro  = warp*16 + (ia ? ra : rb);
                            if (!lod_p_better(kx, r, ia ? wka : wkb, ia ? wia : wib)) {
                                continue;
                            }
                            float * kk_ = tk_k + ro*K;
                            int   * ii_ = tk_i + ro*K;
                            const int slot = ia ? wsa : wsb;
                            kk_[slot] = kx;
                            ii_[slot] = r;
                            float wk = kk_[0];
                            int   wi = ii_[0], ws = 0;
                            for (int x = 1; x < K; ++x) {
                                if (lod_p_better(wk, wi, kk_[x], ii_[x])) { wk = kk_[x]; wi = ii_[x]; ws = x; }
                            }
                            if (ia) { wka = wk; wia = wi; wsa = ws; } else { wkb = wk; wib = wi; wsb = ws; }
                        }
                    }
                    const int src = (lane & ~3) | cc;
                    wka = __shfl_sync(0xffffffff, wka, src); wia = __shfl_sync(0xffffffff, wia, src); wsa = __shfl_sync(0xffffffff, wsa, src);
                    wkb = __shfl_sync(0xffffffff, wkb, src); wib = __shfl_sync(0xffffffff, wib, src); wsb = __shfl_sync(0xffffffff, wsb, src);
                }
            }
    };

    constexpr bool PIPE = TT == GGML_TYPE_Q8_0 && D <= 128; // raw rows copied two steps ahead, converted one step ahead
    if constexpr (PIPE) {
        char    * raw = (char *) (tk_i + NW*16*K); // 2 x [K rows | V rows], then 2 x (RT + 1) offsets
        int32_t * so  = (int32_t *) (raw + 2*2*RT*lod_row_bytes<GGML_TYPE_Q8_0, D>());
        auto issue = [&](const int x, const int r0) {
            char * kr = raw + x*2*RT*lod_row_bytes<GGML_TYPE_Q8_0, D>();
            lod_p_issue_raw<D, RT>(kr, kr + RT*lod_row_bytes<GGML_TYPE_Q8_0, D>(), so + x*(RT + 1), kt, vt, offs, r0, NT);
        };
        auto convert = [&](const int x, const int r0) {
            const char * kr = raw + x*2*RT*lod_row_bytes<GGML_TYPE_Q8_0, D>();
            half * Kt = Tb + x*2*RT*LQ;
            lod_p_convert_raw<D, RT>(Kt, Kt + RT*LQ, s_n[x], s_logn[x], kr, vt ? kr + RT*lod_row_bytes<GGML_TYPE_Q8_0, D>() : nullptr,
                so + x*(RT + 1), r0, R, NT);
        };
        const int nc = (R + RT - 1)/RT;
        if (nc > 0) { issue(0, 0); }
        cp_async_commit_group();
        if (nc > 1) { issue(1, RT); }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();
        if (nc > 0) { convert(0, 0); }
        cp_async_wait_group<0>();
        __syncthreads();
        for (int ci = 0; ci < nc; ++ci) {
            const int b = ci & 1;
            if (ci + 2 < nc) { issue(b, (ci + 2)*RT); }
            cp_async_commit_group();
            if (ci + 1 < nc) { convert(b ^ 1, (ci + 1)*RT); }
            const half * Kt = Tb + b*2*RT*LQ;
            step(Kt, Kt + RT*LQ, s_n[b], s_logn[b], ci*RT);
            cp_async_wait_group<0>();
            __syncthreads();
        }
    } else {
        constexpr bool AS = TT == GGML_TYPE_F16; // double-buffered asynchronous table copies
        if (R > 0 && AS) {
            lod_p_load_tables<D, RT, TT>(Tb, Tb + RT*LQ, nullptr, kt, vt, nullptr, p.R_max, 0, NT);
        }
        for (int r0 = 0, b = 0; r0 < R; r0 += RT, b ^= AS ? 1 : 0) {
            half * Kt = Tb + b*2*RT*LQ;
            half * Vt = Kt + RT*LQ;
            if (!AS) {
                lod_p_load_tables<D, RT, TT>(Kt, Vt, nullptr, kt, vt, nullptr, p.R_max, r0, NT);
            } else if (r0 + RT < R) {
                lod_p_load_tables<D, RT, TT>(Tb + (b ^ 1)*2*RT*LQ, Tb + (b ^ 1)*2*RT*LQ + RT*LQ, nullptr, kt, vt, nullptr, p.R_max, r0 + RT, NT);
            } else {
                cp_async_commit_group();
            }
            if (tid < RT) {
                const int r = r0 + tid;
                const int n = r < R ? offs[r + 1] - offs[r] : 0;
                s_n[b][tid]    = n;
                s_logn[b][tid] = n > 0 ? logf((float) n) : 0.0f;
            }
            if (AS) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
            step(Kt, Vt, s_n[b], s_logn[b], r0);
            __syncthreads();
        }
    }

    // rank order, then keep the regions that are not too large
    for (int r = 0; r < 16 && q0 + r < nt; ++r) {
        const int t  = t0 + q0 + r;
        const int ro = warp*16 + r;
        int32_t * sel = (int32_t *) (dst + ((int64_t) h*p.n_q + t)*p.row + p.off_sel);
        if (lod_pos(dyn, p, t).dense) {
            if (lane == 0) { sel[0] = 0; sel[1] = 1; }
            continue;
        }
        if (lane < K) {
            const float mk = tk_k[ro*K + lane];
            const int   mi = tk_i[ro*K + lane];
            int rank = 0;
            for (int x = 0; x < K; ++x) {
                const float xk = tk_k[ro*K + x];
                const int   xi = tk_i[ro*K + x];
                rank += lod_p_better(xk, xi, mk, mi) || (x < lane && xi == mi && lod_fkey(xk) == lod_fkey(mk));
            }
            s_ord[warp][rank] = mi;
        }
        __syncwarp();
        const int  rr = lane < K ? s_ord[warp][lane] : INT_MAX;
        const int  sz = rr < R ? offs[rr + 1] - offs[rr] : 0;
        const bool ok = rr < R && sz <= p.max_region;
        const uint32_t bal = __ballot_sync(0xffffffff, ok);
        const int pos = __popc(bal & ((1u << lane) - 1));
        if (ok) { sel[4 + pos] = rr; }
        if (!(p.flags & LOD_F_UNION)) {
            int inc = ok ? sz : 0;
#pragma unroll
            for (int off = 1; off < WARP_SIZE; off <<= 1) {
                const int y = __shfl_up_sync(0xffffffff, inc, off);
                if (lane >= off) { inc += y; }
            }
            if (ok) { sel[4 + LOD_MAXSEL + pos] = inc - sz; }
            if (lane == WARP_SIZE - 1) { sel[4 + LOD_MAXSEL + __popc(bal)] = inc; }
        }
        if (lane == 0) {
            sel[0] = __popc(bal);
            sel[1] = 0;
        }
        __syncwarp();
    }
#else
    GGML_UNUSED_VARS(q, kc, kvar, meta, dyn, dst, p, nb2);
    NO_DEVICE_CODE;
#endif
}

// prompt, three tiers: the queries of a tile pick pages from the pages of the tile's routed regions; a page opens
// when its logit is within delta (dyn[29]) of the best routed region of a (query, head) row of the tile; regions without pages open whole.
// grid (ceil(n_q/QM), n_kv_head), G*QM/16 warps; writes the tile lists (lod_ppg_at)
template <int D> static size_t lod_ppg_smem(const int G, const int QM, const int R_max, const int cmax) {
    constexpr int RT = lod_p_rt<D>();
    return (size_t) (2*RT + (D <= 128 ? 0 : G*QM))*(D + 8)*sizeof(half) + (size_t) (R_max + 31)/32*sizeof(uint32_t) +
           (size_t) LOD_PPG_UMAX*sizeof(int32_t) + (size_t) cmax*(2*sizeof(int32_t) + sizeof(int16_t)) + (size_t) cmax/32*sizeof(uint32_t);
}

template <int D, int QM, ggml_type TT>
static __global__ void __launch_bounds__(QM == 16 ? LOD_GMAX*WARP_SIZE : LOD_M32_NT) lod_ppg_kernel(
        const char * __restrict__ q, const char * __restrict__ kc, const char * __restrict__ kvar, const int32_t * __restrict__ meta,
        const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p, const int64_t nb2, const int cmax) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int RT = lod_p_rt<D>(), LQ = D + 8, NQB = QM/16, RB = lod_row_bytes<TT, D>();
    const int G  = p.H / p.n_kv_head, NW = G*NQB, NT = NW*WARP_SIZE;
    const int t0 = blockIdx.x*QM, kvh = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int g = lane / 4, c = lane % 4;
    const int h  = kvh*G + warp / NQB;
    const int q0 = (warp % NQB)*16;
    const int nt = min(QM, p.n_q - t0);
    const int R  = lod_pos(dyn, p, t0).R;
    const int cap = G*nt*LOD_PPG_S;

    extern __shared__ __align__(16) char lod_ppg_buf[];
    half     * Tb    = (half *) lod_ppg_buf; // [Kt RT rows | Vt RT rows]
    half     * Qs    = Tb + 2*RT*LQ;         // D > 128
    uint32_t * ub    = (uint32_t *) (Qs + (D <= 128 ? 0 : NW*16*LQ));
    int32_t  * u_r   = (int32_t *) (ub + (p.R_max + 31)/32);
    int32_t  * c_st  = u_r + LOD_PPG_UMAX;
    int32_t  * c_pid = c_st + cmax; // page id, or -1 - region for a region without pages
    uint32_t * obits = (uint32_t *) (c_pid + cmax);
    int16_t  * c_sz  = (int16_t *) (obits + cmax/32);
    __shared__ int   s_ws[LOD_M32_NT/WARP_SIZE];
    __shared__ int   s_n[RT];
    __shared__ float s_logn[RT];

    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;
    const int       P_max = dyn[LOD_DYN_PMAX];
    const int32_t * poffs = offs + p.meta_ne0 - (p.R_max + 1 + P_max);
    const int32_t * pids  = poffs + p.R_max + 1;

    // the tile's routed regions, in order
    for (int w = tid; w < (p.R_max + 31)/32; w += NT) { ub[w] = 0; }
    __syncthreads();
    for (int i = 0; i < nt; ++i) {
        const int32_t * sel = (const int32_t *) (dst + ((int64_t) (kvh*G)*p.n_q + t0 + i)*p.row + p.off_sel);
        const int n = sel[0];
        for (int j = tid; j < n; j += NT) {
            const int r = sel[4 + j];
            atomicOr(&ub[r / 32], 1u << (r % 32));
        }
    }
    __syncthreads();
    int n_u = 0, tot;
    for (int w0 = 0; w0 < (R + 31)/32; w0 += NT) {
        const int      w    = w0 + tid;
        const uint32_t bits = w < (R + 31)/32 ? ub[w] : 0u;
        int k = n_u + lod_scan_block(__popc(bits), s_ws, &tot, NT);
        for (uint32_t b = bits; b; b &= b - 1, ++k) {
            if (k < LOD_PPG_UMAX) { u_r[k] = 32*w + __ffs(b) - 1; }
        }
        n_u += tot;
    }
    __syncthreads();

    // candidates: the pages of the routed regions
    int nc = 0;
    if (n_u <= LOD_PPG_UMAX) {
        for (int j0 = 0; j0 < n_u; j0 += NT) {
            const int j = j0 + tid;
            int r = 0, st = 0, sz = 0, np = 0;
            if (j < n_u) {
                r  = u_r[j];
                st = offs[r];
                sz = offs[r + 1] - st;
                np = (sz + LOD_PAGE - 1)/LOD_PAGE;
                if (poffs[r + 1] - poffs[r] < np) { np = 0; } // pages not up to date: open the whole region
            }
            const int cnt = j < n_u ? max(np, 1) : 0;
            const int o   = nc + lod_scan_block(cnt, s_ws, &tot, NT);
            if (cnt > 0 && o + cnt <= cmax) {
                if (np == 0) {
                    c_st[o]  = st;
                    c_pid[o] = -1 - r;
                    c_sz[o]  = 0;
                } else {
                    for (int i = 0; i < np; ++i) {
                        c_st[o + i]  = st + LOD_PAGE*i;
                        c_pid[o + i] = pids[poffs[r] + i];
                        c_sz[o + i]  = (int16_t) min(LOD_PAGE, sz - LOD_PAGE*i);
                    }
                }
            }
            nc += tot;
        }
    }
    if (n_u > LOD_PPG_UMAX || nc > cmax || 4 + 4*nc > cap) {
        if (tid == 0) { *lod_ppg_at(dst, p, kvh, G, t0, nt, 0) = -1; }
        return;
    }
    for (int w = tid; w < (nc + 31)/32; w += NT) { obits[w] = 0; }

    uint32_t qa[D <= 128 ? D/16 : 1][4];
    lod_p_load_q<D, RT>(qa, Tb, Qs, q, p, t0, nt, h, q0, NW);
    const half * Qw = Qs + warp*16*LQ;
    const int  ra = q0 + g, rb = q0 + g + 8;
    const bool va = ra < nt && !lod_pos(dyn, p, t0 + ra).dense, vb = rb < nt && !lod_pos(dyn, p, t0 + rb).dense;
    unsigned long long pkp, pvp;
    memcpy(&pkp, dyn + LOD_DYN_PK,   sizeof(pkp));
    memcpy(&pvp, dyn + LOD_DYN_PVAR, sizeof(pvp));
    const char * pk  = (const char *) pkp + (int64_t) kvh*P_max*RB;
    const char * pv  = pvp ? (const char *) pvp + (int64_t) kvh*P_max*RB : nullptr;
    const bool   var = pv != nullptr;
    float delta;
    memcpy(&delta, dyn + 29, sizeof(delta));

    // pass 0: the best routed region logit of every row; pass 1: open the pages within delta of it
    const char * rk = kc + (int64_t) kvh*nb2;
    const char * rv = var && kvar ? kvar + (int64_t) kvh*nb2 : nullptr;
    float ma = -INFINITY, mb = -INFINITY;
    for (int pass = 0; pass < 2; ++pass) {
        const int n_it = pass == 0 ? n_u : nc;
        for (int c0 = 0; c0 < n_it; c0 += RT) {
            __syncthreads();
            for (int i = tid; i < RT*(D/32); i += NT) {
                const int j = i / (D/32), blk = i % (D/32), cc = c0 + j;
                half2 * kd = (half2 *) (Tb + j*LQ + 32*blk), * vd = (half2 *) (Tb + (RT + j)*LQ + 32*blk);
                const char * kr = nullptr, * vr = nullptr;
                if (cc < n_it) {
                    if (pass == 0) {
                        kr = rk + (int64_t) u_r[cc]*RB;
                        vr = rv ? rv + (int64_t) u_r[cc]*RB : nullptr;
                    } else if (c_pid[cc] >= 0) {
                        kr = pk + (int64_t) c_pid[cc]*RB;
                        vr = var ? pv + (int64_t) c_pid[cc]*RB : nullptr;
                    }
                }
                if (kr) {
                    lod_load32<TT>(kr, blk, kd);
                    if (vr) { lod_load32<TT>(vr, blk, vd); }
                } else {
#pragma unroll
                    for (int x = 0; x < 16; ++x) { kd[x] = __float2half2_rn(0.0f); vd[x] = __float2half2_rn(0.0f); }
                }
            }
            if (tid < RT) {
                const int cc = c0 + tid;
                int n = 0;
                if (cc < n_it) {
                    n = pass == 0 ? offs[u_r[cc] + 1] - offs[u_r[cc]] : c_pid[cc] >= 0 ? c_sz[cc] : 0;
                }
                s_n[tid]    = n;
                s_logn[tid] = n > 0 ? logf((float) n) : 0.0f;
            }
            __syncthreads();
            float s1[RT/8][4], s2[RT/8][4];
            lod_p_scores<D, RT>(s1, s2, qa, Qw, Tb, Tb + RT*LQ, var);
            float xa = -INFINITY, xb = -INFINITY;
#pragma unroll
            for (int j = 0; j < RT/8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int rr = j*8 + 2*c + (e & 1);
                    float dd, corr;
                    const float L  = lod_p_logit(s1[j][e], s2[j][e], s_n[rr], s_logn[rr], var, p, &dd, &corr);
                    const bool  ok = s_n[rr] > 0 && (e < 2 ? va : vb);
                    if (pass == 0) {
                        if (ok) {
                            if (e < 2) { xa = fmaxf(xa, L); } else { xb = fmaxf(xb, L); }
                        }
                    } else if (ok && L >= (e < 2 ? ma : mb) - delta) {
                        const int cc = c0 + rr;
                        atomicOr(&obits[cc / 32], 1u << (cc % 32));
                    }
                }
            }
            if (pass == 0) {
#pragma unroll
                for (int off = 1; off < 4; off <<= 1) {
                    xa = fmaxf(xa, __shfl_xor_sync(0xffffffff, xa, off));
                    xb = fmaxf(xb, __shfl_xor_sync(0xffffffff, xb, off));
                }
                ma = fmaxf(ma, xa);
                mb = fmaxf(mb, xb);
            }
        }
    }
    __syncthreads();

    // ordered lists: open segments from entry 4 (adjacent open pages merged), closed pages from entry 4 + 2*nc
    auto is_open = [&](const int cc) { return c_pid[cc] < 0 || ((obits[cc / 32] >> (cc % 32)) & 1u); };
    auto c_len   = [&](const int cc) { const int pid = c_pid[cc]; return pid >= 0 ? (int) c_sz[cc] : offs[-pid] - offs[-1 - pid]; };
    const int cb = 4 + 2*nc;
    int n_open = 0, n_cl = 0;
    for (int c0 = 0; c0 < nc; c0 += NT) {
        const int  cc = c0 + tid;
        const bool op = cc < nc && is_open(cc);
        const bool cl = cc < nc && !op;
        const bool sg = op && !(cc > 0 && is_open(cc - 1) && c_st[cc - 1] + c_len(cc - 1) == c_st[cc]);
        int t_o, t_c;
        const int oo = n_open + lod_scan_block(sg ? 1 : 0, s_ws, &t_o, NT);
        const int oc = n_cl   + lod_scan_block(cl ? 1 : 0, s_ws, &t_c, NT);
        if (sg) {
            int len = c_len(cc);
            for (int x = cc + 1; x < nc && is_open(x) && c_st[x - 1] + c_len(x - 1) == c_st[x]; ++x) { len += c_len(x); }
            *lod_ppg_at(dst, p, kvh, G, t0, nt, 4 + 2*oo)     = c_st[cc];
            *lod_ppg_at(dst, p, kvh, G, t0, nt, 4 + 2*oo + 1) = len;
        }
        if (cl) {
            *lod_ppg_at(dst, p, kvh, G, t0, nt, cb + 2*oc)     = c_pid[cc];
            *lod_ppg_at(dst, p, kvh, G, t0, nt, cb + 2*oc + 1) = c_sz[cc];
        }
        n_open += t_o;
        n_cl   += t_c;
    }
    if (tid == 0) {
        *lod_ppg_at(dst, p, kvh, G, t0, nt, 0) = n_open;
        *lod_ppg_at(dst, p, kvh, G, t0, nt, 1) = n_cl;
        *lod_ppg_at(dst, p, kvh, G, t0, nt, 2) = cb;
    }
#else
    GGML_UNUSED_VARS(q, kc, kvar, meta, dyn, dst, p, nb2, cmax);
    NO_DEVICE_CODE;
#endif
}

template <int D, int QM, ggml_type TT, bool PIPE>
static __global__ void __launch_bounds__(QM == 16 ? LOD_GMAX*WARP_SIZE : LOD_M32_NT) lod_psum_kernel(
        const char * __restrict__ q, const char * __restrict__ kc, const char * __restrict__ kvar,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p, const int64_t nb2) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int RT = lod_p_rt<D>(), LQ = D + 8, LV = RT + 8;
    constexpr int NQB = QM/16;
    const int G  = p.H / p.n_kv_head, NW = G*NQB, NT = NW*WARP_SIZE;
    const int t0 = blockIdx.x*QM, kvh = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int g = lane / 4, c = lane % 4;
    const int h  = kvh*G + warp / NQB;
    const int q0 = (warp % NQB)*16;
    const int nt = min(QM, p.n_q - t0);
    const int R  = lod_pos(dyn, p, t0).R;
    const bool var = kvar != nullptr;

    extern __shared__ __align__(16) char lod_psum_buf[];
    constexpr int NB = TT == GGML_TYPE_F16 || PIPE ? lod_psum_nbuf<D>() : 1;
    static_assert(!PIPE || (TT == GGML_TYPE_Q8_0 && lod_psum_nbuf<D>() == 2), "psum: the pipelined path needs Q8_0 tables and 2 buffers");
    half * Tb = (half *) lod_psum_buf; // NB buffers of [Kt RT rows | Vt RT rows]
    half * Qs = Tb + NB*2*RT*LQ; // D > 128
    half * Mb = Qs + (D <= 128 ? 0 : NW*16*LQ); // NB buffers of mean values [D][LV]
    auto * qmask = (std::conditional_t<QM <= 16, uint16_t, uint32_t> *) (Mb + NB*D*LV);
    __shared__ int   s_n[2][RT];
    __shared__ float s_logn[2][RT];
    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;

    lod_tile_qmask<QM>(qmask, dst, dyn, p, t0, nt, kvh, G, R, NT, false);

    uint32_t qa[D <= 128 ? D/16 : 1][4];
    lod_p_load_q<D, RT>(qa, Tb, Qs, q, p, t0, nt, h, q0, NW);
    const half * Qw = Qs + warp*16*LQ;

    const int  ra = q0 + g, rb = q0 + g + 8;
    const bool va = ra < nt && !lod_pos(dyn, p, t0 + ra).dense, vb = rb < nt && !lod_pos(dyn, p, t0 + rb).dense;
    const char * kt = kc + (int64_t) kvh*nb2;
    const char * vt = var ? kvar + (int64_t) kvh*nb2 : nullptr;
    unsigned long long vp;
    memcpy(&vp, dyn + 16, sizeof(vp));
    const half * mv = (const half *) vp + (int64_t) kvh*D*p.R_max;

    float o[D/8][4];
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    // scores and the closed regions' mean values (flash-style) of regions r0 .. r0 + RT
    // lim >= 0: closed pages r0 .. lim of the tile's page list instead of regions
    auto step = [&](const half * Kt, const half * Vt, const half * Ms, const int * sn, const float * slogn, const int r0, const int lim) {
            float sc[RT/8][4], s2[RT/8][4];
            lod_p_scores<D, RT>(sc, s2, qa, Qw, Kt, Vt, var);
            float xa = -INFINITY, xb = -INFINITY;
#pragma unroll
            for (int j = 0; j < RT/8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int rr = j*8 + 2*c + (e & 1);
                    const int r  = r0 + rr;
                    float dd, corr;
                    const float L = lod_p_logit(sc[j][e], s2[j][e], sn[rr], slogn[rr], var, p, &dd, &corr);
                    const bool ok = (lim >= 0 ? r < lim : r < R && !((qmask[r] >> (e < 2 ? ra : rb)) & 1u)) && (e < 2 ? va : vb);
                    sc[j][e] = ok ? L : -INFINITY;
                }
                xa = fmaxf(xa, fmaxf(sc[j][0], sc[j][1]));
                xb = fmaxf(xb, fmaxf(sc[j][2], sc[j][3]));
            }
#pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffff, xa, off));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffff, xb, off));
            }
            const float na = fmaxf(ma, xa), nb_ = fmaxf(mb, xb);
            const float fa = na  == -INFINITY ? 1.0f : expf(ma - na);
            const float fb = nb_ == -INFINITY ? 1.0f : expf(mb - nb_);
            ma = na;
            mb = nb_;
            la *= fa;
            lb *= fb;
#pragma unroll
            for (int j = 0; j < D/8; ++j) {
                o[j][0] *= fa; o[j][1] *= fa;
                o[j][2] *= fb; o[j][3] *= fb;
            }
            uint32_t pf[RT/16][4];
#pragma unroll
            for (int j = 0; j < RT/8; ++j) {
                float pv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float m = e < 2 ? ma : mb;
                    pv[e] = sc[j][e] == -INFINITY ? 0.0f : expf(sc[j][e] - m);
                }
                la += pv[0] + pv[1];
                lb += pv[2] + pv[3];
                const half2 h01 = __floats2half2_rn(pv[0], pv[1]);
                const half2 h23 = __floats2half2_rn(pv[2], pv[3]);
                pf[j/2][(j % 2)*2 + 0] = *(const uint32_t *) &h01;
                pf[j/2][(j % 2)*2 + 1] = *(const uint32_t *) &h23;
            }
#pragma unroll
            for (int kk = 0; kk < RT/16; ++kk) {
#pragma unroll
                for (int nd = 0; nd < D/16; ++nd) {
                    uint32_t b[4];
                    lod_ldsm_x4<false>(b, Ms + (nd*16 + (lane / 16)*8 + lane % 8)*LV + kk*16 + ((lane / 8) % 2)*8);
                    lod_mma(o[2*nd + 0], pf[kk], b[0], b[1]);
                    lod_mma(o[2*nd + 1], pf[kk], b[2], b[3]);
                }
            }
    };

    if constexpr (PIPE) {
        // raw table rows copied two steps ahead, converted (and mean values copied) one step ahead
        constexpr int RB = lod_row_bytes<GGML_TYPE_Q8_0, D>();
        // after the query masks, 8-byte aligned: 2 x [K rows | V rows], 2 x (RT + 1) offsets
        char    * raw = (char *) (((uintptr_t) (qmask + p.R_max + 2) + 7) & ~(uintptr_t) 7);
        int32_t * so  = (int32_t *) (raw + 2*2*RT*RB);
        auto issue = [&](const int x, const int r0) {
            char * kr = raw + x*2*RT*RB;
            lod_p_issue_raw<D, RT>(kr, kr + RT*RB, so + x*(RT + 1), kt, vt, offs, r0, NT);
        };
        auto convert = [&](const int x, const int r0) {
            const char * kr = raw + x*2*RT*RB;
            half * Kt = Tb + x*2*RT*LQ;
            lod_p_convert_raw<D, RT>(Kt, Kt + RT*LQ, s_n[x], s_logn[x], kr, vt ? kr + RT*RB : nullptr, so + x*(RT + 1), r0, R, NT);
        };
        const int nc = (R + RT - 1)/RT;
        if (nc > 0) {
            issue(0, 0);
            lod_p_issue_means<D, RT>(Mb, mv, p.R_max, 0, NT);
        }
        cp_async_commit_group();
        if (nc > 1) { issue(1, RT); }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();
        if (nc > 0) { convert(0, 0); }
        cp_async_wait_group<0>();
        __syncthreads();
        for (int ci = 0; ci < nc; ++ci) {
            const int b = ci & 1;
            if (ci + 2 < nc) { issue(b, (ci + 2)*RT); }
            if (ci + 1 < nc) { lod_p_issue_means<D, RT>(Mb + (b ^ 1)*D*LV, mv, p.R_max, (ci + 1)*RT, NT); }
            cp_async_commit_group();
            if (ci + 1 < nc) { convert(b ^ 1, (ci + 1)*RT); }
            const half * Kt = Tb + b*2*RT*LQ;
            step(Kt, Kt + RT*LQ, Mb + b*D*LV, s_n[b], s_logn[b], ci*RT, -1);
            cp_async_wait_group<0>();
            __syncthreads();
        }
    } else {
        if (R > 0 && NB == 2) {
            lod_p_load_tables<D, RT, TT>(Tb, Tb + RT*LQ, Mb, kt, vt, mv, p.R_max, 0, NT);
        }
        for (int r0 = 0, b = 0; r0 < R; r0 += RT, b ^= NB - 1) {
            half * Kt = Tb + b*2*RT*LQ;
            half * Vt = Kt + RT*LQ;
            half * Ms = Mb + b*D*LV;
            if (NB == 1) {
                lod_p_load_tables<D, RT, TT>(Kt, Vt, Ms, kt, vt, mv, p.R_max, r0, NT);
            } else if (r0 + RT < R) {
                half * Kn = Tb + (b ^ 1)*2*RT*LQ;
                lod_p_load_tables<D, RT, TT>(Kn, Kn + RT*LQ, Mb + (b ^ 1)*D*LV, kt, vt, mv, p.R_max, r0 + RT, NT);
            } else {
                cp_async_commit_group();
            }
            if (tid < RT) {
                const int r = r0 + tid;
                const int n = r < R ? offs[r + 1] - offs[r] : 0;
                s_n[b][tid]    = n;
                s_logn[b][tid] = n > 0 ? logf((float) n) : 0.0f;
            }
            if (NB == 1) {
                cp_async_wait_group<0>();
            } else {
                cp_async_wait_group<1>();
            }
            __syncthreads();
            step(Kt, Vt, Ms, s_n[b], s_logn[b], r0, -1);
            __syncthreads();
        }
    }

    // prompt pages: the closed pages of the tile's routed regions, one summary each
    const int pg_n = (p.flags & LOD_F_PPAGE) ? *lod_ppg_at(dst, p, kvh, G, t0, nt, 0) : -1;
    if (pg_n >= 0) {
        const int n_cl = *lod_ppg_at(dst, p, kvh, G, t0, nt, 1), cb = *lod_ppg_at(dst, p, kvh, G, t0, nt, 2);
        const int P_max = dyn[LOD_DYN_PMAX];
        constexpr int RB = lod_row_bytes<TT, D>();
        unsigned long long pkp, pvp, pmp;
        memcpy(&pkp, dyn + LOD_DYN_PK,   sizeof(pkp));
        memcpy(&pvp, dyn + LOD_DYN_PVAR, sizeof(pvp));
        memcpy(&pmp, dyn + LOD_DYN_PV,   sizeof(pmp));
        const char * pk = (const char *) pkp + (int64_t) kvh*P_max*RB;
        const char * pv = var && pvp ? (const char *) pvp + (int64_t) kvh*P_max*RB : nullptr;
        const char * pm = (const char *) pmp + (int64_t) kvh*P_max*RB;
        half * Kt = Tb, * Vt = Tb + RT*LQ, * Ms = Mb;
        for (int c0 = 0; c0 < n_cl; c0 += RT) {
            for (int i = tid; i < RT*(D/32); i += NT) {
                const int j = i / (D/32), blk = i % (D/32), cc = c0 + j;
                const int pid = cc < n_cl ? *lod_ppg_at(dst, p, kvh, G, t0, nt, cb + 2*cc) : -1;
                half2 * kd = (half2 *) (Kt + j*LQ + 32*blk), * vd = (half2 *) (Vt + j*LQ + 32*blk);
                if (pid >= 0) {
                    lod_load32<TT>(pk + (int64_t) pid*RB, blk, kd);
                    if (pv) { lod_load32<TT>(pv + (int64_t) pid*RB, blk, vd); }
                } else {
#pragma unroll
                    for (int x = 0; x < 16; ++x) { kd[x] = __float2half2_rn(0.0f); vd[x] = __float2half2_rn(0.0f); }
                }
            }
            for (int i = tid; i < RT*(D/32); i += NT) {
                const int j = i / (D/32), blk = i % (D/32), cc = c0 + j;
                const int pid = cc < n_cl ? *lod_ppg_at(dst, p, kvh, G, t0, nt, cb + 2*cc) : -1;
                half2 m2[16];
                if (pid >= 0) {
                    lod_load32<TT>(pm + (int64_t) pid*RB, blk, m2);
                } else {
#pragma unroll
                    for (int x = 0; x < 16; ++x) { m2[x] = __float2half2_rn(0.0f); }
                }
#pragma unroll
                for (int x = 0; x < 16; ++x) {
                    Ms[(32*blk + 2*x)*LV + j]     = __low2half(m2[x]);
                    Ms[(32*blk + 2*x + 1)*LV + j] = __high2half(m2[x]);
                }
            }
            if (tid < RT) {
                const int cc = c0 + tid;
                const int n  = cc < n_cl ? *lod_ppg_at(dst, p, kvh, G, t0, nt, cb + 2*cc + 1) : 0;
                s_n[0][tid]    = n;
                s_logn[0][tid] = n > 0 ? logf((float) n) : 0.0f;
            }
            __syncthreads();
            step(Kt, Vt, Ms, s_n[0], s_logn[0], c0, n_cl);
            __syncthreads();
        }
    }

#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        la += __shfl_xor_sync(0xffffffff, la, off);
        lb += __shfl_xor_sync(0xffffffff, lb, off);
    }
    const int64_t slot = p.off_part + (int64_t) (p.n_split + p.tiled)*(D + 2);
    float * parta = dst + ((int64_t) h*p.n_q + t0 + ra)*p.row + slot;
    float * partb = dst + ((int64_t) h*p.n_q + t0 + rb)*p.row + slot;
    const bool wa = ra < nt, wb = rb < nt;
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        if (wa) { parta[2 + j*8 + 2*c] = o[j][0]; parta[2 + j*8 + 2*c + 1] = o[j][1]; }
        if (wb) { partb[2 + j*8 + 2*c] = o[j][2]; partb[2 + j*8 + 2*c + 1] = o[j][3]; }
    }
    if (c == 0) {
        if (wa) { parta[0] = la > 0.0f ? ma : -INFINITY; parta[1] = la; }
        if (wb) { partb[0] = lb > 0.0f ? mb : -INFINITY; partb[1] = lb; }
    }
#else
    GGML_UNUSED_VARS(q, kc, kvar, meta, dyn, dst, p, nb2);
    NO_DEVICE_CODE;
#endif
}

// merge the splits and add the closed summaries: one block per (token, head)
// top-K of x[0, n) by (value desc, index asc) into the bitmask bits (bits must be clear); block of LOD_NT threads
static __device__ void lod_topk_mark(const float * x, const int n, const int K, uint32_t * bits) {
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    __shared__ int      hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_need;
    __shared__ int      tmp[LOD_NW];
    if (K <= 0) {
        return;
    }
    if (K >= n) {
        for (int i = tid; i < n; i += LOD_NT) { atomicOr(&bits[i / 32], 1u << (i % 32)); }
        __syncthreads();
        return;
    }
    if (tid == 0) { s_prefix = 0; s_need = K; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += LOD_NT) { hist[i] = 0; }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t hmask  = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int i = tid; i < n; i += LOD_NT) {
            const uint32_t key = lod_fkey(x[i]);
            if ((key & hmask) == prefix) { atomicAdd(&hist[(key >> shift) & 0xff], 1); }
        }
        __syncthreads();
        if (warp == 0) {
            const int need = s_need;
            int c[256/WARP_SIZE], sum = 0;
#pragma unroll
            for (int j = 0; j < 256/WARP_SIZE; ++j) { c[j] = hist[255 - (256/WARP_SIZE)*lane - j]; sum += c[j]; }
            int inc = sum;
#pragma unroll
            for (int off = 1; off < WARP_SIZE; off <<= 1) {
                const int o = __shfl_up_sync(0xffffffff, inc, off);
                if (lane >= off) { inc += o; }
            }
            int acc = inc - sum;
            if (acc < need && inc >= need) {
                int j = 0;
                while (acc + c[j] < need) { acc += c[j]; ++j; }
                s_need   = need - acc;
                s_prefix = prefix | ((uint32_t) (255 - (256/WARP_SIZE)*lane - j) << shift);
            }
        }
        __syncthreads();
    }
    // keys above the K-th key, then the first s_need keys equal to it in index order
    const uint32_t thr = s_prefix;
    int left = s_need;
    for (int i0 = 0; i0 < n; i0 += LOD_NT) {
        const int i = i0 + tid;
        const uint32_t key = i < n ? lod_fkey(x[i]) : 0u;
        const bool eq = i < n && key == thr;
        int n_eq;
        const int rk = lod_block_scan(eq ? 1 : 0, tmp, &n_eq);
        if (i < n && (key > thr || (eq && rk < left))) {
            atomicOr(&bits[i / 32], 1u << (i % 32));
        }
        left -= n_eq;
        if (left <= 0 && i0 + LOD_NT < n) {
            // the rest only needs the keys above the threshold
            for (int j = i0 + LOD_NT + tid; j < n; j += LOD_NT) {
                if (lod_fkey(x[j]) > thr) { atomicOr(&bits[j / 32], 1u << (j % 32)); }
            }
            break;
        }
    }
    __syncthreads();
}

// decode, three tiers, for the heads of one kv group, after the route kernel. Scratch of the first row of the group:
struct lod_pg_scratch {
    float    * lg;                     // candidate logits of head 0 (head g: + g*n_q*row)
    int32_t  * st, * len, * pid, * reg; // candidate key start, key count, page id (or -1: whole region), region
    int32_t  * seg_st, * seg_pre, * seg_cs, * seg_cn, * n_seg; // opened segments (before them: union regions, candidate base)
    int32_t  * nc, * nu, * paged;      // candidate count, union region count, 1: candidates are pages
    uint32_t * obits;                  // [LOD_PG_CMAX/32] opened candidates
};

static __device__ __forceinline__ lod_pg_scratch lod_pg(float * orow0, const lod_attn_params & p) {
    lod_pg_scratch x;
    x.lg      = orow0 + p.off_pg;
    x.st      = (int32_t *) (x.lg + LOD_PG_CMAX);
    x.len     = x.st  + LOD_PG_CMAX;
    x.pid     = x.len + LOD_PG_CMAX;
    x.reg     = x.pid + LOD_PG_CMAX;
    x.seg_st  = x.reg + LOD_PG_CMAX;
    x.seg_pre = x.seg_st  + LOD_MAXSEG;
    x.seg_cs  = x.seg_pre + LOD_MAXSEG + 1;
    x.seg_cn  = x.seg_cs  + LOD_MAXSEG;
    x.n_seg   = x.seg_cn  + LOD_MAXSEG;
    x.nc      = x.n_seg + 1;
    x.nu      = x.nc + 1;
    x.paged   = x.nu + 1;
    x.obits   = (uint32_t *) (x.paged + 1);
    return x;
}

// 1/5: the union of the group's routed regions and the candidate base of each (its pages, or 1 for the whole region,
// all whole if too many): grid (n_q, n_kv_head)
static __global__ void __launch_bounds__(LOD_NT) lod_page_cand_kernel(
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    float * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const lod_pg_scratch x = lod_pg(orow0, p);
    if (pi.dense) {
        if (tid == 0) { *x.n_seg = 0; *x.nc = 0; }
        return;
    }
    const int R     = pi.R;
    const int P_max = dyn[LOD_DYN_PMAX];
    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * poffs = offs + p.meta_ne0 - (p.R_max + 1 + P_max);

    extern __shared__ uint32_t pg_bits[]; // R_max bits
    __shared__ int u_ids[LOD_MAXSEG];
    __shared__ int tmp[LOD_NW];

    for (int w = tid; w < LOD_PG_CMAX/32; w += LOD_NT) { x.obits[w] = 0; }
    const int W = (R + 31) / 32;
    for (int w = tid; w < W; w += LOD_NT) { pg_bits[w] = 0; }
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        const int32_t * sel = (const int32_t *) (orow0 + (int64_t) g*p.n_q*p.row + p.off_sel);
        for (int j = tid; j < sel[0]; j += LOD_NT) {
            const int r = sel[4 + j];
            atomicOr(&pg_bits[r / 32], 1u << (r % 32));
        }
    }
    __syncthreads();
    int n_u;
    {
        const int per = (W + LOD_NT - 1) / LOD_NT;
        const int w0 = min(W, tid*per), w1 = min(W, w0 + per);
        int cnt = 0;
        for (int w = w0; w < w1; ++w) { cnt += __popc(pg_bits[w]); }
        int o = lod_block_scan(cnt, tmp, &n_u);
        for (int w = w0; w < w1; ++w) {
            uint32_t b = pg_bits[w];
            while (b) {
                if (o < LOD_MAXSEG) { u_ids[o] = 32*w + __ffs(b) - 1; }
                o++;
                b &= b - 1;
            }
        }
        n_u = min(n_u, LOD_MAXSEG);
    }
    __syncthreads();

    // 4 union regions per thread (n_u <= LOD_MAXSEG = 4*LOD_NT)
    int np[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = 4*tid + i;
        np[i] = 0;
        if (j < n_u) {
            // the last page of a region is empty when the size is a multiple of LOD_PAGE
            const int r = u_ids[j];
            np[i] = min(poffs[r + 1] - poffs[r], (offs[r + 1] - offs[r] + LOD_PAGE - 1) / LOD_PAGE);
        }
    }
    // the VRAM cache counts the opens of the regions without pages here, of the pages in the segment kernel
    unsigned long long ctp;
    memcpy(&ctp, dyn + 10, sizeof(ctp));
    if (ctp) {
        int32_t * hits = (int32_t *) ctp + kvh*lod_ct_stride(dyn, p.R_max) + 2*p.R_max;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (4*tid + i < n_u && np[i] == 0) { atomicAdd(&hits[u_ids[4*tid + i]], 1); }
        }
    }
    int nc = 0;
    bool paged = true;
    for (int pass = 0; pass < 2; ++pass) {
        paged = pass == 0;
        int cnt[4], sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            cnt[i] = 4*tid + i < n_u ? (paged && np[i] > 0 ? np[i] : 1) : 0;
            sum += cnt[i];
        }
        int b = lod_block_scan(sum, tmp, &nc);
        if (nc > LOD_PG_CMAX) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4*tid + i;
            if (j < n_u) {
                x.seg_st[j]  = u_ids[j];
                x.seg_pre[j] = b;
            }
            b += cnt[i];
        }
        break;
    }
    if (tid == 0) {
        x.seg_pre[n_u] = nc;
        *x.nc    = nc;
        *x.nu    = n_u;
        *x.paged = paged;
    }
}

// four consecutive values d0..d0+3 of a table row (F16 or Q8_0)
static __device__ __forceinline__ void lod_load4(const char * row, const int d0, const bool q8, float * out) {
    if (q8) {
        const block_q8_0 * b = (const block_q8_0 *) row + d0/QK8_0;
        const float d = __half2float(b->d);
        // blocks are 34 bytes: the quants are only 2-byte aligned
        const char2 c0 = *(const char2 *) (b->qs + d0 % QK8_0), c1 = *(const char2 *) (b->qs + d0 % QK8_0 + 2);
        out[0] = d*c0.x; out[1] = d*c0.y; out[2] = d*c1.x; out[3] = d*c1.y;
    } else {
        const uint2 u = *(const uint2 *) (row + 2*d0);
        const float2 a = __half22float2(*(const half2 *) &u.x), b = __half22float2(*(const half2 *) &u.y);
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    }
}

// 2/5: the candidates and the page logits of every head: grid (n_q, n_kv_head, LOD_PG_ZS), one warp per candidate
// (its union region found by binary search), 4 dims per lane
template <int D>
static __global__ void __launch_bounds__(LOD_X_NT) lod_page_score_kernel(
        const char * __restrict__ q, const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn,
        float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    if (pi.dense) {
        return;
    }
    float * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const lod_pg_scratch x = lod_pg(orow0, p);
    const int  n_u   = *x.nu;
    const int  nc    = *x.nc;
    const bool paged = *x.paged;
    constexpr int NL = D / (4*WARP_SIZE) > 0 ? D / (4*WARP_SIZE) : 1; // 4-value groups per lane
    __shared__ float q_s[LOD_GMAX][D];
    __shared__ int   ub_s[LOD_MAXSEG + 1];
    for (int i = tid; i < G*D; i += LOD_X_NT) {
        const int g = i / D, d = i % D;
        q_s[g][d] = ((const float *) (q + (int64_t) t*p.nbq2 + (int64_t) (kvh*G + g)*p.nbq1))[d];
    }
    for (int j = tid; j <= n_u; j += LOD_X_NT) { ub_s[j] = x.seg_pre[j]; }
    __syncthreads();
    const int P_max = dyn[LOD_DYN_PMAX];
    const bool q8 = dyn[LOD_DYN_PQ8] != 0;
    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * poffs = offs + p.meta_ne0 - (p.R_max + 1 + P_max);
    const int32_t * pids  = poffs + p.R_max + 1;
    unsigned long long pkp, pvp;
    memcpy(&pkp, dyn + LOD_DYN_PK,   sizeof(pkp));
    memcpy(&pvp, dyn + LOD_DYN_PVAR, sizeof(pvp));
    const int64_t rb = q8 ? (int64_t) (D/QK8_0)*sizeof(block_q8_0) : (int64_t) D*sizeof(half);
    const char * pk = (const char *) pkp + (int64_t) kvh*P_max*rb;
    const char * pv = pvp ? (const char *) pvp + (int64_t) kvh*P_max*rb : nullptr;
    for (int c = blockIdx.z*LOD_X_NW + warp; c < nc; c += gridDim.z*LOD_X_NW) {
        // last j with ub_s[j] <= c
        int lo = 0, hi = n_u - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (ub_s[mid] <= c) { lo = mid; } else { hi = mid - 1; }
        }
        const int j = lo, i = c - ub_s[j], m = ub_s[j + 1] - ub_s[j];
        const int r = x.seg_st[j];
        const int o_r = offs[r], n_r = offs[r + 1] - o_r;
        if (!paged || m == 1) {
            if (lane == 0) { x.st[c] = o_r; x.len[c] = n_r; x.pid[c] = -1; x.reg[c] = r; }
            if (lane < G) {
                float * og = orow0 + (int64_t) lane*p.n_q*p.row;
                og[p.off_pg + c] = og[r];
            }
            continue;
        }
        const int pid = pids[poffs[r] + i];
        const int n = min(LOD_PAGE, n_r - LOD_PAGE*i);
        if (lane == 0) { x.st[c] = o_r + LOD_PAGE*i; x.len[c] = n; x.pid[c] = pid; x.reg[c] = r; }
        float kx[NL][4], vx[NL][4];
#pragma unroll
        for (int l = 0; l < NL; ++l) {
            const int d0 = 4*(l*WARP_SIZE + lane);
            if (d0 < D) {
                lod_load4(pk + pid*rb, d0, q8, kx[l]);
                if (pv) { lod_load4(pv + pid*rb, d0, q8, vx[l]); } else { vx[l][0] = vx[l][1] = vx[l][2] = vx[l][3] = 0.0f; }
            }
        }
#pragma unroll
        for (int g = 0; g < LOD_GMAX; ++g) {
            if (g >= G) {
                break;
            }
            float a = 0.0f, e2 = 0.0f;
#pragma unroll
            for (int l = 0; l < NL; ++l) {
                const int d0 = 4*(l*WARP_SIZE + lane);
                if (d0 < D) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float qx = q_s[g][d0 + e];
                        a  += qx*kx[l][e];
                        e2 += qx*qx*vx[l][e];
                    }
                }
            }
            a  = warp_reduce_sum(a);
            e2 = warp_reduce_sum(e2);
            if (lane == 0) {
                float corr = 0.0f;
                if (pv && n > 1) {
                    float vv = 0.5f * p.scale * p.scale * e2;
                    if (p.soft > 0.0f) {
                        vv = vv / (1.0f + vv / p.soft);
                    }
                    corr = p.gamma * vv;
                }
                orow0[(int64_t) g*p.n_q*p.row + p.off_pg + c] = a * p.scale + logf((float) n) + corr;
            }
        }
    }
}

// 3/5: every head opens its best pages_per_query candidates: grid (n_q, n_kv_head, G)
static __global__ void __launch_bounds__(LOD_NT) lod_page_topk_kernel(const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, kvh = blockIdx.y, g = blockIdx.z, tid = threadIdx.x;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    if (pi.dense) {
        return;
    }
    float * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const lod_pg_scratch x = lod_pg(orow0, p);
    const int nc = *x.nc;
    __shared__ uint32_t bits[LOD_PG_CMAX/32];
    for (int w = tid; w < LOD_PG_CMAX/32; w += LOD_NT) { bits[w] = 0; }
    __syncthreads();
    lod_topk_mark(x.lg + (int64_t) g*p.n_q*p.row, nc, dyn[LOD_DYN_PB], bits);
    for (int w = tid; w < (nc + 31)/32; w += LOD_NT) {
        if (bits[w]) { atomicOr(&x.obits[w], bits[w]); }
    }
}

// 4/5: the group reads the union of the opened candidates (segments); the union regions get -inf coarse logits:
// grid (n_q, n_kv_head)
static __global__ void __launch_bounds__(LOD_NT) lod_page_seg_kernel(
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    if (pi.dense) {
        return;
    }
    float * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const lod_pg_scratch x = lod_pg(orow0, p);
    const int nc = *x.nc;
    const int32_t * offs = meta + (int64_t) kvh*p.meta_ne0;
    unsigned long long ctp;
    memcpy(&ctp, dyn + 10, sizeof(ctp));
    int32_t * ctab = ctp ? (int32_t *) ctp + kvh*lod_ct_stride(dyn, p.R_max) : nullptr;
    const int P_max = dyn[LOD_DYN_PMAX];
    __shared__ int tmp[LOD_NW];

    const int per = (nc + LOD_NT - 1) / LOD_NT;
    const int c0 = min(nc, tid*per), c1 = min(nc, c0 + per);
    int cnt = 0, len = 0;
    for (int c = c0; c < c1; ++c) {
        if (x.obits[c / 32] & (1u << (c % 32))) { cnt++; len += x.len[c]; }
    }
    int n_seg, n_key;
    int o = lod_block_scan(cnt, tmp, &n_seg);
    int k = lod_block_scan(len, tmp, &n_key);
    for (int c = c0; c < c1; ++c) {
        if (x.obits[c / 32] & (1u << (c % 32))) {
            if (o < LOD_MAXSEG) {
                const int r = x.reg[c], pid = x.pid[c];
                x.seg_st[o]  = x.st[c];
                x.seg_pre[o] = k;
                if (!ctab) {
                    x.seg_cs[o] = 0;
                    x.seg_cn[o] = 0;
                } else if (pid >= 0) {
                    const int ps = ctab[3*p.R_max + pid];
                    x.seg_cs[o] = ps - 1;
                    x.seg_cn[o] = ps > 0 ? x.len[c] : 0;
                    atomicAdd(&ctab[3*p.R_max + P_max + pid], 1);
                } else {
                    x.seg_cs[o] = ctab[r];
                    x.seg_cn[o] = ctab[p.R_max + r];
                }
            }
            o++;
            k += x.len[c];
        }
    }
    if (tid == 0) {
        *x.n_seg = min(n_seg, LOD_MAXSEG);
        x.seg_pre[min(n_seg, LOD_MAXSEG)] = n_key;
    }
    // the union regions are covered by the candidates
    for (int c = tid; c < nc; c += LOD_NT) {
        if (c == 0 || x.reg[c] != x.reg[c - 1]) {
            for (int g = 0; g < G; ++g) {
                orow0[(int64_t) g*p.n_q*p.row + x.reg[c]] = -INFINITY;
            }
        }
    }
    if (tid < G) {
        ((int32_t *) (orow0 + (int64_t) tid*p.n_q*p.row + p.off_sel))[0] = 0;
    }
}

// 5/5: the closed candidates' summaries: grid (n_q, n_kv_head, LOD_PG_NZ), every chunk of candidates writes its own
// partial slot n_split + z of every head
template <int D>
static __global__ void __launch_bounds__(D) lod_page_sum_kernel(const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    constexpr int NW = D / WARP_SIZE;
    constexpr int CH = LOD_PG_CMAX / LOD_PG_NZ;
    const int t = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z, d = threadIdx.x, lane = d % WARP_SIZE, warp = d / WARP_SIZE;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    float * orow0 = dst + ((int64_t) (kvh*G)*p.n_q + t)*p.row;
    const lod_pg_scratch x = lod_pg(orow0, p);
    const int nc = pi.dense ? 0 : *x.nc;
    const int ch = (nc + LOD_PG_NZ - 1) / LOD_PG_NZ;
    const int c0 = min(nc, z*ch), n = min(nc, c0 + ch) - c0;

    __shared__ float w_s[LOD_GMAX][CH];
    __shared__ int   v_s[CH];  // closed: page id, or -1 - region; opened: skipped
    __shared__ int   cnt_s[NW];
    __shared__ float red[LOD_GMAX][NW];
    __shared__ float m_s[LOD_GMAX], s_s[LOD_GMAX];

    // compact the closed candidates (in order) and their logits; max of every head
    float mx[LOD_GMAX];
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) { mx[g] = -INFINITY; }
    int nk = 0;
    for (int i0 = 0; i0 < n; i0 += D) {
        const int i = i0 + d, c = c0 + i;
        const bool closed = i < n && !(x.obits[c / 32] & (1u << (c % 32)));
        const uint32_t bal = __ballot_sync(0xffffffff, closed);
        __syncthreads();
        if (lane == 0) { cnt_s[warp] = __popc(bal); }
        __syncthreads();
        int k = nk + __popc(bal & ((1u << lane) - 1));
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            k  += w < warp ? cnt_s[w] : 0;
            nk += cnt_s[w];
        }
        if (!closed) {
            continue;
        }
        const int pid = x.pid[c];
        v_s[k] = pid >= 0 ? pid : -1 - x.reg[c];
#pragma unroll
        for (int g = 0; g < LOD_GMAX; ++g) {
            if (g < G) {
                const float l = x.lg[(int64_t) g*p.n_q*p.row + c];
                w_s[g][k] = l;
                mx[g] = fmaxf(mx[g], l);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) {
        mx[g] = warp_reduce_max(mx[g]);
        if (lane == 0 && g < G) { red[g][warp] = mx[g]; }
    }
    __syncthreads();
    if (d < G) {
        float m = -INFINITY;
#pragma unroll
        for (int w = 0; w < NW; ++w) { m = fmaxf(m, red[d][w]); }
        m_s[d] = m;
    }
    __syncthreads();
    float sw[LOD_GMAX];
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) { sw[g] = 0.0f; }
    for (int k = d; k < nk; k += D) {
#pragma unroll
        for (int g = 0; g < LOD_GMAX; ++g) {
            if (g < G) {
                const float w = m_s[g] == -INFINITY ? 0.0f : expf(w_s[g][k] - m_s[g]);
                w_s[g][k] = w;
                sw[g] += w;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) {
        sw[g] = warp_reduce_sum(sw[g]);
        if (lane == 0 && g < G) { red[g][warp] = sw[g]; }
    }
    __syncthreads();
    if (d < G) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) { s += red[d][w]; }
        s_s[d] = s;
    }

    const int P_max = dyn[LOD_DYN_PMAX];
    unsigned long long pvv, vrr;
    memcpy(&pvv, dyn + LOD_DYN_PV, sizeof(pvv));
    memcpy(&vrr, dyn + 16, sizeof(vrr));
    const bool q8 = dyn[LOD_DYN_PQ8] != 0;
    const int64_t pb = q8 ? (int64_t) (D/QK8_0)*sizeof(block_q8_0) : (int64_t) D*sizeof(half);
    const char * pval = (const char *) pvv + (int64_t) kvh*P_max*pb;
    const half * rval = (const half *) vrr + (int64_t) kvh*D*p.R_max; // transposed: [D][R_max]

    float acc[LOD_GMAX];
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) { acc[g] = 0.0f; }
#pragma unroll 4
    for (int k = 0; k < nk; ++k) {
        const int v = v_s[k];
        const float vx = v < 0 ? __half2float(rval[(int64_t) d*p.R_max + (-1 - v)]) :
            q8 ? lod_load<GGML_TYPE_Q8_0>(pval + v*pb, d) : lod_load<GGML_TYPE_F16>(pval + v*pb, d);
#pragma unroll
        for (int g = 0; g < LOD_GMAX; ++g) {
            if (g < G) { acc[g] += w_s[g][k]*vx; }
        }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < LOD_GMAX; ++g) {
        if (g < G) {
            float * part = orow0 + (int64_t) g*p.n_q*p.row + p.off_part + (int64_t) (p.n_split + z)*(D + 2);
            part[2 + d] = acc[g];
            if (d == 0) {
                part[0] = s_s[g] > 0.0f ? m_s[g] : -INFINITY;
                part[1] = s_s[g];
            }
        }
    }
}

static __global__ void __launch_bounds__(LOD_NT) lod_combine_kernel(
        const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    const int R = pi.R;

    float         * orow = dst + ((int64_t) h*p.n_q + t)*p.row;
    const int32_t * sel  = (const int32_t *) (orow + p.off_sel);

    extern __shared__ char opened[]; // [R_max]
    __shared__ float red[LOD_NW];

    // the splits' partial softmax: one thread per split (n_part <= LOD_NT)
    // the non-empty splits are compacted to sp_id / f_sp
    __shared__ float f_sp[LOD_NT];
    __shared__ int   sp_id[LOD_NT];
    __shared__ float a_s[LOD_NT];
    __shared__ int   tmp_i[LOD_NW];
    const int n_all = p.n_split + p.tiled + ((p.flags & LOD_F_PAGES) ? LOD_PG_NZ : (p.flags & LOD_F_PSUM) ? 1 : 0);
    const float pm = tid < n_all ? orow[p.off_part + (int64_t) tid*(p.D + 2)] : -INFINITY;
    const float s1 = tid < n_all ? orow[p.off_part + (int64_t) tid*(p.D + 2) + 1] : 0.0f;
    const float me = lod_block_max<LOD_NW>(pm, red);
    const float f  = s1 > 0.0f ? expf(pm - me) : 0.0f;
    int n_part;
    const int ix = lod_block_scan(s1 > 0.0f ? 1 : 0, tmp_i, &n_part);
    if (s1 > 0.0f) {
        f_sp[ix]  = f;
        sp_id[ix] = tid;
    }
    const float se = lod_block_sum<LOD_NW>(s1 * f, red);

    float M = me, sum_c = 0.0f;
    if (p.flags & LOD_F_PSUM) {
        // the summaries are partial slot n_split + tiled
    } else if (!pi.dense) {
        for (int r = tid; r < R; r += LOD_NT) {
            opened[r] = 0;
        }
        __syncthreads();
        const int n_open = sel[0];
        for (int j = tid; j < n_open; j += LOD_NT) {
            opened[sel[4 + j]] = 1;
        }
        __syncthreads();
        float mc = -INFINITY;
        for (int r = tid; r < R; r += LOD_NT) {
            if (!opened[r]) { mc = fmaxf(mc, orow[r]); }
        }
        M = fmaxf(me, lod_block_max<LOD_NW>(mc, red));
        float sc = 0.0f;
        for (int r = tid; r < R; r += LOD_NT) {
            const float w = opened[r] ? 0.0f : expf(orow[r] - M);
            orow[r] = w;
            sc += w;
        }
        for (int r = R + tid; r < p.R_max; r += LOD_NT) {
            orow[r] = 0.0f;
        }
        sum_c = lod_block_sum<LOD_NW>(sc, red);
    } else {
        for (int r = tid; r < p.R_max; r += LOD_NT) {
            orow[r] = 0.0f;
        }
    }

    const float fe = expf(me - M);
    // numerator: thread groups of D threads take every n_grp-th split
    const int n_grp = max(1, LOD_NT / p.D);
    for (int d0 = 0; d0 < p.D; d0 += LOD_NT) {
        const int grp = tid / p.D, d = d0 + tid % p.D;
        float a = 0.0f;
        if (grp < n_grp && d < p.D) {
            const float * pd = orow + p.off_part + 2 + d;
            int sp = grp;
            // 8 independent loads in flight
            for (; sp + 7*n_grp < n_part; sp += 8*n_grp) {
                float x[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { x[i] = pd[(int64_t) sp_id[sp + i*n_grp]*(p.D + 2)]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) { a += x[i] * f_sp[sp + i*n_grp]; }
            }
            for (; sp < n_part; sp += n_grp) {
                a += pd[(int64_t) sp_id[sp]*(p.D + 2)] * f_sp[sp];
            }
        }
        a_s[tid] = a;
        __syncthreads();
        if (tid < min(p.D, LOD_NT) && d0 + tid < p.D) {
            float x = 0.0f;
            for (int g = 0; g < n_grp; ++g) { x += a_s[g*min(p.D, LOD_NT) + tid]; }
            orow[p.rw + d0 + tid] = x * fe;
        }
        __syncthreads();
    }
    if (tid == 0) {
        orow[p.rw + p.D] = se * fe + sum_c;
    }
}

// closed summaries' values numer[g][d] = sum_r w[g][r] * mean_v[r][d] on tensor cores (heads as rows), for the
// heads of one kv group: grid (n_q, n_kv_head, n_chunk), one warp per 32 dims, chunks of rc regions;
// the chunk results go to the partial slots (free after the combine kernel), lod_sumv_add_kernel adds them up
template <int D>
static __global__ void __launch_bounds__(D) lod_sumv_kernel(const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p, const int rc) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int t = blockIdx.x, kvh = blockIdx.y, ck = blockIdx.z, lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const int gr = lane / 4, c = lane % 4;
    const int G = p.H / p.n_kv_head;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    const int R  = pi.dense ? 0 : pi.R;
    const int r0 = ck*rc, r1 = min(R, r0 + rc);

    unsigned long long vp;
    memcpy(&vp, dyn + 16, sizeof(vp));
    const half  * vt = (const half *) vp + (int64_t) kvh*D*p.R_max;
    const float * wr = dst + ((int64_t) (kvh*G + min(gr, G - 1))*p.n_q + t)*p.row;

    // steps of 32 regions (R_max is a multiple of 32, so a step is inside the table; regions >= r1 are masked);
    // the sum over regions allows any order of k: lane c takes regions 8c..8c+7 of the step, one 16-byte load per row,
    // as k = (2c, 2c+1, 2c+8, 2c+9) of two mma steps
    float acc[4][4] = {};
#pragma unroll 2
    for (int r = r0; r < r1; r += 32) {
        const int rl = r + 8*c;
        float w8[8];
        if (gr < G) {
            const float4 x0 = *(const float4 *) (wr + rl);
            const float4 x1 = *(const float4 *) (wr + rl + 4);
            w8[0] = x0.x; w8[1] = x0.y; w8[2] = x0.z; w8[3] = x0.w;
            w8[4] = x1.x; w8[5] = x1.y; w8[6] = x1.z; w8[7] = x1.w;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { w8[i] = 0.0f; }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { w8[i] = rl + i < r1 ? w8[i] : 0.0f; }
        uint32_t a[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const half2 lo = __floats2half2_rn(w8[4*ks + 0], w8[4*ks + 1]);
            const half2 hi = __floats2half2_rn(w8[4*ks + 2], w8[4*ks + 3]);
            a[ks][0] = *(const uint32_t *) &lo;
            a[ks][1] = 0u;
            a[ks][2] = *(const uint32_t *) &hi;
            a[ks][3] = 0u;
        }
        uint4 bv[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            bv[nt] = *(const uint4 *) (vt + (int64_t) (warp*32 + nt*8 + gr)*p.R_max + rl);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            half2 h[4];
            memcpy(h, &bv[nt], sizeof(h));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // the weights are 0 past r1; clear the values too, they may be stale
                const float2 f = __half22float2(h[i]);
                h[i] = __floats2half2_rn(rl + 2*i < r1 ? f.x : 0.0f, rl + 2*i + 1 < r1 ? f.y : 0.0f);
            }
            lod_mma(acc[nt], a[0], *(const uint32_t *) &h[0], *(const uint32_t *) &h[1]);
            lod_mma(acc[nt], a[1], *(const uint32_t *) &h[2], *(const uint32_t *) &h[3]);
        }
    }
    if (gr < G) {
        float * part = dst + ((int64_t) (kvh*G + gr)*p.n_q + t)*p.row + p.off_part + (int64_t) ck*(D + 2) + 2;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            part[warp*32 + nt*8 + 2*c]     = acc[nt][0];
            part[warp*32 + nt*8 + 2*c + 1] = acc[nt][1];
        }
    }
#else
    GGML_UNUSED_VARS(dyn, dst, p, rc);
    NO_DEVICE_CODE;
#endif
}

// numerator += the chunks of lod_sumv_kernel, in chunk order: grid (n_q, H)
static __global__ void lod_sumv_add_kernel(float * __restrict__ dst, const lod_attn_params p, const int n_chunk) {
    float * orow = dst + ((int64_t) blockIdx.y*p.n_q + blockIdx.x)*p.row;
    for (int d = threadIdx.x; d < p.D; d += blockDim.x) {
        float a = 0.0f;
#pragma unroll 8
        for (int ck = 0; ck < n_chunk; ++ck) {
            a += orow[p.off_part + (int64_t) ck*(p.D + 2) + 2 + d];
        }
        orow[p.rw + d] += a;
    }
}

static bool lod_type_ok(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_1 ||
        t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_IQ4_NL;
}

// K and V types may differ only among these
static bool lod_type_mix(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_1;
}

bool ggml_cuda_internal_lod_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * c = op->src[3], * meta = op->src[5], * dyn = op->src[6];
    if (!q || !k || !v || !c || !meta || !dyn) {
        return false;
    }
    const int64_t D = q->ne[0];
    const int  fl = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const bool ct = (fl & LOD_F_SCORES) ? (c->type == GGML_TYPE_F16 || c->type == GGML_TYPE_Q8_0) && D <= 128 :
                    (fl & LOD_F_PSUM)   ? c->type == GGML_TYPE_F16 || c->type == GGML_TYPE_Q8_0 : c->type == GGML_TYPE_F32;
    return q->type == GGML_TYPE_F32 && ct && meta->type == GGML_TYPE_I32 && dyn->type == GGML_TYPE_I32 &&
        op->type == GGML_TYPE_F32 && lod_type_ok(k->type) && lod_type_ok(v->type) && (k->type == v->type || (lod_type_mix(k->type) && lod_type_mix(v->type))) &&
        k->ne[0] == D && v->ne[0] == D && (D == 64 || D == 128 || D == 256) &&
        q->nb[0] == sizeof(float) && ggml_is_contiguous(c) && ggml_is_contiguous(op) &&
        (op->src[4] == nullptr || (op->src[4]->type == c->type && ggml_is_contiguous(op->src[4])));
}

// LOD_MQ=16|32: queries per block of the prompt members tile (head size <= 128)
static int lod_mq() {
    static const int v = getenv("LOD_MQ") ? atoi(getenv("LOD_MQ")) : 32;
    return v == 16 ? 16 : 32;
}

// LOD_MSYNC=1: the prompt members tile reads K/V rows directly, not through the asynchronous raw copy
static bool lod_msync() {
    static const bool v = getenv("LOD_MSYNC") != nullptr;
    return v;
}

// LOD_NO_MTILE=1: prompt members use the warp-per-query kernel (for A/B tests)
static bool lod_no_mtile() {
    static const bool v = getenv("LOD_NO_MTILE") != nullptr;
    return v;
}

// kv=host prompt ubatches: the op copies a layer's cache rows (pinned host memory) into a VRAM staging buffer on a
// side stream, one layer ahead, so the copy overlaps the previous layer's work. Same layout as lod_kv_stage in
// src/llama-lod.cpp; the plan is reached through the extra pointer of the staging view (src 7).
struct lod_kv_stage {
    uint32_t       magic;
    int32_t        state; // 1: copy issued on the side stream
    const void   * k_host, * v_host;
    void         * k_dev,  * v_dev;
    size_t         k_bytes, v_bytes;
    lod_kv_stage * next;
};
#define LOD_KV_STAGE_MAGIC 0x4c4f4453u

// copy st's rows after the work queued on the compute stream so far
static void lod_stage_issue(ggml_backend_cuda_context & ctx, lod_kv_stage * st) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (!as.lod_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.lod_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&as.lod_free,  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&as.lod_ready, cudaEventDisableTiming));
    }
    if (as.lod_open) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.lod_ready, 0));
    }
    CUDA_CHECK(cudaEventRecord(as.lod_free, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(as.lod_stream, as.lod_free, 0));
    CUDA_CHECK(cudaMemcpyAsync(st->k_dev, st->k_host, st->k_bytes, cudaMemcpyHostToDevice, as.lod_stream));
    CUDA_CHECK(cudaMemcpyAsync(st->v_dev, st->v_host, st->v_bytes, cudaMemcpyHostToDevice, as.lod_stream));
    CUDA_CHECK(cudaEventRecord(as.lod_ready, as.lod_stream));
    as.lod_open   = true;
    as.lod_staged = st;
}

template <int D, ggml_type TK, ggml_type TV>
static void lod_attn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const lod_attn_params & p) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * c = dst->src[3], * cv = dst->src[4];
    const int32_t * meta = (const int32_t *) dst->src[5]->data;
    const int32_t * dyn  = (const int32_t *) dst->src[6]->data;
    float * out = (float *) dst->data;
    cudaStream_t stream = ctx.stream();
    lod_kv_stage * st = dst->src[7] ? (lod_kv_stage *) dst->src[7]->extra : nullptr;
    GGML_ASSERT((!st || st->magic == LOD_KV_STAGE_MAGIC) && "LoD gpu: bad staging plan");
    if (st && !(ctx.internal_async->lod_open && ctx.internal_async->lod_staged == st)) {
        lod_stage_issue(ctx, st); // not issued by the previous layer: overlap this layer's routing at least
    }

    const char * k_old = dst->src[7] ? (const char *) dst->src[7]->data : nullptr;
    const char * v_old = dst->src[8] ? (const char *) dst->src[8]->data : nullptr;

    if (p.flags & LOD_F_SCORES) {
        if constexpr (D <= 128) {
            const ggml_type tt = c->type;
            const char * kvp = cv ? (const char *) cv->data : nullptr;
            // about 128 blocks, at least 128 regions each
            const int rc = max(128, (p.R_max + (128 + p.n_kv_head - 1)/p.n_kv_head - 1) / ((128 + p.n_kv_head - 1)/p.n_kv_head) + 15) / 16 * 16;
            const dim3 grid(p.n_q, p.n_kv_head, (p.R_max + rc - 1)/rc);
            if (tt == GGML_TYPE_Q8_0) {
                lod_scores_kernel<D, GGML_TYPE_Q8_0><<<grid, LOD_X_NT, lod_scores_smem<D, GGML_TYPE_Q8_0>(), stream>>>(
                    (const char *) q->data, (const char *) c->data, kvp, dyn, out, p, c->nb[2], rc);
            } else {
                lod_scores_kernel<D, GGML_TYPE_F16><<<grid, LOD_X_NT, lod_scores_smem<D, GGML_TYPE_F16>(), stream>>>(
                    (const char *) q->data, (const char *) c->data, kvp, dyn, out, p, c->nb[2], rc);
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
            GGML_ABORT("LoD gpu: region scores in the op need head size <= 128");
        }
    }

    // prompt members tile: queries per block, shared memory, kernel choice
    const int  G   = p.H / p.n_kv_head;
    constexpr bool raw8 = lod_row_bytes<TK, D>() % 8 == 0 && lod_row_bytes<TV, D>() % 8 == 0;
    bool raw = raw8 && D <= 128 && !lod_msync();
    int  QM  = D <= 128 ? lod_mq() : 16;
    size_t ms = lod_mtile_smem<D, TK, TV>(G, QM, raw, p.R_max);
    constexpr size_t ms_max = 99*1024 - LOD_MT_STATIC;
    const bool psel_big = (p.flags & LOD_F_PSUM) && lod_psel_smem<D>(G, 32, p.route_count) > 99*1024;
    if (QM == 32 && (G*2*WARP_SIZE > LOD_M32_NT || ms > ms_max || psel_big)) {
        QM = 16;
        ms = lod_mtile_smem<D, TK, TV>(G, QM, raw, p.R_max);
    }
    if (raw && ms > ms_max) {
        raw = false;
        ms  = lod_mtile_smem<D, TK, TV>(G, QM, raw, p.R_max);
    }
    const bool mtile = p.tiled && (raw8 || !raw) && ((p.flags & LOD_F_UNION) || G == 1) && G <= LOD_GMAX && ms <= ms_max && !lod_no_mtile();
    const bool psum  = p.flags & LOD_F_PSUM;
    lod_attn_params pt = p;
    if (!mtile) {
        pt.flags &= ~(LOD_F_TUNION | LOD_F_PPAGE); // the warp-per-query kernel opens each query's own regions
    }
    const size_t ss = lod_psel_smem<D>(G, QM, p.route_count), su = lod_psum_smem<D>(G, QM, p.R_max);
    GGML_ASSERT((!psum || (p.tiled && D % 16 == 0 && D <= 256 && p.route_count <= LOD_P_MAXK && ((p.flags & LOD_F_UNION) || G == 1) &&
                (c->type == GGML_TYPE_F16 || c->type == GGML_TYPE_Q8_0) && (!cv || cv->type == c->type) && G*(QM/16) <= LOD_P_MAXW && ss <= 99*1024 && su <= 99*1024)) &&
                "LoD gpu: unsupported fused prompt path");
    const dim3 grid_p((p.n_q + QM - 1)/QM, p.n_kv_head, 1);
    const int  nthr_p = G*(QM/16)*WARP_SIZE;

    if (psum) {
        if constexpr (D % 16 == 0 && D <= 256) {
            const char * kvp = cv ? (const char *) cv->data : nullptr;
            auto launch = [&](auto kern) {
                CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ss));
                kern<<<grid_p, nthr_p, ss, stream>>>((const char *) q->data, (const char *) c->data, kvp, meta, dyn, out, pt, c->nb[2]);
            };
            if (QM == 32) {
                if constexpr (D <= 128) {
                    if (c->type == GGML_TYPE_Q8_0) { launch(lod_psel_kernel<D, 32, GGML_TYPE_Q8_0>); } else { launch(lod_psel_kernel<D, 32, GGML_TYPE_F16>); }
                }
            } else {
                if (c->type == GGML_TYPE_Q8_0) { launch(lod_psel_kernel<D, 16, GGML_TYPE_Q8_0>); } else { launch(lod_psel_kernel<D, 16, GGML_TYPE_F16>); }
            }
        }
    } else {
        const size_t smem_route = (size_t) p.R_max * sizeof(float);
        if (smem_route > 32*1024) { // with the static shared memory
            CUDA_CHECK(cudaFuncSetAttribute(lod_route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_route));
        }
        lod_route_kernel<<<dim3(p.n_q, p.H, 1), LOD_NT, smem_route, stream>>>(
            (const char *) q->data, (const float *) c->data, cv ? (const float *) cv->data : nullptr, meta, dyn, out, p);
    }
    CUDA_CHECK(cudaGetLastError());
    if (p.flags & LOD_F_PAGES) {
        const int G = p.H / p.n_kv_head;
        lod_page_cand_kernel<<<dim3(p.n_q, p.n_kv_head, 1), LOD_NT, (size_t) (p.R_max + 31)/32*sizeof(uint32_t), stream>>>(meta, dyn, out, p);
        lod_page_score_kernel<D><<<dim3(p.n_q, p.n_kv_head, LOD_PG_ZS), LOD_X_NT, 0, stream>>>((const char *) q->data, meta, dyn, out, p);
        lod_page_topk_kernel<<<dim3(p.n_q, p.n_kv_head, G), LOD_NT, 0, stream>>>(dyn, out, p);
        lod_page_seg_kernel<<<dim3(p.n_q, p.n_kv_head, 1), LOD_NT, 0, stream>>>(meta, dyn, out, p);
        lod_page_sum_kernel<D><<<dim3(p.n_q, p.n_kv_head, LOD_PG_NZ), D, 0, stream>>>(dyn, out, p);
        CUDA_CHECK(cudaGetLastError());
    } else if (p.flags & LOD_F_UNION) {
        lod_union_kernel<<<dim3(p.n_q, p.n_kv_head, 1), LOD_NT, (size_t) (p.R_max + 31)/32*sizeof(uint32_t), stream>>>(meta, dyn, out, p);
        CUDA_CHECK(cudaGetLastError());
    }
    if (psum && (pt.flags & LOD_F_PPAGE)) {
        if constexpr (D % 16 == 0 && D <= 256) {
            // after the group union: the tile's routed regions are the union of its heads'
            // as many candidates as the shared memory allows
            const size_t s0   = lod_ppg_smem<D>(G, QM, p.R_max, 0);
            const int    cmax = (int) std::min<size_t>(8192, (99*1024 - 1024 - s0) / (2*sizeof(int32_t) + sizeof(int16_t) + 1)) / 32 * 32;
            GGML_ASSERT(cmax >= 256 && "LoD gpu: prompt pages need more shared memory");
            const size_t sp = lod_ppg_smem<D>(G, QM, p.R_max, cmax);
            auto launch_pg = [&](auto kern) {
                CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sp));
                kern<<<grid_p, nthr_p, sp, stream>>>((const char *) q->data, (const char *) c->data, cv ? (const char *) cv->data : nullptr,
                    meta, dyn, out, pt, c->nb[2], cmax);
            };
            if (QM == 32) {
                if constexpr (D <= 128) {
                    if (c->type == GGML_TYPE_Q8_0) { launch_pg(lod_ppg_kernel<D, 32, GGML_TYPE_Q8_0>); } else { launch_pg(lod_ppg_kernel<D, 32, GGML_TYPE_F16>); }
                }
            } else {
                if (c->type == GGML_TYPE_Q8_0) { launch_pg(lod_ppg_kernel<D, 16, GGML_TYPE_Q8_0>); } else { launch_pg(lod_ppg_kernel<D, 16, GGML_TYPE_F16>); }
            }
        }
    }

    if (st) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.internal_async->lod_ready, 0));
        ctx.internal_async->lod_open = false;
    }
    if (p.tiled) {
        constexpr size_t smem = lod_tile_smem<D>();
        CUDA_CHECK(cudaFuncSetAttribute(lod_tile_kernel<D, TK, TV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        lod_tile_kernel<D, TK, TV><<<dim3((p.n_q + LOD_T_Q - 1)/LOD_T_Q, p.H, 1), LOD_T_NT, smem, stream>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data, k_old, v_old, dyn, out, p);
        CUDA_CHECK(cudaGetLastError());
        if (mtile) {
            const dim3 grid((p.n_q + QM - 1)/QM, p.n_kv_head, 1);
            const char * qd = (const char *) q->data, * kd = (const char *) k->data, * vd = (const char *) v->data;
            auto launch = [&](auto kern, int nthr) {
                CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ms));
                kern<<<grid, nthr, ms, stream>>>(qd, kd, vd, k_old, v_old, meta, dyn, out, pt);
            };
            if (QM == 32) {
                if constexpr (D <= 128) {
                    if (raw) {
                        if constexpr (raw8) { launch(lod_mtile_kernel<D, TK, TV, 32, true>, G*2*WARP_SIZE); }
                    } else {
                        launch(lod_mtile_kernel<D, TK, TV, 32, false>, G*2*WARP_SIZE);
                    }
                }
            } else {
                if (raw) {
                    if constexpr (raw8) { launch(lod_mtile_kernel<D, TK, TV, 16, true>, G*WARP_SIZE); }
                } else {
                    launch(lod_mtile_kernel<D, TK, TV, 16, false>, G*WARP_SIZE);
                }
            }
        } else {
            lod_members_kernel<D, TK, TV><<<dim3((p.n_q + LOD_NW - 1)/LOD_NW, p.H, 1), LOD_NT, 0, stream>>>(
                (const char *) q->data, (const char *) k->data, (const char *) v->data, k_old, v_old, meta, dyn, out, p);
        }
        CUDA_CHECK(cudaGetLastError());
        if (st && st->next) {
            lod_stage_issue(ctx, st->next); // the rest of this layer does not read k_old
        }
        if (psum) {
            if constexpr (D % 16 == 0 && D <= 256) {
                const char * kvp = cv ? (const char *) cv->data : nullptr;
                auto launch = [&](auto kern, const size_t sm) {
                    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
                    kern<<<grid_p, nthr_p, sm, stream>>>((const char *) q->data, (const char *) c->data, kvp, meta, dyn, out, pt, c->nb[2]);
                };
                // pipelined when its raw buffers fit (static shared memory is about 1 KiB)
                const size_t sp   = su + 8 + lod_p_raw_bytes<D>();
                const bool   pipe = D <= 128 && c->type == GGML_TYPE_Q8_0 && sp + 1024 <= 99*1024;
                if (QM == 32) {
                    if constexpr (D <= 128) {
                        if (c->type == GGML_TYPE_Q8_0) {
                            if (pipe) { launch(lod_psum_kernel<D, 32, GGML_TYPE_Q8_0, true>, sp); } else { launch(lod_psum_kernel<D, 32, GGML_TYPE_Q8_0, false>, su); }
                        } else {
                            launch(lod_psum_kernel<D, 32, GGML_TYPE_F16, false>, su);
                        }
                    }
                } else {
                    if (c->type == GGML_TYPE_Q8_0) {
                        if constexpr (D <= 128) {
                            if (pipe) { launch(lod_psum_kernel<D, 16, GGML_TYPE_Q8_0, true>, sp); } else { launch(lod_psum_kernel<D, 16, GGML_TYPE_Q8_0, false>, su); }
                        } else {
                            launch(lod_psum_kernel<D, 16, GGML_TYPE_Q8_0, false>, su);
                        }
                    } else {
                        launch(lod_psum_kernel<D, 16, GGML_TYPE_F16, false>, su);
                    }
                }
                CUDA_CHECK(cudaGetLastError());
            }
        }
    } else if ((p.flags & LOD_F_UNION) && p.H / p.n_kv_head <= LOD_GMAX && p.gmma) {
        if constexpr (D <= 128 && TK != GGML_TYPE_F32 && TV != GGML_TYPE_F32 && lod_row_bytes<TK, D>() % 8 == 0 && lod_row_bytes<TV, D>() % 8 == 0) {
            static_assert(lod_gmma_smem<D, TK, TV>() + 18*1024 <= 99*1024, "gexact mma: too much shared memory");
            CUDA_CHECK(cudaFuncSetAttribute(lod_gexact_mma_kernel<D, TK, TV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) lod_gmma_smem<D, TK, TV>()));
            lod_gexact_mma_kernel<D, TK, TV><<<dim3(p.n_q, p.n_kv_head, p.n_split), LOD_X_NT, lod_gmma_smem<D, TK, TV>(), stream>>>(
                (const char *) q->data, (const char *) k->data, (const char *) v->data, k_old, v_old, meta, dyn, out, p);
            CUDA_CHECK(cudaGetLastError());
        }
    } else if ((p.flags & LOD_F_UNION) && p.H / p.n_kv_head <= LOD_GMAX) {
        lod_gexact_kernel<D, TK, TV><<<dim3(p.n_q, p.n_kv_head, p.n_split), LOD_X_NT, 0, stream>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data, k_old, v_old, meta, dyn, out, p);
        CUDA_CHECK(cudaGetLastError());
    } else {
        lod_exact_kernel<D, TK, TV><<<dim3(p.n_q, p.H, p.n_split), LOD_X_NT, 0, stream>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data, k_old, v_old, meta, dyn, out, p);
        CUDA_CHECK(cudaGetLastError());
    }

    lod_combine_kernel<<<dim3(p.n_q, p.H, 1), LOD_NT, (size_t) p.R_max, stream>>>(dyn, out, p);
    CUDA_CHECK(cudaGetLastError());

    if (p.flags & LOD_F_SUMV) {
        if constexpr (D % 32 == 0) {
            // enough chunks to fill the GPU, at most one per partial slot
            const int n_slot  = p.n_split + 1;
            const int rc      = (max(128, (p.R_max + n_slot - 1) / n_slot) + 31) / 32 * 32;
            const int n_chunk = (p.R_max + rc - 1) / rc;
            lod_sumv_kernel<D><<<dim3(p.n_q, p.n_kv_head, n_chunk), D, 0, stream>>>(dyn, out, p, rc);
            CUDA_CHECK(cudaGetLastError());
            lod_sumv_add_kernel<<<dim3(p.n_q, p.H, 1), D, 0, stream>>>(out, p, n_chunk);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

template <int D, ggml_type TK>
static void lod_attn_dispatch_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const lod_attn_params & p) {
    switch (dst->src[2]->type) {
        case GGML_TYPE_F32:  lod_attn_launch<D, TK, GGML_TYPE_F32 >(ctx, dst, p); break;
        case GGML_TYPE_F16:  lod_attn_launch<D, TK, GGML_TYPE_F16 >(ctx, dst, p); break;
        case GGML_TYPE_Q8_0: lod_attn_launch<D, TK, GGML_TYPE_Q8_0>(ctx, dst, p); break;
        case GGML_TYPE_Q5_1: lod_attn_launch<D, TK, GGML_TYPE_Q5_1>(ctx, dst, p); break;
        default: GGML_ABORT("LoD: unsupported V type");
    }
}

template <int D>
static void lod_attn_dispatch_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const lod_attn_params & p) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_F32:  lod_attn_dispatch_v<D, GGML_TYPE_F32 >(ctx, dst, p); break;
        case GGML_TYPE_F16:  lod_attn_dispatch_v<D, GGML_TYPE_F16 >(ctx, dst, p); break;
        case GGML_TYPE_Q8_0: lod_attn_dispatch_v<D, GGML_TYPE_Q8_0>(ctx, dst, p); break;
        case GGML_TYPE_Q5_1: lod_attn_dispatch_v<D, GGML_TYPE_Q5_1>(ctx, dst, p); break;
        case GGML_TYPE_BF16:  lod_attn_launch<D, GGML_TYPE_BF16, GGML_TYPE_BF16>(ctx, dst, p); break;
        case GGML_TYPE_Q5_0:  lod_attn_launch<D, GGML_TYPE_Q5_0, GGML_TYPE_Q5_0>(ctx, dst, p); break;
        case GGML_TYPE_Q4_0:  lod_attn_launch<D, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst, p); break;
        case GGML_TYPE_Q4_1:  lod_attn_launch<D, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1>(ctx, dst, p); break;
        case GGML_TYPE_IQ4_NL: lod_attn_launch<D, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL>(ctx, dst, p); break;
        default: GGML_ABORT("LoD: unsupported K type");
    }
}

// LOD_NO_GMMA=1: decode uses the scalar group exact kernel (for A/B tests)
static bool lod_no_gmma() {
    static const bool v = getenv("LOD_NO_GMMA") != nullptr;
    return v;
}

void ggml_cuda_internal_lod_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * c = dst->src[3], * meta = dst->src[5];
    const int32_t * op = dst->op_params + GGML_INTERNAL_OP_PARAMS;

    lod_attn_params p;
    memcpy(&p.scale, op + 0, sizeof(float));
    p.route_count = op[1];
    p.max_region  = op[2];
    p.edl         = op[3];
    p.flags       = (op[4] & 0xfff) | ((op[4] >> 24) & 1 ? LOD_F_PPAGE : 0);
    memcpy(&p.gamma,  op + 5, sizeof(float));
    memcpy(&p.soft,   op + 6, sizeof(float));
    memcpy(&p.rgamma, op + 7, sizeof(float));
    p.n_split   = (op[4] >> 12) & 0xfff;
    p.R_max     = (int) ((p.flags & (LOD_F_SCORES | LOD_F_PSUM)) ? c->ne[1] : c->ne[0]);
    p.D         = (int) q->ne[0];
    p.n_q       = (int) q->ne[2];
    p.H         = (int) q->ne[1];
    p.n_kv_head = (int) k->ne[1];
    p.meta_ne0  = meta->ne[0];
    p.row       = dst->ne[0];
    p.rw        = (p.flags & LOD_F_PSUM) ? 0 : p.R_max;
    p.off_sel   = p.rw + p.D + 4;
    p.off_part  = p.off_sel + LOD_SEL;
    p.off_pg    = p.off_part + (int64_t) (p.n_split + 1 + LOD_PG_NZ)*(p.D + 2);
    p.off_ppg   = p.off_part + (int64_t) (p.n_split + 2)*(p.D + 2);
    p.nbq1 = q->nb[1]; p.nbq2 = q->nb[2];
    p.nbk1 = k->nb[1]; p.nbk2 = k->nb[2];
    p.nbv1 = v->nb[1]; p.nbv2 = v->nb[2];

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    p.tiled = (p.flags & LOD_F_TILE) && p.n_q >= LOD_T_MIN_Q &&
        GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
    p.gmma = p.D <= 128 && k->type != GGML_TYPE_F32 && v->type != GGML_TYPE_F32 && ggml_row_size(k->type, p.D) % 8 == 0 && ggml_row_size(v->type, p.D) % 8 == 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && !lod_no_gmma();
#ifndef LOD_MMA
    p.tiled = 0;
    p.gmma  = 0;
#endif
    if (p.tiled) {
        p.n_split = 1; // the members kernel uses one partial slot
    }
    GGML_ASSERT((!(p.flags & LOD_F_SCORES) || (p.n_q == 1 && (int64_t) (p.n_split + 1)*(p.D + 2) >= p.R_max && p.R_max % 32 == 0)) &&
        "LoD gpu: region scores in the op are for decode with enough scratch");
    GGML_ASSERT((!(p.flags & (LOD_F_SUMV | LOD_F_SCORES)) || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE)) &&
        "LoD gpu: decode summaries need Ampere or newer");

    GGML_ASSERT(p.row >= p.off_part + (int64_t) (p.n_split + p.tiled + ((p.flags & LOD_F_PSUM) ? 1 : 0))*(p.D + 2) && dst->ne[1] == p.n_q && dst->ne[2] == p.H);
    GGML_ASSERT((!(p.flags & LOD_F_PPAGE) || ((p.flags & LOD_F_PSUM) && (p.flags & LOD_F_TUNION) && p.tiled && p.row >= p.off_ppg + LOD_PPG_S)) &&
                "LoD gpu: prompt pages need the fused prompt path with tile_union");
    GGML_ASSERT(p.H % p.n_kv_head == 0);
    GGML_ASSERT(p.route_count <= LOD_MAXOPEN && "LoD gpu: route_count > 128 is not supported");
    GGML_ASSERT((!(p.flags & LOD_F_UNION) || (p.H / p.n_kv_head) * p.route_count <= ((p.flags & LOD_F_PAGES) ? LOD_MAXSEG : LOD_MAXSEL)) &&
                "LoD gpu: group_union needs n_head/n_head_kv * route_count <= 512 (1024 with pages)");
    GGML_ASSERT(p.n_split >= 1 && p.n_split + 1 <= LOD_NT);
    GGML_ASSERT((!(p.flags & LOD_F_PAGES) || ((p.flags & LOD_F_UNION) && !(p.flags & LOD_F_PSUM) && p.n_q == 1 && p.H / p.n_kv_head <= LOD_GMAX &&
                p.row >= p.off_pg + LOD_PG_EXTRA)) && "LoD gpu: pages are for decode with group_union");

    switch (q->ne[0]) {
        case  64: lod_attn_dispatch_k< 64>(ctx, dst, p); break;
        case 128: lod_attn_dispatch_k<128>(ctx, dst, p); break;
        case 256: lod_attn_dispatch_k<256>(ctx, dst, p); break;
        default: GGML_ABORT("LoD: unsupported head size");
    }
}

// region table update: srcs kc F16 [D, R_max, n_kv_head], vct F16 [R_max, D, n_kv_head], kvar F16 like kc or NULL,
// rows F16 [3*D, N] (mean key, mean value, key variance), idx I32 [N] (kv_head*R_max + region); writes the srcs
// one row of D values to a Q8_0 table row: one warp per block of 32
static __device__ void lod_store_q8_0(block_q8_0 * dst, const half * x, const int D) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE, nw = blockDim.x / WARP_SIZE;
    for (int b = warp; b < D/QK8_0; b += nw) {
        const float v = __half2float(x[b*QK8_0 + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        const float d  = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f/d : 0.0f;
        dst[b].qs[lane] = (int8_t) roundf(v * id);
        if (lane == 0) {
            dst[b].d = __float2half(d);
        }
    }
}

// rows [3*D] F16 per changed region: mean key, mean value, key variance; idx: kv head * R_max + region
// kc, kvar and vrow are F16 or Q8_0 (q8), vct is F16
static __global__ void lod_scatter_kernel(char * __restrict__ kc, half * __restrict__ vct, char * __restrict__ kvar, char * __restrict__ vrow,
        const half * __restrict__ rows, const int32_t * __restrict__ idx, const int D, const int R_max, const bool q8) {
    const int n = blockIdx.x;
    const int hr = idx[n], h = hr / R_max, r = hr % R_max;
    const half * x = rows + (int64_t) n*3*D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        if (vct)  { vct[((int64_t) h*D + d)*R_max + r] = x[D + d]; }
        if (vrow && !q8) { ((half *) vrow)[(int64_t) hr*D + d] = x[D + d]; }
    }
    if (q8) {
        lod_store_q8_0((block_q8_0 *) kc + (int64_t) hr*(D/QK8_0), x, D);
        if (vrow) {
            lod_store_q8_0((block_q8_0 *) vrow + (int64_t) hr*(D/QK8_0), x + D, D);
        }
        if (kvar) {
            lod_store_q8_0((block_q8_0 *) kvar + (int64_t) hr*(D/QK8_0), x + 2*D, D);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            ((half *) kc)[(int64_t) hr*D + d] = x[d];
            if (kvar) {
                ((half *) kvar)[(int64_t) hr*D + d] = x[2*D + d];
            }
        }
    }
}

// srcs: kc, vct (transposed values, or NULL), kvar (or NULL), rows, idx, vrow (row-major values [D, R_max, n_kv_head], or NULL)
bool ggml_cuda_internal_lod_scatter_supported(const ggml_tensor * op) {
    const ggml_tensor * kc = op->src[0], * vct = op->src[1], * kvar = op->src[2], * rows = op->src[3], * idx = op->src[4], * vrow = op->src[5];
    return kc && (vct || vrow) && rows && idx && (kc->type == GGML_TYPE_F16 || kc->type == GGML_TYPE_Q8_0) && (!vct || vct->type == GGML_TYPE_F16) &&
        (!vrow || vrow->type == kc->type) && (!kvar || kvar->type == kc->type) && rows->type == GGML_TYPE_F16 && idx->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(kc) && (!vct || ggml_is_contiguous(vct)) && ggml_is_contiguous(rows) && ggml_is_contiguous(idx);
}

void ggml_cuda_internal_lod_scatter(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kc = dst->src[0], * vct = dst->src[1], * kvar = dst->src[2], * rows = dst->src[3], * idx = dst->src[4], * vrow = dst->src[5];
    const int D = (int) kc->ne[0], R_max = (int) kc->ne[1];
    GGML_ASSERT(rows->ne[0] == 3*D && (!vct || (vct->ne[0] == R_max && vct->ne[1] == D)) && (!vrow || (vrow->ne[0] == D && vrow->ne[1] == R_max)));
    const int64_t N = idx->ne[0];
    if (N > 0) {
        lod_scatter_kernel<<<(unsigned) N, 128, 0, ctx.stream()>>>((char *) kc->data, vct ? (half *) vct->data : nullptr,
            kvar ? (char *) kvar->data : nullptr, vrow ? (char *) vrow->data : nullptr, (const half *) rows->data, (const int32_t *) idx->data, D, R_max, kc->type == GGML_TYPE_Q8_0);
        CUDA_CHECK(cudaGetLastError());
    }
}

// best region of every new key: argmax_r rms_norm(kc_r) . k (the key norm does not change the argmax)
// srcs: kc [D, R_max, n_kv] F16 or Q8_0, keys F32 [D, n_kv, n]; dst I32 [n * n_kv], index h*n + t; op param: regions R
#define LOD_AS_W  8  // warps per block, 16 keys each
#define LOD_AS_RC 64 // regions per step
template <int D>
static constexpr size_t lod_assign_smem() {
    // keys [16*W][D+8] half at the start, then reused: regions [RC][D+8] half, scores [W][16][RC+4] float, 1/rms [RC] float
    constexpr size_t a = (size_t) 16*LOD_AS_W*(D + 8)*2;
    constexpr size_t b = (size_t) LOD_AS_RC*(D + 8)*2 + (size_t) (LOD_AS_W*16*(LOD_AS_RC + 4) + LOD_AS_RC)*4;
    return a > b ? a : b;
}

template <int D>
static __global__ void __launch_bounds__(LOD_AS_W*WARP_SIZE) lod_assign_kernel(const char * __restrict__ kc, const float * __restrict__ keys,
        int32_t * __restrict__ dst, const int R, const int n, const int n_kv, const int64_t nb1, const int64_t nb2, const bool q8) {
#if defined(LOD_MMA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using namespace nvcuda;
    constexpr int LD = D + 8, LC = LOD_AS_RC + 4, NT = LOD_AS_W*WARP_SIZE;
    const int t0 = blockIdx.x*16*LOD_AS_W, h = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    extern __shared__ __align__(16) char lod_as_buf[];

    // keys, rms-normalized so that F16 does not overflow, kept in registers
    half * As = (half *) lod_as_buf;
    for (int r = warp; r < 16*LOD_AS_W; r += LOD_AS_W) {
        const int t = t0 + r;
        const float * x = keys + ((int64_t) t*n_kv + h)*D;
        float sq = 0.0f;
        for (int d = lane; d < D; d += WARP_SIZE) { sq += t < n ? x[d]*x[d] : 0.0f; }
        sq = warp_reduce_sum(sq);
        const float sc = rsqrtf(fmaxf(sq / D, 1e-12f));
        for (int d = lane; d < D; d += WARP_SIZE) { As[r*LD + d] = __float2half(t < n ? x[d]*sc : 0.0f); }
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[D/16];
#pragma unroll
    for (int k = 0; k < D/16; ++k) {
        wmma::load_matrix_sync(a[k], As + warp*16*LD + k*16, LD);
    }
    __syncthreads();

    half  * Bs  = (half *) lod_as_buf;
    float * Cs  = (float *) (Bs + LOD_AS_RC*LD);
    float * inv = Cs + LOD_AS_W*16*LC;
    float * Cw  = Cs + warp*16*LC;
    float best = -INFINITY;
    int   bidx = INT_MAX;
    const char * kt = kc + (int64_t) h*nb2;
    constexpr int NB = D/QK8_0; // Q8_0 blocks per row
    for (int r0 = 0; r0 < R; r0 += LOD_AS_RC) {
        // region rows to F16 and their sums of squares; q8: one thread per (row, block), F16: 8 values per thread
        constexpr int PER = D/8;
        for (int i = tid; i < LOD_AS_RC*PER; i += NT) {
            const int rr = i / PER, part = i % PER, r = r0 + rr;
            float sq = 0.0f;
            half2 o[4];
            if (r < R) {
                if (q8) {
                    const block_q8_0 * bq = (const block_q8_0 *) (kt + (int64_t) r*nb1) + (part*8)/QK8_0;
                    const float dd = __half2float(bq->d);
                    const int j0 = (part*8) % QK8_0;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float x0 = dd*bq->qs[j0 + 2*e], x1 = dd*bq->qs[j0 + 2*e + 1];
                        sq += x0*x0 + x1*x1;
                        o[e] = __floats2half2_rn(x0, x1);
                    }
                } else {
                    const int4 v = *(const int4 *) ((const half *) (kt + (int64_t) r*nb1) + part*8);
                    const half2 * hv = (const half2 *) &v;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(hv[e]);
                        sq += f.x*f.x + f.y*f.y;
                        o[e] = hv[e];
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) { o[e] = __floats2half2_rn(0.0f, 0.0f); }
            }
            *(int4 *) (Bs + rr*LD + part*8) = *(const int4 *) o;
            // the PER threads of a row are consecutive lanes (PER divides 32)
#pragma unroll
            for (int off = PER/2; off > 0; off >>= 1) { sq += __shfl_xor_sync(0xffffffff, sq, off); }
            if (part == 0) { inv[rr] = rsqrtf(fmaxf(sq / D, 1e-12f)); }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < LOD_AS_RC/16; ++j) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < D/16; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(b, Bs + j*16*LD + k*16, LD);
                wmma::mma_sync(acc, a[k], b, acc);
            }
            wmma::store_matrix_sync(Cw + j*16, acc, LC, wmma::mem_row_major);
        }
        __syncwarp();
        // lane: key lane % 16, one half of the step's regions
        const int tr = lane % 16, c0 = (lane / 16)*(LOD_AS_RC/2);
#pragma unroll 8
        for (int c = c0; c < c0 + LOD_AS_RC/2; ++c) {
            const float v = Cw[tr*LC + c] * inv[c];
            if (r0 + c < R && v > best) { best = v; bidx = r0 + c; }
        }
        __syncthreads();
    }
    GGML_UNUSED(NB);
    const float ov = __shfl_xor_sync(0xffffffff, best, 16);
    const int   oi = __shfl_xor_sync(0xffffffff, bidx, 16);
    if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    const int t = t0 + warp*16 + lane;
    if (lane < 16 && t < n) {
        dst[(int64_t) h*n + t] = bidx == INT_MAX ? 0 : bidx;
    }
#else
    GGML_UNUSED_VARS(kc, keys, dst, R, n, n_kv, nb1, nb2, q8);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_internal_lod_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * kc = op->src[0], * keys = op->src[1];
#ifdef LOD_MMA
    return kc && keys && (kc->type == GGML_TYPE_F16 || kc->type == GGML_TYPE_Q8_0) && keys->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(keys) && keys->ne[0] == kc->ne[0] && keys->ne[1] == kc->ne[2] && kc->ne[0] % 16 == 0 && kc->ne[0] <= 256 &&
        ggml_nelements(op) == keys->ne[1]*keys->ne[2] && (kc->ne[0] == 64 || kc->ne[0] == 128 || kc->ne[0] == 256);
#else
    GGML_UNUSED_VARS(kc, keys);
    return false;
#endif
}

void ggml_cuda_internal_lod_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kc = dst->src[0], * keys = dst->src[1];
    const int D = (int) kc->ne[0], n_kv = (int) kc->ne[2], n = (int) keys->ne[2];
    const int R = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    GGML_ASSERT(R > 0 && R <= kc->ne[1]);
    auto launch = [&](auto kern, const size_t smem) {
        CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        kern<<<dim3((n + 16*LOD_AS_W - 1)/(16*LOD_AS_W), n_kv, 1), LOD_AS_W*WARP_SIZE, smem, ctx.stream()>>>((const char *) kc->data,
            (const float *) keys->data, (int32_t *) dst->data, R, n, n_kv, kc->nb[1], kc->nb[2], kc->type == GGML_TYPE_Q8_0);
    };
    switch (D) {
        case  64: launch(lod_assign_kernel< 64>, lod_assign_smem< 64>()); break;
        case 128: launch(lod_assign_kernel<128>, lod_assign_smem<128>()); break;
        case 256: launch(lod_assign_kernel<256>, lod_assign_smem<256>()); break;
        default: GGML_ABORT("LoD assign: unsupported head size");
    }
    CUDA_CHECK(cudaGetLastError());
}

// VRAM cache fill: copy K and V rows from the pinned host cache (zero-copy) into arena slots
// srcs: 0 arena I8, 1 list I32 [3, n] (kv head, slot, position)
// op params: K and V host pointers, K and V row bytes, kv heads, slots per kv head
// op params: host K base (2 ints), host V base (2 ints), K row bytes, V row bytes, K pos stride, V pos stride, slots per kv head
static __global__ void lod_fill_kernel(char * __restrict__ arena, const int32_t * __restrict__ list,
        const char * __restrict__ kh, const char * __restrict__ vh, const int kb, const int vb, const int nkv, const int B) {
    const int n = blockIdx.x;
    const int h = list[3*n + 0], slot = list[3*n + 1], pos = list[3*n + 2];
    char * dst = arena + ((int64_t) h*B + slot)*(kb + vb);
    const uint32_t * k = (const uint32_t *) (kh + ((int64_t) pos*nkv + h)*kb);
    const uint32_t * v = (const uint32_t *) (vh + ((int64_t) pos*nkv + h)*vb);
    for (int i = threadIdx.x; i < kb/4; i += blockDim.x) { ((uint32_t *) dst)[i] = k[i]; }
    for (int i = threadIdx.x; i < vb/4; i += blockDim.x) { ((uint32_t *) (dst + kb))[i] = v[i]; }
}

bool ggml_cuda_internal_lod_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * arena = op->src[0], * list = op->src[1];
    const int32_t * pp = op->op_params + GGML_INTERNAL_OP_PARAMS;
    return arena && list && arena->type == GGML_TYPE_I8 && list->type == GGML_TYPE_I32 && ggml_is_contiguous(list) &&
        pp[4] % 4 == 0 && pp[5] % 4 == 0;
}

void ggml_cuda_internal_lod_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * arena = dst->src[0], * list = dst->src[1];
    const int32_t * pp = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    unsigned long long kh, vh;
    memcpy(&kh, pp + 0, sizeof(kh));
    memcpy(&vh, pp + 2, sizeof(vh));
    const int64_t N = list->ne[1];
    if (N > 0) {
        lod_fill_kernel<<<(unsigned) N, 64, 0, ctx.stream()>>>((char *) arena->data, (const int32_t *) list->data,
            (const char *) kh, (const char *) vh, pp[4], pp[5], pp[6], pp[7]);
        CUDA_CHECK(cudaGetLastError());
    }
}
