#include "lod-attn.cuh"

// Level-of-Detail attention: the per-(token, head) part of the GPU path of src/llama-lod.cpp.
//
// srcs:
//   0 q     F32 [D, H, n_q]
//   1 k     the layer's K cache view [D, n_kv_head, n_kv] (F32, F16, Q8_0 or Q5_1); cell index == position
//   2 v     the layer's V cache view [D, n_kv_head, n_kv]
//   3 c     F32 [R_max, n_q, H]: q . (mean key of region r), unscaled
//   4 cv    F32 [R_max, n_q, H]: q^2 . (key variance of region r), or NULL (no summary correction)
//   5 meta  I32 [R_max + 1 + n_mem, n_kv_head]: CSR offsets of the regions' members, then the members (positions)
//   6 dyn   I32 [12]: pos0 of the ubatch, coverage (positions 1..coverage are in regions), R, LoD ready, then two
//           64-bit pointers (0 if none) to K and V rows in pinned host memory, then the ring size W:
//           W == 0: k/v are the full cache; opened members are read from the host rows if there are any
//           W >  0: k/v are a ring of the last W positions (row p % W); older positions come from the host rows
//           (the whole cache lives there, kv=host)
//   7, 8    the K/V cache stores of this ubatch (ordering only); with a ring (W > 0) and no host pointers:
//           the full K/V cache views (in VRAM, same row layout), read for positions outside the ring
// dst F32 [row, n_q, H], row = lod_attn_row(R_max, D, n_split) (see below), per (token, head):
//   [0, R_max)        weight exp(coarse_r - M) of every closed region (0 for opened and unused regions)
//   [R_max, R_max+D)  exact part of the attention numerator, scaled by exp(-M)
//   R_max + D         the full denominator (exact + closed summaries), scaled by exp(-M)
//   then scratch: the routed regions, and the partial softmax of every split of the exact keys
// The graph adds mean_v^T . weights and divides by the denominator.
//
// op params after GGML_INTERNAL_OP_PARAMS: scale, route_count, max_region_size, exact_decode_limit, flags,
// summary_gamma, summary_soft, n_split; flags: 1 route_norm_query, 2 diag summary, 4 summary_route, 8 open_all
//
// Three kernels: route (coarse scores, top-K), exact (the sink, local window and opened members, split over
// n_split blocks per query, 4 keys per warp in flight), combine (merge the splits, closed summaries).

#define LOD_NW 8
#define LOD_NT (LOD_NW*WARP_SIZE)
#define LOD_X_NW 4                 // warps per block of the exact kernel
#define LOD_X_NT (LOD_X_NW*WARP_SIZE)
#define LOD_ILP 4                  // keys per warp in flight
#define LOD_MAXOPEN 128            // max routed regions per query
#define LOD_SEL (4 + 2*LOD_MAXOPEN) // scratch: n_open, dense, pad, pad, region ids, member prefix sums

enum {
    LOD_F_ROUTE_NORM = 1,
    LOD_F_DIAG       = 2,
    LOD_F_SROUTE     = 4,
    LOD_F_OPEN_ALL   = 8,
};

struct lod_attn_params {
    float   scale;
    float   gamma;
    float   soft;
    int     route_count;
    int     max_region;
    int     edl;
    int     flags;
    int     n_split;
    int     R_max;
    int     D;
    int     n_q;
    int     H;
    int     n_kv_head;
    int64_t meta_ne0;
    int64_t row;      // dst row length
    int64_t off_sel;  // scratch offsets in the row
    int64_t off_part;
    int64_t nbq1, nbq2;
    int64_t nbk1, nbk2;
    int64_t nbv1, nbv2;
};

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
        static_assert(T == GGML_TYPE_Q5_1, "unsupported type");
        const block_q5_1 * b = (const block_q5_1 *) row + d/QK5_1;
        const int j = d % QK5_1;
        uint32_t qh;
        memcpy(&qh, b->qh, sizeof(qh));
        const int lo = j < QK5_1/2 ? (b->qs[j] & 0x0F) : (b->qs[j - QK5_1/2] >> 4);
        const int q5 = lo | (((qh >> j) & 1) << 4);
        const float2 dm = __half22float2(b->dm);
        return dm.x * (float) q5 + dm.y;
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

// coarse scores and routing: one block per (token, head)
static __global__ void __launch_bounds__(LOD_NT) lod_route_kernel(
        const char * __restrict__ q, const float * __restrict__ c, const float * __restrict__ cv,
        const int32_t * __restrict__ meta, const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int kvh = h / (p.H / p.n_kv_head);
    const lod_pos_info pi = lod_pos(dyn, p, t);
    const int R = pi.R;

    float   * orow = dst + ((int64_t) h*p.n_q + t)*p.row;
    int32_t * sel  = (int32_t *) (orow + p.off_sel);
    if (pi.dense) {
        if (tid == 0) { sel[0] = 0; sel[1] = 1; }
        return;
    }

    extern __shared__ float route[]; // [R_max]
    __shared__ float red[LOD_NW];
    __shared__ int   red_i[LOD_NW];
    __shared__ int   n_open;

    const float   * qrow  = (const float *) (q + (int64_t) t*p.nbq2 + (int64_t) h*p.nbq1);
    const float   * crow  = c + ((int64_t) h*p.n_q + t)*p.R_max;
    const float   * cvrow = cv ? cv + ((int64_t) h*p.n_q + t)*p.R_max : nullptr;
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
        route[r] = dd / qr + logn + ((p.flags & LOD_F_SROUTE) ? corr / qr : 0.0f);
    }
    if (tid == 0) { n_open = 0; }
    __syncthreads();

    const int K = min(p.route_count, R);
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
    if (tid == 0) {
        // member prefix sums of the opened regions
        int32_t * pre = sel + 4 + LOD_MAXOPEN;
        int acc = 0;
        for (int j = 0; j < n_open; ++j) {
            pre[j] = acc;
            const int r = sel[4 + j];
            acc += offs[r + 1] - offs[r];
        }
        pre[n_open] = acc;
        sel[0] = n_open;
        sel[1] = 0;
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
    __shared__ int   s_ids[LOD_MAXOPEN];
    __shared__ int   s_pre[LOD_MAXOPEN + 1];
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
        s_pre[j] = sel[4 + LOD_MAXOPEN + j];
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

// merge the splits and add the closed summaries: one block per (token, head)
static __global__ void __launch_bounds__(LOD_NT) lod_combine_kernel(
        const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const lod_pos_info pi = lod_pos(dyn, p, t);
    const int R = pi.R;

    float         * orow = dst + ((int64_t) h*p.n_q + t)*p.row;
    const int32_t * sel  = (const int32_t *) (orow + p.off_sel);

    extern __shared__ char opened[]; // [R_max]
    __shared__ float red[LOD_NW];

    float me = -INFINITY;
    for (int sp = 0; sp < p.n_split; ++sp) {
        me = fmaxf(me, orow[p.off_part + (int64_t) sp*(p.D + 2)]);
    }
    float se = 0.0f;
    for (int sp = 0; sp < p.n_split; ++sp) {
        const float * part = orow + p.off_part + (int64_t) sp*(p.D + 2);
        se += part[1] > 0.0f ? part[1] * expf(part[0] - me) : 0.0f;
    }

    float M = me, sum_c = 0.0f;
    if (!pi.dense) {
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
    for (int d = tid; d < p.D; d += LOD_NT) {
        float a = 0.0f;
        for (int sp = 0; sp < p.n_split; ++sp) {
            const float * part = orow + p.off_part + (int64_t) sp*(p.D + 2);
            a += part[1] > 0.0f ? part[2 + d] * expf(part[0] - me) : 0.0f;
        }
        orow[p.R_max + d] = a * fe;
    }
    if (tid == 0) {
        orow[p.R_max + p.D] = se * fe + sum_c;
    }
}

static bool lod_type_ok(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_1;
}

bool ggml_cuda_internal_lod_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * c = op->src[3], * meta = op->src[5], * dyn = op->src[6];
    if (!q || !k || !v || !c || !meta || !dyn) {
        return false;
    }
    const int64_t D = q->ne[0];
    return q->type == GGML_TYPE_F32 && c->type == GGML_TYPE_F32 && meta->type == GGML_TYPE_I32 && dyn->type == GGML_TYPE_I32 &&
        op->type == GGML_TYPE_F32 && lod_type_ok(k->type) && lod_type_ok(v->type) &&
        k->ne[0] == D && v->ne[0] == D && (D == 64 || D == 128 || D == 256) &&
        q->nb[0] == sizeof(float) && ggml_is_contiguous(c) && ggml_is_contiguous(op) &&
        (op->src[4] == nullptr || (op->src[4]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[4])));
}

template <int D, ggml_type TK, ggml_type TV>
static void lod_attn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const lod_attn_params & p) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * c = dst->src[3], * cv = dst->src[4];
    const int32_t * meta = (const int32_t *) dst->src[5]->data;
    const int32_t * dyn  = (const int32_t *) dst->src[6]->data;
    float * out = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    const size_t smem_route = (size_t) p.R_max * sizeof(float);
    if (smem_route > 48*1024) {
        CUDA_CHECK(cudaFuncSetAttribute(lod_route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_route));
    }
    lod_route_kernel<<<dim3(p.n_q, p.H, 1), LOD_NT, smem_route, stream>>>(
        (const char *) q->data, (const float *) c->data, cv ? (const float *) cv->data : nullptr, meta, dyn, out, p);
    CUDA_CHECK(cudaGetLastError());

    lod_exact_kernel<D, TK, TV><<<dim3(p.n_q, p.H, p.n_split), LOD_X_NT, 0, stream>>>(
        (const char *) q->data, (const char *) k->data, (const char *) v->data,
        dst->src[7] ? (const char *) dst->src[7]->data : nullptr, dst->src[8] ? (const char *) dst->src[8]->data : nullptr,
        meta, dyn, out, p);
    CUDA_CHECK(cudaGetLastError());

    lod_combine_kernel<<<dim3(p.n_q, p.H, 1), LOD_NT, (size_t) p.R_max, stream>>>(dyn, out, p);
    CUDA_CHECK(cudaGetLastError());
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
        default: GGML_ABORT("LoD: unsupported K type");
    }
}

void ggml_cuda_internal_lod_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * c = dst->src[3], * meta = dst->src[5];
    const int32_t * op = dst->op_params + GGML_INTERNAL_OP_PARAMS;

    lod_attn_params p;
    memcpy(&p.scale, op + 0, sizeof(float));
    p.route_count = op[1];
    p.max_region  = op[2];
    p.edl         = op[3];
    p.flags       = op[4];
    memcpy(&p.gamma, op + 5, sizeof(float));
    memcpy(&p.soft,  op + 6, sizeof(float));
    p.n_split   = op[7];
    p.R_max     = (int) c->ne[0];
    p.D         = (int) q->ne[0];
    p.n_q       = (int) q->ne[2];
    p.H         = (int) q->ne[1];
    p.n_kv_head = (int) k->ne[1];
    p.meta_ne0  = meta->ne[0];
    p.row       = dst->ne[0];
    p.off_sel   = p.R_max + p.D + 4;
    p.off_part  = p.off_sel + LOD_SEL;
    p.nbq1 = q->nb[1]; p.nbq2 = q->nb[2];
    p.nbk1 = k->nb[1]; p.nbk2 = k->nb[2];
    p.nbv1 = v->nb[1]; p.nbv2 = v->nb[2];

    GGML_ASSERT(p.row >= p.off_part + (int64_t) p.n_split*(p.D + 2) && dst->ne[1] == p.n_q && dst->ne[2] == p.H);
    GGML_ASSERT(p.H % p.n_kv_head == 0);
    GGML_ASSERT(p.route_count <= LOD_MAXOPEN && "LoD gpu: route_count > 128 is not supported");
    GGML_ASSERT(p.n_split >= 1);

    switch (q->ne[0]) {
        case  64: lod_attn_dispatch_k< 64>(ctx, dst, p); break;
        case 128: lod_attn_dispatch_k<128>(ctx, dst, p); break;
        case 256: lod_attn_dispatch_k<256>(ctx, dst, p); break;
        default: GGML_ABORT("LoD: unsupported head size");
    }
}
