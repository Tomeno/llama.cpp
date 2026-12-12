#include "lod-attn.cuh"

// Level-of-Detail attention: the per-(token, head) part of the GPU path of src/llama-lod.cpp.
//
// srcs:
//   0 q     F32 [D, H, n_q]
//   1 k     the layer's K cache view [D, n_kv_head, n_kv] (F32, F16 or Q8_0); cell index == position
//   2 v     the layer's V cache view [D, n_kv_head, n_kv]
//   3 c     F32 [R_max, n_q, H]: q . (mean key of region r), unscaled
//   4 cv    F32 [R_max, n_q, H]: q^2 . (key variance of region r), or NULL (no summary correction)
//   5 meta  I32 [R_max + 1 + n_mem, n_kv_head]: CSR offsets of the regions' members, then the members (positions)
//   6 dyn   I32 [4]: pos0 of the ubatch, coverage (positions 1..coverage are in regions), R, LoD ready
//   7, 8    the K/V cache stores of this ubatch (ordering only)
// dst F32 [R_max + D + 1, n_q, H], per (token, head):
//   [0, R_max)        weight exp(coarse_r - M) of every closed region (0 for opened and unused regions)
//   [R_max, R_max+D)  exact part of the attention numerator, scaled by exp(-M)
//   R_max + D         the full denominator (exact + closed summaries), scaled by exp(-M)
// The graph adds mean_v^T . weights and divides by the denominator.
//
// op params after GGML_INTERNAL_OP_PARAMS: scale, route_count, max_region_size, exact_decode_limit, flags,
// summary_gamma, summary_soft; flags: 1 route_norm_query, 2 diag summary, 4 summary_route, 8 open_all

#define LOD_NW 8
#define LOD_NT (LOD_NW*WARP_SIZE)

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
    int     R_max;
    int     n_q;
    int     H;
    int     n_kv_head;
    int64_t meta_ne0;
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
    } else {
        static_assert(T == GGML_TYPE_Q8_0, "unsupported type");
        const block_q8_0 * b = (const block_q8_0 *) row + d/QK8_0;
        return __half2float(b->d) * (float) b->qs[d % QK8_0];
    }
}

static __device__ __forceinline__ float lod_block_sum(float x, float * red) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    x = warp_reduce_sum(x);
    __syncthreads();
    if (lane == 0) { red[warp] = x; }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < LOD_NW; ++w) { s += red[w]; }
    return s;
}

static __device__ __forceinline__ float lod_block_max(float x, float * red) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    x = warp_reduce_max(x);
    __syncthreads();
    if (lane == 0) { red[warp] = x; }
    __syncthreads();
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < LOD_NW; ++w) { m = fmaxf(m, red[w]); }
    return m;
}

template <int D, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(LOD_NT) lod_attn_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v,
        const float * __restrict__ c, const float * __restrict__ cv, const int32_t * __restrict__ meta,
        const int32_t * __restrict__ dyn, float * __restrict__ dst, const lod_attn_params p) {
    constexpr int DL = D / WARP_SIZE; // elements per lane

    const int t    = blockIdx.x;
    const int h    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int kvh  = h / (p.H / p.n_kv_head);

    extern __shared__ float smem[];
    float * route  = smem;                      // [R_max]
    char  * opened = (char *) (smem + p.R_max); // [R_max]

    __shared__ float q_s[D];
    __shared__ float red[LOD_NW];
    __shared__ int   red_i[LOD_NW];
    __shared__ float w_m[LOD_NW], w_s[LOD_NW];
    __shared__ float w_acc[LOD_NW][D];

    const int64_t pos0     = dyn[0];
    const int64_t coverage = dyn[1];
    const int     R        = dyn[2];
    const bool    ready    = dyn[3] != 0;
    const int64_t pos      = pos0 + t;
    const bool    dense    = !ready || pos + 1 <= p.edl || R == 0;

    const float   * qrow  = (const float *) (q + (int64_t) t*p.nbq2 + (int64_t) h*p.nbq1);
    const float   * crow  = c + ((int64_t) h*p.n_q + t)*p.R_max;
    const float   * cvrow = cv ? cv + ((int64_t) h*p.n_q + t)*p.R_max : nullptr;
    float         * orow  = dst + ((int64_t) h*p.n_q + t)*(p.R_max + D + 1);
    const int32_t * offs  = meta + (int64_t) kvh*p.meta_ne0;
    const int32_t * mem   = offs + p.R_max + 1;
    const char    * kbase = k + (int64_t) kvh*p.nbk1;
    const char    * vbase = v + (int64_t) kvh*p.nbv1;

    for (int d = tid; d < D; d += LOD_NT) {
        q_s[d] = qrow[d];
    }
    __syncthreads();

    // coarse scores and routing
    if (!dense) {
        float qr = 1.0f;
        if (p.flags & LOD_F_ROUTE_NORM) {
            float sq = 0.0f;
            for (int d = tid; d < D; d += LOD_NT) { sq += q_s[d]*q_s[d]; }
            sq = lod_block_sum(sq, red);
            qr = sqrtf(fmaxf(sq / D, 1e-12f));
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
            orow[r]   = dd + logn + corr; // coarse logit, replaced by the weight below
            route[r]  = dd / qr + logn + ((p.flags & LOD_F_SROUTE) ? corr / qr : 0.0f);
            opened[r] = 0;
        }
        __syncthreads();

        const int K = min(p.route_count, R);
        if ((p.flags & LOD_F_OPEN_ALL) || K == R) {
            const bool all = p.flags & LOD_F_OPEN_ALL;
            for (int r = tid; r < R; r += LOD_NT) {
                opened[r] = all || offs[r + 1] - offs[r] <= p.max_region;
            }
        } else {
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
                    if (ob > best || (ob == best && oa < arg && oa >= 0)) { best = ob; arg = oa; }
                }
                if (lane == 0) { red[warp] = best; red_i[warp] = arg; }
                __syncthreads();
                if (tid == 0) {
                    float bb = red[0];
                    int   ba = red_i[0];
                    for (int w = 1; w < LOD_NW; ++w) {
                        if (red[w] > bb || (red[w] == bb && red_i[w] < ba && red_i[w] >= 0)) { bb = red[w]; ba = red_i[w]; }
                    }
                    if (ba >= 0) {
                        route[ba]  = -INFINITY;
                        opened[ba] = offs[ba + 1] - offs[ba] <= p.max_region;
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }

    // exact keys: online softmax per warp
    float m = -INFINITY, s = 0.0f;
    float acc[DL];
#pragma unroll
    for (int j = 0; j < DL; ++j) { acc[j] = 0.0f; }

    auto add_key = [&](const int64_t ps) {
        const char * kr = kbase + ps*p.nbk2;
        float part = 0.0f;
#pragma unroll
        for (int j = 0; j < DL; ++j) {
            part += q_s[lane + WARP_SIZE*j] * lod_load<TK>(kr, lane + WARP_SIZE*j);
        }
        const float logit = warp_reduce_sum(part) * p.scale;
        if (logit > m) {
            const float cf = expf(m - logit);
            s *= cf;
#pragma unroll
            for (int j = 0; j < DL; ++j) { acc[j] *= cf; }
            m = logit;
        }
        const float w = expf(logit - m);
        s += w;
        const char * vr = vbase + ps*p.nbv2;
#pragma unroll
        for (int j = 0; j < DL; ++j) { acc[j] += w * lod_load<TV>(vr, lane + WARP_SIZE*j); }
    };

    if (dense) {
        for (int64_t i = warp; i <= pos; i += LOD_NW) {
            add_key(i);
        }
    } else {
        // sink, then the local window coverage+1 .. pos
        const int64_t n_loc = 1 + pos - coverage;
        for (int64_t i = warp; i < n_loc; i += LOD_NW) {
            add_key(i == 0 ? 0 : coverage + i);
        }
        for (int r = 0; r < R; ++r) {
            if (!opened[r]) {
                continue;
            }
            const int b = offs[r], e = offs[r + 1];
            for (int i = b + warp; i < e; i += LOD_NW) {
                add_key(mem[i]);
            }
        }
    }

    if (lane == 0) { w_m[warp] = m; w_s[warp] = s; }
#pragma unroll
    for (int j = 0; j < DL; ++j) { w_acc[warp][lane + WARP_SIZE*j] = acc[j]; }
    __syncthreads();

    float me = -INFINITY;
#pragma unroll
    for (int w = 0; w < LOD_NW; ++w) { me = fmaxf(me, w_m[w]); }
    float se = 0.0f;
    float f[LOD_NW];
#pragma unroll
    for (int w = 0; w < LOD_NW; ++w) {
        f[w] = w_s[w] > 0.0f ? expf(w_m[w] - me) : 0.0f;
        se += w_s[w] * f[w];
    }

    // closed summaries
    float M = me, sum_c = 0.0f;
    if (!dense) {
        float mc = -INFINITY;
        for (int r = tid; r < R; r += LOD_NT) {
            if (!opened[r]) { mc = fmaxf(mc, orow[r]); }
        }
        M = fmaxf(me, lod_block_max(mc, red));
        float sc = 0.0f;
        for (int r = tid; r < R; r += LOD_NT) {
            const float w = opened[r] ? 0.0f : expf(orow[r] - M);
            orow[r] = w;
            sc += w;
        }
        for (int r = R + tid; r < p.R_max; r += LOD_NT) {
            orow[r] = 0.0f;
        }
        sum_c = lod_block_sum(sc, red);
    } else {
        for (int r = tid; r < p.R_max; r += LOD_NT) {
            orow[r] = 0.0f;
        }
    }

    const float fe = expf(me - M);
    for (int d = tid; d < D; d += LOD_NT) {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < LOD_NW; ++w) { a += w_acc[w][d] * f[w]; }
        orow[p.R_max + d] = a * fe;
    }
    if (tid == 0) {
        orow[p.R_max + D] = se * fe + sum_c;
    }
}

static bool lod_type_ok(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0;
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
    const size_t smem = (size_t) p.R_max * (sizeof(float) + 1);
    auto kernel = lod_attn_kernel<D, TK, TV>;
    if (smem > 48*1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    }
    const dim3 grid(p.n_q, p.H, 1);
    kernel<<<grid, LOD_NT, smem, ctx.stream()>>>(
        (const char *) q->data, (const char *) k->data, (const char *) v->data, (const float *) c->data,
        cv ? (const float *) cv->data : nullptr, (const int32_t *) dst->src[5]->data, (const int32_t *) dst->src[6]->data,
        (float *) dst->data, p);
    CUDA_CHECK(cudaGetLastError());
}

template <int D, ggml_type TK>
static void lod_attn_dispatch_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const lod_attn_params & p) {
    switch (dst->src[2]->type) {
        case GGML_TYPE_F32:  lod_attn_launch<D, TK, GGML_TYPE_F32 >(ctx, dst, p); break;
        case GGML_TYPE_F16:  lod_attn_launch<D, TK, GGML_TYPE_F16 >(ctx, dst, p); break;
        case GGML_TYPE_Q8_0: lod_attn_launch<D, TK, GGML_TYPE_Q8_0>(ctx, dst, p); break;
        default: GGML_ABORT("LoD: unsupported V type");
    }
}

template <int D>
static void lod_attn_dispatch_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const lod_attn_params & p) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_F32:  lod_attn_dispatch_v<D, GGML_TYPE_F32 >(ctx, dst, p); break;
        case GGML_TYPE_F16:  lod_attn_dispatch_v<D, GGML_TYPE_F16 >(ctx, dst, p); break;
        case GGML_TYPE_Q8_0: lod_attn_dispatch_v<D, GGML_TYPE_Q8_0>(ctx, dst, p); break;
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
    p.R_max     = (int) c->ne[0];
    p.n_q       = (int) q->ne[2];
    p.H         = (int) q->ne[1];
    p.n_kv_head = (int) k->ne[1];
    p.meta_ne0  = meta->ne[0];
    p.nbq1 = q->nb[1]; p.nbq2 = q->nb[2];
    p.nbk1 = k->nb[1]; p.nbk2 = k->nb[2];
    p.nbv1 = v->nb[1]; p.nbv2 = v->nb[2];

    GGML_ASSERT(dst->ne[0] == p.R_max + q->ne[0] + 1 && dst->ne[1] == p.n_q && dst->ne[2] == p.H);
    GGML_ASSERT(p.H % p.n_kv_head == 0);

    switch (q->ne[0]) {
        case  64: lod_attn_dispatch_k< 64>(ctx, dst, p); break;
        case 128: lod_attn_dispatch_k<128>(ctx, dst, p); break;
        case 256: lod_attn_dispatch_k<256>(ctx, dst, p); break;
        default: GGML_ABORT("LoD: unsupported head size");
    }
}
