#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
    int cand_count; // compact mode: candidates written so far
    int compact;    // 1: the bin of the prefix fits in the candidate buffer, the last pass and the gather skip the row
};

// the histograms of all passes use this many bins per block
#define TOP_K_RADIX_NBINS 2048
// candidates per row for the compact mode
#define TOP_K_RADIX_CAND 2048

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0, 0, 0};
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift,
        int bits) {
    constexpr int NBINS = TOP_K_RADIX_NBINS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const top_k_radix_state state = states[row];
    if (state.compact) {
        return;
    }
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    const int     nbins     = 1 << bits;
    __shared__ int histogram[NBINS];

    for (int i = tid; i < nbins; i += BLOCK_SIZE) {
        histogram[i] = 0;
    }
    __syncthreads();

    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (nbins - 1)], 1);
        }
    }
    __syncthreads();

    int * out = block_histograms + ((size_t) row * blocks_per_row + row_block) * NBINS;
    for (int i = tid; i < nbins; i += BLOCK_SIZE) {
        out[i] = histogram[i];
    }
}

// picks the bin of the rank, the highest bins first; with try_compact set, a row whose bin fits in the candidate buffer goes to compact mode
template<int BLOCK_SIZE>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift,
        int bits,
        bool try_compact) {
    constexpr int NBINS = TOP_K_RADIX_NBINS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    // read before the barriers: the owner thread of the bin overwrites it at the end
    top_k_radix_state state = states[row];
    if (state.compact) {
        return;
    }
    const int nbins = 1 << bits;
    const int per   = (nbins + BLOCK_SIZE - 1) / BLOCK_SIZE;
    __shared__ int histogram[NBINS];
    __shared__ int suffix[BLOCK_SIZE];

    for (int i = tid; i < nbins; i += BLOCK_SIZE) {
        int count = 0;
        for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
            count += block_histograms[((size_t) row * blocks_per_row + row_block) * NBINS + i];
        }
        histogram[i] = count;
    }
    __syncthreads();

    // thread t owns the bins [t*per, (t+1)*per); suffix[t] counts the bins above them
    int own = 0;
    for (int i = tid * per; i < min((tid + 1) * per, nbins); ++i) {
        own += histogram[i];
    }
    suffix[tid] = own;
    __syncthreads();
    for (int off = 1; off < BLOCK_SIZE; off *= 2) {
        const int v = tid + off < BLOCK_SIZE ? suffix[tid + off] : 0;
        __syncthreads();
        suffix[tid] += v;
        __syncthreads();
    }
    const int above = suffix[tid] - own;

    const int lo = tid * per;
    const int hi = min((tid + 1) * per, nbins);
    // the owner thread of the bin: the bins above hold fewer than rank keys, the bins down to its last bin hold enough.
    // if all bins together hold fewer than rank keys, thread 0 takes bin 0 as before.
    if (lo < nbins && ((above < state.rank && above + own >= state.rank) || (tid == 0 && above + own < state.rank))) {
        int rank = state.rank - above;
        int bin  = hi - 1;
        while (bin > lo && histogram[bin] < rank) {
            rank -= histogram[bin--];
        }
        state.rank = rank;
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (nbins - 1) << shift;
        state.compact = try_compact && histogram[bin] <= TOP_K_RADIX_CAND;
        states[row] = state;
    }
}

// compact mode: the keys above the bin of the prefix go to the result, the keys in the bin go to the candidate buffer
template<int BLOCK_SIZE>
static __global__ void top_k_radix_compact(
        const float * __restrict__ src,
        int * __restrict__ dst,
        uint64_t * __restrict__ cands,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    top_k_radix_state * state = &states[row];
    if (!state->compact) {
        return;
    }
    const uint32_t prefix = state->prefix;
    const uint32_t mask   = state->prefix_mask;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    uint64_t * row_cands = cands + (size_t) row * TOP_K_RADIX_CAND;

    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    for (int64_t col = col_begin + threadIdx.x; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        const uint32_t top = key & mask;
        if (top > prefix) {
            row_dst[atomicAdd(&state->greater_count, 1)] = col;
        } else if (top == prefix) {
            // high key first, then low column first
            row_cands[atomicAdd(&state->cand_count, 1)] = ((uint64_t) key << 32) | (uint32_t) ~(uint32_t) col;
        }
    }
}

// compact mode: sort the candidates of a row and take the first rank of them
template<int BLOCK_SIZE>
static __global__ void top_k_radix_finish(
        int * __restrict__ dst,
        const uint64_t * __restrict__ cands,
        const top_k_radix_state * __restrict__ states,
        int k) {
    const int row = blockIdx.x;
    const top_k_radix_state state = states[row];
    if (!state.compact) {
        return;
    }
    __shared__ uint64_t v[TOP_K_RADIX_CAND];
    const int n = state.cand_count;
    int np = 1;
    while (np < n) {
        np *= 2;
    }
    for (int i = threadIdx.x; i < np; i += BLOCK_SIZE) {
        v[i] = i < n ? cands[(size_t) row * TOP_K_RADIX_CAND + i] : 0;
    }
    __syncthreads();

    // bitonic sort, descending
    for (int size = 2; size <= np; size *= 2) {
        for (int stride = size / 2; stride > 0; stride /= 2) {
            for (int i = threadIdx.x; i < np; i += BLOCK_SIZE) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const uint64_t a = v[i];
                    const uint64_t b = v[j];
                    if (desc ? a < b : a > b) {
                        v[i] = b;
                        v[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    int * row_dst = dst + (size_t) row * k + (k - state.rank);
    for (int i = threadIdx.x; i < state.rank; i += BLOCK_SIZE) {
        row_dst[i] = (int) ~(uint32_t) v[i];
    }
}

template<int BLOCK_SIZE, int LAST_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = TOP_K_RADIX_NBINS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    if (state->compact) {
        return;
    }
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & ((1 << LAST_BITS) - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS = TOP_K_RADIX_NBINS;
    // two 11-bit passes, then the compact mode; rows with too many keys in the bin take a 10-bit pass and the gather
    constexpr int BITS0 = 11;
    constexpr int BITS1 = 11;
    constexpr int BITS2 = 32 - BITS0 - BITS1;

    // enough blocks to fill the GPU, at least 1024 columns per block
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t want = std::max<int64_t>(1, (8 * (int64_t) nsm + nrows - 1) / nrows);
    const int blocks_per_row = (int) std::min<int64_t>(std::min<int64_t>(want, ((int64_t) ncols + 1023) / 1024), 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram and candidate memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int) + TOP_K_RADIX_CAND * sizeof(uint64_t), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<uint64_t> cands_alloc(pool, (size_t) chunk_nrows * TOP_K_RADIX_CAND);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    uint64_t * cands = cands_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        const int passes[3][2] = { { 32 - BITS0, BITS0 }, { BITS2, BITS1 }, { 0, BITS2 } };
        for (int p = 0; p < 3; ++p) {
            top_k_radix_histogram<BLOCK_SIZE>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, passes[p][0], passes[p][1]);
            top_k_radix_select<BLOCK_SIZE>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, passes[p][0], passes[p][1], p == 1);
            if (p == 1) {
                top_k_radix_compact<BLOCK_SIZE>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(src, dst, cands, states, ncols, block_cols, k, blocks_per_row);
                top_k_radix_finish<BLOCK_SIZE>
                    <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(dst, cands, states, k);
            }
        }

        top_k_radix_gather<BLOCK_SIZE, BITS2>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
