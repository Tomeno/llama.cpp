#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

template <bool relu_sqr>
static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float y = tanhf(scale * x[i]) * softcap;
    if constexpr (relu_sqr) {
        const float r = fmaxf(y, 0.0f);
        dst[i] = r * r;
    } else {
        dst[i] = y;
    }
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, const bool relu_sqr, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    if (relu_sqr) {
        ggml_cuda_kernel_launch(softcap_f32<true>,  launch_params, x, dst, scale, softcap, k);
    } else {
        ggml_cuda_kernel_launch(softcap_f32<false>, launch_params, x, dst, scale, softcap, k);
    }
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE, then GGML_UNARY_OP_RELU + GGML_OP_SQR if out is set
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src, ggml_tensor * out) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)(out ? out : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), out != nullptr, stream);
}
