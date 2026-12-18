#include "common-context.cuh"

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_out_prod_supported(const ggml_tensor * op);
