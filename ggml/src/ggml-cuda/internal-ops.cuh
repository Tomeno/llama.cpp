#include "common.cuh"

#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[4] = {};
    cudaEvent_t  event      = nullptr;

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the last stream

    // LoD kv=host prompt: copies of the host cache into the staging buffer, one layer ahead
    cudaStream_t lod_stream = nullptr;
    cudaEvent_t  lod_free   = nullptr; // the staging buffer's readers are done
    cudaEvent_t  lod_ready  = nullptr; // the copy is done
    bool         lod_open   = false;   // a copy did not join yet
    const void * lod_staged = nullptr; // the plan of that copy

    ~ggml_cuda_internal_async();
};

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);
