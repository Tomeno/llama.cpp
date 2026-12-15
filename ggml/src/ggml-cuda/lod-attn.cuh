#pragma once

#include "common.cuh"

// Level-of-Detail attention, the per-query part (see src/llama-lod.cpp, internal op "ggml_internal_lod_attn"):
// routing (top-K regions by coarse score), exact attention over the sink, the local window and the opened
// regions' members, and the softmax weights of the closed region summaries.
bool ggml_cuda_internal_lod_attn_supported(const ggml_tensor * op);
void ggml_cuda_internal_lod_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// region table rows written in place (see llama_lod::update_gpu, internal op "ggml_internal_lod_scatter")
bool ggml_cuda_internal_lod_scatter_supported(const ggml_tensor * op);
void ggml_cuda_internal_lod_scatter(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
