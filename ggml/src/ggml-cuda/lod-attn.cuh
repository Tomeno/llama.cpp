#pragma once

#include "common-context.cuh"

// Level-of-Detail attention, the per-query part (see src/llama-lod.cpp, internal op "ggml_internal_lod_attn"):
// routing (top-K regions by coarse score), exact attention over the sink, the local window and the opened
// regions' members, and the softmax weights of the closed region summaries.
bool ggml_cuda_internal_lod_attn_supported(const ggml_tensor * op);
void ggml_cuda_internal_lod_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// region table rows written in place (see llama_lod::update_gpu, internal op "ggml_internal_lod_scatter")
bool ggml_cuda_internal_lod_scatter_supported(const ggml_tensor * op);
void ggml_cuda_internal_lod_scatter(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// best region of every new key (see llama_lod::update_gpu, internal op "ggml_internal_lod_assign")
bool ggml_cuda_internal_lod_assign_supported(const ggml_tensor * op);
void ggml_cuda_internal_lod_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// VRAM cache rows copied from the pinned host cache (see llama_lod::refresh_cache, internal op "ggml_internal_lod_fill")
bool ggml_cuda_internal_lod_fill_supported(const ggml_tensor * op);
void ggml_cuda_internal_lod_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
