#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Recurrent state of one sequence (the "s" rows of the recurrent memory, e.g. delta-net matrices), F32 only.
// The sequence must own its cell alone (no seq_cp sharing). Returns the size of layer il in floats (0: no state on
// that layer, dst == src == nullptr: query only), -1 on error.
LLAMA_API int64_t llama_memory_seq_state_get(struct llama_context * ctx, llama_seq_id seq_id, int32_t il, float * dst);
LLAMA_API int64_t llama_memory_seq_state_set(struct llama_context * ctx, llama_seq_id seq_id, int32_t il, const float * src);
// ... the token shift row of layer il (RWKV: [n_embd_r] floats; the last normed inputs of the time mix and channel mix)
LLAMA_API int64_t llama_memory_seq_shift_get(struct llama_context * ctx, llama_seq_id seq_id, int32_t il, float * dst);
LLAMA_API int64_t llama_memory_seq_shift_set(struct llama_context * ctx, llama_seq_id seq_id, int32_t il, const float * src);

// log-prob mode, temp > 0 (0: off, the default): every output row of a decode is the log-prob of a given target token
// (log-softmax at temperature temp, computed on the device, clamped at about -87.3) instead of the logits, which are not
// copied out. Before every decode, targets[i] is the target of batch token i (only the outputs are read).
LLAMA_API void  llama_set_logprobs       (struct llama_context * ctx, float temp);
LLAMA_API void  llama_set_logprob_targets(struct llama_context * ctx, const llama_token * targets, int32_t n_tokens);
LLAMA_API float llama_get_logprob_ith    (struct llama_context * ctx, int32_t i);

// state-gradient mode (needs the log-prob mode; models with support: EdgeRock, RWKV7): a decode also computes the gradient of
// sum_i w[i] * logp[i] over the log-prob outputs (w[i]: the weight of batch token i, set before every decode) with respect
// to the initial recurrent state of every sequence of the batch (the rows of llama_memory_seq_state_get). Every sequence
// must start at position 0 and the batch must fit in one ubatch. The memory of the sequences is not written: remove
// them after the decode.
LLAMA_API void    llama_set_state_grad        (struct llama_context * ctx, bool on);
// gradient checkpointing: the backward pass in segments of n_layers layers, each recomputed from the hidden state at its
// start (kept by a forward pass): less memory (about one segment of activations), one more forward pass; 0: off
LLAMA_API void    llama_set_state_grad_ckpt   (struct llama_context * ctx, int32_t n_layers);
LLAMA_API void    llama_set_state_grad_weights(struct llama_context * ctx, const float * w, int32_t n_tokens);
// the gradient of layer il of seq_id from the last decode; returns its size in floats (0: no state on that layer, dst ==
// nullptr: query only), -1 if the last decode had no such sequence or layer
LLAMA_API int64_t llama_get_state_grad        (struct llama_context * ctx, llama_seq_id seq_id, int32_t il, float * dst);
// ... of the initial token shift (RWKV7; the rows of llama_memory_seq_shift_get)
LLAMA_API int64_t llama_get_state_grad_shift  (struct llama_context * ctx, llama_seq_id seq_id, int32_t il, float * dst);
// backpropagation through time over chunks (RWKV7): the gradient of the loss with respect to the final state of seq_id on
// layer il, g_s [n_embd_s] for the wkv state and g_r [n_embd_r] for the token shift (nullptr: zero). The next decodes
// in the state-gradient mode add sum(g_s * s_end) + sum(g_r * r_end) to their loss (also with weights all zero), so the
// gradients of the initial state and of the LoRA tensors include what comes after the chunk; kept until cleared
LLAMA_API bool    llama_set_state_grad_end    (struct llama_context * ctx, llama_seq_id seq_id, int32_t il, const float * g_s, const float * g_r);
LLAMA_API void    llama_clear_state_grad_end  (struct llama_context * ctx);

// LoRA training. The A and B tensors of an adapter, sorted by name ("<weight>.lora_a" / ".lora_b"); get and set work on
// F32 adapters only and return the number of floats (-1: no such tensor or not F32), shape: ne[0] ne[1] as in ggml
LLAMA_API int32_t      llama_adapter_lora_n_tensors   (const struct llama_adapter_lora * adapter);
LLAMA_API const char * llama_adapter_lora_tensor_name (const struct llama_adapter_lora * adapter, int32_t i);
LLAMA_API int64_t      llama_adapter_lora_tensor_shape(const struct llama_adapter_lora * adapter, int32_t i, int64_t * ne);
LLAMA_API int64_t      llama_adapter_lora_tensor_get  (const struct llama_adapter_lora * adapter, int32_t i, float * dst);
LLAMA_API int64_t      llama_adapter_lora_tensor_set  (      struct llama_adapter_lora * adapter, int32_t i, const float * src);

// in the state-gradient mode, the A and/or B tensors of an adapter (F32, active in the context) are parameters too: every
// decode adds the gradient of the loss with respect to them to an accumulator (summed over the sequences of the batch).
// adapter nullptr: off. Setting it clears the accumulator.
LLAMA_API void    llama_set_lora_grad  (struct llama_context * ctx, struct llama_adapter_lora * adapter, bool train_a, bool train_b);
// the accumulated gradient of tensor i of that adapter (its size in floats, 0: not trained, -1: no such tensor)
LLAMA_API int64_t llama_get_lora_grad  (struct llama_context * ctx, int32_t i, float * dst);
LLAMA_API void    llama_clear_lora_grad(struct llama_context * ctx);

// gives seq_id its own recurrent cell now (device copy) when it shares one, e.g. right after llama_memory_seq_cp,
// so that llama_memory_seq_state_set works before the next decode; false on error
LLAMA_API bool llama_memory_seq_unshare(struct llama_context * ctx, llama_seq_id seq_id);

// gives the empty sequence seq_id a zeroed recurrent cell before any token, so that llama_memory_seq_state_set can set
// its initial state (a state without a prefix); its first decode starts at position 0 from that state; false on error
LLAMA_API bool llama_memory_seq_seed(struct llama_context * ctx, llama_seq_id seq_id);

// true for the layers of the model that keep a recurrent state (hybrid models: not the attention layers)
LLAMA_API bool llama_model_layer_is_recr(const struct llama_model * model, int32_t il);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
