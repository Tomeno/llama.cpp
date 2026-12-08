#include "models.h"

#include "llama-memory-recurrent.h"

// state_grad: the initial wkv states of the ubatch sequences on one layer, as a parameter: a copy of their cache rows
class llm_graph_input_rwkv_state_param : public llm_graph_input_i {
public:
    llm_graph_input_rwkv_state_param(const llama_memory_recurrent_context * mctx, ggml_tensor * s_all) : mctx(mctx), s_all(s_all) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        GGML_ASSERT(s_all->type == GGML_TYPE_F32);

        const size_t row = ggml_row_size(param->type, param->ne[0]);
        std::vector<uint8_t> buf(row);
        for (int64_t i = 0; i < param->ne[1]; ++i) {
            const int32_t cell = mctx->s_copy(i);
            if (cell == mctx->get_rs_z()) {
                std::fill(buf.begin(), buf.end(), 0); // a new sequence: the zero state
            } else {
                ggml_backend_tensor_get(s_all, buf.data(), cell*s_all->nb[1], row);
            }
            ggml_backend_tensor_set(param, buf.data(), i*param->nb[1], row);
        }
    }

    const llama_memory_recurrent_context * mctx;
    ggml_tensor * s_all;

    ggml_tensor * param = nullptr; // F32 [n_embd_s, n_seqs]
};

// state_grad segment: a tensor from host data (the input of the segment, or the gradient of its output)
class llm_graph_input_rwkv_seg_host : public llm_graph_input_i {
public:
    llm_graph_input_rwkv_seg_host(const std::vector<float> * data) : data(data) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        GGML_ASSERT(data && data->size() == (size_t) ggml_nelements(t));
        ggml_backend_tensor_set(t, data->data(), 0, ggml_nbytes(t));
    }

    const std::vector<float> * data;

    ggml_tensor * t = nullptr;
};

// state_grad: the given gradients of the final states of the ubatch sequences on one layer (zero for the sequences
// without one)
class llm_graph_input_rwkv_state_end : public llm_graph_input_i {
public:
    llm_graph_input_rwkv_state_end(const llm_graph_state_end_grads * grads, int il, bool shift) : grads(grads), il(il), shift(shift) {}

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n = g->ne[0];
        std::vector<float> buf(n);
        for (int64_t i = 0; i < g->ne[1]; ++i) {
            std::fill(buf.begin(), buf.end(), 0.0f);
            const auto it = grads->find(ubatch->seq_id[i*ubatch->n_seq_tokens][0]);
            if (it != grads->end()) {
                const auto & per_layer = shift ? it->second.r : it->second.s;
                if (il < (int) per_layer.size() && !per_layer[il].empty()) {
                    GGML_ASSERT((int64_t) per_layer[il].size() == n);
                    std::copy(per_layer[il].begin(), per_layer[il].end(), buf.begin());
                }
            }
            ggml_backend_tensor_set(g, buf.data(), i*g->nb[1], n*sizeof(float));
        }
    }

    const llm_graph_state_end_grads * grads;
    const int  il;
    const bool shift;

    ggml_tensor * g = nullptr; // F32 [n, n_seqs]
};

llm_build_rwkv7_base::llm_build_rwkv7_base(const llm_graph_params & params) :
    llm_graph_context(params) {}

ggml_tensor * llm_build_rwkv7_base::build_seg_host(const std::vector<float> * data, int64_t ne2) const {
    auto inp = std::make_unique<llm_graph_input_rwkv_seg_host>(data);
    inp->t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens, ne2);
    ggml_set_input(inp->t);
    ggml_tensor * t = inp->t;
    res->add_input(std::move(inp));
    return t;
}

ggml_tensor * llm_build_rwkv7_base::build_rwkv7_shift_param(int il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);
    const int64_t n_seqs = ubatch.n_seqs;

    auto inp = std::make_unique<llm_graph_input_rwkv_state_param>(mctx_cur, mctx_cur->get_r_l(il));
    inp->param = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_r(), n_seqs);
    ggml_set_input(inp->param);
    ggml_set_param(inp->param);
    ggml_format_name(inp->param, "shift_param-%d", il);
    res->t_shift_param[il] = inp->param;
    ggml_tensor * t = inp->param;
    res->add_input(std::move(inp));

    return ggml_reshape_3d(ctx0, t, hparams.n_embd, hparams.token_shift_count, n_seqs);
}

void llm_build_rwkv7_base::build_rwkv7_state_end_loss(ggml_tensor * end, int il, bool shift) const {
    if (!cparams.state_grad || !state_end || state_end->empty() || (grad_seg && grad_seg->fwd_only)) {
        return;
    }
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n      = shift ? hparams.n_embd_r() : hparams.n_embd_s();
    GGML_ASSERT(ggml_nelements(end) == n*n_seqs);

    auto inp = std::make_unique<llm_graph_input_rwkv_state_end>(state_end, il, shift);
    inp->g = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n, n_seqs);
    ggml_set_input(inp->g);
    ggml_tensor * g = inp->g;
    res->add_input(std::move(inp));

    ggml_tensor * e = ggml_is_contiguous(end) ? end : ggml_cont(ctx0, end);
    res->t_loss_terms.push_back(ggml_sum(ctx0, ggml_mul(ctx0, ggml_reshape_2d(ctx0, e, n, n_seqs), g)));
}

ggml_tensor * llm_build_rwkv7_base::build_rwkv7_channel_mix(const llama_layer * layer,
                                                            ggml_tensor *       cur,
                                                            ggml_tensor *       x_prev,
                                                            llm_arch            arch) const {
    ggml_tensor * sx = ggml_sub(ctx0, x_prev, cur);
    switch (arch) {
        case LLM_ARCH_RWKV7:
            {
                ggml_tensor * xk = ggml_add(ctx0, ggml_mul(ctx0, sx, layer->channel_mix_lerp_k), cur);

                ggml_tensor * k = ggml_sqr(ctx0, ggml_relu(ctx0, build_lora_mm(layer->channel_mix_key, xk)));

                cur = build_lora_mm(layer->channel_mix_value, k);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
    return cur;
}

bool llm_build_rwkv7_base::rwkv7_fused(const llama_layer & layer) const {
    return layer.time_mix_g1 && layer.time_mix_g2 && layer.time_mix_ln && layer.time_mix_ln_b;
}

ggml_tensor * llm_build_rwkv7_base::build_rwkv7_decay_pre(const llama_layer & layer, ggml_tensor * xw) const {
    ggml_tensor * pre = build_lora_mm(layer.time_mix_w2, ggml_tanh(ctx0, build_lora_mm(layer.time_mix_w1, xw)));
    // a LoRA "pair" on the w0 vector is a per-channel offset of the decay bias: a [n_embd, 1] * b [1, 1] * scale.
    // It is added here, not to w0, because the fused decay op has no gradient for w0 (same value either way).
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(layer.time_mix_w0);
        if (lw == nullptr) {
            continue;
        }
        ggml_tensor * d = ggml_mul(ctx0, ggml_reshape_2d(ctx0, lw->a, lw->a->ne[0], 1), lw->b);
        pre = ggml_add(ctx0, pre, ggml_scale(ctx0, d, lw->get_scale(lora.first->alpha, lora.second)));
    }
    return pre;
}

ggml_tensor * llm_build_rwkv7_base::build_rwkv7_time_mix(llm_graph_input_rs * inp,
                                                         ggml_tensor *        cur,
                                                         ggml_tensor *        x_prev,
                                                         ggml_tensor *&       first_layer_value,
                                                         const llama_ubatch & ubatch,
                                                         int                  il,
                                                         ggml_tensor *        shift) const {
    const auto n_tokens     = ubatch.n_tokens;
    const auto n_seqs       = ubatch.n_seqs;
    const auto n_embd       = hparams.n_embd;
    const auto head_size    = hparams.wkv_head_size;
    const auto head_count   = n_embd / head_size;
    const auto n_seq_tokens = ubatch.n_seq_tokens;

    const auto & layer = model.layers[il];

    bool has_gating = layer.time_mix_g1 && layer.time_mix_g2;

    if (shift && rwkv7_fused(layer)) {
        return build_rwkv7_time_mix_fused(inp, cur, shift, first_layer_value, ubatch, il);
    }

    ggml_tensor * sx    = ggml_sub(ctx0, x_prev, cur);
    ggml_tensor * dummy = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_embd, n_seq_tokens, n_seqs, has_gating ? 6 : 5);
    sx                  = ggml_repeat(ctx0, sx, dummy);

    ggml_tensor * xxx = ggml_add(ctx0, ggml_mul(ctx0, sx, layer.time_mix_lerp_fused), cur);

    ggml_tensor * xr = ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], 0);
    ggml_tensor * xw = ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * sizeof(float));
    ggml_tensor * xk = ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 2 * sizeof(float));
    ggml_tensor * xv = ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 3 * sizeof(float));
    ggml_tensor * xa = ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 4 * sizeof(float));
    ggml_tensor * xg =
        has_gating ? ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 5 * sizeof(float)) :
                     nullptr;

    ggml_tensor * r = build_lora_mm(layer.time_mix_receptance, xr);
    ggml_tensor * w = ggml_add(ctx0, build_rwkv7_decay_pre(layer, xw), layer.time_mix_w0);
    w = ggml_exp(ctx0, ggml_scale(ctx0, ggml_sigmoid(ctx0, w), -0.606531));

    ggml_tensor * k = build_lora_mm(layer.time_mix_key, xk);
    ggml_tensor * v = build_lora_mm(layer.time_mix_value, xv);
    if (first_layer_value == nullptr) {
        first_layer_value = v;
    } else {
        // Add the first layer value as a residual connection.
        v = ggml_add(ctx0, v,
                     ggml_mul(ctx0, ggml_sub(ctx0, first_layer_value, v),
                              ggml_sigmoid(ctx0, ggml_add(ctx0,
                                                          build_lora_mm(layer.time_mix_v2,
                                                                       build_lora_mm(layer.time_mix_v1, xv)),
                                                          layer.time_mix_v0))));
    }
    ggml_tensor * g = nullptr;
    if (layer.time_mix_g1 && layer.time_mix_g2) {
        g = build_lora_mm(layer.time_mix_g2, ggml_sigmoid(ctx0, build_lora_mm(layer.time_mix_g1, xg)));
    }
    ggml_tensor * a = ggml_sigmoid(
        ctx0, ggml_add(ctx0, build_lora_mm(layer.time_mix_a2, build_lora_mm(layer.time_mix_a1, xa)),
                       layer.time_mix_a0));

    ggml_tensor * kk = ggml_reshape_3d(ctx0, ggml_mul(ctx0, k, layer.time_mix_k_k), head_size, head_count, n_tokens);
    kk               = ggml_l2_norm(ctx0, kk, 1e-12);

    ggml_tensor * ka = ggml_mul(ctx0, k, layer.time_mix_k_a);
    k                = ggml_add(ctx0, k, ggml_sub(ctx0, ggml_mul(ctx0, a, ka), ka));

    r = ggml_reshape_3d(ctx0, r, head_size, head_count, n_tokens);
    w = ggml_reshape_3d(ctx0, w, head_size, head_count, n_tokens);
    k = ggml_reshape_3d(ctx0, k, head_size, head_count, n_tokens);
    v = ggml_reshape_3d(ctx0, v, head_size, head_count, n_tokens);
    a = ggml_reshape_3d(ctx0, a, head_size, head_count, n_tokens);

    cur = build_rwkv7_wkv(inp, r, w, k, v, ggml_neg(ctx0, kk), ggml_mul(ctx0, kk, a), n_seqs, il);

    if (layer.time_mix_ln && layer.time_mix_ln_b) {
        // group norm with head_count groups
        cur = ggml_reshape_3d(ctx0, cur, n_embd / head_count, head_count, n_tokens);
        cur = ggml_norm(ctx0, cur, 64e-5f);

        // Convert back to regular vectors.
        cur = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
        cur = ggml_add(ctx0, ggml_mul(ctx0, cur, layer.time_mix_ln), layer.time_mix_ln_b);
    } else {
        cur = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
    }
    ggml_tensor * rk = ggml_sum_rows(
        ctx0, ggml_mul(ctx0, ggml_mul(ctx0, k, r), ggml_reshape_2d(ctx0, layer.time_mix_r_k, head_size, head_count)));
    cur = ggml_add(ctx0, cur, ggml_reshape_2d(ctx0, ggml_mul(ctx0, v, rk), n_embd, n_tokens));

    if (has_gating) {
        cur = ggml_mul(ctx0, cur, g);
    }
    cur = build_lora_mm(layer.time_mix_output, cur);

    return ggml_reshape_3d(ctx0, cur, n_embd, n_seq_tokens, n_seqs);
}

ggml_tensor * llm_build_rwkv7_base::build_rwkv7_wkv(llm_graph_input_rs * inp,
                                                   ggml_tensor *        r,
                                                   ggml_tensor *        w,
                                                   ggml_tensor *        k,
                                                   ggml_tensor *        v,
                                                   ggml_tensor *        a,
                                                   ggml_tensor *        b,
                                                   int64_t              n_seqs,
                                                   int                  il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto n_embd    = hparams.n_embd;
    const auto head_size = hparams.wkv_head_size;
    const auto kv_head   = mctx_cur->get_head();

    ggml_tensor * wkv_state;
    if (cparams.state_grad) {
        auto inp_param = std::make_unique<llm_graph_input_rwkv_state_param>(mctx_cur, mctx_cur->get_s_l(il));
        inp_param->param = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_s(), n_seqs);
        ggml_set_input(inp_param->param);
        ggml_set_param(inp_param->param);
        ggml_format_name(inp_param->param, "state_param-%d", il);
        res->t_state_param[il] = inp_param->param;
        wkv_state = inp_param->param;
        res->add_input(std::move(inp_param));
    } else {
        wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hparams.n_embd_s(), n_seqs);
    }

    // the states are a view of the cache rows of the ubatch (see build_rs): the new state is written over them
    if (!cparams.state_grad && !mctx_cur->get_rs_snapshots()) {
        return ggml_rwkv_wkv7_inplace(ctx0, r, w, k, v, a, b, wkv_state);
    }

    ggml_tensor * wkv_output = ggml_rwkv_wkv7(ctx0, r, w, k, v, a, b, wkv_state);
    ggml_tensor * out = ggml_view_1d(ctx0, wkv_output, n_embd * n_tokens, 0);
    wkv_state = ggml_view_1d(ctx0, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * sizeof(float));

    build_rwkv7_state_end_loss(wkv_state, il, false);

    // state_grad: the cache is not written (a later pass of gradient checkpointing reads the same states)
    if (!cparams.state_grad) {
        ggml_build_forward_expand(
            gf, ggml_cpy(ctx0, wkv_state,
                         ggml_view_1d(ctx0, mctx_cur->get_s_l(il), hparams.n_embd_s() * n_seqs,
                                      hparams.n_embd_s() * kv_head * ggml_element_size(mctx_cur->get_s_l(il)))));
    }

    return out;
}

ggml_tensor * llm_build_rwkv7_base::build_rwkv7_time_mix_fused(llm_graph_input_rs * inp,
                                                               ggml_tensor *        cur,
                                                               ggml_tensor *        shift,
                                                               ggml_tensor *&       first_layer_value,
                                                               const llama_ubatch & ubatch,
                                                               int                  il) const {
    const auto n_seqs       = ubatch.n_seqs;
    const auto n_seq_tokens = ubatch.n_seq_tokens;
    const auto n_embd       = hparams.n_embd;
    const auto head_size    = hparams.wkv_head_size;
    const auto head_count   = n_embd / head_size;

    const auto & layer = model.layers[il];

    // the 6 lerps of the token shift, [n_embd, n_tokens] each
    ggml_tensor * xxx = ggml_rwkv7_lerp(ctx0, cur, shift, ggml_reshape_2d(ctx0, layer.time_mix_lerp_fused, n_embd, 6));
    auto lerp = [&](int i) { return ggml_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], i * n_embd * n_tokens * sizeof(float)); };

    ggml_tensor * r = build_lora_mm(layer.time_mix_receptance, lerp(0));
    ggml_tensor * w = ggml_rwkv7_decay(ctx0, build_rwkv7_decay_pre(layer, lerp(1)), layer.time_mix_w0);
    ggml_tensor * k = build_lora_mm(layer.time_mix_key, lerp(2));
    ggml_tensor * v = build_lora_mm(layer.time_mix_value, lerp(3));
    if (first_layer_value == nullptr) {
        first_layer_value = v;
    } else {
        v = ggml_rwkv7_vres(ctx0, v, first_layer_value,
            ggml_mul_mat(ctx0, layer.time_mix_v2, ggml_mul_mat(ctx0, layer.time_mix_v1, lerp(3))), layer.time_mix_v0);
    }
    ggml_tensor * a12 = ggml_mul_mat(ctx0, layer.time_mix_a2, ggml_mul_mat(ctx0, layer.time_mix_a1, lerp(4)));
    ggml_tensor * g   = ggml_mul_mat(ctx0, layer.time_mix_g2, ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, layer.time_mix_g1, lerp(5))));

    // [n_embd, n_tokens, 3]: the new k, the wkv7 a (-kk) and b (kk * a)
    ggml_tensor * kka = ggml_rwkv7_kka(ctx0, k, a12, layer.time_mix_a0, layer.time_mix_k_k, layer.time_mix_k_a, head_size);
    auto part = [&](int i) {
        return ggml_reshape_3d(ctx0, ggml_view_2d(ctx0, kka, n_embd, n_tokens, kka->nb[1], i * kka->nb[2]), head_size, head_count, n_tokens);
    };
    k = part(0);

    ggml_tensor * y = build_rwkv7_wkv(inp,
        ggml_reshape_3d(ctx0, r, head_size, head_count, n_tokens),
        ggml_reshape_3d(ctx0, w, head_size, head_count, n_tokens), k,
        ggml_reshape_3d(ctx0, v, head_size, head_count, n_tokens), part(1), part(2), n_seqs, il);

    cur = ggml_rwkv7_out(ctx0, ggml_reshape_2d(ctx0, y, n_embd, n_tokens), r, k, v, g, layer.time_mix_ln, layer.time_mix_ln_b, layer.time_mix_r_k, head_size, 64e-5f);
    cur = build_lora_mm(layer.time_mix_output, cur);

    return ggml_reshape_3d(ctx0, cur, n_embd, n_seq_tokens, n_seqs);
}
