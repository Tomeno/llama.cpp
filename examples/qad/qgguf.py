"""GGUF quantized tensors as integer codes times trainable per-block fp16 scales, mapped to HF Qwen3.5 names.

W = d * U + dmin * M per block, U and M from the codes (dequantized with d = 1, dmin = 0 and d = 0, dmin = 1).
Only d and dmin (the fp16 super-block scales) change, so a trained model writes back into the same format and size.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

Q = gguf.GGMLQuantizationType
# byte offsets of the fp16 d and dmin in a block (None: no such field)
D_OFFSETS = {
    Q.Q2_K: (80, 82), Q.Q3_K: (108, None), Q.Q4_K: (0, 2), Q.Q5_K: (0, 2), Q.Q6_K: (208, None),
    Q.Q8_0: (0, None), Q.Q4_0: (0, None), Q.Q4_1: (0, 2), Q.Q5_0: (0, None), Q.Q5_1: (0, 2),
    Q.IQ2_XXS: (0, None), Q.IQ2_XS: (0, None), Q.IQ2_S: (0, None), Q.IQ3_XXS: (0, None), Q.IQ3_S: (0, None),
    Q.IQ4_XS: (0, None), Q.IQ4_NL: (0, None),
}


def _f16_field(blocks: np.ndarray, off: int) -> np.ndarray:
    return blocks[:, off:off + 2].copy().view(np.float16)[:, 0]


def _set_f16_field(blocks: np.ndarray, off: int, val: np.ndarray):
    blocks[:, off:off + 2] = np.ascontiguousarray(val.astype(np.float16)).view(np.uint8).reshape(-1, 2)


def _as_int(x: np.ndarray, name: str):
    """x * 2^k integer for the smallest k <= 6; returns (int array, 2^-k)."""
    for k in range(7):
        y = x * (1 << k)
        if np.array_equal(y, np.round(y)):
            m = np.abs(y).max() if y.size else 0
            dt = np.int8 if m <= 127 else np.int16 if m <= 32767 else None
            if dt is None:
                break
            return y.astype(dt), 1.0 / (1 << k)
    raise ValueError(f"{name}: codes are not small integers")


class QTensor:
    """codes of one quantized 2D tensor [rows, cols] (numpy layout of the GGUF data)."""

    def __init__(self, name: str, qtype, raw: np.ndarray):
        self.name, self.qtype = name, qtype
        bs, ts = gguf.GGML_QUANT_SIZES[qtype]
        rows = raw.shape[0]
        self.rows, self.cols, self.bs = rows, raw.shape[1] // ts * bs, bs
        nb = self.cols // bs
        blocks = raw.reshape(rows * nb, ts)
        od, om = D_OFFSETS[qtype]
        self.d = _f16_field(blocks, od).astype(np.float32).reshape(rows, nb)
        self.dmin = _f16_field(blocks, om).astype(np.float32).reshape(rows, nb) if om is not None else None
        w = dequantize(raw, qtype).reshape(rows, self.cols)

        b = blocks.copy()
        _set_f16_field(b, od, np.ones(len(b), np.float32))
        if om is not None:
            _set_f16_field(b, om, np.zeros(len(b), np.float32))
        U = dequantize(b.reshape(raw.shape), qtype).reshape(rows, nb, bs)
        self.U, self.u_scale = _as_int(U, name)
        rec = self.d[:, :, None] * U
        self.M = None
        if om is not None:
            _set_f16_field(b, od, np.zeros(len(b), np.float32))
            _set_f16_field(b, om, np.ones(len(b), np.float32))
            M = dequantize(b.reshape(raw.shape), qtype).reshape(rows, nb, bs)
            rec = rec + self.dmin[:, :, None] * M
            # per 16-weight groups when constant there (K-quants with mins)
            Mg = M.reshape(rows, nb, bs // 16, 16)
            if np.array_equal(Mg, np.broadcast_to(Mg[..., :1], Mg.shape)):
                self.M, self.m_scale = _as_int(np.ascontiguousarray(Mg[..., 0]), name)
                self.m_group = 16
            else:
                self.M, self.m_scale = _as_int(M, name)
                self.m_group = 1
        err = np.abs(rec.reshape(rows, -1) - w).max()
        tol = 1e-5 * max(np.abs(w).max(), 1e-12)
        if not err <= tol:
            raise ValueError(f"{name} {qtype.name}: reconstruction error {err:g} > {tol:g}")

    def write(self, raw: np.ndarray, d: np.ndarray, dmin: np.ndarray | None):
        """write d (and dmin) [rows, nb] as fp16 into the raw block bytes in place."""
        bs, ts = gguf.GGML_QUANT_SIZES[self.qtype]
        blocks = raw.reshape(-1, ts)
        od, om = D_OFFSETS[self.qtype]
        _set_f16_field(blocks, od, d.reshape(-1))
        if om is not None:
            _set_f16_field(blocks, om, dmin.reshape(-1))


# ---- HF <-> GGUF mapping (Qwen3.5 dense text model) ----

def vreorder_index(nk: int, nvpk: int, hd: int) -> np.ndarray:
    """the converter's grouped -> tiled V head order: gguf[i] = hf[idx[i]]."""
    return np.arange(nk * nvpk * hd).reshape(nk, nvpk, hd).transpose(1, 0, 2).reshape(-1)


def hf_map(cfg) -> dict:
    """gguf name -> (hf name, kind, row index or None, col index or None)

    kind: 'q' quantized linear, 'norm1' (gguf = hf + 1), 'f32' as is, 'ssm_a' (gguf = -exp(hf)), 'conv'."""
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    hk, hv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    nvpk = nv // nk
    v_idx = vreorder_index(nk, nvpk, hv)
    qk = 2 * nk * hk
    qkv_idx = np.concatenate([np.arange(qk), qk + v_idx])
    h1_idx = vreorder_index(nk, nvpk, 1)
    m = {"token_embd.weight": ("model.embed_tokens.weight", "q", None, None),
         "output_norm.weight": ("model.norm.weight", "norm1", None, None)}
    for i, lt in enumerate(cfg.layer_types):
        g, h = f"blk.{i}.", f"model.layers.{i}."
        m[g + "attn_norm.weight"] = (h + "input_layernorm.weight", "norm1", None, None)
        m[g + "post_attention_norm.weight"] = (h + "post_attention_layernorm.weight", "norm1", None, None)
        for a, b in (("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")):
            m[g + a + ".weight"] = (h + f"mlp.{b}.weight", "q", None, None)
        if lt == "linear_attention":
            la = h + "linear_attn."
            m[g + "attn_qkv.weight"] = (la + "in_proj_qkv.weight", "q", qkv_idx, None)
            m[g + "attn_gate.weight"] = (la + "in_proj_z.weight", "q", v_idx, None)
            m[g + "ssm_alpha.weight"] = (la + "in_proj_a.weight", "q", h1_idx, None)
            m[g + "ssm_beta.weight"] = (la + "in_proj_b.weight", "q", h1_idx, None)
            m[g + "ssm_out.weight"] = (la + "out_proj.weight", "q", None, v_idx)
            m[g + "ssm_conv1d.weight"] = (la + "conv1d.weight", "conv", qkv_idx, None)
            m[g + "ssm_a"] = (la + "A_log", "ssm_a", h1_idx, None)
            m[g + "ssm_dt.bias"] = (la + "dt_bias", "f32", h1_idx, None)
            m[g + "ssm_norm.weight"] = (la + "norm.weight", "f32", None, None)
        else:
            sa = h + "self_attn."
            for a, b in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
                m[g + a + ".weight"] = (sa + b + ".weight", "q", None, None)
            m[g + "attn_q_norm.weight"] = (sa + "q_norm.weight", "norm1", None, None)
            m[g + "attn_k_norm.weight"] = (sa + "k_norm.weight", "norm1", None, None)
    return m


def inv(idx: np.ndarray) -> np.ndarray:
    r = np.empty_like(idx)
    r[idx] = np.arange(len(idx))
    return r


def f32_to_hf(kind: str, x: np.ndarray, row_idx) -> np.ndarray:
    """a GGUF F32 tensor (numpy layout) to HF values, HF order."""
    if kind == "norm1":
        x = x - 1.0
    elif kind == "ssm_a":
        x = np.log(-x)
    if row_idx is not None:
        x = x[inv(row_idx)]
    if kind == "conv":
        x = x[:, None, :]  # [channels, 1, kernel]
    return x


def f32_from_hf(kind: str, x: np.ndarray, row_idx) -> np.ndarray:
    if kind == "conv":
        x = x[:, 0, :]
    if row_idx is not None:
        x = x[row_idx]
    if kind == "norm1":
        x = x + 1.0
    elif kind == "ssm_a":
        x = -np.exp(x)
    return x


# ---- sub-block scales of Q2_K and Q3_K (one per 16 weights) ----

SUB_TYPES = (Q.Q2_K, Q.Q3_K)


def q3k_unpack_scales(sb: np.ndarray) -> np.ndarray:
    """[n, 12] packed bytes -> [n, 16] unsigned 6-bit scales (value = s - 32)."""
    i = np.arange(16)
    low = (sb[:, i % 8] >> (4 * (i // 8)).astype(np.uint8)) & 0xF
    high = (sb[:, 8 + i % 4] >> (2 * (i // 4)).astype(np.uint8)) & 3
    return (low | (high << 4)).astype(np.uint8)


def q3k_pack_scales(s: np.ndarray) -> np.ndarray:
    """[n, 16] unsigned 6-bit scales -> [n, 12] packed bytes."""
    s = s.astype(np.uint8)
    out = np.zeros((len(s), 12), np.uint8)
    for i in range(16):
        out[:, i % 8] |= (s[:, i] & 0xF) << (4 * (i // 8))
        out[:, 8 + i % 4] |= ((s[:, i] >> 4) & 3) << (2 * (i // 4))
    return out


def sub_decompose(qtype, raw: np.ndarray):
    """per weight codes Q [rows, nb, 16, 16] int8 and sub-scales [rows, nb, 16] of a Q2_K / Q3_K tensor.

    Q2_K: W = d * sc * Q - dmin * m, sc, m in 0..15 (returns sc, m)
    Q3_K: W = d * (s - 32) * Q, s in 0..63 (returns s, None)"""
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    rows = raw.shape[0]
    blocks = raw.reshape(-1, ts).copy()
    nb = blocks.shape[0] // rows
    od, om = D_OFFSETS[qtype]
    _set_f16_field(blocks, od, np.ones(len(blocks), np.float32))
    if qtype == Q.Q2_K:
        sc = blocks[:, :16] & 0xF
        m = blocks[:, :16] >> 4
        blocks[:, :16] = 1
        _set_f16_field(blocks, om, np.zeros(len(blocks), np.float32))
        Qc = dequantize(blocks.reshape(raw.shape), qtype)
        return Qc.reshape(rows, nb, 16, 16).astype(np.int8), sc.reshape(rows, nb, 16), m.reshape(rows, nb, 16)
    s = q3k_unpack_scales(blocks[:, 96:108])
    blocks[:, 96:108] = q3k_pack_scales(np.full((len(blocks), 16), 33, np.uint8))
    Qc = dequantize(blocks.reshape(raw.shape), qtype)
    return Qc.reshape(rows, nb, 16, 16).astype(np.int8), s.reshape(rows, nb, 16), None


def sub_write(qtype, raw: np.ndarray, sc: np.ndarray, m):
    """write the sub-scales [rows, nb, 16] into the raw block bytes in place."""
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    blocks = raw.reshape(-1, ts)
    if qtype == Q.Q2_K:
        blocks[:, :16] = (sc.reshape(-1, 16).astype(np.uint8) & 0xF) | (m.reshape(-1, 16).astype(np.uint8) << 4)
    else:
        blocks[:, 96:108] = q3k_pack_scales(sc.reshape(-1, 16))
