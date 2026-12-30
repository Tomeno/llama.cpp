"""Qwen3.5 text model (HF transformers) as BF16 teacher or as a GGUF student with trainable block scales."""
import os
import json
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qgguf import QTensor, hf_map, f32_to_hf, f32_from_hf, inv, gguf, SUB_TYPES, sub_decompose, sub_write, Q  # noqa: E402

HF_DIR = os.environ.get("QAD_HF_DIR", "runs/qad/hf")


def text_config():
    cfg = AutoConfig.from_pretrained(HF_DIR).text_config
    cfg._attn_implementation = "sdpa"
    return cfg


def load_teacher(device="cuda"):
    cfg = text_config()
    with torch.device("meta"):
        model = mq.Qwen3_5ForCausalLM(cfg)
    idx = json.load(open(f"{HF_DIR}/model.safetensors.index.json"))["weight_map"]
    sd = {}
    files = {}
    for full, f in idx.items():
        if not full.startswith("model.language_model."):
            continue
        if f not in files:
            files[f] = safe_open(f"{HF_DIR}/{f}", "pt", device=device)
        sd["model." + full[len("model.language_model."):]] = files[f].get_tensor(full).to(torch.bfloat16)
    model.load_state_dict(sd, strict=False, assign=True)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.rotary_emb = mq.Qwen3_5TextRotaryEmbedding(cfg).to(device)
    return model.eval()


class QuantLinear(nn.Module):
    """y = x W^T, W = d U + dmin M per block (GGUF layout), then the HF row/column order.

    d = d0 exp(s), dmin = m0 exp(t); s, t trainable; fp16 rounding of d and dmin in the forward (straight-through)."""

    def __init__(self, q: QTensor, row_idx, col_idx, device):
        super().__init__()
        self.rows, self.cols, self.bs = q.rows, q.cols, q.bs
        self.register_buffer("U", torch.from_numpy(q.U).to(device), persistent=False)
        self.u_scale = q.u_scale
        self.register_buffer("d0", torch.from_numpy(q.d).to(device), persistent=False)
        self.s = nn.Parameter(torch.zeros_like(self.d0))
        self.has_m = q.M is not None
        if self.has_m:
            self.register_buffer("M", torch.from_numpy(q.M).to(device), persistent=False)
            self.m_scale, self.m_group = q.m_scale, q.m_group
            self.register_buffer("m0", torch.from_numpy(q.dmin).to(device), persistent=False)
            self.t = nn.Parameter(torch.zeros_like(self.m0))
        # HF index i reads GGUF index perm[i]
        self.register_buffer("rperm", None if row_idx is None else torch.from_numpy(inv(row_idx)).to(device), persistent=False)
        self.register_buffer("cperm", None if col_idx is None else torch.from_numpy(inv(col_idx)).to(device), persistent=False)

    @staticmethod
    def _f16(x):
        return x + (x.half().float() - x).detach()

    def scales(self):
        d = self._f16(self.d0 * torch.exp(self.s))
        m = self._f16(self.m0 * torch.exp(self.t)) if self.has_m else None
        return d, m

    def weight(self):
        d, m = self.scales()
        w = d.unsqueeze(-1) * (self.U.float() * self.u_scale)
        if self.has_m:
            Mf = self.M.float() * self.m_scale
            if self.m_group > 1:
                w = w.view(self.rows, -1, self.bs // self.m_group, self.m_group)
                w = w + (m.unsqueeze(-1) * Mf).unsqueeze(-1)
            else:
                w = w + m.unsqueeze(-1) * Mf
        w = w.reshape(self.rows, self.cols).to(torch.bfloat16)
        if self.rperm is not None:
            w = w.index_select(0, self.rperm)
        if self.cperm is not None:
            w = w.index_select(1, self.cperm)
        return w

    def forward(self, x):
        return F.linear(x, self.weight())


class QuantLinearSub(QuantLinear):
    """Q2_K / Q3_K with trainable sub-block scales: latent floats, rounded and clamped in the forward (straight-through)."""

    def __init__(self, q: QTensor, raw, row_idx, col_idx, device):
        nn.Module.__init__(self)
        self.qtype = q.qtype
        self.rows, self.cols, self.bs = q.rows, q.cols, q.bs
        Qc, sc, m = sub_decompose(q.qtype, raw)
        self.register_buffer("Qc", torch.from_numpy(Qc).to(device), persistent=False)
        self.register_buffer("d0", torch.from_numpy(q.d).to(device), persistent=False)
        self.s = nn.Parameter(torch.zeros_like(self.d0))
        self.sc = nn.Parameter(torch.from_numpy(sc.astype(np.float32)).to(device))
        self.has_m = q.qtype == Q.Q2_K
        self.hi = 15 if self.has_m else 63
        if self.has_m:
            self.register_buffer("m0", torch.from_numpy(q.dmin).to(device), persistent=False)
            self.t = nn.Parameter(torch.zeros_like(self.m0))
            self.mm = nn.Parameter(torch.from_numpy(m.astype(np.float32)).to(device))
        self.register_buffer("rperm", None if row_idx is None else torch.from_numpy(inv(row_idx)).to(device), persistent=False)
        self.register_buffer("cperm", None if col_idx is None else torch.from_numpy(inv(col_idx)).to(device), persistent=False)

    def _round(self, x):
        return x + (x.detach().round().clamp(0, self.hi) - x).detach()

    def subscales(self):
        return self._round(self.sc), (self._round(self.mm) if self.has_m else None)

    def weight(self):
        d, m = self.scales()
        sc, mm = self.subscales()
        if not self.has_m:
            sc = sc - 32
        w = (d.unsqueeze(-1) * sc).unsqueeze(-1) * self.Qc.float()
        if self.has_m:
            w = w - (m.unsqueeze(-1) * mm).unsqueeze(-1)
        w = w.reshape(self.rows, self.cols).to(torch.bfloat16)
        if self.rperm is not None:
            w = w.index_select(0, self.rperm)
        if self.cperm is not None:
            w = w.index_select(1, self.cperm)
        return w


def _set_module(model, name, mod):
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent), leaf, mod)


def load_student(path, device="cuda", sub=False):
    """returns (model, info): info maps gguf name -> ('q', module) or ('f32', param, kind, row_idx)."""
    cfg = text_config()
    with torch.device("meta"):
        model = mq.Qwen3_5ForCausalLM(cfg)
    m = hf_map(cfg)
    r = gguf.GGUFReader(path)
    info = {}
    for t in r.tensors:
        hn, kind, ri, ci = m[t.name]
        data = np.asarray(t.data)
        if t.name == "token_embd.weight":
            w = gguf.quants.dequantize(data, t.tensor_type)
            emb = torch.from_numpy(w).to(torch.bfloat16).to(device)
            model.model.embed_tokens.weight = nn.Parameter(emb, requires_grad=False)
            continue
        if kind == "q":
            q = QTensor(t.name, t.tensor_type, data)
            if sub and t.tensor_type in SUB_TYPES:
                mod = QuantLinearSub(q, data, ri, ci, device)
            else:
                mod = QuantLinear(q, ri, ci, device)
            _set_module(model, hn[: -len(".weight")], mod)
            info[t.name] = ("q", mod)
        else:
            x = f32_to_hf(kind, np.asarray(data, dtype=np.float32), ri)
            p = model.get_parameter(hn)
            x = torch.from_numpy(np.ascontiguousarray(x)).reshape(p.shape)
            if kind == "conv":
                # conv1d needs the activation dtype: frozen, not written back
                _set_module(model, hn, nn.Parameter(x.to(device=device, dtype=torch.bfloat16), requires_grad=False))
                continue
            newp = nn.Parameter(x.to(device=device, dtype=torch.float32))
            _set_module(model, hn, newp)
            info[t.name] = ("f32", newp, kind, ri)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.rotary_emb = mq.Qwen3_5TextRotaryEmbedding(cfg).to(device)
    for n, b in model.named_buffers():
        assert b is None or b.device.type != "meta", n
    for n, p in model.named_parameters():
        assert p.device.type != "meta", n
    return model, info, r


def write_student(model, info, src_path, dst_path):
    """copy the source GGUF and write the trained scales and F32 tensors into the copy."""
    import shutil
    shutil.copyfile(src_path, dst_path)
    r = gguf.GGUFReader(dst_path, "r+")
    n_changed = 0
    with torch.no_grad():
        for t in r.tensors:
            if t.name not in info:
                continue
            it = info[t.name]
            if it[0] == "q":
                mod = it[1]
                d, mm = mod.scales()
                q = QTensor.__new__(QTensor)
                q.qtype = t.tensor_type
                q.write(t.data, d.float().cpu().numpy(), None if mm is None else mm.float().cpu().numpy())
                if isinstance(mod, QuantLinearSub):
                    sc, m = mod.subscales()
                    sub_write(t.tensor_type, t.data, sc.detach().cpu().numpy().round(), None if m is None else m.detach().cpu().numpy().round())
                n_changed += 1
            else:
                _, p, kind, ri = it
                x = f32_from_hf(kind, p.detach().float().cpu().numpy(), ri)
                t.data[...] = x.reshape(t.data.shape)
                n_changed += 1
    r.data.flush()
    return n_changed
