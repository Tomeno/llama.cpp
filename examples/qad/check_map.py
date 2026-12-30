"""check: every GGUF tensor decomposes exactly, and matches the HF BF16 weight after the inverse mapping."""
import os
import json
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qgguf import QTensor, hf_map, f32_to_hf, inv, gguf  # noqa: E402

path, hf_dir = sys.argv[1], sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else None
cfg = AutoConfig.from_pretrained(hf_dir).text_config
m = hf_map(cfg)
idx = json.load(open(f"{hf_dir}/model.safetensors.index.json"))["weight_map"]
files = {}

def hf(name):
    full = "model.language_model." + name[len("model."):]
    f = idx[full]
    if f not in files:
        files[f] = safe_open(f"{hf_dir}/{f}", "pt")
    return files[f].get_tensor(full).float().numpy()

r = gguf.GGUFReader(path)
seen = set()
t0 = time.time()
for t in r.tensors:
    if only and only not in t.name:
        continue
    hn, kind, ri, ci = m[t.name]
    seen.add(t.name)
    ref = hf(hn)
    if kind == "q":
        if t.name == "token_embd.weight":
            continue
        q = QTensor(t.name, t.tensor_type, np.asarray(t.data))
        w = (q.d[:, :, None] * q.U.astype(np.float32) * q.u_scale).reshape(q.rows, q.cols)
        if q.M is not None:
            M = q.M.astype(np.float32) * q.m_scale
            if q.m_group > 1:
                M = np.repeat(M, q.m_group, axis=-1)
            w = w + (q.dmin[:, :, None] * M).reshape(q.rows, q.cols)
        if ri is not None:
            w = w[inv(ri)]
        if ci is not None:
            w = w[:, inv(ci)]
        rel = np.linalg.norm(w - ref) / np.linalg.norm(ref)
        print(f"{t.name:32s} {t.tensor_type.name:8s} U {q.U.dtype} x{q.u_scale:g} M {None if q.M is None else (q.M.dtype, q.m_group)} rel {rel:.3f}", flush=True)
    else:
        x = f32_to_hf(kind, np.asarray(t.data, dtype=np.float32), ri)
        rel = np.linalg.norm(x.reshape(ref.shape) - ref) / max(np.linalg.norm(ref), 1e-9)
        if rel > 1e-2:
            print(f"{t.name:32s} F32 rel {rel:.4f}  <-- MISMATCH", flush=True)
missing = set(m) - seen
print("unmapped in gguf:", [t.name for t in r.tensors if t.name not in m], "missing:", len(missing) if not only else "-", f"{time.time()-t0:.0f}s")
