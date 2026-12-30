import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qgguf import gguf, sub_decompose, sub_write, q3k_pack_scales, q3k_unpack_scales, Q, _f16_field, D_OFFSETS
from gguf.quants import dequantize
r = gguf.GGUFReader(sys.argv[1])
done = set()
for t in r.tensors:
    if t.tensor_type not in (Q.Q2_K, Q.Q3_K) or t.tensor_type in done:
        continue
    done.add(t.tensor_type)
    raw = np.asarray(t.data)[:256].copy()
    w = dequantize(raw, t.tensor_type).reshape(raw.shape[0], -1)
    Qc, sc, m = sub_decompose(t.tensor_type, raw)
    bs, ts = gguf.GGML_QUANT_SIZES[t.tensor_type]
    od, om = D_OFFSETS[t.tensor_type]
    blocks = raw.reshape(-1, ts)
    d = _f16_field(blocks, od).astype(np.float32).reshape(raw.shape[0], -1)
    if t.tensor_type == Q.Q2_K:
        dm = _f16_field(blocks, om).astype(np.float32).reshape(raw.shape[0], -1)
        rec = d[:, :, None, None] * sc[..., None] * Qc - dm[:, :, None, None] * m[..., None]
    else:
        rec = d[:, :, None, None] * (sc.astype(np.float32) - 32)[..., None] * Qc
    print(t.name, t.tensor_type.name, "Q range", Qc.min(), Qc.max(), "sc range", sc.min(), sc.max(),
          "rec err", np.abs(rec.reshape(w.shape) - w).max(), "w max", np.abs(w).max())
    raw2 = raw.copy()
    sub_write(t.tensor_type, raw2, sc, m)
    print("  rewrite identical:", np.array_equal(raw, raw2))
s = np.random.default_rng(0).integers(0, 64, (1000, 16)).astype(np.uint8)
print("q3k pack/unpack:", np.array_equal(q3k_unpack_scales(q3k_pack_scales(s)), s))
