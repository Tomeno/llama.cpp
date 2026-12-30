"""top-K log-probs of the BF16 teacher for packed sequences: OUT_ids.npy int32 [N, L, K], OUT_lp.npy fp16 [N, L, K]."""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load_teacher  # noqa: E402

src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
bs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
toks = np.load(src)
N, L = toks.shape
ids = np.lib.format.open_memmap(out + "_ids.npy", "w+", np.int32, (N, L, K))
lps = np.lib.format.open_memmap(out + "_lp.npy", "w+", np.float16, (N, L, K))
model = load_teacher()
E = model.model.embed_tokens.weight
torch.backends.cuda.matmul.allow_tf32 = True
t0 = time.time()
mass = []
with torch.inference_mode():
    for i in range(0, N, bs):
        x = torch.from_numpy(toks[i:i + bs]).long().cuda()
        h = model.model(input_ids=x).last_hidden_state  # [b, L, n_embd]
        for j in range(0, L, 512):
            z = (h[:, j:j + 512] @ E.T).float()
            lp = torch.log_softmax(z, -1)
            v, k = lp.topk(K, -1)
            ids[i:i + bs, j:j + 512] = k.int().cpu().numpy()
            lps[i:i + bs, j:j + 512] = v.half().cpu().numpy()
            mass.append(v.exp().sum(-1).mean().item())
        if (i // bs) % 20 == 0:
            dt = time.time() - t0
            print(f"{i + bs}/{N} seqs, {(i + bs) * L / dt:.0f} tok/s, top-{K} mass {np.mean(mass):.4f}", flush=True)
ids.flush()
lps.flush()
print(f"done {N} seqs in {time.time() - t0:.0f}s, top-{K} mass {np.mean(mass):.4f}", flush=True)
