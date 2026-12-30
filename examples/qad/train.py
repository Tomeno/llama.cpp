"""quantization-aware distillation of a GGUF: trains the block scales (d, dmin) and F32 tensors against cached teacher top-K."""
import os
import argparse
import math
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load_student, write_student  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--data", default="runs/qad/data/mix1")
ap.add_argument("--val", help="data prefix of the validation set (default: --data)")
ap.add_argument("--out", help="write the trained GGUF here")
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--seqs", type=int, default=8, help="sequences per optimizer step")
ap.add_argument("--micro", type=int, default=4, help="sequences per forward pass")
ap.add_argument("--lr-s", type=float, default=2e-4, help="log-scale lr of d and dmin")
ap.add_argument("--lr-f", type=float, default=5e-5, help="lr of the F32 tensors (norms, ssm a, dt bias)")
ap.add_argument("--sub", action="store_true", help="also train the Q2_K / Q3_K sub-block scales")
ap.add_argument("--lr-sub", type=float, default=3e-3, help="lr of the latent sub-block scales (integer steps)")
ap.add_argument("--no-f32", action="store_true")
ap.add_argument("--no-scales", action="store_true")
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--eval-every", type=int, default=25)
ap.add_argument("--n-val", type=int, default=48)
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--roundtrip", help="write the untrained model to this path and stop")
args = ap.parse_args()
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True

model, info, _ = load_student(args.gguf, sub=args.sub)
if args.roundtrip:
    print("written tensors:", write_student(model, info, args.gguf, args.roundtrip))
    sys.exit()

E = model.model.embed_tokens.weight
P_s = [p for n, p in model.named_parameters() if n.endswith(".s") or n.endswith(".t")]
P_sub = [p for n, p in model.named_parameters() if n.endswith(".sc") or n.endswith(".mm")]
P_f = [it[1] for it in info.values() if it[0] == "f32"]
for p in model.parameters():
    p.requires_grad_(False)
groups = []
if not args.no_scales:
    groups.append({"params": P_s, "lr": args.lr_s})
lion = None
if args.sub:
    # Lion (one bf16 momentum): a step moves every latent by exactly lr, and Adam's two fp32 states do not fit
    lion = {"params": P_sub, "lr": args.lr_sub, "m": [torch.zeros_like(p, dtype=torch.bfloat16) for p in P_sub]}
if not args.no_f32:
    groups.append({"params": P_f, "lr": args.lr_f})
for g in groups:
    for p in g["params"]:
        p.requires_grad_(True)
for p in P_sub if args.sub else []:
    p.requires_grad_(True)


def trained():
    return [p for g in groups for p in g["params"]] + (P_sub if args.sub else [])
print(f"trainable: scales {sum(p.numel() for p in P_s)/1e6:.2f}M, sub-scales {sum(p.numel() for p in P_sub)/1e6:.1f}M, f32 {sum(p.numel() for p in P_f)/1e6:.3f}M; "
      f"GPU {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)


def kl_chunk(h, ids, lp):
    """sum over positions of KL(teacher || student) on top-K + rest bucket."""
    lq = torch.log_softmax((h @ E.T).float(), -1)
    lq_k = lq.gather(-1, ids)
    p_k = lp.float().exp()
    p_rest = (1 - p_k.sum(-1)).clamp_min(1e-6)
    q_rest = (1 - lq_k.exp().sum(-1)).clamp_min(1e-6)
    kl = (p_k * (lp.float() - lq_k)).sum(-1) + p_rest * (p_rest.log() - q_rest.log())
    top1 = (lq.argmax(-1) == ids[..., 0]).float()
    return kl.sum(), top1.sum()


def seq_loss(x, ids, lp, grad):
    """mean KL per token over a batch [B, L]."""
    h = model.model(input_ids=x).last_hidden_state
    B, L = x.shape
    tot, agree = 0.0, 0.0
    for b in range(B):
        for j in range(0, L, 512):
            a_ = (h[b, j:j + 512], ids[b, j:j + 512], lp[b, j:j + 512])
            kl, a = checkpoint(kl_chunk, *a_, use_reentrant=False) if grad else kl_chunk(*a_)
            tot = tot + kl
            agree += a.item()
    return tot / (B * L), agree / (B * L)


def batch(toks, ids, lps, idx):
    idx = np.sort(np.asarray(idx))
    x = torch.from_numpy(toks[idx]).long().cuda()
    return x, torch.from_numpy(np.asarray(ids[idx])).long().cuda(), torch.from_numpy(np.asarray(lps[idx])).cuda()


d = args.data
dv = args.val or d
vt, vi, vl = np.load(dv + "_val.npy"), np.load(dv + "_val_t_ids.npy", mmap_mode="r"), np.load(dv + "_val_t_lp.npy", mmap_mode="r")


def evaluate():
    model.eval()
    kls, ags = [], []
    with torch.no_grad():
        for i in range(min(args.n_val, len(vt))):
            kl, ag = seq_loss(*batch(vt, vi, vl, [i]), False)
            kls.append(kl.item())
            ags.append(ag)
    return float(np.mean(kls)), float(np.mean(ags))


t0 = time.time()
v0 = evaluate()
print(f"val KL {v0[0]:.5f} top1 {v0[1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
if args.eval_only:
    sys.exit()

tt, ti, tl = np.load(d + "_train.npy"), np.load(d + "_train_t_ids.npy", mmap_mode="r"), np.load(d + "_train_t_lp.npy", mmap_mode="r")
n_have = len(tt)
steps = args.steps or n_have // args.seqs
opt = torch.optim.Adam(groups, betas=(0.9, 0.95), eps=1e-10)
base = [g["lr"] for g in opt.param_groups]
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
order = np.random.default_rng(0).permutation(n_have)
best = (v0[0], 0)
best_state = None
t0 = time.time()
for step in range(1, steps + 1):
    f = min(1.0, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps))
    for g, b in zip(opt.param_groups, base):
        g["lr"] = b * max(f, 0.05 if step > args.warmup else f)
    model.train()
    opt.zero_grad(set_to_none=True)
    tr = []
    for k in range(0, args.seqs, args.micro):
        idx = [order[((step - 1) * args.seqs + k + m) % n_have] for m in range(args.micro)]
        loss, _ = seq_loss(*batch(tt, ti, tl, idx), True)
        (loss * args.micro / args.seqs).backward()
        tr.append(loss.item())
    opt.step()
    if lion is not None:
        lr = args.lr_sub * max(f, 0.05 if step > args.warmup else f)
        with torch.no_grad():
            for p, m in zip(lion["params"], lion["m"]):
                if p.grad is None:
                    continue
                g = p.grad
                p.sub_(torch.sign(m.float().mul(0.9).add_(g, alpha=0.1)), alpha=lr)
                m.copy_(m.float().mul_(0.99).add_(g, alpha=0.01))
                p.grad = None
    if step % 5 == 0 or step == 1:
        el = time.time() - t0
        print(f"step {step}/{steps} train KL {np.mean(tr):.5f} {step*args.seqs*tt.shape[1]/el:.0f} tok/s "
              f"GPU max {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    if step % args.eval_every == 0 or step == steps:
        v = evaluate()
        print(f"step {step} val KL {v[0]:.5f} top1 {v[1]:.4f}", flush=True)
        if v[0] < best[0]:
            best = (v[0], step)
            best_state = [p.detach().to("cpu", copy=True) for p in trained()]
print(f"best val KL {best[0]:.5f} at step {best[1]} (start {v0[0]:.5f})", flush=True)
if args.out and best_state is not None:
    with torch.no_grad():
        for p, s in zip(trained(), best_state):
            p.copy_(s)
    print("written tensors:", write_student(model, info, args.gguf, args.out), "->", args.out, flush=True)
