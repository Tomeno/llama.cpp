#!/usr/bin/env python3
"""Learn the LoD region assignment transform A (keys join regions by cosine of A k) by backprop (prototype).

Training relaxes the hard assignment: an archived key spreads over its --cand nearest regions with weights
softmax(tau * cos(A k, A mean_r)). Region sums, the exact weight of keys in opened regions and the closed
summaries are then differentiable in A. Hard regions and routing are rebuilt with the current A every
--rebuild steps. Loss: |o_lod - o_dense|^2 / |o_dense|^2 per layer (layer-local, all layers at once).
Evaluation uses hard regions built with A, as inference would. A starts from M^(1/2), M = E[q q^T].
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import lod_replay as R  # noqa: E402
from lod_adapt import replay_params  # noqa: E402


class Item:
    pass


def load_item(dump: Path, il: int, stride: int):
    meta = json.loads((dump / "meta.json").read_text())
    nh, nkv, dk = meta["n_head"], meta["n_head_kv"], meta["head_dim"]
    ld = lambda kind, heads: torch.from_numpy(np.fromfile(dump / f"{kind}_{il}.f32", np.float32).reshape(-1, heads, dk))
    it = Item()
    it.layer, it.n_tok, it.nkv, it.g, it.s = il, meta["n_tokens"], nkv, nh // nkv, 1.0 / math.sqrt(dk)
    it.K, it.V = ld("k", nkv).pin_memory(), ld("v", nkv).pin_memory()
    Q = ld("q", nh)
    qi = torch.arange(0, Q.shape[0], stride)
    it.q = Q[qi].view(len(qi), nkv, it.g, dk).contiguous()       # [B, nkv, G, d]
    it.qall = Q.view(Q.shape[0], nkv, it.g, dk)
    it.pos = meta["q_first"] + qi
    return it


def build(P, it, A, dev):
    """Hard regions with transform A (per kv head), routing with the base settings, dense reference."""
    K, V = it.K.to(dev), it.V.to(dev)
    heads, cov, _, _, _ = R.build(P, torch.einsum("tkd,ked->tke", K, A), V, it.n_tok)
    it.cov = cov
    t = torch.arange(it.n_tok, device=dev)
    pos = it.pos.to(dev)
    it.causal = t[None] <= pos[:, None]
    it.hs = []
    for kvh, h in enumerate(heads):
        st = Item()
        st.own = h.owner[1:cov + 1].clone()                     # region of archived positions 1..cov
        st.R = h.R
        k = K[1:cov + 1, kvh].double()
        cnt = torch.zeros(h.R, dtype=torch.float64, device=dev).index_add_(0, st.own, torch.ones_like(k[:, 0]))
        mean = torch.zeros(h.R, k.shape[1], dtype=torch.float64, device=dev).index_add_(0, st.own, k) / cnt.clamp_min(1)[:, None]
        var = (torch.zeros_like(mean).index_add_(0, st.own, k * k) / cnt.clamp_min(1)[:, None] - mean ** 2).clamp_min(0)
        q = it.q[:, kvh].to(dev)                                  # [B, G, d]
        s = it.s
        d = s * torch.einsum("bgd,rd->bgr", q, mean.float())
        corr = 0.5 * s * s * P.summary_gamma * torch.einsum("bgd,rd->bgr", q * q, var.float())
        corr = torch.where(cnt.float()[None, None] > 1, corr, torch.zeros_like(corr))
        route = d + cnt.float().clamp_min(1).log()[None, None] + corr + torch.log(corr.clamp_min(0) + P.rank_err)
        route = route.masked_fill((cnt < 0.5)[None, None], -torch.inf)
        top = route.topk(min(P.route_count, h.R), -1).indices
        op = torch.zeros(q.shape[0], it.g, h.R, dtype=torch.bool, device=dev).scatter_(2, top, True)
        st.opened = (op & (cnt <= P.max_region_size)[None, None]).any(1)   # [B, R]
        lg = s * torch.einsum("bgd,td->bgt", q, K[:, kvh])
        st.ref = torch.einsum("bgt,td->bgd", torch.softmax(lg.masked_fill(~it.causal[:, None], -torch.inf), -1), V[:, kvh])
        it.hs.append(st)


def soft_err(it, A, kvh, a, dev):
    st = it.hs[kvh]
    K, V = it.K[:, kvh].to(dev), it.V[:, kvh].to(dev)
    cov, s = it.cov, it.s
    k, v = K[1:cov + 1], V[1:cov + 1]
    kA = R.rmsn(k @ A[kvh].T)
    # centers: mean of A k over hard members
    cA = torch.zeros(st.R, k.shape[1], device=dev).index_add(0, st.own, kA)
    cA = R.rmsn(cA)
    with torch.no_grad():
        sim = kA @ cA.T
        cand = sim.topk(a.cand, -1).indices                       # [N, C]
        del sim
    cs = (kA[:, None, :] * cA[cand]).sum(-1) / k.shape[1]         # [N, C]
    p = torch.softmax(a.tau * cs, -1)
    # soft region sums of the original keys / values
    flat = cand.reshape(-1)
    pw = p.reshape(-1, 1)
    n = torch.zeros(st.R, device=dev).index_add(0, flat, p.reshape(-1))
    ks = torch.zeros(st.R, k.shape[1], device=dev).index_add(0, flat, pw * k.repeat_interleave(a.cand, 0))
    kq = torch.zeros(st.R, k.shape[1], device=dev).index_add(0, flat, pw * (k * k).repeat_interleave(a.cand, 0))
    vs = torch.zeros(st.R, v.shape[1], device=dev).index_add(0, flat, pw * v.repeat_interleave(a.cand, 0))
    n1 = n.clamp_min(1e-6)
    mean, vmean = ks / n1[:, None], vs / n1[:, None]
    var = (kq / n1[:, None] - mean ** 2).clamp_min(0)
    q = it.q[:, kvh].to(dev)
    B = q.shape[0]
    tot = 0.0
    errs = []
    for b0 in range(0, B, a.qblock):
        qb, opb = q[b0:b0 + a.qblock], st.opened[b0:b0 + a.qblock]
        causal = it.causal[b0:b0 + a.qblock]
        # exact weight of archived keys: share of the key in opened regions
        wopen = (p[None] * opb[:, cand].float()).sum(-1)          # [b, N]
        lg = s * torch.einsum("bgd,td->bgt", qb, K)                # [b, G, T]
        lgl = lg.clone()
        lgl[:, :, 1:cov + 1] = -torch.inf
        lgl = lgl.masked_fill(~causal[:, None], -torch.inf)       # sink + local window
        la = lg[:, :, 1:cov + 1]
        closed = ~opb & (n > 1e-3)[None]
        corr = 0.5 * s * s * a.gamma * torch.einsum("bgd,rd->bgr", qb * qb, var)
        L = s * torch.einsum("bgd,rd->bgr", qb, mean) + n1.log()[None, None] + corr
        L = L.masked_fill(~closed[:, None], -torch.inf)
        m = torch.maximum(torch.maximum(lgl.amax(-1), la.amax(-1)), L.amax(-1)).detach()
        el = (lgl - m[..., None]).exp()
        ea = (la - m[..., None]).exp() * wopen[:, None]
        ec = (L - m[..., None]).exp()
        num = el @ V + ea @ v + ec @ vmean
        den = el.sum(-1) + ea.sum(-1) + ec.sum(-1)
        o = num / den[..., None]
        ref = st.ref[b0:b0 + a.qblock]
        e = (o - ref).pow(2).sum(-1) / ref.pow(2).sum(-1).clamp_min(1e-12)
        errs.append(e)
    return torch.cat(errs)


def hard_eval(P, items, A, dev):
    """Hard regions with A, base routing and summaries: mean relative error per layer."""
    per = {}
    for it in items:
        build(P, it, A[it.layer], dev)
        for kvh, st in enumerate(it.hs):
            K, V = it.K[:, kvh].to(dev), it.V[:, kvh].to(dev)
            cov, s = it.cov, it.s
            k = K[1:cov + 1].double()
            cnt = torch.zeros(st.R, dtype=torch.float64, device=dev).index_add_(0, st.own, torch.ones_like(k[:, 0]))
            mean = torch.zeros(st.R, k.shape[1], dtype=torch.float64, device=dev).index_add_(0, st.own, k) / cnt.clamp_min(1)[:, None]
            var = (torch.zeros_like(mean).index_add_(0, st.own, k * k) / cnt.clamp_min(1)[:, None] - mean ** 2).clamp_min(0)
            vmean = torch.zeros(st.R, V.shape[1], dtype=torch.float64, device=dev).index_add_(0, st.own, V[1:cov + 1].double()) / cnt.clamp_min(1)[:, None]
            q = it.q[:, kvh].to(dev)
            lg = s * torch.einsum("bgd,td->bgt", q, K)
            ex = it.causal.clone()
            ex[:, 1:cov + 1] &= st.opened.gather(1, st.own[None].expand(q.shape[0], -1))
            lg = lg.masked_fill(~ex[:, None], -torch.inf)
            corr = 0.5 * s * s * P.summary_gamma * torch.einsum("bgd,rd->bgr", q * q, var.float())
            corr = torch.where(cnt.float()[None, None] > 1, corr, torch.zeros_like(corr))
            L = s * torch.einsum("bgd,rd->bgr", q, mean.float()) + cnt.float().clamp_min(1).log()[None, None] + corr
            L = L.masked_fill((~(~st.opened & (cnt > 0.5)[None]))[:, None], -torch.inf)
            m = torch.maximum(lg.amax(-1), L.amax(-1))
            we, wc = (lg - m[..., None]).exp(), (L - m[..., None]).exp()
            o = (we @ V + wc @ vmean.float()) / (we.sum(-1) + wc.sum(-1))[..., None]
            e = ((o - st.ref).norm(dim=-1) / st.ref.norm(dim=-1).clamp_min(1e-12)).flatten()
            per.setdefault(it.layer, []).append(e)
    tot = float(torch.cat([torch.cat(v) for v in per.values()]).mean())
    return tot, {k: float(torch.cat(v).mean()) for k, v in per.items()}


def calib(items, layers, dev):
    A = {}
    for il in layers:
        acc, n = None, 0
        for it in items:
            if it.layer != il:
                continue
            q = it.qall.to(dev).double()
            m = torch.einsum("bkgd,bkge->kde", q, q)
            acc = m if acc is None else acc + m
            n += q.shape[0] * q.shape[2]
        ev, evec = torch.linalg.eigh(acc / n)
        ev = ev.clamp_min(ev.amax(-1, keepdim=True) * 1e-4).sqrt()
        A[il] = (evec * ev[:, None, :] @ evec.transpose(1, 2)).float()
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--layers", default="3,7,11,15,19,23")
    ap.add_argument("--gamma", type=float, default=0.75)
    ap.add_argument("--route-count", type=int, default=16)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--q-stride", type=int, default=16)
    ap.add_argument("--qblock", type=int, default=32)
    ap.add_argument("--cand", type=int, default=8)
    ap.add_argument("--tau", type=float, default=200.0, help="softmax sharpness over cos / d")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--rebuild", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    P = replay_params(a)
    layers = [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    tr = [load_item(Path(d), il, a.q_stride) for d in a.train for il in layers]
    ev = [load_item(Path(d), il, a.q_stride) for d in a.eval for il in layers]
    A0 = calib(tr, layers, dev)
    I = {il: torch.eye(A0[il].shape[-1], device=dev).expand_as(A0[il]).contiguous() for il in layers}
    print(f"loaded {len(tr)} train / {len(ev)} eval in {time.time() - t0:.0f} s", flush=True)
    for tag, Am in (("cosine", I), ("calibrated", A0)):
        e, pl = hard_eval(P, ev, Am, dev)
        print(f"{tag:10s} eval err {e:.4f} per layer " + " ".join(f"{k}:{v:.4f}" for k, v in pl.items()), flush=True)
    A = {il: torch.nn.Parameter(A0[il].clone()) for il in layers}
    opt = torch.optim.Adam(A.values(), lr=a.lr)
    for step in range(a.steps):
        if step % a.rebuild == 0:
            with torch.no_grad():
                for it in tr:
                    build(P, it, A[it.layer].detach(), dev)
        opt.zero_grad()
        tot, n = 0.0, 0
        for it in tr:
            for kvh in range(it.nkv):
                e = soft_err(it, A[it.layer], kvh, a, dev).mean()
                e.backward()
                tot += e.item()
                n += 1
        opt.step()
        print(f"step {step + 1:3d} soft loss {tot / n:.5f}  {time.time() - t0:.0f} s", flush=True)
        if (step + 1) % a.rebuild == 0 or step + 1 == a.steps:
            with torch.no_grad():
                e, pl = hard_eval(P, ev, {k: v.detach() for k, v in A.items()}, dev)
                etr, _ = hard_eval(P, tr, {k: v.detach() for k, v in A.items()}, dev)
            print(f"learned    train err {etr:.4f} eval err {e:.4f} per layer " + " ".join(f"{k}:{v:.4f}" for k, v in pl.items()), flush=True)
    if a.out:
        torch.save({il: A[il].detach().cpu() for il in layers}, a.out)


if __name__ == "__main__":
    main()
