#!/usr/bin/env python3
"""Train LoD-only adapter parameters per attention layer against dense attention (prototype).

The model is frozen. Each layer's loss only depends on its own adapter, so all layers train in one loop
without backprop through the model. Data: llama-lod-dump directories (K/V of all positions, Q of the last
LOD_DUMP_Q_LAST positions). The region state is built with the replay tool (lod_replay.build).

Two adapter parts per layer and KV head, trained in stages:
  route    routing score c_d * s (q + q U W).mean + c_n * ln(n) + c_c * corr_r + c_l * ln(corr_r + kappa),
           corr_r = 0.5 s^2 sum_d rg_d var_d q_d^2 (base: c = 1, rg = summary_gamma, kappa = 0.5, U W = 0).
           Loss: cross-entropy of softmax(route score) against the exact mass distribution over regions.
  summary  closed-region logit s q.mean + lnw * ln(n) + 0.5 s^2 sum_d gvec_d var_d q_d^2 (base: lnw = 1,
           gvec = summary_gamma). Loss: |o_lod - o_dense|^2 / |o_dense|^2 with the routing fixed.

Reported error: mean over queries and heads of |o_lod - o_dense| / |o_dense|.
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


def replay_params(a):
    return argparse.Namespace(
        ubatch=a.ubatch, chunk_size=256, local_window=512, state_growth=16.0, state_min_size=256,
        route_count=a.route_count, max_region_size=1024, route_norm_query=True, summary=2,
        summary_gamma=a.gamma, summary_route=False, route_gamma=None, split_size=0, split_coh=None,
        route_bound=False, resist=0.0, rebalance=0, outliers=0, clamp=0.0, route_p=0.0, route_min=1,
        rank_err=0.5, group_union=True, oracle=None, pages=0, page_size=16, page_rest="region",
        page_pool="own", page_budget=0, page_rel=0.0, page_global=False, tile=1, heavy=0.01)


class Item:
    """One (dump, layer, kv head)."""


def prepare(P, a, dump: Path, il: int, dev):
    meta = json.loads((dump / "meta.json").read_text())
    n_tok, nh, nkv, dk = meta["n_tokens"], meta["n_head"], meta["n_head_kv"], meta["head_dim"]
    q_first = meta["q_first"]
    g = nh // nkv

    def load(kind, heads):
        x = np.fromfile(dump / f"{kind}_{il}.f32", np.float32).reshape(-1, heads, dk)
        return torch.from_numpy(x).to(dev)

    K, V, Q = load("k", nkv), load("v", nkv), load("q", nh)
    if a.metric != "none":
        # assign keys to regions under a query-weighted metric, then sum the original keys per region
        Mh = a.metric_mats[il]                                          # [nkv, d, d]
        heads, coverage, _, _, _ = R.build(P, torch.einsum("tkd,kde->tke", K, Mh), V, n_tok)
        for kvh, h in enumerate(heads):
            own = h.owner[1:coverage + 1]
            k64 = K[1:coverage + 1, kvh].double()
            h.ksum.zero_(); h.ksq.zero_()
            h.ksum[:h.R].index_add_(0, own, k64)
            h.ksq[:h.R].index_add_(0, own, k64 * k64)
        Kh = [K[:, i].contiguous() for i in range(nkv)]
        Vh = [V[:, i].contiguous() for i in range(nkv)]
    else:
        heads, coverage, _, Kh, Vh = R.build(P, K, V, n_tok)
    del K, V
    s = 1.0 / math.sqrt(dk)
    qi = torch.arange(0, Q.shape[0], a.q_stride, device=dev)
    pos = q_first + qi
    items = []
    for kvh in range(nkv):
        h = heads[kvh]
        it = Item()
        it.layer, it.kvh, it.s, it.g, it.coverage = il, kvh, s, g, coverage
        it.K, it.V = Kh[kvh].float().contiguous(), Vh[kvh].float().contiguous()
        cnt = h.view("count").float()
        c1 = cnt.clamp_min(1.0).double()
        it.cnt, it.nz = cnt, cnt > 0.5
        it.mean = (h.view("ksum") / c1[:, None]).float()
        it.var = (h.view("ksq") / c1[:, None] - (h.view("ksum") / c1[:, None]) ** 2).clamp_min(0).float()
        it.vmean = (h.view("vsum") / c1[:, None]).float()
        it.own = h.owner.clone()
        it.q = Q[qi, kvh * g:(kvh + 1) * g].float().contiguous()       # [B, G, d]
        t = torch.arange(n_tok, device=dev)
        it.causal = t[None] <= pos[:, None]                            # [B, T]
        it.arch_m = (t >= 1) & (t <= coverage) & (it.own >= 0)         # [T]
        it.local_m = (t == 0) | (t > coverage)
        lg = s * torch.einsum("bgd,td->bgt", it.q, it.K)
        it.ref = torch.einsum("bgt,td->bgd", torch.softmax(lg.masked_fill(~it.causal[:, None], -torch.inf), -1), it.V)
        # exact log-mass of each region (archived keys are before every query)
        la = lg.masked_fill(~it.arch_m[None, None], -torch.inf)
        ma = la.amax(-1, keepdim=True)
        idx = it.own.clamp_min(0)[None, None].expand(lg.shape[0], g, -1)
        mass = torch.zeros(lg.shape[0], g, h.R, device=dev).scatter_add_(2, idx, (la - ma).exp())
        it.lmass = (mass.log() + ma).masked_fill(~it.nz[None, None], -torch.inf)
        it.lmax = torch.full((lg.shape[0], g, h.R), -torch.inf, device=dev).scatter_reduce_(2, idx, la, "amax", include_self=True)
        # dense weight of heavy archived keys (> heavy) per region: the routing recall target
        w = torch.softmax(lg.masked_fill(~it.causal[:, None], -torch.inf), -1).masked_fill(~it.arch_m[None, None], 0)
        it.hm = torch.zeros(lg.shape[0], g, h.R, device=dev).scatter_add_(2, idx, w * (w > a.heavy))
        kn = it.K.norm(dim=-1).masked_fill(~it.arch_m, 0)
        it.knmax = torch.zeros(h.R, device=dev).scatter_reduce_(0, it.own.clamp_min(0), kn, "amax", include_self=True)
        del lg, la, mass, idx, w
        it.K, it.V = it.K.cpu().pin_memory(), it.V.cpu().pin_memory()  # only fix_routing reads them
        items.append(it)
    return items


class RouteAd(torch.nn.Module):
    def __init__(self, dk, gamma, rank):
        super().__init__()
        self.rg = torch.nn.Parameter(torch.full((dk,), gamma))
        self.c = torch.nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]))
        self.kappa = torch.nn.Parameter(torch.tensor(math.log(math.exp(0.5) - 1)))  # softplus -> 0.5
        self.rank = rank
        if rank > 0:
            self.U = torch.nn.Parameter(torch.randn(dk, rank) * 0.01)
            self.W = torch.nn.Parameter(torch.zeros(rank, dk))

    def score(self, it):
        s, q = it.s, it.q
        qr = q + (q @ self.U) @ self.W if self.rank > 0 else q
        d = s * torch.einsum("bgd,rd->bgr", qr, it.mean)
        corr = 0.5 * s * s * torch.einsum("bgd,rd->bgr", q * q, it.var * self.rg[None])
        corr = torch.where(it.cnt[None, None] > 1, corr, torch.zeros_like(corr))
        kap = torch.nn.functional.softplus(self.kappa)
        sc = self.c[0] * d + self.c[1] * it.cnt.clamp_min(1).log()[None, None] + self.c[2] * corr + \
            self.c[3] * torch.log(corr.clamp_min(0) + kap)
        # upper bound of any member logit: |q| * max member |k|
        sc = sc + self.c[4] * s * q.norm(dim=-1, keepdim=True) * it.knmax[None, None]
        return sc.masked_fill(~it.nz[None, None], -torch.inf)


def write_summary_bin(path, gvecs):
    """gvecs: {(layer, kv head): [dk] array}. Format of src/llama-lod.cpp summary_file."""
    import struct
    dk = len(next(iter(gvecs.values())))
    with open(path, "wb") as f:
        f.write(b"LODS" + struct.pack("<3i", 1, dk, len(gvecs)))
        for (il, h), g in sorted(gvecs.items()):
            f.write(struct.pack("<2i", int(il), int(h)) + np.asarray(g, dtype="<f4").tobytes())


class SumAd(torch.nn.Module):
    def __init__(self, dk, gamma):
        super().__init__()
        self.gvec = torch.nn.Parameter(torch.full((dk,), gamma))
        self.lnw = torch.nn.Parameter(torch.ones(()))

    def logit(self, it):
        s, q = it.s, it.q
        corr = 0.5 * s * s * torch.einsum("bgd,rd->bgr", q * q, it.var * self.gvec[None])
        corr = torch.where(it.cnt[None, None] > 1, corr, torch.zeros_like(corr))
        return s * torch.einsum("bgd,rd->bgr", q, it.mean) + self.lnw * it.cnt.clamp_min(1).log()[None, None] + corr


def route_loss(rt, it, target="mass", k=16):
    sc = rt.score(it)
    if target == "recall":
        # push regions with heavy keys above the k-th best region without them
        pos = it.hm > 0
        thr = sc.masked_fill(pos, -torch.inf).topk(k, dim=-1).values[..., -1:]
        l = (it.hm * torch.nn.functional.softplus(thr + 1.0 - sc).masked_fill(~pos, 0)).sum(-1)
        return (l / it.hm.sum(-1).clamp_min(1e-6)).mean()
    p = torch.softmax(it.lmax if target == "max" else it.lmass, -1)
    lq = torch.log_softmax(sc, -1)
    return -(p * lq.masked_fill(~it.nz[None, None], 0)).sum(-1).mean()


def fix_routing(rt, it, a):
    """Opened regions from the route score (top route_count per query head, union over the group), exact part."""
    with torch.no_grad():
        sc = rt.score(it)
        B, g, Rn = sc.shape
        top = sc.topk(min(a.route_count, Rn), dim=-1).indices
        op = torch.zeros(B, g, Rn, dtype=torch.bool, device=sc.device).scatter_(2, top, True)
        op = (op & (it.cnt <= 1024)[None, None]).any(1)                # [B, R]
        it.closed = ~op & it.nz[None]
        ex = it.causal & (it.local_m[None] | (it.arch_m[None] & op.gather(1, it.own.clamp_min(0)[None].expand(B, -1))))
        Kd, Vd = it.K.to(sc.device, non_blocking=True), it.V.to(sc.device, non_blocking=True)
        lg = (it.s * torch.einsum("bgd,td->bgt", it.q, Kd)).masked_fill(~ex[:, None], -torch.inf)
        me = lg.amax(-1, keepdim=True)
        w = (lg - me).exp()
        it.me, it.se, it.ae = me.squeeze(-1), w.sum(-1), torch.einsum("bgt,td->bgd", w, Vd)
        del Kd, Vd, lg, w
        it.n_open = float(op.sum(1).float().mean())
        it.recall = float((it.hm * op[:, None]).sum() / it.hm.sum().clamp_min(1e-9))


def out_err(sa, it):
    L = sa.logit(it).masked_fill(~it.closed[:, None], -torch.inf)
    m = torch.maximum(it.me, L.amax(-1))
    wc = (L - m[..., None]).exp()
    f = (it.me - m).exp()
    o = (it.ae * f[..., None] + torch.einsum("bgr,rd->bgd", wc, it.vmean)) / (it.se * f + wc.sum(-1))[..., None]
    return (o - it.ref).pow(2).sum(-1) / it.ref.pow(2).sum(-1).clamp_min(1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--layers", default="3,7,11,15,19,23")
    ap.add_argument("--stages", default="route,summary")
    ap.add_argument("--route-rank", type=int, default=16)
    ap.add_argument("--gamma", type=float, default=0.75)
    ap.add_argument("--route-count", type=int, default=16)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--q-stride", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--metric", choices=["none", "diag", "full"], default="none", help="assign keys under M^(pow/2), M = E[q q^T]")
    ap.add_argument("--metric-pow", type=float, default=1.0)
    ap.add_argument("--route-target", choices=["mass", "max", "recall"], default="mass")
    ap.add_argument("--heavy", type=float, default=0.01, help="dense weight above which a key counts as heavy")
    ap.add_argument("--fix-lnw", action="store_true", help="keep the ln(n) weight at 1 (train only gvec)")
    ap.add_argument("--out")
    ap.add_argument("--out-bin", help="write the summary weights for LLAMA_LOD summary_file=")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = a.device
    P = replay_params(a)
    layers = [int(x) for x in a.layers.split(",")]
    stages = a.stages.split(",") if a.stages else []
    t0 = time.time()
    if a.metric != "none":
        # query second moment per layer and kv head from the training dumps: M = E[q q^T] over the group's heads
        a.metric_mats = {}
        for il in layers:
            acc, n = None, 0
            for dname in a.train:
                meta = json.loads((Path(dname) / "meta.json").read_text())
                nh, nkv, dk = meta["n_head"], meta["n_head_kv"], meta["head_dim"]
                Q = torch.from_numpy(np.fromfile(Path(dname) / f"q_{il}.f32", np.float32).reshape(-1, nh, dk)).to(dev).double()
                Q = Q.view(Q.shape[0], nkv, nh // nkv, dk)
                m = torch.einsum("tkgd,tkge->kde", Q, Q)
                acc = m if acc is None else acc + m
                n += Q.shape[0] * Q.shape[2]
            Mq = acc / n
            if a.metric == "diag":
                Mq = torch.diag_embed(torch.diagonal(Mq, dim1=1, dim2=2))
            ev, evec = torch.linalg.eigh(Mq)
            ev = ev.clamp_min(ev.amax(-1, keepdim=True) * 1e-4) ** (0.5 * a.metric_pow)
            a.metric_mats[il] = (evec * ev[:, None, :] @ evec.transpose(1, 2)).float()
    data = {"train": [], "eval": []}
    for split, dirs in (("train", a.train), ("eval", a.eval)):
        for dname in dirs:
            for il in layers:
                data[split] += prepare(P, a, Path(dname), il, dev)
    allit = data["train"] + data["eval"]
    print(f"prepared {len(data['train'])} train / {len(data['eval'])} eval items in {time.time() - t0:.0f} s", flush=True)
    dk = allit[0].q.shape[-1]
    nkv = max(it.kvh for it in allit) + 1
    keys = [(il, k) for il in layers for k in range(nkv)]
    rts = {k: RouteAd(dk, a.gamma, a.route_rank).to(dev) for k in keys}
    sas = {k: SumAd(dk, a.gamma).to(dev) for k in keys}
    base_rt = RouteAd(dk, a.gamma, 0).to(dev)
    base_sa = SumAd(dk, a.gamma).to(dev)

    def report(tag, use_rt, use_sa):
        for it in allit:
            fix_routing(rts[(it.layer, it.kvh)] if use_rt else base_rt, it, a)
        msg = []
        for split in ("train", "eval"):
            per = {}
            with torch.no_grad():
                for it in data[split]:
                    e = out_err(sas[(it.layer, it.kvh)] if use_sa else base_sa, it).sqrt().flatten()
                    per.setdefault(it.layer, []).append(e)
            tot = float(torch.cat([torch.cat(v) for v in per.values()]).mean())
            msg.append(f"{split} err {tot:.4f}")
            if split == "eval":
                msg.append("per layer " + " ".join(f"{k}:{float(torch.cat(v).mean()):.4f}" for k, v in per.items()))
        no = np.mean([it.n_open for it in data["eval"]])
        rc = np.mean([it.recall for it in data["eval"]])
        print(f"{tag:8s} " + "  ".join(msg) + f"  opened {no:.1f}  heavy recall {rc:.4f}", flush=True)

    report("base", False, False)
    if "route" in stages:
        opt = torch.optim.Adam([p for m in rts.values() for p in m.parameters()], lr=a.lr)
        for step in range(1, a.steps + 1):
            opt.zero_grad()
            tot = 0.0
            for it in data["train"]:
                loss = route_loss(rts[(it.layer, it.kvh)], it, a.route_target, a.route_count)
                loss.backward()
                tot += loss.item()
            opt.step()
            if step % 50 == 0 or step == a.steps:
                with torch.no_grad():
                    ev = np.mean([route_loss(rts[(it.layer, it.kvh)], it, a.route_target, a.route_count).item() for it in data["eval"]])
                    ev0 = np.mean([route_loss(base_rt, it, a.route_target, a.route_count).item() for it in data["eval"]])
                print(f"route step {step:4d} train ce {tot / len(data['train']):.4f} eval ce {ev:.4f} (base {ev0:.4f})", flush=True)
        report("route", True, False)
    use_rt = "route" in stages
    if "summary" in stages:
        for it in allit:
            fix_routing(rts[(it.layer, it.kvh)] if use_rt else base_rt, it, a)
        if a.fix_lnw:
            for m in sas.values():
                m.lnw.requires_grad_(False)
        opt = torch.optim.Adam([p for m in sas.values() for p in m.parameters() if p.requires_grad], lr=a.lr)
        for step in range(1, a.steps + 1):
            opt.zero_grad()
            for it in data["train"]:
                out_err(sas[(it.layer, it.kvh)], it).mean().backward()
            opt.step()
        report("summary", use_rt, True)
    for k in keys:
        r, sm = rts[k], sas[k]
        print(f"layer {k[0]} kvh {k[1]}: route c {[round(x, 3) for x in r.c.tolist()]} "
              f"kappa {float(torch.nn.functional.softplus(r.kappa)):.3f} rg mean {float(r.rg.mean()):.3f}  "
              f"summary lnw {float(sm.lnw):.3f} gvec mean {float(sm.gvec.mean()):.3f}")
    if a.out:
        torch.save({"route": {f"{k[0]}.{k[1]}": m.state_dict() for k, m in rts.items()},
                    "summary": {f"{k[0]}.{k[1]}": m.state_dict() for k, m in sas.items()}}, a.out)
    if a.out_bin and "summary" in stages:
        write_summary_bin(a.out_bin, {k: m.gvec.detach().float().cpu().numpy() for k, m in sas.items()})


if __name__ == "__main__":
    main()
