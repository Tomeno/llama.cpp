#!/usr/bin/env python3
"""Routing recall study on llama-lod-dump directories (prototype).

LoD errors that matter end to end come from queries whose few heavy keys sit in regions that routing does not
open (the region mean dilutes a lone matching key). This compares routing scores at the same route count by:
  heavy recall  share of the dense attention mass on heavy archived keys (weight > --heavy) in opened regions
  max recall    share of (query, head) whose heaviest archived key is in an opened region

Scores (higher opens first; the group union and max_region_size apply as in the GPU path):
  base      coarse logit + ln(corr + 0.5) (current)
  bound     s * sum_d max(q_d kmax_d, q_d kmin_d) over the region's members (upper bound of q.k)
  repN      max(base, s * max over N representative members of q.k + ln-mass offset), representatives
            are the members with the largest |k - mean|
  oracle-max / oracle-mass  the region's exact max logit / exact log-mass
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import lod_replay as R  # noqa: E402
from lod_adapt import replay_params  # noqa: E402


def region_stats(h, K, cov, dev):
    own = h.owner[1:cov + 1]
    k = K[1:cov + 1].float()
    cnt = torch.zeros(h.R, device=dev).index_add_(0, own, torch.ones(cov, device=dev))
    c1 = cnt.clamp_min(1)
    mean = torch.zeros(h.R, k.shape[1], device=dev).index_add_(0, own, k) / c1[:, None]
    var = (torch.zeros_like(mean).index_add_(0, own, k * k) / c1[:, None] - mean * mean).clamp_min(0)
    kmax = torch.full_like(mean, -torch.inf).scatter_reduce_(0, own[:, None].expand_as(k), k, "amax")
    kmin = torch.full_like(mean, torch.inf).scatter_reduce_(0, own[:, None].expand_as(k), k, "amin")
    return own, k, cnt, mean, var, kmax, kmin


def representatives(own, k, mean, R_, n_rep):
    """Per region, the n_rep members farthest from the region mean: [R, n_rep] positions (-1 if fewer)."""
    dist = (k - mean[own]).norm(dim=1)
    order = torch.argsort(own * 1e6 - dist.double().clamp_max(9e5))       # by region, then farthest first
    o_s = own[order]
    start = torch.zeros(R_ + 1, dtype=torch.long, device=k.device)
    start[1:] = torch.bincount(own, minlength=R_).cumsum(0)
    rank = torch.arange(len(order), device=k.device) - start[o_s]
    sel = rank < n_rep
    rep = torch.full((R_, n_rep), -1, dtype=torch.long, device=k.device)
    rep[o_s[sel], rank[sel]] = order[sel]
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--layers", default="3,7,11,15,19,23")
    ap.add_argument("--route-count", type=int, default=16)
    ap.add_argument("--gamma", type=float, default=0.75)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--q-stride", type=int, default=4)
    ap.add_argument("--heavy", type=float, default=0.01)
    ap.add_argument("--reps", default="2,4,8")
    ap.add_argument("--rerank", default="", help="comma list of m: rescore only the best m * route_count regions with representatives")
    a = ap.parse_args()
    dev = "cuda"
    P = replay_params(a)
    layers = [int(x) for x in a.layers.split(",")]
    reps = [int(x) for x in a.reps.split(",")] if a.reps else []
    rr = [int(x) for x in a.rerank.split(",")] if a.rerank else []
    names = ["base", "bound"] + [f"rep{n}" for n in reps] + [f"rr{n}x{m}" for n in reps for m in rr] + ["oracle-max", "oracle-mass"]
    acc = {n: [0.0, 0.0, 0, 0, 0.0] for n in names}   # heavy mass in opened, heavy mass, max hits, max n, opened sum
    per_layer = {}
    for dname in a.dumps:
        d = Path(dname)
        meta = json.loads((d / "meta.json").read_text())
        nh, nkv, dk, n_tok, q_first = meta["n_head"], meta["n_head_kv"], meta["head_dim"], meta["n_tokens"], meta["q_first"]
        g = nh // nkv
        s = 1.0 / math.sqrt(dk)
        for il in layers:
            ld = lambda kind, hh: torch.from_numpy(np.fromfile(d / f"{kind}_{il}.f32", np.float32).reshape(-1, hh, dk)).to(dev)
            K, V, Q = ld("k", nkv), ld("v", nkv), ld("q", nh)
            heads, cov, _, Kh, _ = R.build(P, K, V, n_tok)
            qi = torch.arange(0, Q.shape[0], a.q_stride, device=dev)
            pos = q_first + qi
            for kvh in range(nkv):
                h = heads[kvh]
                own, k, cnt, mean, var, kmax, kmin = region_stats(h, Kh[kvh], cov, dev)
                q = Q[qi, kvh * g:(kvh + 1) * g].float()                  # [B, G, d]
                B = q.shape[0]
                c1 = cnt.clamp_min(1)
                nz = cnt > 0.5
                # dense weights of archived keys
                lg = s * torch.einsum("bgd,td->bgt", q, Kh[kvh].float())
                t = torch.arange(n_tok, device=dev)
                lg = lg.masked_fill(~(t[None] <= pos[:, None])[:, None], -torch.inf)
                w = torch.softmax(lg, -1)[:, :, 1:cov + 1]                  # [B, G, N]
                la = lg[:, :, 1:cov + 1]
                idx = own[None, None].expand(B, g, -1)
                rmax = torch.full((B, g, h.R), -torch.inf, device=dev).scatter_reduce_(2, idx, la, "amax")
                rmass = torch.zeros(B, g, h.R, device=dev).scatter_add_(2, idx, w).clamp_min(1e-30).log()
                heavy = w > a.heavy
                top_key = la.argmax(-1)                                     # [B, G]
                top_reg = own[top_key]
                dd = s * torch.einsum("bgd,rd->bgr", q, mean)
                corr = 0.5 * s * s * a.gamma * torch.einsum("bgd,rd->bgr", q * q, var)
                corr = torch.where(cnt[None, None] > 1, corr, torch.zeros_like(corr))
                base = dd + c1.log()[None, None] + corr + torch.log(corr.clamp_min(0) + P.rank_err)
                scores = {"base": base,
                          "bound": s * torch.maximum(torch.einsum("bgd,rd->bgr", q.clamp_min(0), kmax) + torch.einsum("bgd,rd->bgr", q.clamp_max(0), kmin),
                                                     torch.einsum("bgd,rd->bgr", q.clamp_min(0), kmin) + torch.einsum("bgd,rd->bgr", q.clamp_max(0), kmax)),
                          "oracle-max": rmax, "oracle-mass": rmass}
                for n_rep in reps:
                    rep = representatives(own, k, mean, h.R, n_rep)        # [R, n]
                    rk = k[rep.clamp_min(0)]                                 # [R, n, d]
                    rl = s * torch.einsum("bgd,rnd->bgrn", q, rk).masked_fill((rep < 0)[None, None], -torch.inf)
                    # a representative stands for a lone key: compare its logit with the base score's scale
                    scores[f"rep{n_rep}"] = torch.maximum(base, rl.amax(-1))
                    # two stages: only the best rerank * route_count regions by the base score get the representative check
                    for m in rr:
                        cand = torch.zeros_like(base, dtype=torch.bool).scatter_(2, base.masked_fill(~nz[None, None], -torch.inf).topk(min(m * a.route_count, h.R), -1).indices, True)
                        scores[f"rr{n_rep}x{m}"] = scores[f"rep{n_rep}"].masked_fill(~cand, -torch.inf)
                for name, sc in scores.items():
                    sc = sc.masked_fill(~nz[None, None], -torch.inf)
                    top = sc.topk(min(a.route_count, h.R), -1).indices
                    op = torch.zeros(B, g, h.R, dtype=torch.bool, device=dev).scatter_(2, top, True)
                    op = (op & (cnt <= P.max_region_size)[None, None]).any(1)   # [B, R]
                    opk = op.gather(1, own[None].expand(B, -1))[:, None].expand(-1, g, -1)
                    hm = float((w * heavy * opk).sum())
                    ht = float((w * heavy).sum())
                    hits = op.gather(1, top_reg.view(B, -1)).sum()
                    A_ = acc[name]
                    A_[0] += hm; A_[1] += ht; A_[2] += int(hits); A_[3] += B * g; A_[4] += float(op.sum(1).float().mean())
                    pl = per_layer.setdefault((name, il), [0.0, 0.0])
                    pl[0] += hm; pl[1] += ht
                del lg, w, la, idx
            del K, V, Q
    n_items = len(a.dumps) * len(layers) * nkv
    print(f"route count {a.route_count}, {len(a.dumps)} dumps, heavy > {a.heavy}")
    for name in names:
        A_ = acc[name]
        pl = " ".join(f"{il}:{per_layer[(name, il)][0] / max(per_layer[(name, il)][1], 1e-12):.3f}" for il in layers)
        print(f"{name:12s} heavy recall {A_[0] / max(A_[1], 1e-12):.3f}  max recall {A_[2] / max(A_[3], 1):.3f}  "
              f"opened {A_[4] / n_items:.1f}  per layer {pl}", flush=True)


if __name__ == "__main__":
    main()
