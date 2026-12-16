#!/usr/bin/env python3
"""Replay the llama.cpp LoD region construction (src/llama-lod.cpp append_state) on K/V dumped by
llama-lod-dump, then compare LoD and dense attention for the dumped queries (LOD_DUMP_Q_LAST).

Reports per layer the output error against dense attention and the heavy-key recall: the dense
attention mass of archived keys with weight > --heavy, and the part of it that falls in opened
regions. With --needle TEXT it also reports, per query head, the dense and LoD attention mass on
the needle tokens and the regions that hold them.

Experiments on the region construction:
  --split-size S [--split-coh C]  after every update, split regions with more than S members (and
                                  mean member cosine below C) in two by 2-means on key directions
  --resist A                      a new key joins the region with the best cos - A * ln(size)
  --rebalance N                   N spherical k-means passes over all keys after the prompt
  --outliers N                    per region, the N members farthest from the mean leave the summary and are exact
  --route-bound                   route by the q.k upper bound from per-dim key min/max
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


def rmsn(x):
    return x / x.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


class Head:
    def __init__(self, dk, dv, n_tok, cap, dev):
        self.dk, self.dv, self.R = dk, dv, 0
        f64, f32 = torch.float64, torch.float32
        self.ksum = torch.zeros(cap, dk, dtype=f64, device=dev)
        self.ksq = torch.zeros(cap, dk, dtype=f64, device=dev)
        self.vsum = torch.zeros(cap, dv, dtype=f64, device=dev)
        self.count = torch.zeros(cap, dtype=f64, device=dev)
        self.kmax = torch.full((cap, dk), -torch.inf, dtype=f32, device=dev)
        self.kmin = torch.full((cap, dk), torch.inf, dtype=f32, device=dev)
        self.owner = torch.full((n_tok,), -1, dtype=torch.long, device=dev)

    def grow(self, n):
        cap = self.count.numel()
        if self.R + n <= cap:
            return
        new = max(cap * 2, self.R + n)
        for name in ("ksum", "ksq", "vsum", "count", "kmax", "kmin"):
            t = getattr(self, name)
            fill = {"kmax": -torch.inf, "kmin": torch.inf}.get(name, 0.0)
            ext = torch.full((new - cap,) + tuple(t.shape[1:]), fill, dtype=t.dtype, device=t.device)
            setattr(self, name, torch.cat([t, ext]))

    def add_regions(self, k, v, pos):
        n = len(pos)
        self.grow(n)
        sl = slice(self.R, self.R + n)
        k64 = k.double()
        self.ksum[sl], self.ksq[sl], self.vsum[sl] = k64, k64 * k64, v.double()
        self.count[sl] = 1.0
        self.kmax[sl], self.kmin[sl] = k, k
        self.owner[pos] = torch.arange(self.R, self.R + n, device=k.device)
        self.R += n

    def join(self, r, k, v, pos):
        k64 = k.double()
        self.ksum.index_add_(0, r, k64)
        self.ksq.index_add_(0, r, k64 * k64)
        self.vsum.index_add_(0, r, v.double())
        self.count.index_add_(0, r, torch.ones_like(r, dtype=torch.float64))
        idx = r.unsqueeze(1).expand(-1, self.dk)
        self.kmax.scatter_reduce_(0, idx, k, "amax")
        self.kmin.scatter_reduce_(0, idx, k, "amin")
        self.owner[pos] = r

    def view(self, name):
        return getattr(self, name)[:self.R]


def append_state(P, h, K, V, p0, p1, ctx_len):
    dev = K.device
    if h.R == 0:
        n_seed = min(P.chunk_size, p1 - p0)
        pos = torch.arange(p0, p0 + n_seed, device=dev)
        h.add_regions(K[pos], V[pos], pos)
        p0 += n_seed
        if p0 == p1:
            return
    n = p1 - p0
    available = p1 - 1
    scheduled = max(P.state_min_size, int(math.floor(P.state_growth * math.sqrt(ctx_len))))
    target = min(scheduled, available)
    R0 = h.R
    n_append = min(max(target - R0, 0), n)
    pos = torch.arange(p0, p1, device=dev)
    k = K[pos]
    d = rmsn(k)
    c = rmsn((h.view("ksum") / h.view("count")[:, None]).float())
    sc = d @ c.T / h.dk
    if P.resist:
        sc = sc - P.resist * h.view("count").log().float()[None, :]
    best0, arg0 = sc.max(1)
    appended = torch.zeros(n, dtype=torch.bool, device=dev)
    pick = torch.zeros(0, dtype=torch.long, device=dev)
    if n_append > 0:
        order = torch.sort(best0, stable=True).indices  # ascending by (best0, index)
        pick = torch.sort(order[:n_append]).values
        appended[pick] = True
        h.add_regions(k[pick], V[pos[pick]], pos[pick])
    rest = torch.nonzero(~appended).squeeze(1)
    if len(rest) == 0:
        return
    dest = arg0[rest].clone()
    if len(pick):
        sp = d[rest] @ d[pick].T / h.dk
        bs, j = sp.max(1)
        better = bs > best0[rest]
        dest[better] = R0 + j[better]
    h.join(dest, k[rest], V[pos[rest]], pos[rest])


def split_regions(P, h, K, V, coverage):
    """Split regions above split_size (and below split_coh coherence) by 2-means on directions."""
    count = h.view("count")
    big = torch.nonzero(count > P.split_size).squeeze(1)
    if len(big) == 0:
        return 0
    owner = h.owner[1:coverage + 1]
    isbig = torch.zeros(h.R, dtype=torch.bool, device=K.device)
    isbig[big] = True
    idx = torch.nonzero(isbig[owner]).squeeze(1)
    idx = idx[torch.sort(owner[idx], stable=True).indices]
    sizes = torch.bincount(owner[idx], minlength=h.R)[big].tolist()
    groups = torch.split(idx + 1, sizes)
    n_split = 0
    for r, mem in zip(big.tolist(), groups):
        km = K[mem]
        d = rmsn(km)
        mu = rmsn(d.mean(0, keepdim=True))
        if P.split_coh is not None and float((d @ mu.T).mean()) / h.dk >= P.split_coh:
            continue
        a = d[torch.argmin(d @ mu.T)]
        b = d[torch.argmin(d @ a)]
        cen = torch.stack([a, b])
        lab = None
        for _ in range(8):
            lab = (d @ cen.T).argmax(1)
            n1 = int(lab.sum())
            if n1 == 0 or n1 == len(lab):
                break
            cen = rmsn(torch.stack([d[lab == 0].mean(0), d[lab == 1].mean(0)]))
        n1 = int(lab.sum())
        if n1 == 0 or n1 == len(lab):
            continue
        move, stay = mem[lab == 1], mem[lab == 0]
        kmv, vmv = K[move].double(), V[move].double()
        h.ksum[r] -= kmv.sum(0)
        h.ksq[r] -= (kmv * kmv).sum(0)
        h.vsum[r] -= vmv.sum(0)
        h.count[r] -= len(move)
        h.kmax[r], h.kmin[r] = K[stay].max(0).values, K[stay].min(0).values
        h.grow(1)
        R = h.R
        h.ksum[R], h.ksq[R], h.vsum[R] = kmv.sum(0), (kmv * kmv).sum(0), vmv.sum(0)
        h.count[R] = len(move)
        h.kmax[R], h.kmin[R] = K[move].max(0).values, K[move].min(0).values
        h.owner[move] = R
        h.R += 1
        n_split += 1
    return n_split


def rebalance(P, h, K, V, coverage):
    """Spherical k-means passes over all assigned keys, keeping the region count."""
    dev = K.device
    pos = torch.arange(1, coverage + 1, device=dev)
    d = rmsn(K[pos])
    own = h.owner[pos].clone()
    R = h.R
    for _ in range(P.rebalance):
        cen = torch.zeros(R, h.dk, device=dev).index_add_(0, own, d)
        cnt = torch.bincount(own, minlength=R)
        empty = cnt == 0
        cen = rmsn(cen + empty[:, None] * 1e-6)
        pen = P.resist * h.dk * cnt.clamp_min(1).float().log() if P.resist else None
        for b0 in range(0, len(pos), 16384):
            sc = d[b0:b0 + 16384] @ cen.T
            if pen is not None:
                sc -= pen[None, :]
            sc[:, empty] = -torch.inf
            own[b0:b0 + 16384] = sc.argmax(1)
    used, own = torch.unique(own, return_inverse=True)
    R = len(used)
    h.ksum.zero_(); h.ksq.zero_(); h.vsum.zero_(); h.count.zero_()
    h.kmax.fill_(-torch.inf); h.kmin.fill_(torch.inf)
    h.R = 0
    h.grow(R)
    h.R = R
    h.join(own, K[pos], V[pos], pos)


def pick_outliers(P, h, K, V, coverage):
    """Take the P.outliers members farthest from their region mean out of the summary; they are always exact."""
    dev = K.device
    pos = torch.arange(1, coverage + 1, device=dev)
    own = h.owner[pos]
    mean = h.view("ksum") / h.view("count")[:, None]
    dist = (K[pos].double() - mean[own]).pow(2).sum(1)
    order = torch.argsort(-dist, stable=True)
    order = order[torch.argsort(own[order], stable=True)]
    start = torch.zeros(h.R + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(torch.bincount(own, minlength=h.R), 0)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=dev) - start[own[order]]
    sel = pos[(rank < P.outliers) & (h.view("count")[own] > 1)]
    h.outl = torch.zeros(h.owner.numel(), dtype=torch.bool, device=dev)
    h.outl[sel] = True
    r = h.owner[sel]
    k64 = K[sel].double()
    h.ksum.index_add_(0, r, -k64)
    h.ksq.index_add_(0, r, -k64 * k64)
    h.vsum.index_add_(0, r, -V[sel].double())
    h.count.index_add_(0, r, -torch.ones_like(r, dtype=torch.float64))
    return len(sel)


def target_of(P, total):
    rounded = (total + P.chunk_size - 1) // P.chunk_size * P.chunk_size
    return max(0, max(0, rounded - P.local_window) - 1)


def build(P, K, V, n_tok):
    nkv = K.shape[1]
    cap = 2 * max(P.state_min_size, int(P.state_growth * math.sqrt(n_tok))) + 1024
    heads = [Head(K.shape[2], V.shape[2], n_tok, cap, K.device) for _ in range(nkv)]
    Kh = [K[:, i].contiguous() for i in range(nkv)]
    Vh = [V[:, i].contiguous() for i in range(nkv)]
    coverage = 0
    n_split = 0
    last_pos0 = (n_tok - 1) // P.ubatch * P.ubatch
    for pos0 in range(0, last_pos0 + 1, P.ubatch):
        target = target_of(P, pos0 + 1)
        if target > coverage:
            for i, h in enumerate(heads):
                append_state(P, h, Kh[i], Vh[i], coverage + 1, target + 1, pos0 + 1)
                if P.split_size:
                    n_split += split_regions(P, h, Kh[i], Vh[i], target)
            coverage = target
    if P.rebalance:
        for i, h in enumerate(heads):
            rebalance(P, h, Kh[i], Vh[i], coverage)
    for i, h in enumerate(heads):
        h.outl = None
        if P.outliers:
            pick_outliers(P, h, Kh[i], Vh[i], coverage)
        if P.pages:
            build_pages(P, h, Kh[i], Vh[i], coverage)
    return heads, coverage, n_split, Kh, Vh


def build_pages(P, h, K, V, coverage):
    """Split every region's members, in position order, into pages of page_size keys with their own sums."""
    dev = K.device
    own = h.owner[1:coverage + 1]
    order = torch.sort(own, stable=True).indices
    cnt = h.view("count").long()
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.empty_like(own)
    rank[order] = torch.arange(len(own), device=dev) - start[own[order]]
    npg = (cnt + P.page_size - 1) // P.page_size
    poff = torch.cumsum(npg, 0) - npg
    page = poff[own] + rank // P.page_size
    n = int(npg.sum())
    k64, v64 = K[1:coverage + 1].double(), V[1:coverage + 1].double()
    z = lambda d: torch.zeros(n, d, dtype=torch.float64, device=dev)
    h.pg_count = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, page, torch.ones_like(k64[:, 0]))
    h.pg_ksum = z(K.shape[1]).index_add_(0, page, k64)
    h.pg_ksq = z(K.shape[1]).index_add_(0, page, k64 * k64)
    h.pg_vsum = z(V.shape[1]).index_add_(0, page, v64)
    h.pg_region = torch.repeat_interleave(torch.arange(h.R, device=dev), npg)
    h.pg_of_key = page
    h.n_pages = n


def summary_logit(P, cnt, ksum, ksq, q64, scale):
    """Estimated log-mass of summaries given their sums (mean + diag correction)."""
    c = cnt.clamp_min(1.0)
    mean = ksum / c[:, None]
    d = (mean @ q64) * scale
    corr = torch.zeros_like(d)
    if P.summary:
        var = (ksq / c[:, None] - mean * mean).clamp_min(0)
        corr = P.summary_gamma * 0.5 * scale * scale * (var @ (q64 * q64))
        corr[cnt <= 1] = 0
    return (d + c.log() + corr).masked_fill(cnt < 0.5, -torch.inf)


def attend_pages(P, h, q, K, V, pos, coverage, scale, routed, force=None):
    """Three tiers: routed regions open their top pages; the rest of a routed region is one leftover summary
    (page_rest=region) or one summary per page (page_rest=pages)."""
    dev = q.device
    q64 = q.double()
    pl = summary_logit(P, h.pg_count, h.pg_ksum, h.pg_ksq, q64, scale)
    own_routed = routed
    if force is not None and force[0] is None:
        # page_pool=union: pick pages from all regions the group routed
        own_routed = routed = force[1]
        force = None
    if force is not None:
        # group union: the group's opened pages, and its routed regions are summarized by pages
        popen, routed = force[0].clone(), force[1]
    in_routed = routed[h.pg_region]
    in_own = own_routed[h.pg_region]
    if force is not None:
        pass  # opened pages come from the group
    elif P.page_global:
        sc = pl.masked_fill(~in_own, -torch.inf)
        if P.page_rel > 0:
            # every page within page_rel of the best page's log-mass
            popen = in_own & (sc >= sc.max() - P.page_rel)
        else:
            n_open = P.page_budget or int(own_routed.sum()) * P.pages
            top = torch.topk(sc, min(n_open, int(in_own.sum()))).indices
            popen = torch.zeros(h.n_pages, dtype=torch.bool, device=dev)
            popen[top] = True
    else:
        sc = pl.masked_fill(~in_own, -torch.inf)
        o1 = torch.sort(-sc, stable=True).indices
        o2 = o1[torch.sort(h.pg_region[o1], stable=True).indices]
        reg = h.pg_region[o2]
        first = torch.searchsorted(reg, reg, right=False)
        rk = torch.arange(len(o2), device=dev) - first
        popen = torch.zeros(h.n_pages, dtype=torch.bool, device=dev)
        popen[o2[(rk < P.pages)]] = True
        popen &= in_own
    sel = popen[h.pg_of_key]
    exact_pos = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.nonzero(sel).squeeze(1) + 1,
                           torch.arange(coverage + 1, pos + 1, device=dev)])
    le = (K[exact_pos].double() @ q64) * scale
    if P.page_rest == "pages":
        lc = pl.masked_fill(popen | ~in_routed, -torch.inf)
        vm = h.pg_vsum / h.pg_count.clamp_min(1)[:, None]
        # unrouted regions stay one summary each
        rl = summary_logit(P, h.view("count"), h.view("ksum"), h.view("ksq"), q64, scale).masked_fill(routed, -torch.inf)
        rv = h.view("vsum") / h.view("count").clamp_min(1)[:, None]
        lc, vm = torch.cat([lc, rl]), torch.cat([vm, rv])
        oc = lambda x: x
        wkey = torch.cat([h.pg_count, h.view("count")])
    else:
        po = popen.double()
        sub = lambda t: torch.zeros(h.R, *t.shape[1:], dtype=torch.float64, device=dev).index_add_(0, h.pg_region, t * (po if t.dim() == 1 else po[:, None]))
        cl = h.view("count") - sub(h.pg_count)
        ks = h.view("ksum") - sub(h.pg_ksum)
        kq = h.view("ksq") - sub(h.pg_ksq)
        vs = h.view("vsum") - sub(h.pg_vsum)
        lc = summary_logit(P, cl, ks, kq, q64, scale)
        vm = vs / cl.clamp_min(1)[:, None]
        wkey = cl
    live = torch.isfinite(lc)
    m = torch.maximum(le.max(), lc[live].max() if live.any() else le.max())
    we, wc = (le - m).exp(), (lc[live] - m).exp()
    s = we.sum() + wc.sum()
    out = (we @ V[exact_pos].double() + wc @ vm[live]) / s
    # per-key weight of summarized keys, for needle accounting
    wsum = torch.zeros_like(lc)
    wsum[live] = wc / s
    if P.page_rest == "pages":
        pk = torch.where(routed[h.owner[1:coverage + 1]], h.pg_of_key, h.n_pages + h.owner[1:coverage + 1])
    else:
        pk = h.owner[1:coverage + 1]
    wkey_tok = torch.zeros(coverage + 1, dtype=torch.float64, device=dev)
    wkey_tok[1:] = torch.where(sel, torch.zeros_like(wsum[pk]), wsum[pk] / wkey[pk].clamp_min(1))
    return out, dict(popen=popen, sel=sel, exact_pos=exact_pos, we=we / s, wtok=wkey_tok, n_pscored=int(in_routed.sum()))


def attend(P, h, q, K, V, pos, coverage, scale, force=None):
    """LoD attention of one query against one KV head's state."""
    cnt0 = h.view("count")
    empty = cnt0 < 0.5
    cnt = cnt0.clamp_min(1.0)
    mean = h.view("ksum") / cnt[:, None]
    q64 = q.double()
    d = (mean @ q64) * scale
    logn = cnt.log()
    corr = torch.zeros_like(d)
    if P.summary == 3:
        # full covariance: the exact variance of the region's scores q.k
        own = h.owner[1:coverage + 1]
        la = (K[1:coverage + 1].double() @ q64) * scale
        s1 = torch.zeros(h.R, dtype=torch.float64, device=q.device).index_add_(0, own, la)
        s2 = torch.zeros(h.R, dtype=torch.float64, device=q.device).index_add_(0, own, la * la)
        corr = P.summary_gamma * 0.5 * (s2 / cnt - (s1 / cnt) ** 2).clamp_min(0)
        corr[cnt <= 1] = 0
    elif P.summary:
        var = (h.view("ksq") / cnt[:, None] - mean * mean).clamp_min(0)
        corr = P.summary_gamma * 0.5 * scale * scale * (var @ (q64 * q64))
        corr[cnt <= 1] = 0
        if P.clamp:
            # no member is farther from the mean than the region radius: corr <= scale |q| radius
            if getattr(h, "radius", None) is None or h.radius.numel() != h.R:
                own = h.owner[1:coverage + 1]
                dist = (K[1:coverage + 1].double() - mean[own]).norm(dim=1)
                h.radius = torch.zeros(h.R, dtype=torch.float64, device=q.device).scatter_reduce_(0, own, dist, "amax")
            corr = torch.minimum(corr, P.clamp * scale * q64.norm() * h.radius)
    coarse = d + logn + corr
    qr = math.sqrt(max(float(q64.pow(2).mean()), 1e-12)) if P.route_norm_query else 1.0
    rcorr = corr if P.route_gamma is None or P.summary_gamma == 0 else corr * (P.route_gamma / P.summary_gamma)
    route = d / qr + logn + (rcorr / qr if P.summary_route else 0)
    if P.route_bound:
        route = torch.maximum(h.view("kmax") * q, h.view("kmin") * q).sum(1).double() * scale / qr
    route = route.masked_fill(empty, -torch.inf)
    coarse = coarse.masked_fill(empty, -torch.inf)
    if P.rank_err:
        # expected summary error: estimated mass times the second-order spread term
        route = coarse + torch.log(corr.clamp_min(0) + P.rank_err) if P.summary else route
    order = torch.sort(-route, stable=True).indices
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=order.device)
    opened = torch.zeros(h.R, dtype=torch.bool, device=q.device)
    n_top = min(P.route_count, h.R)
    if P.route_p:
        # open regions in route order until the exact part plus the opened estimated mass reaches route_p of the total
        dev = q.device
        loc = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.arange(coverage + 1, pos + 1, device=dev)])
        lloc = torch.logsumexp((K[loc].double() @ q64) * scale, 0)
        lc = coarse[order]
        lt = torch.logaddexp(lloc, torch.logsumexp(lc, 0))
        cum = torch.logaddexp(lloc, torch.logcumsumexp(lc, 0)) - lt
        n_top = int((cum < math.log(P.route_p)).sum()) + 1
        n_top = max(P.route_min, min(n_top, P.route_count, h.R))
    top = order[:n_top]
    opened[top[cnt[top] <= P.max_region_size]] = True
    if P.pages:
        out, det = attend_pages(P, h, q, K, V, pos, coverage, scale, opened, force)
        det.update(rank=rank, opened=opened, bias=None)
        return out, det
    if force is not None:
        opened = force.clone()
    dev = q.device
    sel = opened[h.owner[1:coverage + 1]]
    if h.outl is not None:
        sel = sel | h.outl[1:coverage + 1]
    exact_pos = torch.cat([torch.zeros(1, dtype=torch.long, device=dev),
                           torch.nonzero(sel).squeeze(1) + 1,
                           torch.arange(coverage + 1, pos + 1, device=dev)])
    le = (K[exact_pos].double() @ q64) * scale
    closed = ~opened & ~empty
    vmean = h.view("vsum") / cnt[:, None]
    if P.oracle:
        # exact log-mass and attention-weighted value of every region
        own = h.owner[1:coverage + 1]
        la = (K[1:coverage + 1].double() @ q64) * scale
        ma = la.max()
        ea = (la - ma).exp()
        mass = torch.zeros(h.R, dtype=torch.float64, device=q.device).index_add_(0, own, ea)
        vnum = torch.zeros(h.R, V.shape[1], dtype=torch.float64, device=q.device).index_add_(0, own, ea[:, None] * V[1:coverage + 1].double())
        if P.oracle in ("mass", "both"):
            coarse = mass.log() + ma
        if P.oracle in ("value", "both"):
            vmean = vnum / mass[:, None]
    lc = coarse[closed]
    bias = None
    if closed.any():
        # log of estimated over exact total mass of the closed regions
        own = h.owner[1:coverage + 1]
        cl = closed[own]
        if cl.any():
            la = (K[1:coverage + 1][cl].double() @ q64) * scale
            bias = float(torch.logsumexp(lc, 0) - torch.logsumexp(la, 0))
    m = torch.maximum(le.max(), lc.max() if len(lc) else le.max())
    we, wc = (le - m).exp(), (lc - m).exp()
    s = we.sum() + wc.sum()
    out = (we @ V[exact_pos].double() + wc @ vmean[closed]) / s
    wc_full = torch.where(closed, (coarse - m).exp() / s, torch.zeros_like(coarse))
    return out, dict(bias=bias, rank=rank, opened=opened, exact_pos=exact_pos, we=we / s, wc_full=wc_full, sel=sel)


def needle_positions(dump_dir, vocab_path, text):
    """Token positions whose text overlaps the first occurrence of text; vocab: JSON list of token texts."""
    toks = np.fromfile(dump_dir / "tokens.i32", np.int32)
    vocab = json.loads(Path(vocab_path).read_text())
    pieces = [vocab[t] for t in toks]
    off = np.cumsum([0] + [len(p) for p in pieces])
    full = "".join(pieces)
    i = full.find(text)
    if i < 0:
        raise SystemExit(f"needle not found: {text!r}")
    j = i + len(text)
    return np.where((off[1:] > i) & (off[:-1] < j))[0]


def run_layer(P, dump_dir, il, needle, q_eval, dev):
    meta = json.loads((dump_dir / "meta.json").read_text())
    n_tok, nh, nkv, dk = meta["n_tokens"], meta["n_head"], meta["n_head_kv"], meta["head_dim"]
    q_first = meta.get("q_first", 0)

    def load(kind, heads):
        a = np.fromfile(dump_dir / f"{kind}_{il}.f32", np.float32).reshape(-1, heads, dk)
        return torch.from_numpy(a).to(dev)

    K, V, Q = load("k", nkv), load("v", nkv), load("q", nh)
    heads, coverage, n_split, Kh, Vh = build(P, K, V, n_tok)
    del K, V
    scale = 1.0 / math.sqrt(dk)
    g = nh // nkv
    res = dict(layer=il, coverage=coverage, regions=[h.R for h in heads], n_split=n_split,
               max_size=[int(h.view("count").max()) for h in heads],
               n_over_max=[int((h.view("count") > P.max_region_size).sum()) for h in heads],
               err=[], heads=[], heavy_tot=0.0, heavy_open=0.0, heavy_n=0, n_exact=0, n_q=0)
    needle_t = torch.as_tensor(needle, device=dev) if needle is not None else None
    union = {}
    if P.group_union:
        # per (kv head, position): union of the regions the group's query heads open, and the keys it reads once
        for kvh in range(nkv):
            h = heads[kvh]
            for p in range(n_tok - q_eval, n_tok):
                u, ur = None, None
                for qh in range(kvh * g, (kvh + 1) * g):
                    _, det = attend(P, h, Q[p - q_first, qh], Kh[kvh], Vh[kvh], p, coverage, scale)
                    o = det["popen"] if P.pages else det["opened"]
                    u = o if u is None else u | o
                    ur = det["opened"] if ur is None else ur | det["opened"]
                if P.pages and P.page_pool == "union":
                    u = None
                    for qh in range(kvh * g, (kvh + 1) * g):
                        _, det = attend(P, h, Q[p - q_first, qh], Kh[kvh], Vh[kvh], p, coverage, scale, (None, ur))
                        u = det["popen"] if u is None else u | det["popen"]
                union[(kvh, p)] = (u, ur) if P.pages else u
                if P.pages:
                    u = union[(kvh, p)][0]
                    res["n_pscored"] = res.get("n_pscored", 0) + int(ur[h.pg_region].sum())
                ksel = u[h.pg_of_key] if P.pages else u[h.owner[1:coverage + 1]]
                res["n_union"] = res.get("n_union", 0) + int(ksel.sum()) + 1 + p - coverage
                res["n_uq"] = res.get("n_uq", 0) + 1
            if P.tile > 1 and P.pages and P.page_pool == "tile":
                # the queries of a tile pick pages from the tile's union of routed regions
                ps = list(range(n_tok - q_eval, n_tok))
                for t0 in range(0, len(ps), P.tile):
                    tp = ps[t0:t0 + P.tile]
                    ur = torch.stack([union[(kvh, p)][1] for p in tp]).any(0)
                    u = None
                    for p in tp:
                        for qh in range(kvh * g, (kvh + 1) * g):
                            _, det = attend(P, h, Q[p - q_first, qh], Kh[kvh], Vh[kvh], p, coverage, scale, (None, ur))
                            u = det["popen"] if u is None else u | det["popen"]
                    for p in tp:
                        union[(kvh, p)] = (u, ur)
            if P.tile > 1:
                # prompt tiles: T consecutive queries share the union of their opened regions (pages)
                ps = list(range(n_tok - q_eval, n_tok))
                for t0 in range(0, len(ps), P.tile):
                    tp = ps[t0:t0 + P.tile]
                    if P.pages:
                        u = torch.stack([union[(kvh, p)][0] for p in tp]).any(0)
                        ur = torch.stack([union[(kvh, p)][1] for p in tp]).any(0)
                        for p in tp:
                            union[(kvh, p)] = (u, ur)
                        ksel = u[h.pg_of_key]
                        res["n_tile_pscored"] = res.get("n_tile_pscored", 0) + int(ur[h.pg_region].sum())
                        res["n_tile_regions"] = res.get("n_tile_regions", 0) + int(ur.sum())
                    else:
                        u = torch.stack([union[(kvh, p)] for p in tp]).any(0)
                        for p in tp:
                            union[(kvh, p)] = u
                        ksel = u[h.owner[1:coverage + 1]]
                    res["n_tile_keys"] = res.get("n_tile_keys", 0) + int(ksel.sum())
                    res["n_tiles"] = res.get("n_tiles", 0) + 1
    for qh in range(nh):
        kvh = qh // g
        h, Kk, Vv = heads[kvh], Kh[kvh], Vh[kvh]
        errs = []
        for p in range(n_tok - q_eval, n_tok):
            q = Q[p - q_first, qh]
            out, det = attend(P, h, q, Kk, Vv, p, coverage, scale, union.get((kvh, p)))
            w = torch.softmax((Kk[:p + 1].double() @ q.double()) * scale, 0)
            ref = w @ Vv[:p + 1].double()
            errs.append(float((out - ref).norm() / ref.norm().clamp_min(1e-12)))
            heavy = torch.nonzero(w[1:coverage + 1] > P.heavy).squeeze(1) + 1
            res["heavy_tot"] += float(w[heavy].sum())
            hx = det["sel"][heavy - 1]
            res["heavy_open"] += float(w[heavy][hx].sum())
            res["n_exact"] += len(det["exact_pos"])
            if det["bias"] is not None:
                res.setdefault("bias", []).append(det["bias"])
            res["n_q"] += 1
            res["heavy_n"] += len(heavy)
            if p == n_tok - 1 and needle_t is not None:
                own = h.owner[needle_t]
                ex = torch.zeros(n_tok, dtype=torch.float64, device=dev)
                ex[det["exact_pos"]] = det["we"]
                lod_needle = float(ex[needle_t].sum())
                if P.pages:
                    lod_needle += float(det["wtok"][needle_t[needle_t <= coverage]].sum())
                else:
                    for r in torch.unique(own[own >= 0]).tolist():
                        if not bool(det["opened"][r]):
                            lod_needle += float(det["wc_full"][r]) * int((own == r).sum()) / float(h.count[r])
                toks, regs = [], {}
                for x, r in zip(needle.tolist(), own.tolist()):
                    t = dict(pos=x, w=float(w[x]), r=r, size=int(h.count[r]) if r >= 0 else 0,
                             rank=int(det["rank"][r]) if r >= 0 else -1,
                             opened=bool(det["opened"][r]) if r >= 0 else True)
                    toks.append(t)
                    if r >= 0:
                        e = regs.setdefault(r, dict(r=r, size=t["size"], rank=t["rank"], opened=t["opened"], n_needle=0))
                        e["n_needle"] += 1
                res["heads"].append(dict(qh=qh, dense_needle=float(w[needle_t].sum()), lod_needle=lod_needle,
                                         tokens=toks, regions=list(regs.values())))
        res["err"].append(errs)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--layers")
    ap.add_argument("--needle", help="text of the needle in the prompt")
    ap.add_argument("--vocab", help="JSON list of token texts (for --needle)")
    ap.add_argument("--q-eval", type=int, default=16, help="evaluate the last N dumped queries")
    ap.add_argument("--ubatch", type=int, default=256)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--local-window", type=int, default=512)
    ap.add_argument("--state-growth", type=float, default=16.0)
    ap.add_argument("--state-min-size", type=int, default=256)
    ap.add_argument("--route-count", type=int, default=8)
    ap.add_argument("--max-region-size", type=int, default=1024)
    ap.add_argument("--no-route-norm-query", dest="route_norm_query", action="store_false")
    ap.add_argument("--summary", type=int, default=0, help="0 mean, 2 diag, 3 full covariance")
    ap.add_argument("--summary-gamma", type=float, default=1.0)
    ap.add_argument("--summary-route", action="store_true")
    ap.add_argument("--route-gamma", type=float, help="gamma of the correction used for routing (default: summary_gamma)")
    ap.add_argument("--best", action="store_true", help="route_count=16,summary=diag,summary_gamma=0.5,summary_route=1")
    ap.add_argument("--split-size", type=int, default=0)
    ap.add_argument("--split-coh", type=float, help="split only regions with mean member cosine below this")
    ap.add_argument("--route-bound", action="store_true", help="route by the q.k upper bound from per-dim key min/max")
    ap.add_argument("--resist", type=float, default=0.0, help="join score is cos - resist * ln(region size)")
    ap.add_argument("--rebalance", type=int, default=0, help="k-means passes over all keys after the prompt")
    ap.add_argument("--outliers", type=int, default=0, help="per region, the N members farthest from the mean are always exact")
    ap.add_argument("--clamp", type=float, default=0.0, help="cap the correction at clamp * scale * |q| * region radius")
    ap.add_argument("--route-p", type=float, default=0.0, help="open regions until this share of the estimated mass is covered (route_count is the cap)")
    ap.add_argument("--route-min", type=int, default=1, help="least regions opened with --route-p")
    ap.add_argument("--rank-err", type=float, default=0.0, help="rank regions by coarse mass + log(correction + this)")
    ap.add_argument("--group-union", action="store_true", help="every query head opens the union of its kv group's routed regions")
    ap.add_argument("--oracle", choices=["mass", "value", "both"], help="closed regions use their exact log-mass and/or weighted value")
    ap.add_argument("--pages", type=int, default=0, help="three tiers: a routed region opens its N best pages")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--page-rest", choices=["region", "pages"], default="region", help="summary of a routed region's closed pages")
    ap.add_argument("--page-pool", choices=["own", "union", "tile"], default="own", help="group union: a head picks pages from its own or the group's routed regions")
    ap.add_argument("--page-budget", type=int, default=0, help="pages opened per head with --page-global (0: route_count * pages)")
    ap.add_argument("--page-rel", type=float, default=0.0, help="with --page-global: open the pages within this of the best page's log-mass")
    ap.add_argument("--page-global", action="store_true", help="open the best routed*N pages over all routed regions")
    ap.add_argument("--tile", type=int, default=1, help="with --group-union: T consecutive queries share their union (prompt tiles)")
    ap.add_argument("--heavy", type=float, default=0.01, help="dense weight of a heavy archived key")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json")
    P = ap.parse_args()
    if P.best:
        P.route_count, P.summary, P.summary_gamma, P.summary_route = 16, 2, 0.5, True
    torch.backends.cuda.matmul.allow_tf32 = False
    d = Path(P.dump)
    meta = json.loads((d / "meta.json").read_text())
    layers = [int(x) for x in P.layers.split(",")] if P.layers else \
        sorted(int(p.stem.split("_")[1]) for p in d.glob("k_*.f32"))
    needle = needle_positions(d, P.vocab, P.needle) if P.needle else None
    q_eval = min(P.q_eval, meta["n_tokens"] - meta.get("q_first", 0))
    results, all_err = [], []
    for il in layers:
        r = run_layer(P, d, il, needle, q_eval, P.device)
        results.append(r)
        e = np.array(r["err"])
        all_err.append(e.ravel())
        print(f"layer {r['layer']:2d} R={r['regions']} split={r['n_split']} max_size={r['max_size']} "
              f">max={r['n_over_max']} heavy {r['heavy_open'] / max(r['heavy_tot'], 1e-12):.3f} "
              f"err mean {e.mean():.4f} last {e[:, -1].mean():.4f} bias {np.mean(r.get('bias', [0])):+.3f} exact {r['n_exact'] / max(r['n_q'], 1):.0f}", flush=True)
        for hd in r["heads"]:
            regs = " ".join(f"[{x['n_needle']}/{x['size']} rk{x['rank']}{'*' if x['opened'] else ''}]" for x in hd["regions"])
            print(f"   qh{hd['qh']} needle dense {hd['dense_needle']:.3f} lod {hd['lod_needle']:.3f}  {regs}")
    e = np.concatenate(all_err)
    ht, ho, hn = (sum(r[k] for r in results) for k in ("heavy_tot", "heavy_open", "heavy_n"))
    nx = sum(r["n_exact"] for r in results) / max(sum(r["n_q"] for r in results), 1)
    print(f"exact keys per query {nx:.0f}")
    if P.group_union:
        nu = sum(r.get("n_union", 0) for r in results) / max(sum(r.get("n_uq", 0) for r in results), 1)
        print(f"keys read per kv head (group union) {nu:.0f}")
        if P.tile > 1:
            nt = sum(r.get("n_tile_keys", 0) for r in results) / max(sum(r.get("n_tiles", 0) for r in results), 1)
            print(f"archived keys per tile of {P.tile} queries and kv head {nt:.0f}")
            if P.pages:
                ntp = sum(r.get("n_tile_pscored", 0) for r in results) / max(sum(r.get("n_tiles", 0) for r in results), 1)
                ntr = sum(r.get("n_tile_regions", 0) for r in results) / max(sum(r.get("n_tiles", 0) for r in results), 1)
                print(f"routed regions per tile and kv head {ntr:.0f}, their pages {ntp:.0f}")
        if P.pages:
            print(f"pages scored per kv head {sum(r.get('n_pscored', 0) for r in results) / max(sum(r.get('n_uq', 0) for r in results), 1):.0f}")
    print(f"heavy keys {hn}, dense mass {ht:.3f}, in opened regions {ho:.3f} ({ho / max(ht, 1e-12):.3f})")
    ab = np.concatenate([np.array(r.get("bias", [])) for r in results])
    print(f"closed mass log bias mean {ab.mean():+.4f} median {np.median(ab):+.4f}")
    print(f"all err mean {e.mean():.4f} p50 {np.median(e):.4f} p99 {np.quantile(e, 0.99):.4f}")
    if P.json:
        Path(P.json).write_text(json.dumps(results))


if __name__ == "__main__":
    sys.exit(main())
