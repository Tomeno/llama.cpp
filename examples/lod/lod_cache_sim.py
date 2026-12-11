#!/usr/bin/env python3
"""Replay a LoD route trace (LLAMA_LOD="...,trace=FILE") through a VRAM page cache.

Model of the paging design in README.md ("Paging"):
  - VRAM always holds the sink, the local window and every region's summary;
    exact archived keys/values live in RAM in pages of --page-size members of a
    region (append-only, so a full page never changes; a region's last, partial
    page gets a new version whenever the region grows).
  - Decode opens the pages of the routed regions. A page not resident in the
    VRAM cache is a miss: in "lenient" mode its region's summary is used for
    that token and the page is fetched for the next one, so a miss costs the
    attention mass the page would have carried.
  - The cache is LRU over pages, shared by all layers and KV heads, with a fixed
    budget in tokens (a page of m members takes m tokens: small regions do not
    waste a whole page). Misses for every budget come from one pass (LRU stack
    distances, weighted by page size).

Reports route stability between consecutive traced tokens, where the attention
mass goes (opened regions / summaries / sink + local window), and for a range of
cache budgets: page miss rate, pages fetched per token and the fraction of
attention mass that lenient mode would replace by summaries.

Needs a trace written with trace_every=1 for the stability and cache numbers.
"""

from __future__ import annotations

import argparse
import struct
import sys
from collections import defaultdict

import numpy as np


def read_trace(path: str):
    with open(path, "rb") as f:
        data = f.read()
    hdr = struct.unpack_from("<8i", data, 0)
    if hdr[0] != 0x54444F4C:
        sys.exit(f"{path}: not a LoD trace")
    meta = dict(n_layer=hdr[2], n_head=hdr[3], n_head_kv=hdr[4], chunk_size=hdr[5],
                local_window=hdr[6], route_count=hdr[7])
    off = 32
    recs = []
    rec_hdr = struct.Struct("<ii3i2f")
    ent = struct.Struct("<iif")
    n = len(data)
    while off < n:
        pos, lh, R, cov, n_open, closed, local = rec_hdr.unpack_from(data, off)
        off += rec_hdr.size
        opens = [ent.unpack_from(data, off + i * ent.size) for i in range(n_open)]
        off += n_open * ent.size
        recs.append((pos, lh & 0xFFFF, lh >> 16, R, cov, closed, local, opens))
    return meta, recs


class Fenwick:
    def __init__(self, n: int) -> None:
        self.n = n
        self.t = np.zeros(n + 1, dtype=np.int32)

    def add(self, i: int, v: int) -> None:
        i += 1
        t, n = self.t, self.n
        while i <= n:
            t[i] += v
            i += i & -i

    def prefix(self, i: int) -> int:  # sum of [0, i)
        s = 0
        t = self.t
        while i > 0:
            s += t[i]
            i -= i & -i
        return int(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--page-size", type=int, default=16, help="members per page (paper: 16)")
    ap.add_argument("--token-bytes", type=float, default=0.0,
                    help="bytes of one token's K+V for one KV head, to report transfer volume")
    ap.add_argument("--layers", default="", help="comma-separated layers to simulate (default all traced)")
    ap.add_argument("--budgets", default="0.01,0.02,0.05,0.1,0.2,0.5",
                    help="cache budgets as fractions of the final archive size (archived tokens)")
    args = ap.parse_args()

    meta, recs = read_trace(args.trace)
    H, KV = meta["n_head"], meta["n_head_kv"]
    gqa = H // KV
    layers = sorted({r[1] for r in recs})
    if args.layers:
        keep = {int(x) for x in args.layers.split(",")}
        recs = [r for r in recs if r[1] in keep]
        layers = sorted(keep & set(layers))
    print(f"trace: {len(recs)} records, layers {layers}, {H} heads / {KV} KV heads, "
          f"positions {min(r[0] for r in recs)}..{max(r[0] for r in recs)}")

    # ---- where the mass goes (per query head) ----
    m_open = np.array([sum(e[2] for e in r[7]) for r in recs])
    m_closed = np.array([r[5] for r in recs])
    m_local = np.array([r[6] for r in recs])
    top1 = np.array([max((e[2] for e in r[7]), default=0.0) for r in recs])
    print("\nattention mass (mean over LoD queries)")
    print(f"  {'layer':>5} {'opened':>8} {'top-1 reg':>9} {'summaries':>9} {'sink+local':>10} {'regions':>8} {'mean size':>9}")
    lay = np.array([r[1] for r in recs])
    for il in layers + ["all"]:
        sel = lay == il if il != "all" else np.ones(len(recs), bool)
        Rm = np.mean([r[3] for r, s in zip(recs, sel) if s])
        cov = np.mean([r[4] for r, s in zip(recs, sel) if s])
        print(f"  {il:>5} {m_open[sel].mean():8.3f} {top1[sel].mean():9.3f} {m_closed[sel].mean():9.3f} "
              f"{m_local[sel].mean():10.3f} {Rm:8.0f} {cov / Rm:9.1f}")

    # ---- group query heads to KV heads: one access per (pos, layer, kv head, page) ----
    groups: dict[tuple[int, int, int], dict[int, list[float]]] = defaultdict(dict)
    for pos, il, h, R, cov, closed, local, opens in recs:
        g = groups[(pos, il, h // gqa)]
        for region, count, share in opens:
            if region in g:
                g[region][1] += share / gqa
            else:
                g[region] = [count, share / gqa]
    keys = sorted(groups)  # by position, then layer, then KV head

    # ---- route stability: Jaccard of opened regions, consecutive traced positions ----
    prev: dict[tuple[int, int], set[int]] = {}
    jac = defaultdict(list)
    for pos, il, kvh in keys:
        cur = set(groups[(pos, il, kvh)])
        p = prev.get((il, kvh))
        if p is not None and (cur or p):
            jac[il].append(len(cur & p) / len(cur | p))
        prev[(il, kvh)] = cur
    print("\nroute stability (Jaccard of a KV head's opened regions vs the previous token)")
    print("  " + "  ".join(f"L{il}:{np.mean(jac[il]):.2f}" for il in layers if jac[il])
          + f"  | all: {np.mean([x for v in jac.values() for x in v]):.2f}")

    # ---- page accesses ----
    ps = args.page_size
    assert ps < 32, "page size must be < 32 (key encoding)"
    acc_key: list[int] = []
    acc_mass: list[float] = []
    acc_pos: list[int] = []
    acc_size: list[int] = []
    final_tokens = 0
    last_pos = max(k[0] for k in keys)
    for pos, il, kvh in keys:
        lk = (il * KV + kvh) << 40
        for region, (count, share) in groups[(pos, il, kvh)].items():
            npages = (count + ps - 1) // ps
            for j in range(npages):
                members = min(ps, count - j * ps)
                # a partial page is a new version whenever it grows
                key = lk | (region << 16) | (j << 5) | (members if members < ps else 0)
                acc_key.append(key)
                acc_mass.append(share * members / count)
                acc_pos.append(pos)
                acc_size.append(members)
    for pos, il, h, R, cov, *_ in recs:
        if pos == last_pos and h % gqa == 0:
            final_tokens += cov
    total_mass = len(keys)  # each (token, layer, KV head) carries mass <= 1 (mean over its query heads)
    N = len(acc_key)
    size = np.array(acc_size)
    print(f"\n{N} page accesses over {len(set(acc_pos))} tokens, mean page {size.mean():.1f} members; "
          f"final archive {final_tokens} tokens (summed over traced layers and KV heads)")

    # LRU stack distances
    fw = Fenwick(N)
    last: dict[int, int] = {}
    dist = np.empty(N, dtype=np.int64)
    for t, key in enumerate(acc_key):
        lt = last.get(key)
        if lt is None:
            dist[t] = -1  # first touch
        else:
            # tokens of the distinct pages used since this page's last use, plus its own
            dist[t] = fw.prefix(t) - fw.prefix(lt + 1) + acc_size[t]
            fw.add(lt, -acc_size[lt])
        fw.add(t, acc_size[t])
        last[key] = t
    mass = np.array(acc_mass)
    first = dist < 0
    n_tok = len(set(acc_pos))
    print(f"first touches (compulsory misses): {first.mean():.1%} of accesses, "
          f"{mass[first].sum() / total_mass:.4f} of attention mass")
    print("\n  budget (tokens, % of archive) | page miss rate | non-compulsory | tokens fetched/token"
          + (" | MB/token" if args.token_bytes else "") + " | mass on summaries (lenient)")
    for b in [float(x) for x in args.budgets.split(",")]:
        B = max(1, int(b * final_tokens))
        miss = first | (dist > B)
        fetched = size[miss].sum() / n_tok
        line = (f"  {B:>9} ({b:5.1%})          | {miss.mean():14.1%} | {(miss & ~first).mean():14.1%} | "
                f"{fetched:20.1f}")
        if args.token_bytes:
            line += f" | {fetched * args.token_bytes / 2**20:8.2f}"
        line += f" | {mass[miss].sum() / total_mass:.4f}"
        print(line)


if __name__ == "__main__":
    main()
