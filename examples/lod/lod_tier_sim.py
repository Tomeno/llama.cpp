#!/usr/bin/env python3
"""Eviction policies and a gated cold tier on a LoD route trace (see lod_cache_sim.py).

1. VRAM page cache: LRU vs Belady (evict the page whose next use is furthest
   away: the offline bound for any policy) vs mass-aware eviction (evict the
   page with the least exponentially decayed attention mass).
2. Idle-page reopening: how much attention mass pages carry when they are
   reopened after being idle for a long time.
3. Cold tier: RAM holds an LRU set of pages (capacity as a fraction of the
   archive, to mimic a context too long for RAM); the rest sits on SSD. A page
   on SSD is read (and promoted to RAM) only if the mass its summary predicts,
   est_share (trace v2), reaches a threshold; otherwise the query uses the
   summary and loses the page's true mass.

All mass numbers are fractions of the total attention mass of the traced queries.
"""

from __future__ import annotations

import argparse
import heapq
import importlib.util
import math
import struct
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np


def read_trace_v2(path: str):
    data = Path(path).read_bytes()
    hdr = struct.unpack_from("<8i", data, 0)
    if hdr[0] != 0x54444F4C or hdr[1] < 2:
        sys.exit(f"{path}: need a LoD trace of version >= 2 (with est_share)")
    meta = dict(version=hdr[1], n_layer=hdr[2], n_head=hdr[3], n_head_kv=hdr[4])
    rec_hdr = struct.Struct("<ii3i2f")
    ent = struct.Struct("<iiff")
    off, n, recs = 32, len(data), []
    while off < n:
        pos, lh, R, cov, n_open, closed, local = rec_hdr.unpack_from(data, off)
        off += rec_hdr.size
        opens = [ent.unpack_from(data, off + i * ent.size) for i in range(n_open)]
        off += n_open * ent.size
        near = []
        if hdr[1] >= 3:  # near misses: regions ranked right after the routed ones
            (n_near,) = struct.unpack_from("<i", data, off)
            off += 4
            near = list(struct.unpack_from(f"<{2 * n_near}i", data, off))
            off += 8 * n_near
        recs.append((pos, lh & 0xFFFF, lh >> 16, cov, opens, near))
    return meta, recs


def accesses(meta, recs, ps: int):
    """One access per (token, layer, KV head, page), in decode order."""
    gqa = meta["n_head"] // meta["n_head_kv"]
    KV = meta["n_head_kv"]
    groups: dict[tuple[int, int, int], dict[int, list[float]]] = defaultdict(dict)
    for pos, il, h, cov, opens, *_ in recs:
        g = groups[(pos, il, h // gqa)]
        for region, count, share, est in opens:
            e = g.setdefault(region, [count, 0.0, 0.0])
            e[1] += share / gqa
            e[2] += est / gqa
    keys = sorted(groups)
    out = []  # (pos, key, size, mass, est)
    for pos, il, kvh in keys:
        lk = (il * KV + kvh) << 40
        for region, (count, share, est) in groups[(pos, il, kvh)].items():
            for j in range((count + ps - 1) // ps):
                m = min(ps, count - j * ps)
                key = lk | (region << 16) | (j << 5) | (m if m < ps else 0)
                out.append((pos, key, m, share * m / count, est * m / count))
    final_tokens = sum(cov for pos, il, h, cov, *_ in recs if pos == keys[-1][0] and h % gqa == 0)
    return out, len(keys), final_tokens


def sim_lru(acc, B):
    cache, used, lost, miss = OrderedDict(), 0, 0.0, 0
    for _, key, size, mass, _ in acc:
        if key in cache:
            cache.move_to_end(key)
            continue
        miss += 1; lost += mass
        cache[key] = size; used += size
        while used > B:
            _, s = cache.popitem(last=False); used -= s
    return lost, miss


def sim_belady(acc, B):
    N = len(acc)
    nxt = [N] * N
    last: dict[int, int] = {}
    for t in range(N - 1, -1, -1):
        k = acc[t][1]
        nxt[t] = last.get(k, N)
        last[k] = t
    cache: dict[int, tuple[int, int]] = {}  # key -> (next use, size)
    heap: list[tuple[int, int]] = []  # (-next use, key)
    used, lost, miss = 0, 0.0, 0
    for t, (_, key, size, mass, _) in enumerate(acc):
        if key in cache:
            cache[key] = (nxt[t], size)
        else:
            miss += 1; lost += mass
            cache[key] = (nxt[t], size); used += size
        heapq.heappush(heap, (-nxt[t], key))
        while used > B:
            nu, k = heapq.heappop(heap)
            if k in cache and cache[k][0] == -nu:
                used -= cache.pop(k)[1]
    return lost, miss


def sim_mass(acc, B, half_life: float):
    """Evict the page with the least decayed mass: value = sum mass * 2^(t / half_life),
    kept as log2 to stay finite; lazy min-heap (values only grow)."""
    lam = 1.0 / half_life
    val: dict[int, tuple[float, int]] = {}  # key -> (log2 value, size)
    heap: list[tuple[float, int]] = []
    used, lost, miss = 0, 0.0, 0
    for pos, key, size, mass, _ in acc:
        lv_new = math.log2(max(mass, 1e-12)) + pos * lam
        if key in val:
            lv, s = val[key]
            lv = max(lv, lv_new) + math.log2(1.0 + 2.0 ** (-abs(lv - lv_new)))
            val[key] = (lv, s)
        else:
            miss += 1; lost += mass
            val[key] = (lv_new, size); used += size
            lv = lv_new
        heapq.heappush(heap, (lv, key))
        keep = None
        while used > B and heap:
            v, k = heapq.heappop(heap)
            if k not in val or val[k][0] != v:
                continue  # stale
            if k == key:
                keep = (v, k)  # never evict the page being used
                continue
            used -= val.pop(k)[1]
        if keep:
            heapq.heappush(heap, keep)
    return lost, miss


def sim_cold(acc, C, tau):
    """RAM: LRU of C tokens; the rest on SSD. SSD pages are read only if est >= tau."""
    ram, used = OrderedDict(), 0
    seen: set[int] = set()
    lost = 0.0; ssd_reads = 0; ssd_skips = 0; ssd_mass = 0.0
    for _, key, size, mass, est in acc:
        if key in ram:
            ram.move_to_end(key)
            continue
        if key not in seen:  # new page: written by the GPU when it was archived, lands in RAM
            seen.add(key)
        else:
            ssd_mass += mass
            if est < tau:
                lost += mass; ssd_skips += 1
                continue
            ssd_reads += 1
        ram[key] = size; used += size
        while used > C:
            _, s = ram.popitem(last=False); used -= s
    return lost, ssd_reads, ssd_skips, ssd_mass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--budgets", default="0.05,0.1,0.2", help="VRAM budgets, fractions of the archive")
    ap.add_argument("--half-lives", default="16,64,256", help="mass-aware eviction half-lives (tokens)")
    ap.add_argument("--ram", default="0.25,0.5", help="RAM capacities for the cold-tier sim (fractions)")
    ap.add_argument("--taus", default="0,0.001,0.003,0.01,0.03", help="SSD read thresholds on est_share")
    args = ap.parse_args()

    meta, recs = read_trace_v2(args.trace)
    acc, n_units, final_tokens = accesses(meta, recs, args.page_size)
    n_tok = len({a[0] for a in acc})
    total = float(n_units)
    print(f"{len(acc)} page accesses, {n_tok} tokens, final archive {final_tokens} tokens")

    print("\n1. VRAM cache policies: mass on summaries (lenient) / miss rate")
    hls = [float(x) for x in args.half_lives.split(",")]
    print(f"  {'budget':>7} | {'LRU':>15} | {'Belady':>15} | " + " | ".join(f"{f'mass hl={h:g}':>15}" for h in hls))
    for b in [float(x) for x in args.budgets.split(",")]:
        B = int(b * final_tokens)
        cells = [sim_lru(acc, B), sim_belady(acc, B)] + [sim_mass(acc, B, h) for h in hls]
        print(f"  {b:7.1%} | " + " | ".join(f"{l / total:.4f} ({m / len(acc):5.1%})" for l, m in cells), flush=True)

    print("\n2. mass carried by reopened pages, by how long they were idle (tokens since last use)")
    last: dict[int, int] = {}
    bins = [0, 1, 4, 16, 64, 256, 1024, 4096, 1 << 30]
    bm = np.zeros(len(bins)); bn = np.zeros(len(bins))
    for pos, key, size, mass, _ in acc:
        lp = last.get(key)
        i = 0 if lp is None else int(np.searchsorted(bins, pos - lp, side="right"))
        bm[i] += mass; bn[i] += 1
        last[key] = pos
    labels = ["new"] + [f"{bins[i - 1]}-{bins[i] - 1}" if bins[i] < 1 << 30 else f">={bins[i - 1]}"
                        for i in range(1, len(bins))]
    for i, lab in enumerate(labels):
        if bn[i]:
            print(f"  idle {lab:>11}: {bn[i] / len(acc):6.1%} of accesses, {bm[i] / total:.4f} mass, "
                  f"{bm[i] / bn[i]:.2e} per access")

    # how well the summary's estimate predicts an opened page's true mass
    tr = np.array([a[3] for a in acc]); es = np.array([a[4] for a in acc])
    rk = lambda x: np.argsort(np.argsort(x))
    ratio = tr / np.maximum(es, 1e-12)
    print(f"\n  est_share vs true share per access: Spearman {np.corrcoef(rk(tr), rk(es))[0, 1]:.2f}, "
          f"true/est median x{np.median(ratio):.2f} (p10 x{np.percentile(ratio, 10):.2f}, p90 x{np.percentile(ratio, 90):.2f})")
    for tau in [float(x) for x in args.taus.split(",")][1:]:
        below = es < tau
        print(f"    est < {tau:g}: {below.mean():6.1%} of accesses carry {tr[below].sum() / tr.sum():6.1%} of opened mass")

    print("\n3. cold tier: RAM = LRU of a fraction of the archive, rest on SSD, read if est_share >= tau")
    for r in [float(x) for x in args.ram.split(",")]:
        C = int(r * final_tokens)
        for tau in [float(x) for x in args.taus.split(",")]:
            lost, reads, skips, ssd_mass = sim_cold(acc, C, tau)
            print(f"  RAM {r:4.0%} tau {tau:<6g}: SSD reads {reads / n_tok:7.1f}/token, skipped {skips / n_tok:7.1f}/token, "
                  f"mass on SSD pages {ssd_mass / total:.4f}, lost {lost / total:.4f}", flush=True)


if __name__ == "__main__":
    main()
