#!/usr/bin/env python3
"""Offline studies on LoD route traces (v2, see lod_tier_sim.py):

  policies   VRAM page-cache eviction: LRU, LRU-2, a layer-schedule-aware policy
             and Belady (the offline optimum).
  calibrate  how the summary's mass estimate (est_share) relates to an opened
             page's true mass, a fitted correction, and whether one SSD read
             threshold carries over between traces of different lengths.

Layer-schedule-aware eviction: decode visits the attention layers in a fixed
cycle, so the next time a page *can* be used is known exactly: when its layer
runs again. LRU evicts the page unused for longest, which in this cyclic
pattern is often a page of the layer about to run. The "sched" policy keeps an
LRU list per layer and, among the layers' oldest pages, evicts the one whose
predicted next use is furthest away:
    predicted = steps until its layer runs again + alpha * n_layers * idle tokens
alpha -> infinity is LRU; alpha -> 0 evicts from the layer that just ran.

Near-miss policies (trace v3, which logs the regions each query ranked right
after the ones it routed): the runtime knows which regions *almost* got opened,
a cheap predictor of what the next token opens.
  near-touch     a resident page of a near-miss region counts as used (stays hot)
  near-prefetch  near-miss pages that are not resident are also fetched; this
                 costs transfers but no attention mass
"""

from __future__ import annotations

import argparse
import heapq
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lod_tier_sim import accesses, read_trace_v2, sim_belady, sim_lru  # noqa: E402


def layer_of(key: int, n_kv: int) -> int:
    return (key >> 40) // n_kv


def sim_lru2(acc, B):
    """Evict the page whose second most recent use is oldest (never-reused pages first)."""
    hist: dict[int, tuple[int, int]] = {}  # key -> (last, second last) access step, -1 if none
    size_of: dict[int, int] = {}
    heap: list[tuple[int, int, int]] = []  # (second last, last, key)
    used, lost, miss = 0, 0.0, 0
    for t, (_, key, size, mass, _) in enumerate(acc):
        if key in size_of:
            last, _ = hist[key]
            hist[key] = (t, last)
        else:
            miss += 1; lost += mass
            size_of[key] = size; used += size
            prev = hist.get(key)  # history survives eviction (as in LRU-K)
            hist[key] = (t, prev[0] if prev else -1)
        heapq.heappush(heap, (hist[key][1], hist[key][0], key))
        keep = None
        while used > B and heap:
            sl, la, k = heapq.heappop(heap)
            if k not in size_of or hist[k] != (la, sl):
                continue  # stale
            if k == key:
                keep = (sl, la, k)  # never evict the page being used
                continue
            used -= size_of.pop(k)
        if keep:
            heapq.heappush(heap, keep)
    return lost, miss


def sim_sched(acc, B, n_kv: int, layers: list[int], alpha: float):
    idx = {l: i for i, l in enumerate(layers)}
    nL = len(layers)
    lists = [OrderedDict() for _ in layers]  # per layer: key -> (size, last pos)
    used, lost, miss = 0, 0.0, 0
    for pos, key, size, mass, _ in acc:
        li = idx[layer_of(key, n_kv)]
        lst = lists[li]
        if key in lst:
            lst.move_to_end(key)
            lst[key] = (lst[key][0], pos)
            continue
        miss += 1; lost += mass
        lst[key] = (size, pos); used += size
        while used > B:
            best, best_li = -1.0, -1
            for j, other in enumerate(lists):
                if not other:
                    continue
                k0 = next(iter(other))
                if k0 == key:
                    continue
                steps = (j - li - 1) % nL + 1  # layer steps until layer j runs again
                score = steps + alpha * nL * (pos - other[k0][1])
                if score > best:
                    best, best_li = score, j
            if best_li < 0:
                break
            _, (s, _) = lists[best_li].popitem(last=False)
            used -= s
    return lost, miss


def near_events(meta, recs, ps: int = 16):
    """Accesses in decode order with near misses: (pos, key, size, mass, kind),
    kind 0 = opened page, 1 = near-miss page (mass 0). Opened pages of a
    (token, layer, KV head) come before its near misses."""
    gqa = meta["n_head"] // meta["n_head_kv"]
    KV = meta["n_head_kv"]
    groups: dict[tuple[int, int, int], tuple[dict, dict]] = {}
    for pos, il, h, cov, opens, near in recs:
        g_open, g_near = groups.setdefault((pos, il, h // gqa), ({}, {}))
        for region, count, share, est in opens:
            e = g_open.setdefault(region, [count, 0.0])
            e[1] += share / gqa
        for i in range(0, len(near), 2):
            g_near[near[i]] = near[i + 1]
    out = []
    for (pos, il, kvh) in sorted(groups):
        g_open, g_near = groups[(pos, il, kvh)]
        lk = (il * KV + kvh) << 40
        for region, (count, share) in g_open.items():
            for j in range((count + ps - 1) // ps):
                m = min(ps, count - j * ps)
                out.append((pos, lk | (region << 16) | (j << 5) | (m if m < ps else 0), m, share * m / count, 0))
        for region, count in g_near.items():
            if region in g_open:
                continue  # opened by another query head of the group
            for j in range((count + ps - 1) // ps):
                m = min(ps, count - j * ps)
                out.append((pos, lk | (region << 16) | (j << 5) | (m if m < ps else 0), m, 0.0, 1))
    return out, len(groups)


def sim_lru_near(ev, B, prefetch: bool):
    cache, used, lost, miss, fetched, n_open = OrderedDict(), 0, 0.0, 0, 0, 0
    for _, key, size, mass, kind in ev:
        if kind == 0:
            n_open += 1
        if key in cache:
            cache.move_to_end(key)
            continue
        if kind == 1 and not prefetch:
            continue
        if kind == 0:
            miss += 1; lost += mass
        fetched += size
        cache[key] = size; used += size
        while used > B:
            _, sz = cache.popitem(last=False); used -= sz
    return lost, miss, fetched, n_open


def policies(args) -> None:
    meta, recs = read_trace_v2(args.trace)
    acc, n_units, final_tokens = accesses(meta, recs, 16)
    layers = sorted({r[1] for r in recs})
    total = float(n_units)
    alphas = [float(x) for x in args.alphas.split(",")]
    print(f"{args.trace}: {len(acc)} page accesses, archive {final_tokens} tokens, layers {layers}")
    print("mass on summaries (lenient) / miss rate")
    print(f"  {'budget':>7} | {'LRU':>15} | {'LRU-2':>15} | "
          + " | ".join(f"{f'sched a={a:g}':>15}" for a in alphas) + f" | {'Belady':>15}")
    for b in [float(x) for x in args.budgets.split(",")]:
        B = int(b * final_tokens)
        cells = [sim_lru(acc, B), sim_lru2(acc, B)]
        cells += [sim_sched(acc, B, meta["n_head_kv"], layers, a) for a in alphas]
        cells += [sim_belady(acc, B)]
        print(f"  {b:7.1%} | " + " | ".join(f"{l / total:.4f} ({m / len(acc):5.1%})" for l, m in cells), flush=True)
    if meta.get("version", 2) >= 3:
        ev, n_units2 = near_events(meta, recs)
        n_tok = len({e[0] for e in ev})
        print("\nnear-miss policies: mass on summaries / miss rate / exact tokens fetched per token")
        print(f"  {'budget':>7} | {'LRU':>26} | {'near-touch':>26} | {'near-prefetch':>26}")
        for b in [float(x) for x in args.budgets.split(",")]:
            B = int(b * final_tokens)
            cells = []
            for mode in ["lru", "touch", "prefetch"]:
                evs = [e for e in ev if e[4] == 0] if mode == "lru" else ev
                l, m, f, n = sim_lru_near(evs, B, mode == "prefetch")
                cells.append(f"{l / n_units2:.4f} ({m / n:5.1%}) {f / n_tok:8.0f}")
            print(f"  {b:7.1%} | " + " | ".join(f"{c:>26}" for c in cells), flush=True)


# ---------------------------------------------------------------- calibration

def page_table(path: str):
    """Per opened (token, layer, KV head, region): true share, est share, region size,
    position, layer; shares summed over the KV head's query heads / gqa."""
    meta, recs = read_trace_v2(path)
    gqa = meta["n_head"] // meta["n_head_kv"]
    agg: dict[tuple[int, int, int, int], list[float]] = {}
    for pos, il, h, cov, opens, *_ in recs:
        for region, count, share, est in opens:
            e = agg.setdefault((pos, il, h // gqa, region), [0.0, 0.0, count])
            e[0] += share / gqa
            e[1] += est / gqa
    k = np.array(list(agg.keys()), dtype=np.int64)
    v = np.array(list(agg.values()))
    n_units = len({(a, b, c) for a, b, c, _ in agg})
    return dict(pos=k[:, 0], layer=k[:, 1], true=v[:, 0], est=v[:, 1], count=v[:, 2], n_units=n_units)


def fit(t) -> np.ndarray:
    """log(true/est) ~ c0 + c1 log(count) + c2 log(pos), weighted by true mass."""
    X = np.stack([np.ones_like(t["count"]), np.log(t["count"]), np.log(t["pos"] + 1.0)], 1)
    y = np.log(np.maximum(t["true"], 1e-12) / np.maximum(t["est"], 1e-12))
    w = np.sqrt(t["true"])
    c, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return c


def corrected(t, c) -> np.ndarray:
    return t["est"] * np.exp(c[0] + c[1] * np.log(t["count"]) + c[2] * np.log(t["pos"] + 1.0))


def calibrate(args) -> None:
    tabs = [(p, page_table(p)) for p in args.traces]
    for p, t in tabs:
        r = t["true"] / np.maximum(t["est"], 1e-12)
        print(f"{p}: {len(r)} region accesses; true/est median x{np.median(r):.2f}")
        for lo, hi in [(1, 4), (4, 8), (8, 16), (16, 64), (64, 1 << 20)]:
            m = (t["count"] >= lo) & (t["count"] < hi)
            if m.any():
                print(f"    region size {lo:>3}-{hi - 1 if hi < 1 << 20 else 'inf':<4}: {m.mean():6.1%} of accesses, "
                      f"true/est median x{np.median(r[m]):.2f}")
        for il in sorted(set(t["layer"].tolist())):
            m = t["layer"] == il
            print(f"    layer {il:>2}: true/est median x{np.median(r[m]):.2f}")
    # fit on the first trace, evaluate on every trace
    c = fit(tabs[0][1])
    print(f"\nfit on {tabs[0][0]}: log(true/est) = {c[0]:.3f} + {c[1]:.3f} log(size) + {c[2]:.3f} log(pos)")
    t0 = tabs[0][1]
    rk = lambda x: np.argsort(np.argsort(x))
    fracs = [0.75, 0.5, 0.25, 0.1]
    print("\nranking: lost mass when only the top fraction of opened regions (by score) is read")
    print(f"  {'trace':<40} {'score':<10} {'Spearman':>8} " + " ".join(f"{f'read {f:.0%}':>10}" for f in fracs))
    for p, t in tabs:
        for name, sc in [("raw est", t["est"]), ("corrected", corrected(t, c))]:
            o = np.argsort(-sc)
            tail = np.concatenate([np.cumsum(t["true"][o][::-1])[::-1], [0.0]]) / t["n_units"]
            cells = [tail[int(f * len(o))] for f in fracs]
            print(f"  {Path(p).name:<40} {name:<10} {np.corrcoef(rk(sc), rk(t['true']))[0, 1]:8.3f} "
                  + " ".join(f"{x:10.4f}" for x in cells))
    print(f"\nthreshold transfer: threshold set on {Path(tabs[0][0]).name} for lost mass {args.target:g}, "
          "applied unchanged to every trace")
    for name, f in [("raw est", lambda t: t["est"]), ("corrected", lambda t: corrected(t, c))]:
        sc0 = f(t0)
        o = np.argsort(sc0)  # ascending: skipping the lowest scores first
        lost = np.cumsum(t0["true"][o]) / t0["n_units"]
        i = int(np.searchsorted(lost, args.target))
        tau = sc0[o][min(i, len(o) - 1)]
        print(f"  {name}: threshold {tau:.3g}")
        for p, t in tabs:
            sc = f(t)
            below = sc < tau
            print(f"    {Path(p).name:<40} reads {1 - below.mean():6.1%} of opened regions, "
                  f"lost mass {t['true'][below].sum() / t['n_units']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("policies")
    a.add_argument("trace")
    a.add_argument("--budgets", default="0.05,0.1,0.2")
    a.add_argument("--alphas", default="0.1,0.5,2")
    a = sub.add_parser("calibrate")
    a.add_argument("traces", nargs="+", help="first trace is used for fitting and picking the threshold")
    a.add_argument("--target", type=float, default=0.002, help="target lost mass when picking the threshold")
    args = ap.parse_args()
    policies(args) if args.cmd == "policies" else calibrate(args)


if __name__ == "__main__":
    main()
