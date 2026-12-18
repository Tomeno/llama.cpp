#!/usr/bin/env python3
"""Analyse LoD open traces (LLAMA_LOD=...,open_trace=FILE): how often each archived page is read exactly.

usage: lod_open_trace.py PROMPT_TRACE [PROMPT_AND_DECODE_TRACE N_DECODED]

A page is LOD_PAGE members of a region in member order (the GPU page split). Its open count is the largest count of
its members. With a second trace of the same prompt plus N decoded tokens, the decode opens are the difference, and
a cold tier chosen from the prompt counts is scored by the cold page reads per decoded token.
"""
import sys
import numpy as np


def load(path):
    f = open(path, "rb")
    magic, ver, n_layer, n_kv, n_ctx, page = np.fromfile(f, np.int32, 6)
    assert magic == 0x4F444F4C and ver == 1, "not an open trace"
    layers = {}
    while True:
        lh = np.fromfile(f, np.int32, 2)
        if lh.size < 2:
            break
        il, n_pos = int(lh[0]), int(lh[1])
        cnt = np.fromfile(f, np.int32, n_ctx * n_kv).reshape(n_ctx, n_kv)
        heads = []
        for h in range(n_kv):
            R = int(np.fromfile(f, np.int32, 1)[0])
            regs = []
            for _ in range(R):
                n = int(np.fromfile(f, np.int32, 1)[0])
                regs.append(np.fromfile(f, np.int32, n))
            heads.append(regs)
        layers[il] = (n_pos, cnt, heads)
    return int(n_kv), int(page), layers


def pages_of(heads, page):
    """(head, member positions) of every page"""
    out = []
    for h, regs in enumerate(heads):
        for m in regs:
            if len(m) <= page:
                out.append((h, m))
            else:
                for i in range(0, len(m), page):
                    out.append((h, m[i:i + page]))
    return out


def main():
    n_kv, page, A = load(sys.argv[1])
    B = load(sys.argv[2])[2] if len(sys.argv) > 3 else None
    n_dec = int(sys.argv[3]) if B else 0

    rows = []  # per page: layer, prompt opens, decode opens, keys, mean position
    for il, (n_pos, cnt, heads) in sorted(A.items()):
        cntd = B[il][1] - cnt if B else None
        for h, m in pages_of(heads, page):
            po = int(cnt[m, h].max())
            do = int(cntd[m, h].max()) if B else 0
            rows.append((il, po, do, len(m), float(m.mean()) / max(1, n_pos)))
    r = np.array(rows, dtype=np.float64)
    layer, po, do, nk, age = r.T
    n_pages, n_keys = len(r), nk.sum()
    print(f"{len(A)} layers, {n_pages} pages, {int(n_keys)} archived keys (x kv heads)")
    print(f"prompt: pages never opened {np.mean(po == 0):.3f} (keys {nk[po == 0].sum() / n_keys:.3f})")

    def conc(x, w):
        o = np.argsort(-x)
        c = np.cumsum(x[o]) / max(1, x.sum())
        kc = np.cumsum(w[o]) / w.sum()
        return " ".join(f"{q:.0%} of opens in {kc[np.searchsorted(c, q)]:.1%} of keys" for q in (0.5, 0.9, 0.99))
    print("prompt concentration:", conc(po, nk))
    if B:
        print(f"decode ({n_dec} tokens): pages never opened {np.mean(do == 0):.3f}, page reads per token {do.sum() / n_dec:.1f}")
        print("decode concentration:", conc(do, nk))
        print("cold tier from prompt opens (coldest first) -> decode reads that hit it:")
        o = np.lexsort((-age, po))  # fewest prompt opens first, newer last among ties
        kc = np.cumsum(nk[o]) / n_keys
        dc = np.cumsum(do[o])
        for frac in (0.25, 0.5, 0.6, 0.7, 0.8, 0.9):
            i = min(len(o) - 1, np.searchsorted(kc, frac))
            hit = dc[i] / n_dec
            print(f"  cold {frac:.0%} of keys: {hit:7.2f} cold page reads per token (all layers and kv heads), "
                  f"{dc[i] / max(1, do.sum()):.2%} of decode reads, prompt opens <= {int(po[o][i])}")
        print("decode reads by age (position / context):")
        for a0 in np.arange(0, 1, 0.2):
            s = (age >= a0) & (age < a0 + 0.2)
            print(f"  {a0:.1f}-{a0 + 0.2:.1f}: keys {nk[s].sum() / n_keys:.2f}, decode reads {do[s].sum() / max(1, do.sum()):.2f}, "
                  f"prompt opens {po[s].sum() / max(1, po.sum()):.2f}")
    print("per layer: share of keys never opened in the prompt" + (" / decode" if B else ""))
    for il in sorted(set(layer.astype(int))):
        s = layer == il
        z = nk[s & (po == 0)].sum() / nk[s].sum()
        zd = nk[s & (do == 0)].sum() / nk[s].sum() if B else None
        print(f"  layer {il:2d}: {z:.2f}" + (f" / {zd:.2f}" if B else ""))


if __name__ == "__main__":
    main()
