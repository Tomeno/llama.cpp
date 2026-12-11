#!/usr/bin/env python3
"""Offline LoD attention error on Q/K/V dumped by llama-lod-dump.

Runs the paper's PyTorch reference engine (featherless-ai/LoD-paper,
language-lod/lod_attention/pytorch_engine.py) on real per-layer tensors and
compares its output with dense causal attention.

Two measurements, matching the paper's two code paths:

  decode   build the LoD cache for the first N-D tokens (as prefill with
           use_cache does), then decode the last D tokens one at a time.
  prefill  evaluate one later prefill block [N-B, N) with LoD on the remote
           prefix, as for every block after the first.

Every length setting of the paper config can be overridden, and --scale
multiplies the context-length settings (local window, chunk size, prefill
block and lookback, exact decode limit, minimum state size) and the growth
factor by sqrt(scale), so a context of scale*N reproduces the paper's
ratios at N. The --check option opens every region, which must reproduce
dense attention.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from lod_common import Dump, dense_causal, rel_error

DEFAULT_LOD_REPO = Path(os.environ.get(
    "LOD_PAPER_DIR", "/home/user/featherless-ai/lod-paper/language-lod"))


def import_engine(repo: Path):
    sys.path.insert(0, str(repo))
    from lod_attention import LODMode, PytorchLODAttention, PytorchLODConfig  # noqa: E402
    return LODMode, PytorchLODAttention, PytorchLODConfig


def make_config(PytorchLODConfig, args) -> object:
    base = PytorchLODConfig()
    s = args.scale
    fields = {
        "chunk_size": max(1, round(base.chunk_size * s)),
        "local_window": max(1, round(base.local_window * s)),
        "prefill_block_size": max(1, round(base.prefill_block_size * s)),
        "prefill_lookback": max(1, round(base.prefill_lookback * s)),
        "state_growth_factor": base.state_growth_factor * math.sqrt(s),
        "state_min_size": max(1, round(base.state_min_size * s)),
        "route_count": base.route_count,
        "max_region_size": base.max_region_size,
        "page_size": base.page_size,
        "exact_decode_limit": max(0, round(base.exact_decode_limit * s)),
    }
    for name in list(fields):
        value = getattr(args, name)
        if value is not None:
            fields[name] = value
    if args.check:
        fields["route_count"] = 1 << 30
        fields["max_region_size"] = 1 << 30
    return PytorchLODConfig(**fields)


def make_engine(PytorchLODAttention, config, mode: str, summary: str,
                gamma: float = 1.0, soft: float = 0.0):
    """The paper engine, optionally with a second-order summary-mass correction.

    The paper's closed-region logit s(q, mean k) + log n is a Jensen lower bound
    on log sum_i exp(s(q, k_i)). If the scores in a region are roughly Gaussian,
    log E[exp(x)] = E[x] + Var(x)/2 with Var(x) = scale^2 q^T Cov(k) q, using the
    full covariance ("full") or its diagonal ("diag") of the region's keys.
    The term v = Var(x)/2 is applied as gamma * v, or as gamma * v / (1 + v/soft)
    when soft > 0, because it overshoots the true gap for high-variance regions."""
    if summary == "mean":
        return PytorchLODAttention(config, mode=mode)

    class Corrected(PytorchLODAttention):
        def _lod_attention(self, query, local_key, local_value, cache, **kw):
            cov = cache.coverage
            key = cache.archive_key[..., :cov, :].float()       # [B, KV, cov, D]
            owner = cache.owner                                  # [B, KV, cov]
            regions = cache.state.size
            b, kv, _, dim = key.shape
            count = cache.state.count.float().clamp_min(1)      # [B, KV, R]
            mean = cache.state.mean_key.float()                  # [B, KV, R, D]
            if summary == "diag":
                sq = torch.zeros(b, kv, regions, dim).scatter_add_(
                    2, owner.unsqueeze(-1).expand(-1, -1, -1, dim), key * key)
                self._lod_var = (sq / count.unsqueeze(-1) - mean * mean).clamp_min(0)
            else:
                outer = (key.unsqueeze(-1) * key.unsqueeze(-2)).flatten(-2)
                sq = torch.zeros(b, kv, regions, dim * dim).scatter_add_(
                    2, owner.unsqueeze(-1).expand(-1, -1, -1, dim * dim), outer)
                second = (sq / count.unsqueeze(-1)).view(b, kv, regions, dim, dim)
                self._lod_var = second - mean.unsqueeze(-1) * mean.unsqueeze(-2)
            return super()._lod_attention(query, local_key, local_value, cache, **kw)

        def _routes(self, query, state, *, scale):
            coarse, value, routes = super()._routes(query, state, scale=scale)
            groups = query.size(1) // state.count.size(1)
            var = self._lod_var.repeat_interleave(groups, dim=1).float()
            qf = query.float()
            if summary == "diag":
                spread = torch.einsum("bhqd,bhrd->bhqr", qf * qf, var)
            else:
                spread = torch.einsum("bhqd,bhrde,bhqe->bhqr", qf, var, qf)
            half = 0.5 * scale * scale * spread.clamp_min(0)
            if self._lod_soft > 0:
                half = half / (1 + half / self._lod_soft)
            return coarse + self._lod_gamma * half, value, routes

    engine = Corrected(config, mode=mode)
    engine._lod_gamma, engine._lod_soft = gamma, soft
    return engine


def summarize(err: torch.Tensor) -> dict:
    flat = err.flatten().float()
    return {
        "mean": float(flat.mean()),
        "p50": float(flat.quantile(0.5)),
        "p99": float(flat.quantile(0.99)),
        "max": float(flat.max()),
    }


def eval_decode(engine, q, k, v, n_decode: int) -> torch.Tensor:
    n = q.size(2)
    p = n - n_decode
    valid_starts = torch.zeros(1, dtype=torch.long)
    cache = engine._new_cache(k[:, :, :p], v[:, :, :p], valid_starts, p)
    cache = engine._compress_to(cache, engine._decode_target(p), context_length=p)
    outs = []
    for t in range(p, n):
        out, cache = engine._decode_one(
            q[:, :, t:t + 1], k[:, :, t:t + 1], v[:, :, t:t + 1], cache,
            scale=1.0 / math.sqrt(q.size(-1)))
        outs.append(out)
    lod = torch.cat(outs, dim=2)
    ref = dense_causal(q, k, v, rows=slice(p, n))
    return rel_error(lod, ref), cache


def eval_prefill(engine, q, k, v, block: int, q_chunk: int) -> torch.Tensor:
    cfg = engine.config
    n = q.size(2)
    begin = max(1, n - block)
    local_begin = max(0, begin - cfg.prefill_lookback)
    valid_starts = torch.zeros(1, dtype=torch.long)
    cache = engine._new_cache(k, v, valid_starts, n)
    cache = engine._compress_to(
        cache, engine._archive_target(local_begin), context_length=begin)
    outs = []
    for c0 in range(begin, n, q_chunk):
        c1 = min(n, c0 + q_chunk)
        res = engine._lod_attention(
            q[:, :, c0:c1], k[:, :, local_begin:c1], v[:, :, local_begin:c1], cache,
            scale=1.0 / math.sqrt(q.size(-1)), query_offset=c0 - local_begin,
            full_regions=True)
        outs.append(res.output)
    lod = torch.cat(outs, dim=2)
    ref = dense_causal(q, k, v, rows=slice(begin, n))
    return rel_error(lod, ref), cache


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", help="directory written by llama-lod-dump")
    ap.add_argument("--layers", help="comma-separated layers (default: all dumped)")
    ap.add_argument("--tokens", type=int, help="use only the first N tokens")
    ap.add_argument("--path", choices=["decode", "prefill", "both"], default="decode")
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--prefill-block", type=int, default=1024,
                    help="size of the evaluated prefill block")
    ap.add_argument("--q-chunk", type=int, default=128)
    ap.add_argument("--mode", default="two-tier", choices=["two-tier", "three-tier-bf16"])
    ap.add_argument("--summary", default="mean", choices=["mean", "diag", "full"],
                    help="closed-region mass estimate: the paper's mean-key logit, "
                         "or with a second-order (diagonal or full covariance) correction")
    ap.add_argument("--summary-gamma", type=float, default=1.0)
    ap.add_argument("--summary-soft", type=float, default=0.0,
                    help="saturate the correction v as v/(1+v/soft) (0: off)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply context-length settings (see module docs)")
    for name, typ in [("chunk_size", int), ("local_window", int),
                      ("prefill_block_size", int), ("prefill_lookback", int),
                      ("state_growth_factor", float), ("state_min_size", int),
                      ("route_count", int), ("max_region_size", int),
                      ("page_size", int), ("exact_decode_limit", int)]:
        ap.add_argument("--" + name.replace("_", "-"), type=typ, dest=name)
    ap.add_argument("--check", action="store_true",
                    help="open every region: the result must match dense attention")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", help="write results to this file")
    ap.add_argument("--lod-repo", type=Path, default=DEFAULT_LOD_REPO)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    LODMode, PytorchLODAttention, PytorchLODConfig = import_engine(args.lod_repo)
    config = make_config(PytorchLODConfig, args)
    engine = make_engine(PytorchLODAttention, config, args.mode, args.summary,
                         args.summary_gamma, args.summary_soft)
    dump = Dump(args.dump)
    layers = ([int(x) for x in args.layers.split(",")] if args.layers else dump.layers())

    print(f"# {dump.dir}: {dump.n_tokens} tokens, mode={args.mode}, "
          f"summary={args.summary}, scale={args.scale}")
    print("# config:", json.dumps(dataclasses.asdict(config)))
    results = {"config": dataclasses.asdict(config), "mode": args.mode,
               "summary": args.summary, "layers": {}}
    paths = ["decode", "prefill"] if args.path == "both" else [args.path]
    print(f"{'layer':>5} {'path':>7} {'regions':>7} {'mean':>9} {'p50':>9} {'p99':>9} {'max':>9} {'sec':>6}")
    totals: dict[str, list[torch.Tensor]] = {p: [] for p in paths}
    for il in layers:
        q, k, v = dump.qkv(il)
        if args.tokens:
            q, k, v = (t[:, :, :args.tokens].contiguous() for t in (q, k, v))
        results["layers"][il] = {}
        for path in paths:
            t0 = time.time()
            if path == "decode":
                err, cache = eval_decode(engine, q, k, v, args.decode_tokens)
            else:
                err, cache = eval_prefill(engine, q, k, v, args.prefill_block, args.q_chunk)
            stats = summarize(err)
            stats["regions"] = int(cache.state.size)
            results["layers"][il][path] = stats
            totals[path].append(err.flatten())
            print(f"{il:>5} {path:>7} {stats['regions']:>7} {stats['mean']:>9.2e} "
                  f"{stats['p50']:>9.2e} {stats['p99']:>9.2e} {stats['max']:>9.2e} "
                  f"{time.time() - t0:>6.1f}", flush=True)
    for path, errs in totals.items():
        s = summarize(torch.cat(errs))
        results[f"all_{path}"] = s
        print(f"{'all':>5} {path:>7} {'':>7} {s['mean']:>9.2e} {s['p50']:>9.2e} "
              f"{s['p99']:>9.2e} {s['max']:>9.2e}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
