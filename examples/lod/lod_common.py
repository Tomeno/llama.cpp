"""Shared helpers for the offline LoD experiments: loading lod-dump output and
dense reference attention."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


class Dump:
    """Post-RoPE Q/K/V written by llama-lod-dump."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.n_tokens = int(self.meta["n_tokens"])
        self.n_head = int(self.meta["n_head"])
        self.n_head_kv = int(self.meta["n_head_kv"])
        self.head_dim = int(self.meta["head_dim"])

    def layers(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in self.dir.glob("q_*.f32"))

    def _load(self, kind: str, layer: int, heads: int) -> torch.Tensor:
        path = self.dir / f"{kind}_{layer}.f32"
        data = np.fromfile(path, dtype=np.float32)
        expected = self.n_tokens * heads * self.head_dim
        if data.size != expected:
            raise ValueError(f"{path}: {data.size} floats, expected {expected}")
        # [tokens, heads, dim] -> [1, heads, tokens, dim]
        t = torch.from_numpy(data).view(self.n_tokens, heads, self.head_dim)
        return t.permute(1, 0, 2).unsqueeze(0).contiguous()

    def qkv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._load("q", layer, self.n_head),
            self._load("k", layer, self.n_head_kv),
            self._load("v", layer, self.n_head_kv),
        )

    def attn_out(self, layer: int) -> torch.Tensor | None:
        """Attention output dumped from llama.cpp, [1, heads, tokens, dim]."""
        if not (self.dir / f"o_{layer}.f32").exists():
            return None
        return self._load("o", layer, self.n_head)


def dense_causal(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    rows: slice | None = None,
    block: int = 1024,
) -> torch.Tensor:
    """Exact causal softmax attention with GQA, computed in query blocks.

    rows selects the query positions to evaluate (default: all)."""
    groups = query.size(1) // key.size(1)
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    scale = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
    n = query.size(2)
    start, stop = (0, n) if rows is None else (rows.start or 0, rows.stop or n)
    out = []
    for b0 in range(start, stop, block):
        b1 = min(b0 + block, stop)
        s = torch.matmul(query[:, :, b0:b1], key[:, :, :b1].transpose(-1, -2)) * scale
        qpos = torch.arange(b0, b1).view(-1, 1)
        kpos = torch.arange(b1).view(1, -1)
        s = s.masked_fill(kpos > qpos, -torch.inf)
        out.append(torch.matmul(torch.softmax(s, dim=-1), value[:, :, :b1]))
    return torch.cat(out, dim=2)


def rel_error(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row relative L2 error ||a-b|| / ||b||, shape a.shape[:-1]."""
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
