# Level-of-Detail attention experiments

Tools for evaluating [Level of Detail (LoD) Attention](https://arxiv.org/abs/2612.06330)
on models run by llama.cpp, before LoD itself is implemented in ggml.

The workflow is offline: run a long prompt through a model once, save every
layer's post-RoPE Q, K and V, then replay attention on those tensors with the
paper's PyTorch reference engine and compare it against dense attention.

## 1. Dump Q/K/V

```bash
cmake --build build --target llama-lod-dump
LOD_DUMP_DIR=dumps/wt16k LOD_DUMP_NTOK=16384 \
  ./build/bin/llama-lod-dump -m Llama-3.2-1B-Instruct-Q8_0.gguf \
  -f wikitext-2-raw/wiki.test.raw -c 16384 -b 2048 -ub 512 -fa on
```

Environment variables:

| Variable | Meaning |
|---|---|
| `LOD_DUMP_DIR` | output directory (default `lod-dump`) |
| `LOD_DUMP_NTOK` | truncate the tokenized prompt to this many tokens |
| `LOD_DUMP_LAYERS` | comma-separated layers to dump (default: all) |
| `LOD_DUMP_OUT` | also dump llama.cpp's attention output, to validate the replay |

Files: `meta.json`, `tokens.i32`, and `{q,k,v,o}_<layer>.f32` as row-major
float32 `[n_tokens, n_heads, head_dim]`. A 16K-token dump of Llama-3.2-1B is
about 3.2 GB.

## 2. Replay attention with LoD

`lod_eval.py` needs `torch` and a checkout of
[featherless-ai/LoD-paper](https://github.com/featherless-ai/LoD-paper)
(`--lod-repo`, or the `LOD_PAPER_DIR` environment variable, pointing at its
`language-lod` directory).

```bash
python3 examples/lod/lod_eval.py dumps/wt16k --path both            # paper settings
python3 examples/lod/lod_eval.py dumps/wt16k --check                # must match dense
python3 examples/lod/lod_eval.py dumps/wt1k --scale 0.0625          # scaled-down toy
```

It reports the per-row relative L2 error of LoD against dense attention for
each layer:

* `decode`: builds the LoD cache for the first `N - D` tokens, as prefill does,
  then decodes the last `D` tokens (`--decode-tokens`) one at a time.
* `prefill`: evaluates one later prefill block of `--prefill-block` queries
  with LoD over the remote prefix.

Every setting of the paper's `PytorchLODConfig` can be overridden
(`--local-window`, `--chunk-size`, `--prefill-block-size`, `--prefill-lookback`,
`--state-growth-factor`, `--state-min-size`, `--route-count`,
`--max-region-size`, `--page-size`, `--exact-decode-limit`), and `--mode`
selects `two-tier` or `three-tier-bf16`.

`--scale s` multiplies every context-length setting by `s` and the region
growth factor by `sqrt(s)`. A context of `s * N` tokens then has the same
ratios as the paper's defaults at `N`: the same share of exact local tokens,
the same number of keys per region and the same number of routed regions.
The model's own attention locality does not scale with it, so the scaled-down
settings overstate the error; use them to compare variants, not to predict
quality at full scale.

`--check` opens every region, which must reproduce dense attention up to
rounding.

### Closed-region mass estimate

The paper scores a closed region with `s(q, mean k) + log n`, a Jensen lower
bound on its true log-mass `log sum_i exp(s(q, k_i))`. `--summary diag|full`
adds the second-order term `v = Var(s)/2 = scale^2 q^T Cov(k) q / 2` from the
diagonal or full key covariance of each region. The term overshoots the true
gap for high-variance regions, so it can be damped: `--summary-gamma g` uses
`g * v`, and `--summary-soft c` uses `v / (1 + v/c)`.

## 3. LoD inside llama.cpp (CPU reference)

`src/llama-lod.{h,cpp}` implements the two-tier LoD frontier with the decode
schedule of the paper's reference engine, as two ggml custom ops per layer
(one updates the regions, one computes attention). It is enabled per context
with the `LLAMA_LOD` environment variable:

```bash
LLAMA_LOD=1                                  # paper settings
LLAMA_LOD="scale=0.125"                      # scaled-down settings
LLAMA_LOD="local_window=1024,route_count=16" # any override
LLAMA_LOD="open_all=1"                       # open every region: equals dense attention
```

Keys: `chunk_size`, `local_window`, `state_growth`, `state_min_size`,
`route_count`, `max_region_size`, `exact_decode_limit`, `route_norm_query`,
`open_all`, `stats` and `scale` (as in `lod_eval.py`), and the summary
correction: `summary=mean|iso|diag` adds the second-order term
`v = scale^2 q^T Cov(k) q / 2` to each closed region's logit, with the key
covariance approximated by its diagonal (`diag`, one vector per region) or its
trace (`iso`, one number per region), damped by `summary_gamma` and
`summary_soft` as in `lod_eval.py`; `summary_route=1` also routes by the
corrected mass.

Limitations: CPU only, one sequence per context with consecutive positions,
no KV cache edits, flash attention required (`-fa on`), and a ubatch must not
cross a chunk boundary (use `-ub` equal to the chunk size, 256 by default).

## 4. End-to-end comparison: KL divergence

`llama-lod-kld` loads a model once and runs a dense and a LoD context over
the same tokens in lockstep. For each scored position it reports
`KL(dense || LoD)` of the next-token distributions, top-1 agreement and the
perplexity of both.

```bash
LOD_KLD_SPEC=1 LOD_KLD_NTOK=16384 ./build/bin/llama-lod-kld \
  -m Llama-3.2-1B-Instruct-Q8_0.gguf -f wikitext-2-raw/wiki.test.raw \
  -c 16384 -b 256 -ub 256 -fa on
```

| Variable | Meaning |
|---|---|
| `LOD_KLD_SPEC` | LoD settings (`LLAMA_LOD` syntax; `0` runs two dense contexts) |
| `LOD_KLD_NTOK` | tokens to evaluate |
| `LOD_KLD_START` | first scored position (default: where LoD starts, `exact_decode_limit`) |
| `LOD_KLD_EVERY` | print running results every this many tokens |
| `LOD_KLD_DENSE_NOFA` | run the dense context without flash attention |

`LOD_KLD_SPEC=0 LOD_KLD_DENSE_NOFA=1` measures the numeric noise between
llama.cpp's two dense attention paths, a floor for any LoD comparison: for
Llama-3.2-1B Q8_0 it is a mean KL of about 5e-4, the same as between
`LLAMA_LOD=open_all=1` and dense attention.

## 5. Route traces and paging simulation

Add `trace=FILE` to the LoD settings to log, for every LoD query (or every
`trace_every`-th position), the regions it opened with their member counts and
the share of the query's attention mass on each, on the closed summaries and on
the sink + local window. With `llama-lod-kld` the trace comes for free with a KL
run:

```bash
LOD_KLD_SPEC="1,trace=llama.trace" LOD_KLD_NTOK=8192 ./build/bin/llama-lod-kld \
  -m Llama-3.2-1B-Instruct-Q8_0.gguf -f wikitext-2-raw/wiki.test.raw \
  -c 8192 -b 256 -ub 256 -fa on
python3 examples/lod/lod_cache_sim.py llama.trace --token-bytes 256
```

`lod_cache_sim.py` models a VRAM/RAM split: the sink, local window and region
summaries always stay in VRAM; exact archived K/V lives in RAM in append-only
pages of 16 members of a region, and an LRU cache of pages (budget in tokens,
shared by all layers and KV heads) holds the hot ones in VRAM. It reports:

- where the attention mass goes (opened regions, the best single region,
  summaries, sink + local window), per layer
- route stability: Jaccard similarity of a KV head's opened regions between
  consecutive tokens (what a "reuse the previous token's routes" prefetcher
  can hope for)
- for a range of cache budgets: page miss rate, tokens fetched per decoded
  token (and MB with `--token-bytes`, the K+V bytes of one token for one KV
  head: `2 * head_dim * bytes_per_element`), and the attention mass a
  "lenient" cache would replace by summaries (a miss uses the region's summary
  for that token and fetches the page for the next one)

The trace format is documented next to the writer in `src/llama-lod.cpp`.
