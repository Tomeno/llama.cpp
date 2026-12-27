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
| `LOD_DUMP_Q_LAST` | write Q only for the last N positions (`meta.json`: `q_first`; needs `-ub` equal to `-b`) |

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

## 3. LoD inside llama.cpp (GPU and CPU reference)

`src/llama-lod.{h,cpp}` implements the two-tier LoD frontier with the decode
schedule of the paper's reference engine (also for prompt tokens). It is
enabled per context with the `LLAMA_LOD` environment variable:

```bash
LLAMA_LOD=1                                  # defaults: route_count=64, pages=128, summary=diag, summary_gamma=0.75,
                                             # route_err=1, group_union=1, tile_union=1, prefill_route=16, prefill_pages=3,
                                             # dense_first=-1 (auto: first n_attn/12 attention layers dense)
LLAMA_LOD="scale=0.125"                      # scaled-down settings
LLAMA_LOD="local_window=1024,route_count=16" # any override
LLAMA_LOD="open_all=1"                       # open every region: equals dense attention
LLAMA_LOD="route_count=8,pages=0,summary=mean,group_union=0,tile_union=0,route_err=0,prefill_route=0,prefill_pages=0"  # paper settings
```

There are two implementations:

- **GPU** (`impl=gpu`, the default when the KV cache is offloaded). Between
  ubatches, the host fetches the newly archived K/V rows from the cache,
  updates the regions (parallel over layers and KV heads) and uploads the region
  means (F16), key variances, member lists (CSR) and a few scalars to persistent
  tensors. In the graph, `mul_mat` scores every region mean, and the CUDA internal
  op `ggml_internal_lod_attn` (`ggml/src/ggml-cuda/lod-attn.cu`) runs three
  kernels: route (coarse scores, top-K), exact (the sink, local window and
  opened members, split over several blocks per query in decode) and combine.
  Prompt ubatches (16+ tokens, Ampere or newer) replace the exact kernel by a
  tile kernel (sink + local window for 64 queries of a head, `mma.sync`) and a
  members kernel (one warp per query). A second `mul_mat` then adds the closed
  summaries' mean values. The region assignment of new keys is scored on the
  GPU (`LLAMA_LOD_CPU_ASSIGN=1`: on the host). KV cache types: F16, F32, Q8_0,
  Q5_1; head sizes 64, 128, 256 (K and V equal). CUDA only.
- **CPU reference** (`impl=cpu`, or when the KV cache is on the host): two ggml
  custom ops per layer. It is slow, but it supports `trace=` and `summary=iso`.

Keys: `chunk_size`, `local_window`, `state_growth`, `state_min_size`,
`route_count`, `max_region_size`, `exact_decode_limit`, `route_norm_query`,
`open_all`, `stats` and `scale` (as in `lod_eval.py`), and the summary
correction: `summary=mean|iso|diag` adds the second-order term
`v = scale^2 q^T Cov(k) q / 2` to each closed region's logit, with the key
covariance approximated by its diagonal (`diag`, one vector per region) or its
trace (`iso`, one number per region), damped by `summary_gamma` and
`summary_soft` as in `lod_eval.py`; `summary_route=1` also routes by the
corrected mass. Further keys:

| Key | Meaning |
|---|---|
| `impl=auto\|cpu\|gpu` | implementation (auto: gpu if the LoD layers' KV cache is on a GPU) |
| `layers=a-b:c-d` | LoD only on these layers, dense attention elsewhere |
| `dense_first=N` | the first N attention layers keep dense attention; -1 (default): n_attn/12, so 3 on Nanbeige (44), 0 on Qwen3.5-0.8B (6); with `kv=host` their KV cache stays in VRAM |
| `dense_f16=0/1` | 1: the dense attention layers keep an f16 cache when the cache type is quantized (GPU flash attention decode reads a quantized cache once per query head) |
| `summary_file=path` | per (layer, kv head, dim) weights of the key variance in the closed summaries, written by `lod_adapt.py --out-bin` |
| `summary_pages=0/1` | 1: the summary_file weights also apply to the page summaries |
| `rc_layers=a-b/N:c-d/M` | per-layer `route_count` (gpu) |
| `pr_layers=a-b/N:c-d/M` | per-layer `prefill_route` (gpu) |
| `archive=gpu\|host` | host: decode reads opened members from a pinned host copy of the archive, zero-copy over PCIe (a prototype of the CPU/GPU split; the KV cache in VRAM is still complete) |
| `kv=gpu\|host` | host: the KV cache of the LoD layers lives in pinned host memory; a VRAM ring holds the last 4096 positions; decode reads older positions zero-copy, prompt ubatches get the cache copied by the scheduler |
| `cache=MiB`, `cache_every=N` | gpu, `kv=host` + `group_union=1`: a VRAM cache of the members of the most often opened regions (with `pages`: of the most often opened pages) (decayed open counts per layer and KV head); refreshed from the host cache after 16, 32, ... decoded tokens, then every `cache_every` (256); decode reads cached members from VRAM, the rest zero-copy |
| `prefill=lod\|dense` | dense: ubatches of 16+ tokens use dense attention (exact prompt, LoD decode); the regions are still built |
| `tile=0` | prompt ubatches use the per-query exact kernel (gpu) |
| `route_gamma=g` | gamma of the summary correction used for routing (default: `summary_gamma`); e.g. `summary_gamma=1.0,route_gamma=0.5` |
| `route_err=1` | rank regions by the expected summary error, `coarse logit + log(correction + 0.5)`, instead of the routing score; needs `summary=diag` |
| `group_union=1` | gpu: every query head of a KV group attends the union of the regions routed by the group's heads (needs `n_head/n_head_kv * route_count <= 512`); on Ampere+ with head size <= 128 the decode kernel uses tensor cores (`LOD_NO_GMMA=1` in the environment selects the scalar kernel) |
| `table_q8=1` | gpu: the mean key and key variance tables in Q8_0 instead of F16 (half the bytes of the region scores; Nanbeige 32K decode +2%, median KL +4%) |
| `tile_union=1` | gpu prompt: every query of a tile (16 or 32 consecutive queries) attends exactly the union of the tile's opened regions; same cost as without it, lower KL (0.8B 16K: 0.00122 vs 0.00191) |
| `pages=B` | gpu decode, `group_union=1`, no rebalance: three tiers. A region with more than 16 members is split into pages of 16 with their own mean key, key variance and mean value; every query head opens its best B candidates (pages of the group's routed regions, or whole regions without pages), the group reads their union as exact keys, every closed candidate is one summary. B <= 1024 / (query heads per KV head). With `cache=MiB` the VRAM cache holds pages. Nanbeige 16K KL: rc64 + `pages=128` 0.186 vs rc16 0.266 (32K decode 36.5 vs 40.1 t/s) |
| `prefill_route=N` | gpu prompt: route count of ubatches of >= 16 tokens (0: `route_count`); with `tile_union=1`, 8 gives about the KL of 16 without it |
| `rebalance=N` | gpu: N k-means passes over all archived keys (same region count) once the coverage reaches `rebalance_min` (8192) and grew by `rebalance_grow` (0.25) since the last rebalance |
| `stats=1` | at exit: regions per head, and (gpu) host time of the region updates |
| `trace=FILE` | route trace (cpu only), see section 5 |

`lod_replay.py` replays the region construction of `llama-lod` on a dump (best with `LOD_DUMP_Q_LAST`) on the
GPU with PyTorch, and reports per layer the attention output error and the heavy-key recall of the last dumped
queries, optionally the attention on a needle (`--needle TEXT --vocab tokens.json`). It also tries region rules
(`--split-size`, `--resist`, `--rebalance`, `--route-bound`) and closed-region oracles (`--oracle mass|value|both`).

Limitations: one sequence per context with consecutive positions, no KV cache
edits (the state resets when a ubatch starts at position 0), flash attention
required (`-fa on`). On the CPU path a ubatch must not cross a chunk boundary
(use `-ub` equal to the chunk size, 256 by default); on the GPU path a ubatch
uses the coverage of its first token, so larger ubatches see a wider exact
window (lower KL). A KV cache rotation (quantized KV) is
fine: q and k share it. The GPU path supports `route_count` up to 128.
With more than 8 query heads per KV head the GPU path turns `group_union`, `tile_union` and `pages` off.
Models with a sparse attention indexer (Qwen4 QSA, NemoChonk) keep their own attention, LoD does not apply to them.
To keep their K/V in host memory set `LLAMA_KV_SPARSE_HOST=1` (one sequence, `-np 1`); measured setups for 512K are at the end of [RESULTS.md](RESULTS.md).

GPU prompt ubatches (>= 16 tokens, Ampere+) with `group_union=1` (or one query head per KV head) and `route_count` <= 32
use a fused path: no score tensors, the op routes from the region tables and adds the closed summaries itself, and
the opened members of a query tile run on tensor cores. Environment switches for A/B tests: `LOD_NO_PSUM=1` (score
tensors and matrix products as before), `LOD_NO_MTILE=1` (warp-per-query members kernel), `LOD_MQ=16` (16 instead of
32 queries per tile, head size <= 128), `LOD_MSYNC=1` (no asynchronous copy of the K/V rows).

## 3b. Retrieval tests: `llama-lod-gen`, `lod_tasks.py`

`lod_tasks.py` writes passkey, multi-key needle (RULER niah_multikey style) and
variable-tracking prompts over natural haystacks (random offsets into a text
file, e.g. wikitext-2 train), as JSONL with the expected answer. Use
`--chat chatml-nothink` for ChatML models (the answer prefix goes into the
assistant turn after an empty think block). `llama-lod-gen` loads the model once,
runs every prompt with greedy decoding under each setting of `LOD_GEN_SPECS`
(`0` = dense), and writes one JSONL record per (setting, prompt) with the
output, correctness and the answer's first-token log-probability.

```bash
python3 examples/lod/lod_tasks.py --text wikitext-2-raw/wiki.train.raw \
  --lengths 16384,32768,65536 --tasks passkey,multikey --n 10 --out tasks.jsonl
LOD_GEN_TASKS=tasks.jsonl LOD_GEN_SPECS="0;1" LOD_GEN_OUT=out.jsonl ./build/bin/llama-lod-gen \
  -m model.gguf -c 70000 -b 2048 -ub 256 -fa on -ngl 99
```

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
