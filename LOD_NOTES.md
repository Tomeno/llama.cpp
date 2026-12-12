# Level-of-Detail attention in llama.cpp: notes and handoff

Working notes for the `lod-attention` branch: what Level-of-Detail (LoD)
attention is, what is built, what the CPU experiments found, and the ideas
and plan for the GPU work. Detailed tables are in
[`examples/lod/RESULTS.md`](examples/lod/RESULTS.md); tool usage is in
[`examples/lod/README.md`](examples/lod/README.md).

## 0. Quick start for the next agent

- Branch `lod-attention` of Tomeno/llama.cpp, based on upstream master
  `e43fe3ba` (fork master was fast-forwarded to it). Leave the old branch
  `claude/relaxed-ptolemy-ndq1zj` alone.
- **CI**: the fork runs upstream's GitHub Actions on every push (CANN build,
  Python type-check, full CI on master), and they fail or queue forever. Until
  Actions are disabled in the fork's settings (Settings → Actions → General →
  Disable actions), put `[skip ci]` in commit messages.
- Everything here is a **CPU reference**: correct, slow, and single-sequence.
  No GPU code exists yet.
- Build: `cmake -B build && cmake --build build --target llama-lod-kld llama-lod-dump`.
- Python tools need `torch` (CPU is fine), `numpy`; `lod_eval.py` also needs
  the paper's repo (below).

## 1. The method (short)

Paper: "Level of Detail Attention: Allocating Resolution Instead of Sparsity"
(arXiv 2612.06330), code at github.com/featherless-ai/LoD-paper
(`language-lod/` holds the PyTorch reference engine, Triton/CUDA kernels for
AMD MI325X; `video-lod/` targets NVIDIA SM120).

Per query, attention is computed over a *frontier* that covers the whole
context at varying resolution, with one softmax:

- **Exact**: the sink (position 0) and a local window (512 tokens plus the
  current 256-token chunk).
- **Regions**: older keys are grouped online into semantic regions (16·√T
  regions, at least 256; append-and-merge by directional cosine on
  rms-normalized keys, updated every 256 tokens).
- **Routing**: each query opens its top-8 regions (score
  `β·q·k̄/rms(q) + log n`, regions over 1024 members are never opened) to their
  exact keys; three-tier mode opens the top-2 pages of 16 members instead.
- **Summaries**: every other region contributes one entry with logit
  `q·k̄/√d + log n` and the mean value.
- Dense attention up to 2048 tokens (`exact_decode_limit`); prefill uses
  16384-token blocks, the first exact.

Paper results to remember: training-free retrofit; ProLong perplexity,
LongBench v2 and RULER at 64K on Qwen3.8-27B and K2-Horizon-32B
(perplexity +0.1–0.26%); INT4 page compression cuts the LoD cache 57% (Qwen) /
51% (K2) at 128K; no short-context, long-output, thinking-mode or chat
evaluations. Closely related: Sol-Attn, PSA, VSA (trainable), RetroInfer
(GPU/CPU KV store), NSA (trained sparse attention).

Key theory: by Jensen, a closed summary *underestimates* its region's mass
(gap ≥ 0, growing with the score variance inside the region). Second-order
fix: add `½·scale²·qᵀCov(k)q`.

## 2. What is built (all on `lod-attention`)

| Path | What |
|---|---|
| `src/llama-lod.{h,cpp}` | CPU reference of two-tier LoD as two ggml custom ops per layer (region update, attention). Enabled with the `LLAMA_LOD` env var when a context is created. |
| `src/llama-graph.cpp` | Hooks in `build_attn` (KV cache path) and `build_attn_iswa_impl` (non-SWA layers of iSWA/hybrid models). |
| `src/llama-context.cpp` | Creates the LoD state (geometry from the attention layers, so hybrids work), calls `begin_ubatch`. |
| `examples/lod/lod-dump.cpp` | `llama-lod-dump`: post-RoPE Q/K/V per layer as float32 for offline work. |
| `examples/lod/lod-kld.cpp` | `llama-lod-kld`: dense and LoD contexts in lockstep; KL(dense‖LoD), top-1 agreement, perplexity of both. |
| `examples/lod/lod_eval.py` | Replays dumps through the paper's PyTorch engine (two-tier and three-tier), with summary-correction options. |
| `examples/lod/lod_cache_sim.py` | Paging simulator: mass breakdown, route stability, shared and per-layer-group LRU caches. |
| `examples/lod/lod_tier_sim.py` | Eviction policies (LRU, Belady, mass-aware), idle-reopen analysis, RAM + SSD tier with a read threshold. |
| `examples/lod/lod_policy_sim.py` | LRU-2, layer-schedule-aware eviction, near-miss retention/prefetch, mass-estimate calibration. |
| `examples/lod/RESULTS.md` | All measured numbers. |

`LLAMA_LOD` keys: `chunk_size`, `local_window`, `state_growth`,
`state_min_size`, `route_count`, `max_region_size`, `exact_decode_limit`,
`route_norm_query`, `open_all` (must equal dense), `scale` (shrinks every
length setting, growth by √scale), `summary=mean|iso|diag`, `summary_gamma`,
`summary_soft`, `summary_route`, `stats`, `trace=FILE`, `trace_every`,
`trace_near`. Example: `LLAMA_LOD="1,route_count=16,summary=diag,summary_gamma=0.5,summary_route=1"`.

Reference limitations: CPU only; one sequence, consecutive positions, no KV
edits (state resets when a ubatch starts at position 0); flash attention
required (`-fa on`, non-transposed V); a ubatch must not cross a 256-token
chunk boundary (`-ub 256`); assumes KV cell index == position; F16/F32 KV
cache only (quantized KV not supported yet); decode schedule is used for
every token, including prompt tokens (the paper's block-prefill schedule is
not implemented); two-tier only (no three-tier pages in C++).

Route trace format (v3, written under a mutex, records unordered across
threads): header `int32[8]` = magic "LODT", version, n_layer, n_head,
n_head_kv, chunk_size, local_window, route_count. Per LoD query:
`int32 pos, int32 (layer | head<<16), int32 n_regions, int32 coverage,
int32 n_open, float closed_share, float local_share`, then n_open ×
`{int32 region, int32 count, float true_share, float est_share}`, then
`int32 n_near` and n_near × `{int32 region, int32 count}`.

Validation done: dumps match llama.cpp's attention output (~3e-4);
`open_all=1` matches dense within the noise floor on Llama, Qwen3.5, LFM3
(KL ≈ 5e-4 to 1.1e-3; flash vs non-flash dense noise floor is ≈ 5e-4).

## 3. What the CPU experiments found

Models (Q8_0, wikitext-2 test): Llama-3.2-1B (16 full-attention layers),
Qwen3.5-0.8B (6 full-attention + 18 Gated DeltaNet layers, head size 256,
2 KV heads), LFM3-1.7B (6 full-attention + conv/SWA layers).

1. **Attention sharpness decides how well LoD works.** Llama is diffuse (37%
   of mass on the sink; the 8 best regions hold 5.5% of the mass). Qwen3.5's
   full-attention layers are sharp: half of the remote mass is in 8 regions,
   and routing finds 80% of what an oracle would. Hybrid models' global
   layers are the best fit for LoD.
2. **Qwen3.5 KL** (paper settings): 0.0069 at 8K, 0.0089 at 16K, 0.0130 at 32K;
   perplexity +1.5–2.3%. Grows slowly with context.
3. **Best setting found** (Qwen3.5): `route_count=16, summary=diag,
   summary_gamma=0.5, summary_route=1`: KL 0.0027 at 8K, 0.0037 at 16K, worst
   token 0.26–0.48 (paper: 2.0), perplexity +0.8% at 16K. Equivalent to ~22–24
   plain regions at ~1.65x the paper's exact reads. Opening more regions is the
   strongest lever (32 regions: KL 0.0019). Summary corrections alone help 5–13%
   on Qwen and mostly hurt on Llama (undamped `diag`/`iso` are harmful).
4. **LFM3** has a large KL (0.045) with perplexity *dropping* 6% under LoD; not
   a bug (open_all matches dense). Likely layer 18, which puts 71% of its mass
   on closed summaries. Unverified: keep layer 18 dense and recheck.
5. **Per-token exact reads grow as ~√T** (regions grow as √T, a fixed number is
   opened): Qwen3.5 working set 4.9K / 6.7K / 10.6K tokens per token at
   8K / 16K / 32K (all 6 layers × 2 KV heads); ~880 tokens per KV head per
   layer at 32K, extrapolating to ~5K at 1M.
6. **Paging** (VRAM LRU page cache, "lenient": a miss uses the summary): the
   cache cliff sits around 5–10% of the archive and moves left with context.
   At 32K a 10% cache misses 8.9% of pages and loses 2.4% of the mass.
   Route stability (Jaccard vs previous token) is only ~0.45.
7. **Eviction**: Belady loses about a third less than LRU, but LRU-2,
   layer-schedule-aware and mass-aware eviction do not beat LRU at usable
   sizes. **Prefetching near-misses** (the regions ranked right after the
   routed ones) matches Belady once the cache is ≥ 20% (0.59% vs 0.97% lost),
   at ~4.4x transfers; with small caches it is much worse.
8. **Cold tier**: pages reopened after long idle carry as much mass as recent
   ones, so "cold" must not mean "unimportant": gate SSD reads on predicted
   mass. The summary's estimate ranks well (Spearman ~0.93) but underestimates
   by ~1.1x (1–3 member regions) to ~3.2x (64+). The fitted correction
   `log(true/est) = −1.02 + 0.14·log(size) + 0.21·log(pos)` makes one threshold
   hold across 16K → 32K. With RAM = 25% of the archive and a 0.001 threshold:
   2.8 SSD reads per token, 0.17% of the mass lost (32K).
9. Partitioning the VRAM cache by layer group only helps below the cliff.

Caveats: one 0.8B model, one text type (wikitext), ≤ 32K tokens, decode
schedule only, no retrieval tasks yet.

## 4. Design ideas

### 4.1 Lossless CPU/GPU split (main idea for long context)

A layer's attention can be computed as partial softmaxes (running max, sum,
weighted value accumulator) merged exactly by log-sum-exp. So any partition of
the frontier across devices is exact:

- GPU: sink, local window, all region summaries, routing, hot pages in VRAM.
- RAM pages: either the CPU computes their part in place, or the GPU reads
  them zero-copy from pinned host memory. Choose per layer by load (MoE with
  CPU experts → push more to GPU zero-copy; dense model on GPU → more to CPU).
- Only q and the partial results cross PCIe in the CPU path.

The scheduler decides speed, never quality. Lossy "lenient" mode (miss →
summary) is optional, mainly for latency guarantees and the SSD tier.

Sizing (estimate, model with 10 attention layers, 4 KV heads, head 128, q8
KV): at 1M, ~5K exact tokens per KV head per layer → ~100 MB read per token
(~1.5–2 ms at DDR5 bandwidth); dense would read ~20 GB per token. A MoE with
~3B active params at Q4 streams ~1.7 GB of experts per token, so LoD's reads
add a few percent; VRAM freed by CPU experts can hold summaries + hot cache.

### 4.2 Tiers

| Tier | Holds |
|---|---|
| VRAM, always | sink, local window + current chunk, region summaries (and page summaries for three-tier), routing metadata (~2% of KV at 1M) |
| VRAM, cache | hot exact pages, LRU; prefetch near-misses when the cache is ≥ ~2x the per-token working set |
| Pinned RAM | all exact pages, optionally q5_1/q8_0/INT4 |
| NVMe (XLC, ~1M) | cold pages; read only if the size-corrected estimated mass clears a threshold, promote to RAM on read; io_uring with deep queues |

RAM layout: append-only page lists per (layer, KV head, region), 16 members per
page, like vLLM block tables. Full pages never change, so cached copies stay
valid; only a region's last partial page changes. Tokens leaving the local
window are already on GPU: write them back asynchronously. Note: at ≤ 32K the
average region has 4–8 members, so most "pages" are partial; transfer
batching matters more than page size there.

Latency hiding: temporal (reuse last token's routes; weak here, Jaccard ~0.45),
near-miss prefetch, cross-layer prediction (route layer l+1 early by applying
its query projection to layer l's hidden state, as in InfiniGen; untested).

Prefill: opens far more pages (a 16K query block touches most regions); stream
each layer's archive in layer-ahead with double buffering instead of paging.
Persist KV pages + LoD state to disk to reuse long prompts across sessions.

### 4.3 Extremely long context (512K–1M) on consumer hardware

1. Prefer hybrid models (KV in 1/4–1/8 of layers; their global layers are the
   sharp ones). LoD on attention layers only.
2. Quantized KV pages (and models trained for it, e.g. Nanbeige4.3-3B GGUFs:
   Q4_K_M with q5_1/q5_1 KV, Q6_K with q8_0/q5_1). Possible: centroid-relative
   page coding.
3. CPU/GPU split (4.1) as the baseline, VRAM cache as optimization, NVMe tier
   for XLC.
4. Prefill throughput and prefix persistence are the real bottleneck.
5. The model must be trained for that context (LoD does not extend context).
   Nanbeige 512K native; Qwen3.5 262K native.

### 4.4 Quality improvements

- Summary correction: `diag` with damping, also used for routing (done).
- Cheaper alternatives: per-region spread statistic; learned per-head bias
  `β_h`/`b_h` on summary logits; learned pooling weights; small learned router
  trained on full-attention page masses (ranking loss, avoids differentiating
  top-k). Adapter-style: initialized so untrained = plain LoD, LoD off = base model.
- Diagnostics per layer/head to find where LoD fails, keep worst layers dense
  or give them more regions (per-layer `route_count`).
- Training: distill a LoRA/adapter with LoD active against the dense teacher
  (match per-layer attention outputs, random budget per batch); needs a
  backward pass (FlexAttention block mask for exact pages + dense pass over
  centroids, merged by LSE). Longer term: continued pretraining with LoD.

### 4.5 Other open items

Block-prefill schedule; three-tier pages in C++; quantized KV support;
multiple sequences / continuous batching / prefix caching (region assignment
depends on update order); determinism under batching; QK-norm clustering mode
from the paper (Qwen3.5, LFM3 use QK-norm; the reference uses the plain rule).

## 5. GPU work plan

1. **Port the reference to a backend** (CUDA first): region update (can stay on
   CPU initially, it runs every 256 tokens), routing (one matmul per layer
   against centroids), attention over sink + local + opened regions +
   summaries with an online softmax. Validate against the CPU reference with
   `llama-lod-kld` (`open_all=1` must hit the noise floor; paper settings must
   match the CPU KL numbers in RESULTS.md).
2. **Quality at scale**: Qwen3.5-0.8B and Nanbeige4.3-3B (with its trained
   q5_1 KV) at 64K–128K: KL, RULER subset (needle multikey, variable tracking,
   QA, where the paper saw regressions), passkey retrieval at several depths,
   compare paper settings vs `route_count=16` + diag routing.
3. **Speed**: decode tok/s and prefill throughput vs dense flash attention at
   16K–128K; the paper sees speedups only from ~16K.
4. **CPU/GPU split** (4.1): exact merge by LSE; measure PCIe/DDR traffic per
   token vs the √T estimate; try zero-copy pinned reads.
5. **Paging**: VRAM LRU page cache + near-miss prefetch; measure real hit rates
   against `lod_cache_sim.py` predictions from traces of the same run
   (`trace=` works in the CPU reference; add the same to the GPU path).
6. **1M experiments**: hybrid MoE with CPU experts, quantized pages, NVMe tier
   with the calibrated read gate.
7. Later: backward pass and adapter distillation.

## 6. Experiments not yet run (CPU-feasible too)

- Passkey / needle retrieval at 8–16K, dense vs LoD (most important missing
  test; wikitext KL does not measure retrieval).
- Per-layer ablation (LoD on one attention layer at a time); LFM3 layer 18 dense.
- Other text types (code, long chat / document QA).
- Route traces with `trace_near` at 32K to confirm near-miss prefetch scaling.

## 7. Reproduction

```bash
# KL vs dense (+ route trace)
LOD_KLD_SPEC="1,trace=q.trace,trace_near=16" LOD_KLD_NTOK=16384 ./build/bin/llama-lod-kld \
  -m Qwen3.5-0.8B-Q8_0.gguf -f wikitext-2-raw/wiki.test.raw -c 16384 -b 256 -ub 256 -fa on
python3 examples/lod/lod_cache_sim.py q.trace --token-bytes 1024    # 2*head_dim*bytes per KV-head token
python3 examples/lod/lod_tier_sim.py q.trace
python3 examples/lod/lod_policy_sim.py policies q.trace
python3 examples/lod/lod_policy_sim.py calibrate q16k.trace q32k.trace
# dumps for offline probes (attention layer indices: Qwen3.5 3,7,...,23; LFM3 2,6,...,22)
LOD_DUMP_DIR=dumps/qwen LOD_DUMP_NTOK=16384 LOD_DUMP_LAYERS=3,7,11,15,19,23 \
  ./build/bin/llama-lod-dump -m Qwen3.5-0.8B-Q8_0.gguf -f wikitext-2-raw/wiki.test.raw \
  -c 16384 -b 2048 -ub 512 -fa on
```

Timings on 4 CPU cores: Qwen3.5-0.8B KL run 8K ≈ 4 min, 16K ≈ 10 min,
32K ≈ 26 min; Llama-3.2-1B 8K ≈ 5.5 min.
