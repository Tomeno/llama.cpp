# LoD CPU experiments: results so far

Everything below comes from the CPU reference in this directory (4 cores, no GPU),
on wikitext-2 test text, with Q8_0 models and an F16 KV cache. KL is the mean
KL(dense ‖ LoD) of next-token distributions over the positions after the first
2048 tokens (LoD is exact before that). The noise floor (llama.cpp flash vs
non-flash dense attention) is about 5e-4.

## Models

| Model | Attention layers | Heads / KV heads, head size | Notes |
|---|---|---|---|
| Llama-3.2-1B-Instruct | 16 of 16 | 32 / 8, 64 | diffuse attention: 37% of mass on the sink |
| Qwen3.5-0.8B | 6 of 24 (rest Gated DeltaNet) | 8 / 2, 256 | QK-norm, M-RoPE, output gate |
| LFM3-1.7B | 6 of 24 (rest conv / SWA) | 16 / 4, 128 | QK-norm |

## Diffuseness probe (16K dumps, 4 query positions, attention layers averaged)

| | Llama-3.2-1B | Qwen3.5-0.8B | LFM3-1.7B |
|---|---|---|---|
| sink / local window / remote mass | 37% / 35% / 28% | 1% / 40% / 58% | 2% / 28% / 70% |
| remote mass in the 8 best regions (oracle) | 20% | 50% | 31% |
| remote mass in LoD's 8 routed regions | 16% | 40% | 24% |
| closed-summary mass underestimate (true / est) | 3.3x | 5.2x | 2.7x |

## End-to-end KL, paper settings

| Model | 8K | 16K | 32K |
|---|---|---|---|
| Llama-3.2-1B | 0.0158 (ppl 15.16 -> 15.34) | 0.0255 | |
| Qwen3.5-0.8B | 0.0069 (ppl 19.35 -> 19.63) | 0.0089 (ppl 12.31 -> 12.50) | 0.0130 (ppl 13.52 -> 13.84) |
| LFM3-1.7B | 0.0448 (ppl 18.79 -> 17.67) | | |

LFM3 with every region opened matches dense (KL 0.0011, ppl 18.78), so its large
KL is LoD's approximation, most likely layer 18, which puts 71% of its mass on
closed summaries.

## Settings sweep (Qwen3.5-0.8B)

| Setting | KL 8K | worst token | KL 16K | worst token |
|---|---|---|---|---|
| paper (route_count 8) | 0.0069 | 2.01 | 0.0089 | 2.01 |
| route_count 4 | 0.0127 | 2.80 | | |
| route_count 12 | 0.0053 | 1.96 | | |
| route_count 16 | 0.0040 | 1.50 | 0.0045 | 1.50 |
| route_count 32 | 0.0019 | 0.40 | | |
| summary=diag, gamma 0.5 | 0.0066 | 2.51 | | |
| summary=diag, soft 6 | 0.0065 | 2.62 | | |
| diag gamma 0.5 + summary_route | 0.0060 | 1.89 | | |
| diag soft 6 + summary_route | 0.0052 | 2.03 | | |
| **route_count 16 + diag gamma 0.5 + summary_route** | **0.0027** | **0.26** | **0.0037** | **0.48** |

On Llama-3.2-1B (8K) the corrections mostly hurt: iso 0.052, iso soft 6 0.022,
diag 0.156, diag soft 6 0.017, diag gamma 0.5 0.0147 (paper 0.0158).

## Paging simulation (Qwen3.5-0.8B, `lod_cache_sim.py` / `lod_tier_sim.py`)

Working set per token (exact K/V tokens read with an empty cache, all 6 layers
x 2 KV heads): 4.9K at 8K, 6.7K at 16K, 10.6K at 32K; it grows as ~sqrt(T),
because regions grow as sqrt(T) and a fixed number of them is opened.
route_count 16 + corrected routing: 11.1K at 16K (1.65x the paper setting).

Route stability (Jaccard of a KV head's opened regions vs the previous token):
0.42 (8K), 0.45 (16K, 32K), 0.50 with route_count 16.

VRAM page cache, LRU, mass falling back to summaries in "lenient" mode (miss rate):

| Cache (% of archive) | 8K | 16K | 32K | 16K, rc16 + diag route |
|---|---|---|---|---|
| 5% | 0.150 (76%) | 0.077 (37%) | 0.060 (28%) | 0.226 (81%) |
| 10% | 0.035 (20%) | 0.023 (11%) | 0.024 (8.9%) | 0.033 (18%) |
| 20% | 0.014 (6.6%) | 0.010 (3.4%) | 0.010 (2.7%) | 0.010 (4.6%) |

- Belady (offline optimum) loses about a third less than LRU (10% cache, 32K:
  0.015 vs 0.024); mass-aware eviction (decayed mass) is no better than LRU.
- Partitioning the cache by layer group helps only below the cliff (<= 5%).
- Pages reopened after long idle periods carry as much mass per access as
  recently used ones: a cold tier must gate on predicted mass, not on age.
- The summary's mass estimate ranks opened pages well (Spearman 0.93-0.95) but
  underestimates by a factor that grows with context (median 1.8x at 1K, 2.7x at
  16K, 3.0x at 32K).
- Cold tier, RAM = LRU of 25% of the archive, the rest on SSD, read only if the
  estimated share >= 0.001: 2.8 SSD reads per token (vs 9.1 ungated) losing
  0.17% of the mass at 32K.

## Offline policy and calibration studies (Qwen3.5-0.8B, `lod_policy_sim.py`)

Eviction at 16K, mass on summaries (lenient) / miss rate:

| Cache | LRU | LRU-2 | layer-schedule (alpha 2) | near-touch | near-prefetch | Belady |
|---|---|---|---|---|---|---|
| 5% | 0.076 (37%) | 0.070 (30%) | 0.069 (34%) | 0.092 (42%) | 0.235 (89%) | 0.033 (16%) |
| 10% | 0.023 (11%) | 0.034 (13%) | 0.023 (11%) | 0.023 (10%) | 0.066 (28%) | 0.015 (6%) |
| 20% | 0.0097 (3.4%) | 0.015 (4.5%) | 0.0097 (3.4%) | 0.0096 (3.2%) | **0.0059 (2.1%)** | 0.0061 (1.9%) |

Exact tokens fetched per token at 20%: LRU 164, near-touch 150, near-prefetch 718.
Near misses are the 16 regions each query ranked right after its 8 routed ones
(trace v3, `trace_near=16`). Prefetching them matches Belady's loss once the
cache is big enough, at ~4.4x the transfers; with small caches it evicts pages
that are needed and is much worse.

Mass estimate calibration (fit on 16K, tested on 32K):
log(true/est) = -1.015 + 0.141 log(region size) + 0.210 log(position).
The underestimate depends mostly on region size (x1.13 for 1-3 members, x3.2
for 64+). The corrected estimate ranks slightly better (Spearman 0.911 -> 0.927
at 16K; 4-6% less lost mass at equal reads) and a threshold set on 16K for 0.2%
lost mass keeps 0.19% on 32K (raw estimate: 0.25%).
