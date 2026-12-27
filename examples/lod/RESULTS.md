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

# LoD GPU implementation (RTX A4000 16 GB, CUDA)

KL as above, from `llama-lod-kld` (prompt logits, ubatch 256 unless noted). The
GPU path runs the LoD layers in the CUDA op `ggml_internal_lod_attn`; the host
updates the regions between ubatches (see README section 3).

## Validation (Qwen3.5-0.8B, 8K, Q8_0 KV)

| Setting | KL | Notes |
|---|---|---|
| open_all | 6.8e-4 | equals dense up to F16 summaries / KV noise |
| paper | 0.0067-0.0071 | CPU reference 0.0069; varies with region assignment order |
| best (rc16, diag 0.5, summary_route) | 0.0026 | CPU sweep: 0.0027 |
| paper, ubatch 1024 / 2048 | 0.0049 / 0.0035 | a ubatch uses its first token's coverage: wider exact window |
| paper / best at 32K | 0.0129 / 0.0053 | |
| paper / best at 64K | 0.0172 / 0.0076 | ppl 13.58 -> 13.93 / 13.78 |
| paper / best at 128K | 0.0228 / 0.0105 | ppl 12.40 -> 12.73 / 12.58; KL grows ~x1.35 per doubling |

kv=host, archive=host, the GPU assignment hints and the tiled prompt kernels
give the same KL within this run-to-run spread.

## Nanbeige4.3-3B (looped: 22 layers x 2 = 44 KV layers, 48 / 8 heads, head 128)

Noise floor is large: dense flash vs non-flash KL 0.015 mean (max 5.9), and
open_all 0.027 (median 0.0013). Compare medians and retrieval, not mean KL.
8K, paper settings on 4 layers at a time: first-loop layers (0-21) KL
0.02-0.09 (perplexity drops), second loop (22-43) 0.003-0.008; all layers 0.172.

| 8K, ppl dense 68.06 | KL mean | median | ppl |
|---|---|---|---|
| paper, layers 22-43 | 0.023 | 0.0045 | 71.3 |
| best, all layers | 0.108 | 0.0050 | 68.1 |
| best, layers 22-43 | 0.011 | 0.0027 | 71.6 |
| rc32 + diag, all layers | 0.072 | 0.0031 | 68.4 |
| rc_layers first loop 128 / second loop 16 | 0.049 | 0.0035 | 69.7 |

At 32K (ppl dense 56.34): best on all layers KL 0.349 (median 0.014, top-1
agreement 87%, ppl 56.27); best on layers 22-43 KL 0.037 (median 0.0058, top-1
94%, ppl 61.6). The first loop does not tolerate LoD at long context.

## Retrieval (`llama-lod-gen`, greedy, natural haystacks)

Qwen3.5-0.8B, raw prompts, passkey + multikey at 16K-128K (10 prompts per cell),
pairs of the same prompt (80 prompts; rc32 60):

| | dense | paper | best | rc32 |
|---|---|---|---|---|
| correct, paired | 69 | 59 | 60 | 52 of dense 52 |

Most losses are at 128K, where rc32 (route_count 32, 20 prompts) does not help:

| 128K, 10 + 10 prompts | dense | paper | best | rc32 |
|---|---|---|---|---|
| passkey | 8 | 6 | 5 | 6 |
| multikey | 9 | 6 | 8 | 7 |
 Variable tracking
fails even dense and was dropped from the task set.

Nanbeige4.3-3B, ChatML with thinking off, Q8_0 KV, passkey + multikey, 8 prompts
per task and length (5 of the 64K prompts exceed the 68608 context and are
skipped). Mean prompt t/s in parentheses (ubatch 2048, LoD prompt ubatch 512):

| | 16K | 32K | 64K |
|---|---|---|---|
| dense | 16/16 (1625) | 16/16 (1098) | 11/11 (685) |
| paper, prefill=dense | 16/16 (1349) | 16/16 (956) | 11/11 (622) |
| best, prefill=dense | 16/16 (1330) | 16/16 (948) | 11/11 (617) |
| best, layers 22-43, LoD prompt | 16/16 (546) | 16/16 (363) | |
| best, all layers, LoD prompt | 16/16 (335) | 16/16 (223) | |

Nanbeige is at the ceiling on these tasks in every mode, even best on all
layers with LoD prompt processing (32K KL 0.35, see above); harder tasks are
needed to separate the settings. The LoD prompt rows skip 64K (ubatch 512).

## Prompt kernels

Nanbeige prompt processing at 8K was 6x slower than dense: the exact kernel ran
one block per (query, head) over the 600-2800 keys of the sink + local window
(76% of the time, 106 ms per layer-ubatch at ubatch 2048). With the tile
kernel (64 queries of a head share the window's K/V tiles, mma.sync m16n8k16,
softmax and O in registers) that part takes 3.5 ms; the opened members run one
warp per (query, head).

| Nanbeige pp t/s, Q8_0 KV | dense | LoD before | LoD tiled | prefill=dense |
|---|---|---|---|---|
| 8K, ubatch 2048 | 1993 | 314 | 901 | |
| pp2048 at depth 32K | 657 | ~110 | 310 | 634 |

LoD prompt processing stays slower than dense up to 32K: every query gathers
its own opened members (a few hundred random rows) and its coarse scores
(R_max x n_q x H floats for c and cv, 2.3 GB per layer-ubatch at R 2900), with
no reuse across queries, while flash attention streams the KV once per query
tile. `prefill=dense` keeps exact prompt processing and uses LoD for decode
only; the regions are still built during the prompt.

Host state update at 32K (Nanbeige, 2048 new keys): 600 ms -> 300 ms after
parallel dequant/upload; the GPU assignment hints save 15 s per 16 updates
over CPU assignment.

Nanbeige decode and prompt speed at depth (llama-bench, Q8_0 KV, pp2048 / tg32, ubatch 2048, mean of 3 runs with the first dropped; LoD with prefill=dense):

| depth | dense pp | dense tg | best pp | best tg | paper pp | paper tg |
|---|---|---|---|---|---|---|
| 16K | 1046 | 28.9 | 1050 | 31.5 | 1133 | 42.7 |
| 32K | 661 | 19.4 | 668 | 27.1 | 688 | 39.0 |
| 64K | 381 | 11.3 | 383 | 22.8 | 381 | 35.5 |

Decode with LoD stays nearly flat with depth (paper 42.7 -> 35.5 t/s) while dense falls 2.6x; at 64K paper decodes 3.1x and best 2.0x faster than dense. The first tg sample of each LoD run is slow (0.25-2 t/s): it includes the host region build for the whole depth.

## Region construction and summary (`lod_replay.py`, `rebalance`, `route_gamma`)

`lod_replay.py` replays the region update of `append_state` on dumped K/V (dense prompt, `LOD_DUMP_Q_LAST`) and
scores the last dumped queries. Heavy-key recall: the dense attention mass of archived keys with weight > 0.01,
and the part of it in opened regions. Error: relative L2 error of the attention output against dense.

Qwen 128K passkey prompts that LoD fails: the needle tokens are spread over ~15 regions of 1-300 members, not
diluted in one big region. Missed needle keys are usually outliers of a region whose mean key ranks low (a digit
with 0.29 of a head's dense mass in an 18-member region at route rank 394). In the failing prompts dense attention
itself puts little mass on the digits (0.14-0.38 vs 1.3 in a passing prompt).

Qwen 128K, best settings, 3 passkey prompts, all 6 attention layers, last 16 queries:

| region rule | heavy recall | err mean | err p99 |
|---|---|---|---|
| streaming (current) | 0.870 | 0.0897 | 0.367 |
| + split regions > 64 by 2-means | 0.853 | 0.0986 | 0.411 |
| + split > 16 if mean cosine < 0.8 | 0.833 | 0.0951 | 0.410 |
| + join score cos - 0.02 ln(size) | 0.855 | 0.0992 | 0.407 |
| + 3 k-means passes after the prompt | 0.903 | 0.0895 | 0.362 |
| + 10 k-means passes after the prompt | 0.910 | 0.0892 | 0.342 |
| routing by per-dim min/max bound of q.k | 0.100 | 0.1395 | 0.599 |

Nanbeige 64K multikey (44 layers): heavy mass missed 1.1% (best) -> 0.6% with 3 k-means passes, error unchanged:
routing is not the limit there. Oracle split of the closed-region error (Nanbeige, 7 layers): exact region mass
0.076 -> 0.044, exact mean value -> 0.068, both -> 0. A full-covariance second-order term (exact variance of q.k
per region) only reaches 0.072. Routing wants the damped correction (gamma 0.5) but the mass estimate a stronger
one, so `route_gamma` sets the routing correction separately from `summary_gamma`:

| replay err mean | Qwen 128K (3 prompts) | Nanbeige 64K (7 layers) |
|---|---|---|
| summary_gamma 0.5 (best) | 0.087-0.096 | 0.076 |
| summary_gamma 0.75, route_gamma 0.5 | 0.073-0.081 | 0.058 |
| summary_gamma 1.0, route_gamma 0.5 | 0.062-0.070 | 0.070 |

End-to-end KL (wikitext, `llama-lod-kld`, LoD prompt processing):

| KL mean (median) | best | + rebalance=3 | summary_gamma 1.0, route_gamma 0.5 |
|---|---|---|---|
| Qwen 64K | 0.00758 (0.00325) | 0.00740 (0.00324) | 0.00628 (0.00272) |
| Qwen 128K | 0.01046 (0.00431) | 0.01015 (0.00433) | 0.00912 (0.00362) |
| Nanbeige 32K, all layers | 0.349 (0.0141) | 0.351 (0.0143) | 0.352 (0.0174); gamma 0.75: 0.343 (0.0149) |
| Nanbeige 32K, layers 22-43 | 0.0371 (0.0058) | 0.0322 (0.0059) | 0.0483 (0.0081); gamma 0.75: 0.0376 (0.0064) |

The split gamma is a gain on Qwen (-13 to -17%) but not on Nanbeige, where the replay (one layer at a time) and
KL (errors compounding over 44 layers) disagree; rebalancing helps Nanbeige's second loop (-13%). Qwen 128K
retrieval with best + rebalance=3: 12/20 (best 13, dense 17); 20 prompts cannot resolve one-prompt differences.
`rebalance` costs 44-150 ms per rebalance at 2-8K for Qwen's 6 layers (3 passes, GPU assignment, host means).
Qwen 128K with summary_gamma 1.0, route_gamma 0.5: KL 0.00912, with rebalance=3 0.00898; retrieval 13/20 with
or without rebalance (best 13, dense 17). passkey-1, passkey-7 and multikey-5 fail in every LoD setting.

Nanbeige per-position KL (8K wikitext, Q8_0 KV, `LOD_KLD_DUMP`), with the shift of the true-token NLL:

| LoD on | KL mean | KL median | PPL (dense 68.06) | median dNLL |
|---|---|---|---|---|
| layers 0-21, open_all | 0.031 | 0.0013 | 68.70 | 0.00002 |
| layers 22-43, open_all | 0.0016 | 0.0009 | 68.31 | 0.00002 |
| layers 0-21, paper | 0.159 | 0.0050 | 64.55 | -0.0026 |
| layers 0-21, best | 0.101 | 0.0030 | 65.63 | -0.0010 |
| layers 22-43, paper | 0.025 | 0.0047 | 71.23 | +0.0025 |
| layers 22-43, best | 0.0105 | 0.0028 | 71.70 | +0.0065 |
| all, paper | 0.175 | 0.0094 | 67.81 | 0.0000 |
| all, best | 0.108 | 0.0052 | 69.28 | +0.0002 |

The first loop amplifies any perturbation (open_all on 0-21 alone reaches mean KL 0.031, max 17): the KL
outliers are positions where the dense model is confidently wrong (true-token NLL 13-26), and LoD's top outliers
overlap with those of open_all (log-KL correlation 0.84). LoD on the first loop lowers the PPL, on the second loop
raises it, by a shift at almost every position; the two cancel on all layers. On Nanbeige the PPL shows the
direction of LoD's bias, not its fidelity: judge LoD by KL.

## Qwen3.5-2B-Base (base model, same attention geometry as Qwen3.5-0.8B)

Instruct models are miscalibrated on raw wikitext (confidently wrong positions whose KL explodes under any
perturbation); a base model measures LoD's fidelity without that noise. Q6_K (mradermacher i1), F16 KV,
wikitext, LoD prompt processing, ubatch 256:

| KL mean (median) | 32K | 128K | PPL 128K (dense 7.850) |
|---|---|---|---|
| open_all | 0.00056 (0.00041), max 0.017 | | |
| paper | 0.0074 (0.0027) | 0.0129 (0.0047) | 7.951 |
| best | 0.0030 (0.0014) | 0.0059 (0.0024) | 7.892 |
| summary_gamma 1.0, route_gamma 0.5 | 0.0028 (0.0012) | 0.0055 (0.0023) | 7.880 |
| + rebalance=3 | | 0.0053 (0.0022) | 7.883 |

The noise floor is 50x below Nanbeige's, and the top 1% of positions carry ~20% of the KL (Nanbeige: 86%).

Replay (`lod_replay.py`, 32K wikitext dump, last 256 queries) against KL on the same model: paper 0.082 / best
0.050 / summary_gamma 0.75, 1.0, 1.25 with route_gamma 0.5: 0.044, 0.041, 0.042; route_gamma 0.35-0.75 no change.
Both rank the settings alike and find route_gamma flat and summary_gamma flat around 1.0, but the replay
overstates the gain of the mass correction (-19% vs -7% in KL). Gamma sweep in KL at 32K: summary_gamma
0.75 / 1.25 with route_gamma 0.5: 0.0028 / 0.0027; summary_gamma 1.0 with route_gamma 0.75 / 0.35: 0.0026 / 0.0027.

Retrieval at 128K (20 raw passkey + multikey prompts, LoD prompt processing, ubatch 256): dense 19/20 (mean
first-token logprob -0.16; Qwen3.5-0.8B: -0.83), best 17/20, summary_gamma 1.0 + route_gamma 0.5 + rebalance=3
17/20. LoD loses passkey-5 completely (answers "a security feature used in ...", logprob -2.3) and takes a
distractor's number on multikey-2. With dense K/V the replay routes the final query to the needle (88% of the
dense digit mass of the retrieval heads in opened regions), and with `prefill=dense` both prompts pass in every
setting (the six later digits of multikey-2 come from LoD decode): the losses come from LoD prompt processing,
whose errors compound over the layers into the K/V of the needle and the question.
All 20 prompts with `prefill=dense` (ubatch 2048): paper 19/20 (as dense), best 18/20, summary_gamma 1.0 +
route_gamma 0.5 + rebalance=3 18/20. passkey-5 and multikey-2 pass; the one new loss (multikey-7, best and
split gamma) takes a distractor's number at the first decoded digit (Qwen tokenizes ' ' and each digit apart, so the
dense prefill only gives the space; the digits are all LoD decode). multikey-4 fails in every mode, dense too.

### Outlier keys exact vs more routed regions (replay)

`lod_replay.py --outliers N` takes the N members farthest from each region's mean out of the summary and always
attends them exactly. 2B base, wikitext 32K, 6 attention layers, last 16 queries, diag summary + summary routing:

| setting | exact keys / query | err mean | err p99 |
|---|---|---|---|
| route_count 16, gamma 1.0, route gamma 0.5 | 2353 | 0.0298 | 0.148 |
| + 1 outlier per region | 4587 | 0.0263 | 0.132 |
| + 2 outliers per region | 6831 | 0.0239 | 0.121 |
| route_count 32 (gamma 0.5) | 3540 | 0.0241 | 0.114 |
| route_count 64 | 5396 | 0.0141 | 0.063 |
| route_count 128 | 8265 | 0.0077 | 0.033 |
| route_count 256 | 12459 | 0.0033 | 0.017 |

Outliers by distance cost about one key per region and fix little; opening more regions is 2-3x better per
exact key. The error halves with each doubling of route_count.

### Summary correction at equal route_count, and decode cost

Region key variance on the GPU is now F16 (`mul_mat_vec_f` on F32 took 224 us per layer on Nanbeige at 32K, the
F16 one 61 us): the diag correction costs 7-8% of decode instead of ~30%, with KL unchanged (2B 32K 0.00279 vs
0.00284). KL against dense, wikitext, 2B base at 32K (all 6 attention layers) and Nanbeige at 32K (layers 22-43):

| setting | 2B rc8 | 2B rc16 | 2B rc32 | Nanbeige rc16 | Nanbeige rc32 |
|---|---|---|---|---|---|
| mean only | 0.00749 | 0.00354 | 0.00181 | 0.0461 | 0.0264 |
| diag gamma 0.5, routed (`best`) | | 0.00297 | | 0.0371 | |
| diag gamma 1.0 mass only | | 0.00285 | | | |
| diag gamma 1.0, route gamma 0.5 | 0.00564 | 0.00279 | | 0.0473 | |
| diag gamma 1.0, `route_err=1` | | 0.00237 | | | |

On the 2B nearly all of the diag gain comes from the closed-region mass (gamma 1.0, the second-order cumulant
value); routing by the corrected mass adds little. On Nanbeige gamma 1.0 overshoots (PPL 64.7 vs 59.4 mean only)
while gamma 0.5 helps 20%. The replay disagrees there: per-layer error on 7 layers of the 64K multikey dump is 0.101
mean only, 0.067 gamma 0.5, 0.055 gamma 1.0. The gamma 1.0 errors are smaller but all of one sign (closed mass too
high) and add up over 22 layers. A cap of the correction at `scale |q| radius` (radius: largest member distance
from the mean) never binds. Doubling route_count beats any correction at equal route_count.

`route_err=1` ranks regions by the expected summary error, coarse logit + log(correction + 0.5), instead of the
routing score. Replay (2B 32K): rc16 0.0282 error with 2079 exact keys vs 0.0298 with 2353; rc64 0.0106 with 4784
keys vs 0.0109 with 5396. Top-p routing (open until a share of the estimated mass incl. the exact window) only ties
fixed route_count at equal keys (worse below ~6K keys, ~8% better above).

Decode (llama-bench tg32, mean of 2 after a dropped first run; diag gamma 1.0, route gamma 0.5, prefill=dense):

| model, depth | dense | rc8 | rc16 | rc32 | rc64 | rc128 | rc8 mean | rc16 mean |
|---|---|---|---|---|---|---|---|---|
| Nanbeige, 64K, Q8_0 KV | 11.5 | 28.7 | 23.4 | 17.5 | 12.4 | 9.0 | 31.1 | 25.1 |
| 2B base, 128K | 109.6 | | 154.3 | 140.0 | 119.6 | 94.4 | | |

2B KL at 128K for the same settings: rc16 0.00551, rc32 0.00294, rc64 0.00178, rc128 0.00119. The cost of more
routed regions is the gather of their members in `lod_exact_kernel` (one pass per query head, no reuse across the
GQA group). The top-K loop is now a radix select (2% at rc64); route_count 128 overflowed the routing scratch, fixed.

### route_err, gamma, and GQA group union

`route_err=1` on the GPU (summary_gamma 1.0): 2B base KL rc16 0.00237 (32K) and 0.00444 (128K, routed 0.00551),
rc32 at 128K 0.00261 (0.00294), rc64 at 32K 0.00082 (0.00084). Nanbeige layers 22-43 at 32K: 0.0336 with
summary_gamma 0.5 (best routed 0.0371), 0.0412 with 1.0. It opens smaller regions, so decode is also faster:
Nanbeige 64K rc16 24.7 t/s (23.4), rc32 18.2 (17.5), rc64 12.8 (12.4).

Mass gamma: 2B 32K routed 0.5 / 0.75 / 1.0 = 0.00305 / 0.00281 / 0.00284; Nanbeige 22-43 = 0.0371 / 0.0376 /
0.0483. In the replay (Nanbeige 64K multikey, layers 22/28/34/40) the log bias of the estimated closed mass is
-0.73 (mean only), -0.40 (0.5), -0.23 (0.75), -0.03 (1.0): gamma 1.0 is unbiased on average, but the late layers
turn positive (+0.08, +0.10) and the error tail grows. Overestimated closed mass seems to cost more than
underestimated mass (weight moves from the exact keys to blurred region means); 0.75 is near the best on both models.

Group union (replay, same Nanbeige layers, diag 0.75, ranked by expected error): every query head of a KV group
attends the union of the group's routed regions, so a key is read once per KV head instead of once per query head.

| routing | keys read per KV head | err mean | err p99 |
|---|---|---|---|
| rc16 per query head | 3361 x 6 = 20166 | 0.0503 | 0.273 |
| rc16, group union | 6721 | 0.0442 | 0.244 |
| rc32 per query head | 6365 x 6 = 38190 | 0.0417 | 0.235 |
| rc64 per query head | 11298 x 6 = 67788 | 0.0331 | 0.196 |

`group_union=1` on the GPU: a union kernel merges the routed regions of a KV group's query heads and writes the
union to every head; decode then uses `lod_gexact_kernel` (one block per KV head and split, each key read once and
scored for all query heads of the group). The region score and summary value products also take the group's query
heads as columns of one product, so each KV head's region table is read once instead of once per query head.

KL, 2B base 32K, rc16, route_err, gamma 1.0: 0.00237 -> 0.00169 with the union (0.00165 through the grouped decode
kernel with `tile=0`). Gamma 0.75 + route_err (no union): 2B 0.00259, Nanbeige layers 22-43 0.0338, Nanbeige all
layers 0.326 (`best` 0.349).

Decode t/s (gamma 0.75, route_err, prefill=dense):

| setting | Nanbeige 64K | 2B 128K |
|---|---|---|
| dense | 11.5 | 109.6 |
| rc8 mean only | 31.5 | |
| rc16 | 26.0 | 153.1 |
| rc16 + group_union | 27.8 | 147.7 |
| rc32 + group_union | 23.1 | |

Profile of Nanbeige decode at 32K (rc16, union), LoD time per layer: grouped exact kernel 37%, region score
products 32%, summary values 15%, route + union + combine 15%; together about the cost of the layer's weight matvecs.

Recommended spec `route_count=16,summary=diag,summary_gamma=0.75,route_err=1,group_union=1`, KL vs dense: Nanbeige
32K layers 22-43 0.0227 (`best` 0.0371, rc32 mean only 0.0264), all layers 0.289 (median 0.0105; `best` 0.349);
2B base 128K 0.00335 (`best` 0.0059, rc32 routed 0.00294).
2B base 128K retrieval (20 prompts) with the recommended spec: prefill=dense 19/20, the same as dense (multikey-4
fails in every mode; multikey-7 now passes); LoD prompt 17/20 (passkey-5 now passes, multikey-2 and multikey-8 take
a distractor's number).

## Qwen3.5-4B-Base (mradermacher i1 Q6_K)

KL vs dense, wikitext (open_all noise floor at 32K: 0.00043):

| spec | 32K | 128K | tg t/s at 128K |
|---|---|---|---|
| dense | | | 44.7 |
| paper | 0.00588 | | |
| best | 0.00237 | 0.00446 | 68.3 |
| recommended (gamma 0.75, route_err, group_union) | 0.00138 | 0.00267 | 67.9 |

The recommended spec cuts KL by 40% at the same speed (1.5x dense at 128K); the worst token at 32K drops 1.17 -> 0.12.

### LoD prompt processing: the early attention layer

The 2B multikey prompts that fail with LoD prompt processing (multikey-2, multikey-8 at 128K) both pass when layer 7
(the second attention layer) is dense; layer 3 dense fixes only multikey-8, any later layer neither. LoD on layers
12-23 only also passes both. More routes on that layer work as well: `rc_layers=7-7/64` passes both (`rc_layers=0-7/32`
does not), with the answer's first digit at logprob -0.37 / -0.58 (rc 32: -0.98 / -1.71).

Full 2B 128K set, LoD prompt, recommended spec + `rc_layers=7-7/64`: 19/20 (also with `rc_layers=0-7/64`), the same as
dense (multikey-4 fails in every mode); without it 17/20. KL at 128K 0.00312 (0.00335 without). Decode cost not
measured cleanly yet (the GPU was shared).

`lod-gen`'s `lp_answer` scored the answer's first token, which for Qwen is a lone space; it now scores the first
non-blank answer token (earlier `lp_answer` values are not meaningful).

## KV cache in host RAM (`kv=host`, Nanbeige4.3-3B)

`kv=host` keeps the KV cache of the LoD layers in pinned host memory with a 4096-position VRAM ring; decode reads the
opened members zero-copy over PCIe, prompt ubatches get the cache copied to VRAM by the scheduler. `prefill=dense` now
works with it (dense prompt ubatches still fill the ring). Qwen3.5-2B-Base 128K retrieval, recommended spec +
`prefill=dense,kv=host`: 19/20, the same as with the cache in VRAM.

Nanbeige at 128K (Q8_0 KV: 12.5 GB, does not fit in 16 GB VRAM next to the 3.7 GB weights), 8 prompts
(4 passkey + 4 multikey with 8 keys, ChatML no-think, ~132K tokens):

| setting | correct | prompt time | VRAM |
|---|---|---|---|
| recommended + `prefill=dense,kv=host`, Q8_0 KV in RAM | 8/8 | 380 s (348 t/s) | 9.4 GB |
| dense, q4_0 KV in VRAM | 8/8 | 329 s (402 t/s) | |

Prompt processing with the cache in RAM is 14% slower than dense on the GPU (region build + per-ubatch cache copies).

Decode speed, timed by `llama-lod-gen` (`LOD_GEN_BENCH=128`: 128 greedy tokens after the answer, one prompt per
depth). llama-bench is not usable here: it keeps a host copy of the whole context state to reuse the depth prompt
(another 23 GiB at 256K) and its restore does not refill the LoD VRAM ring.

| depth | LoD, KV in RAM | LoD, KV in VRAM | dense, KV in VRAM | dense, `-nkvo` (CPU attention) |
|---|---|---|---|---|
| 32K | | | | 5.3 |
| 64K | 17.7 (9.0 GB VRAM) | 30.7 (15.2 GB) | 11.2 (14.2 GB) | |
| 128K | 13.5 (9.9 GB) | does not fit | 6.3 with q4_0 KV (14.0 GB) | |
| 256K | 10.7-11.9 (12.4 GB) | does not fit | does not fit | |

Nanbeige 256K (~254K tokens, 2 passkey + 2 multikey): 4/4 with the KV cache in RAM (23.4 GiB pinned, ~33 GB for
the process); prompt 183-192 t/s. At 64K the RAM cache costs 24 ms per token (56.5 vs 32.6 ms). A profile shows
~6.7K exact keys per KV head at 64K with `group_union` (~640 MB per token over 44 layers), read zero-copy at ~23 GB/s,
close to the PCIe 4.0 x16 limit; the scattered rows are not the problem, the bytes are. The next section removes most
of this cost.

## Decode speed work (2026-12-15, Nanbeige4.3-3B)

Changes, all for decode:
- `kv=host`: the KV rotation matrices are allocated on the GPU (they were on the CPU next to the host KV buffers, 176 graph splits per token).
- `cache=MiB`: a VRAM arena with the members of the most often opened regions. The refresh is incremental; a GPU op copies new rows from the pinned host cache.
- The group exact kernel runs on tensor cores. It was compute-bound (warp shuffles per head and key): compute only 122 us, loads only 61 us per call at 32K. Splits take fixed-size key chunks, because the KV heads differ up to ~3.6x in exact keys.
- The op scores the regions (`q . mean_k`, `q^2 . var_k`) and adds the closed summaries' values itself, on tensor cores, in place of three mul_mats.
- `table_q8=1`: mean key and key variance tables in Q8_0. Median KL +4% (0.00318 vs 0.00306), so it is opt-in.
- Smaller fixes: parallel union compaction and combine merge, one upload of the per-layer state per token, cheaper host region updates.

Decode t/s, timed by `llama-lod-gen` (`LOD_GEN_BENCH=300`, one passkey prompt per depth, all answers correct), Q8_0 KV, recommended spec + `prefill=dense`, bin-v15:

| depth | setting | before (12-13) | now |
|---|---|---|---|
| 32K | KV in VRAM | 34.8 | 40.3 (41.2 with `table_q8=1`) |
| 64K | KV in VRAM, `table_q8=1` | 30.7 | 38.3 |
| 64K | KV in RAM, `cache=5000,table_q8=1` | 17.7 | 36.2 |
| 128K | KV in RAM, `cache=5000,table_q8=1` | 13.5 | 32.3 |
| 256K | KV in RAM, `cache=2500,table_q8=1` | 11.5 | 24.6 |

Dense references: 11.2 t/s at 64K (KV in VRAM), 6.3 at 128K (q4_0 KV), and at 256K dense does not fit. Prompt processing is unchanged (256K: 200 t/s).

Per call at 32K (KV in VRAM): group exact 117 -> 59 us, union 18 -> 7 us, combine 22 -> 13 us, region scores 2 x 21.5 -> 27 us (Q8_0 tables), summary values 21.5 -> 20 + 4 us. At 128K with KV in RAM the model's own matmuls are now half of the decode time (16 of 31 ms).

Accuracy checks (`llama-lod-kld`, wikitext, Nanbeige 5-8K): tensor-core group exact vs scalar, median KL 0.00372 vs 0.00364; in-op summaries and scores vs mul_mat, 0.00306 vs 0.00298; LoD prompt processing (`-ub 256`) is bit-identical to the previous build. Qwen3.5-0.8B decode: mean KL 0.00126 vs 0.00132. With F16 KV, decode with and without the VRAM cache gives identical tokens over 1500 tokens.

Not kept: more blocks or splits for the exact kernel (slower), minimum-blocks launch bounds (no gain or spills), `__match_any_sync` histograms in the route kernel (22 -> 34 us), Q8_0 tables through ggml `mul_mat` (55 us per call vs 21 us F16).

## Prompt speed work (2026-12-15, Nanbeige4.3-3B, Qwen3.5-0.8B)

Dense prompt processing is compute-bound flash attention (0.8B at 96K: ~36 TFLOPS, KV type and ubatch size change nothing), so the gain has to come from LoD prompt processing (`prefill=lod`), which was 6x slower than dense at 32K on the 0.8B (1803 vs 10781 t/s) and 2.2x slower on Nanbeige (310 vs 693).

Changes (fused prompt path, ubatches >= 16 tokens, Ampere+):
- Opened members on tensor cores (`lod_mtile_kernel`): 16 or 32 consecutive queries x the query heads of a KV head walk the union of their opened regions; a key counts for a query only if its own region set has it. K/V rows are gathered with 8-byte `cp.async` one chunk ahead (head size <= 128).
- No score tensors: `lod_psel_kernel` scores the regions from the tables on tensor cores and keeps each row's top K in shared memory (thresholds in registers); `lod_psum_kernel` scores them again and adds the closed summaries flash-style. This removes the `[R_max, n_q, H]` F32 score tensors (~1.2 GB each per layer at 32K), the F16/F32 conversions, the route kernel and the summary `mul_mat`.
- `tile_union=1`: every query of a tile attends exactly the tile's whole union (same cost). `prefill_route=N`: route count of prompt ubatches.
- The VRAM cache (`cache=MiB`) counts opens in decode only: prompt counts kept the prompt's regions cached during decode (256K decode 19.2 -> 25.2 t/s).

KL (`llama-lod-kld`, wikitext, Qwen3.5-0.8B 16K, `-ub 2048`): old path 0.00195, fused path 0.00191, fused + `tile_union=1` 0.00122, `tile_union=1,prefill_route=8` 0.00192, `prefill_route=8` without the union 0.00332. Decode (`-ub 1`) and `group_union=0` prompts are bit-identical to bin-v15.

Members kernel load vs compute (0.8B, 96K, last ubatch, 6 layers): full 119 ms, loads only 81 ms, compute only ~12 ms. Head size 256 forces Q into shared memory and one 4-warp block per SM, so the fused kernels gain less there.

Whole-prompt time, Nanbeige, one passkey prompt per depth (`llama-lod-gen`, all answers correct, Q8_0 KV, `table_q8=1`):

| depth | setting | `prefill=dense` (bin-v15) | LoD prompt, `tile_union=1,prefill_route=8` (bin-v16/v18) | decode t/s v15 / v18 |
|---|---|---|---|---|
| 32K | KV in VRAM | 30.5 s | 32.2 s | 40.2 / 40.5 (F16 tables) |
| 64K | KV in RAM, `cache=5000` | 103.7 s | 82.5 s | 36.2 / 34.6 (F16 tables) |
| 128K | KV in RAM, `cache=5000` | 371.2 s | 219.8 s | 32.3 / 32.0 |
| 256K | KV in RAM, `cache=2500` | 1269.8 s | 610.5 s | 24.6 / 25.2 |

Last 2048-token ubatch at 32K depth (Nanbeige, KV in VRAM): dense flash attention 2270 ms; LoD attention 2750 ms before, now ~1840 ms (members 715, select 344, summaries 361, sink/local tile 154, combine + union 76). A 32-query tile walks 10-18K keys at 32K (routing favours large regions), so the members kernel is the largest part.

Not kept: raw-row staging without async copies (slower: 202 vs 119 ms on the 0.8B), `__launch_bounds__(512)` for 32-query tiles (register spills, 5x slower).

## Prompt kernel pipelining (2026-12-16, Nanbeige4.3-3B)

Nsight Compute on the three fused prompt kernels at 32K (one instance each, before): all at 25% occupancy (one 12-warp block per SM: 168 registers x 384 threads), tensor pipe 29-35% busy. The members kernel lost ~30% of its samples at barriers: warp 0 built each chunk's key list alone (a dependent chain of global loads per 32 regions) while 11 warps waited, and each 64-key chunk had three barriers with the tensor cores idle during conversion. psel and psum waited on synchronous gathers of the Q8_0 tables at every 32-region step.

Changes (all prompt-only, decode untouched):
- Members: all threads compact the opened regions into a shared list (256 per pass) with prefix sums; a chunk's keys are found by binary search, positions load with `cp.async`. With raw rows (head size <= 128) the loop is pipelined: positions 3 chunks ahead, raw rows 2 ahead, half tiles 1 ahead (double-buffered, 32 keys per chunk), one barrier per chunk. The launcher now counts static shared memory (the 128K case overflowed).
- psel / psum (Q8_0 tables, head size <= 128): table rows and region offsets copied with `cp.async` two steps ahead, converted one step ahead, one barrier per step; psum also prefetches the mean values. psum keeps the old loop when the raw buffers do not fit (256K).

Per-layer kernel time of the last 2048-token ubatch at 32K depth (nsys), and prompt speed (`llama-bench -p 2048 -d 32768`, spec `route_count=16,...,tile_union=1,prefill_route=8,table_q8=1`, KV in VRAM):

| build | members | psel | psum | LoD total | pp2048 t/s |
|---|---|---|---|---|---|
| bin-t3g (before) | 15.7 ms | 8.3 | 8.6 | 37.8 | 786 |
| parallel fill | 14.2 | 8.7 | 9.0 | 37.2 | 785 |
| pipelined members | 11.7 | 8.5 | 8.8 | 34.3 | 829 |
| + pipelined psel / psum | 12.2 | 7.9 | 7.7 | 33.2 | 837 |

At 128K with the KV cache in RAM (`kv=host`): 405 -> 433 t/s; last ubatch 4.67 -> 4.30 s (members 1.59 -> 1.31 s, psum 0.75 -> 0.67, psel 0.69 -> 0.62). The scheduler's copy of each layer's K and V to VRAM (88 x 145 MB, 0.49 s) runs on the compute stream and overlaps nothing.

Correctness: the pipelined members loop is bit-identical to an unpipelined loop with the same 32-key chunks; 32 instead of 64 keys per chunk changes the softmax rounding, which Nanbeige amplifies (16K prompt KL 0.209 -> 0.197, median 0.003965 both). The pipelined psel feeds bit-identical tables and sizes to the selection (checked in a debug build), but the selection flips on one-ulp changes from code generation (a build with read-only debug checks also differs). The 0.8B (head size 256) takes the unpipelined paths and is bit-identical (KL 0.001860).

Not kept: 16-query tiles (members 14.3 -> 19.2 ms), raw rows without `cp.async` (16.6 ms), scanning psel's regions newest first (8.5 -> 9.4 ms: old regions, with the sinks, score high), `max_region_size` 512 / 256 for prompts (members -3% / -18%, KL 0.209 -> 0.210 / 0.232).

## Prompt: KV copy one layer ahead, fused region assignment, host update (2026-12-16, Nanbeige4.3-3B)

- `kv=host` LoD prompts: the op copies the next layer's old K/V rows from RAM into one VRAM staging buffer on a side stream while the current layer runs (in place of the scheduler's copy on the compute stream). Same VRAM as before (~290 MB at 128K). The copy joins the CUDA graph capture through the internal async bookkeeping. `LOD_NO_STAGE=1` restores the scheduler copy.
- Region assignment of the new keys (best region of each key): one WMMA kernel scores the keys against the region mean keys and keeps the argmax, in place of rms_norm + mul_mat + argmax (no F32 score matrix, ~380 MB per layer at 128K). `LOD_NO_ASSIGN_OP=1` restores the graph.
- Host region update: blocked AVX2 dots (4 keys x 2 regions) for the new keys against this update's new regions, and no direction table of all regions when the GPU gives the best one (it zero-filled ~2 MB per head and update).

| step | before | after |
|---|---|---|
| 128K `kv=host` pp2048 (llama-bench) | 433 t/s | 470 (copy ahead), 493 (+ assign kernel) |
| K/V copy on the compute stream, 128K | 88 x 145 MB, 475 ms, no overlap | on a side stream, overlapped |
| assignment GPU time per update, 128K | ~354 ms (mul_mat 158-238, argmax 78-103, casts) | ~57 ms (1.3 ms per layer) |
| host region update per update, 64K | 121 ms | 80 ms (pp2048 @ 64K: 662 -> 671 t/s) |
| 0.8B `kv=host` pp2048 @ 64K | 6186 t/s | 6494 (copy ahead) |

KL (16K prompt, -b/-ub 2048, the spec above): bit-identical for the copy change; Nanbeige 0.388 (old assignment) / 0.380 (kernel) / 0.380 (host update), 0.8B 0.00630 / 0.00628 / 0.00626: argmax ties and float order only.

llama-bench idles the GPU for ~2.3 s (state restore) before the timed ubatch: the first assignment kernels after it ran at 5.6 ms instead of 1.3 ms (clocks ramping up), so the 128K bench numbers understate the gain in a continuous prompt.

End to end (`llama-lod-gen`, one 128K passkey prompt, KV in RAM, three tiers `route_count=64,pages=128,cache=3000` + the prompt spec above): whole prompt 571 t/s (bin-t3g, before today's prompt work) -> 694 t/s (bin-t3h), decode 28.4 -> 28.0 t/s, answer correct in both.

Remaining per 2048-token ubatch at 64K: key fetch 17 ms, F32 conversion 40 ms, assignment 44 ms (GPU), region updates ~60 ms (16 threads), scatter 11 ms. At 128K the LoD kernels dominate: members 1.38 s, psum 0.68, psel 0.64, tile 0.20 of a ~3.8 s ubatch (mul_mat 0.58).

## Three tiers: pages inside routed regions (replay, 2026-12-15)

`lod_replay.py --pages N` splits each region's members, in position order, into pages of `--page-size` keys (16) with their own key sum, key square sum and value sum. A routed region no longer opens all its members: it opens its N best pages, ranked by the same estimated log-mass as regions (mean + diag correction). The closed pages of a routed region become one leftover summary (region sums minus opened pages), or one summary per page with `--page-rest pages`. `--page-global` opens the best `route_count * N` pages (or `--page-budget`) over all routed regions instead of N per region; `--page-pool union` picks them from all regions the kv group routed. With all pages open the replay matches two-tier exactly.

Base: diag 0.75, route_err, group union, last 16 queries. Keys: exact keys read per KV head (group union). Pages: page logits computed per KV head. Nanbeige 64K multikey layers 22/28/34/40, Qwen3.5-0.8B 128K passkey prompts 1/2/7 (all 6 attention layers). sg32: `state_growth=32` (2x regions).

| setting | Nanbeige keys | err mean | p99 | Qwen pk1 keys | err mean | p99 | Qwen pk2 err | Qwen pk7 err | pages |
|---|---|---|---|---|---|---|---|---|---|
| two-tier rc16 (current) | 6721 | 0.0442 | 0.244 | 5350 | 0.0614 | 0.240 | 0.0693 | 0.0633 | |
| two-tier rc32 | 11480 | 0.0355 | 0.201 | 9317 | 0.0476 | 0.191 | 0.0546 | 0.0506 | |
| two-tier rc64 | 18052 | 0.0268 | 0.160 | 15807 | 0.0348 | 0.139 | 0.0404 | 0.0365 | |
| two-tier rc16 sg32 | 5696 | 0.0389 | 0.218 | 3541 | 0.0584 | 0.209 | 0.0666 | 0.0600 | |
| two-tier rc32 sg32 | 9287 | 0.0316 | 0.182 | 6106 | 0.0475 | 0.175 | 0.0529 | 0.0484 | |
| two-tier rc64 sg32 | 13978 | 0.0248 | 0.152 | 10395 | 0.0360 | 0.141 | 0.0405 | 0.0376 | |
| rc64, 2 pages per region | 5155 | 0.0397 | 0.202 | 4228 | 0.0532 | 0.201 | 0.0604 | 0.0587 | |
| rc64, best 128 pages | 5165 | 0.0346 | 0.187 | 4348 | 0.0447 | 0.172 | 0.0521 | 0.0473 | |
| rc64, best 128 pages, page summaries | 5165 | 0.0341 | 0.185 | 4348 | 0.0442 | 0.171 | 0.0516 | 0.0468 | 1173 |
| rc128, best 128 pages | 4948 | 0.0328 | 0.176 | 4176 | 0.0429 | 0.160 | 0.0496 | 0.0460 | |
| rc64, best 128 pages, sg32 | 4844 | 0.0295 | 0.164 | 4158 | 0.0407 | 0.150 | 0.0463 | 0.0422 | |
| rc128, best 128 pages, page summaries, sg32 | 4624 | 0.0270 | 0.146 | 3866 | 0.0380 | 0.140 | 0.0431 | 0.0393 | 1341 |
| rc128, 128 pages from the group's regions, page summaries, sg32 | 4152 | 0.0279 | 0.152 | 3662 | 0.0389 | 0.141 | 0.0436 | 0.0400 | 1341 |
| rc64, 128 pages from the group's regions, page summaries, sg32 | 4145 | 0.0302 | 0.167 | 3594 | 0.0420 | 0.156 | 0.0474 | 0.0434 | 927 |
| rc128, best 256 pages, page summaries | 9127 | 0.0254 | 0.146 | 8143 | 0.0319 | 0.134 | 0.0371 | 0.0340 | 1696 |

N pages per region (the paper's rule) is only even with two-tier at 2x regions. The gain comes from ranking pages over all routed regions and from 2x regions; per-page summaries of the closed pages add little (0.0295 -> 0.0293). With 128 pages from the group's routed regions (the GPU rule), rc128 and sg32 have the error of two-tier rc64 sg32 at about 3x fewer exact keys (Nanbeige 4152 vs 13978, Qwen 3662 vs 10395); vs the current rc16: 38% fewer keys, 37% lower error. An earlier version of this table counted a page twice in group union mode with page summaries (fixed).

## Three tiers for prompts: replay with prompt tiles (2026-12-16)

`lod_replay.py --tile 32`: with `--group-union`, 32 consecutive queries share the union of their opened regions (pages), as the fused prompt path does. "Keys" are archived keys per 32-query tile and KV head (what the members kernel reads). Nanbeige 64K multikey dump, layers 22/28/34/40, last 64 queries, `--summary 2 --summary-gamma 0.75 --rank-err 0.5`, default region count. Three tiers: `--page-global --page-rest pages --page-pool union --page-budget B`.

| setting | keys / tile | err mean | p50 | p99 |
|---|---|---|---|---|
| two-tier rc4 | 5378 | 0.0599 | 0.0347 | 0.318 |
| two-tier rc8 (current `prefill_route=8`) | 10622 | 0.0468 | 0.0254 | 0.266 |
| two-tier rc16 | 17520 | 0.0354 | 0.0183 | 0.209 |
| rc16, best 32 pages | 5852 | 0.0440 | 0.0243 | 0.232 |
| rc16, best 64 pages | 9152 | 0.0394 | 0.0212 | 0.217 |
| rc16, best 64 pages, own pool | 10876 | 0.0382 | 0.0204 | 0.212 |
| rc32, best 64 pages | 10128 | 0.0333 | 0.0175 | 0.183 |
| rc32, best 128 pages | 14973 | 0.0289 | 0.0144 | 0.168 |

The tile union keeps most of the decode gain: at the current error, ~45% fewer keys (rc16 / 32 pages: 5852 vs 10622, err 0.0440 vs 0.0468); at the current key count, ~29% lower error (rc32 / 64 pages). Page scoring adds ~425 page logits per KV head and query (rc16), small next to the ~4K region logits. The members kernel is ~36% of a 128K ubatch, so the faster setting would save roughly 12-15% of prompt time.

## Three tiers on the GPU (decode, 2026-12-16)

`pages=B` (decode only, needs `group_union`): a routed region with more than 16 members is split into pages of 16 with their own mean key, key variance and mean value tables. The kv group's routed regions give the candidates (their pages, or the whole region when it has one page); every query head opens its best B candidates, the group reads the union of them as exact keys, and every closed candidate is one summary. Five kernels: candidates, page logits (one warp per candidate), top-B per head, segments, closed summaries (16 partial slots). With all candidates open the output is the same as two-tier (Nanbeige rc1 KL 0.235627 both).

Nanbeige4.3-3B Q6_K, Q8_0 KV. KL: 16K wikitext, decode path (`-b 1 -ub 1`). Speed: 32K passkey prompt, KV in VRAM, LoD prompt (`tile_union=1,prefill_route=8,table_q8=1`), 300 decoded tokens; all answers correct. sg32: `state_growth=32` (2x regions).

| setting | KL mean | median | top1 | decode t/s | prompt t/s |
|---|---|---|---|---|---|
| two-tier rc16 | 0.266 | 0.0061 | 0.899 | 40.1 | |
| two-tier rc32 | 0.215 | 0.0040 | 0.914 | 38.6 | 983 |
| two-tier rc32 sg32 | 0.198 | 0.0032 | 0.919 | 36.5 | 796 |
| three-tier rc64, 128 pages | 0.186 | 0.0029 | 0.923 | 36.5 | 919 |
| three-tier rc128, 128 pages | 0.183 | 0.0026 | 0.926 | 35.3 | 920 |
| two-tier rc64 sg32 | 0.161 | 0.0024 | 0.929 | 34.6 | 793 |
| three-tier rc128, 128 pages, sg32 | 0.144 | 0.0021 | 0.932 | 32.3 | |
| three-tier rc64, 170 pages | 0.182 | 0.0028 | 0.924 | 34.1 | 902 |
| three-tier rc128, 170 pages | 0.158 | 0.0024 | 0.929 | 32.6 | 882 |

With the KV cache in VRAM at 32K, three tiers are a small step ahead of two-tier at the same decode speed (0.186 vs 0.198 at 36.5 t/s), and the best KL (0.144) costs about 7% of decode speed against two-tier rc64 sg32. sg32 also costs prompt speed (about 800 vs 920-980 t/s).

Decode kernel time per layer at 32K (nsys, median): the first version (one block per kv head for all page work) took 565 us for pages alone (18.9 t/s). The five-kernel split and a binary search for the first segment of every exact-key split (the linear walk went through up to ~700 segments) brought three-tier rc128 sg32 to about 270 us per layer of LoD work (two-tier rc16: about 160 us): exact keys 66, region scores 45, closed region summaries 39, route 32, page logits 28, combine 17, page summaries 13, candidates 9, top-B 9, segments 7. The region tables are read at about 280-300 GB/s, so the sg32 kernels are near the bandwidth limit.

KV cache in RAM (`kv=host`, VRAM cache `cache=MiB` as noted), same prompt settings, 300 decoded tokens, one passkey prompt per depth, all answers correct:

| setting (16K KL) | 64K decode t/s | 64K prompt t/s | 128K decode t/s | 128K prompt t/s |
|---|---|---|---|---|
| two-tier rc16 (0.266), cache 5000 | 36.0 | 777 | 31.8 | 601 |
| two-tier rc32 sg32 (0.198), cache 4000 | 31.2 | 568 | | |
| three-tier rc64, 128 pages (0.186), cache 4000 / 3000 | 32.1 | 731 | 27.2 | 570 |
| two-tier rc64 sg32 (0.161), cache 4000 / 2500 | 29.2 | 566 | 20.7 | 436 |
| three-tier rc128, 128 pages, sg32 (0.144), cache 4000 / 2500 | 28.8 | 552 | 23.1 | 420 |

With the KV cache in RAM the smaller exact-key set counts more: at 128K three-tier rc128 sg32 is 12% faster than two-tier rc64 sg32 at lower KL, and at 64K three-tier rc64 matches two-tier rc32 sg32 in decode at lower KL and 29% faster prompts. sg32 needs more host RAM: the 128K three-tier sg32 run peaked at 34.5 GB (two-tier rc64 sg32: 26.2 GB); the host keeps sums of every region and of the last page of every region. At 128K, three-tier sg32 with a 4000 MiB VRAM cache does not fit in 16 GB.

VRAM cache in pages (68aa05d28): with three tiers the cache units are full pages and regions without pages (at most 16 members), one block of 16 slots each, ranked by decayed open counts; before, it held a prefix of each hot region's members, so the opened pages deep inside big regions were rarely cached. Output is the same with and without the cache (Nanbeige 3K KL bit-identical at cache 0 / 60 / 300 MiB). 128K, three-tier rc64, 128 pages:

| VRAM cache | region cache t/s | page cache t/s |
|---|---|---|
| none | 20.1 | |
| 500 MiB | 21.9 | 23.8 |
| 3000 MiB | 27.2 | 28.4 |

256K, KV in RAM, three-tier rc64 with 128 pages, page cache 2000 MiB: decode 23.1 t/s, prompt 399 t/s, passkey correct, 37.8 GB host RAM peak (two-tier rc16 with cache 2500: 25.2 t/s, prompt 430 t/s).

Retrieval at 128K with three tiers (rc64, 128 pages, KV in RAM, page cache 3000 MiB): 7/7 correct on the Nanbeige 126K passkey and multikey prompts (`tasks_nb_128k.jsonl`), about 226 s prompt each.

Host RAM (128K, three-tier rc128 sg32, KV in RAM, cache 2500): the per-region host arrays grew by doubling and kept a key variance copy that only the CPU path reads. Reserving them once for R_max regions (untouched pages stay unallocated) and computing the variance at upload time: peak 34.5 -> 26.7 GB (12.9 GB of it is the pinned KV cache). Output unchanged (bit-identical KL); decode 22.2 t/s, prompt 392 t/s (one run each, the earlier run had 420).

With `kv=host` the last-page sums of the regions are no longer kept on the host: when an update first touches a paged region, they are summed again from the page's rows in the pinned KV cache (at most 15 rows; the update's own keys are read from the same Q8_0 rows, so the result is bit-identical). Same 128K run: peak host RAM 26.7 -> 20.8 GB (12.9 GB pinned KV), prompt 400 t/s, decode 22.5 t/s. Two-tier with the same settings needs about the same host state now.

## Prompt pages (`prefill_pages=δ`, three tiers in the prompt path)

The fused prompt path can open pages instead of whole regions (needs `pages > 0` and `tile_union=1`). After the group union, a page kernel takes the union of the routed regions of each 32-query tile, scores the 16-key pages of those regions for every (query, head) row of the tile, and opens a page when its logit is within δ of the row's best routed region logit. Adjacent open pages merge into one segment for the members kernel; the closed pages of the routed regions are summarized one page each in the summary kernel. Regions whose page table is not up to date open whole; tiles with too many candidates fall back to whole regions.

The replay's δ does not carry over. With the threshold relative to the row's best page, δ=4 opened 90-100% of the candidate keys on the GPU at 64K (the open set is the union over 192 rows: 32 queries x 6 heads); δ=1 opened 15-30%. The threshold relative to the best routed region also needs one scoring pass over the pages instead of two.

Nanbeige, Q8_0 KV in VRAM; total GPU kernel time of a llama-bench run to 64K (prefill to depth plus one 2048-token ubatch, nsys), KL of the prompt path at 16K (`llama-lod-kld -b 2048`):

| prompt setting | GPU time | KL mean | KL median |
|---|---|---|---|
| route 8 (before) | 70.9 s | 0.200 | 0.0039 |
| route 16 | 82.0 s | 0.152 | 0.0028 |
| route 16, pages δ=3 | 69.8 s | 0.181 | 0.0032 |
| route 16, pages δ=4 | 74.4 s | 0.166 | 0.0029 |

With δ=3, the members kernel takes 5.4 s (route 8: 17.4 s), the page kernel 5.3 s, and the closed page summaries add about 3 s to the summary kernel. Route 16 selection costs 4 s more than route 8.

End to end at 128K (lod-gen, KV in RAM, decode three-tier rc64 128 pages with a 3000 MiB VRAM cache): prompt 695 t/s with route 8, 718 t/s with route 16 and δ=3, 691 t/s with δ=4; decode about 27 t/s in all three. Retrieval with δ=3: 7/7 correct on `tasks_nb_128k.jsonl` (prompt 718-725 t/s).

## KV cache types

The LoD kernels also read BF16, Q4_0, Q4_1, Q5_0 and IQ4_NL caches (K and V of the same type; F32, F16, Q8_0 and Q5_1 can still be mixed). CUDA copies IQ4_NL to F32 for the region update. Smoke tests only (0.8B and Nanbeige, prompt and decode, KV in VRAM and in RAM): all run, KL is in the expected range for the cache precision.

The VRAM cache fill op wrote 9 op params into the 8 free slots, so its slot count came from outside the array; with many slots per layer (small rows or a large cache at short context) rows went to the wrong slots. Fixed in 7cc65d718: q4_0 with `cache=256` and q8_0 with `cache=600` now give the same KL as without the cache.

## Opened regions vs speed and KL (2026-12-17)

Nanbeige decode (lod-gen, `LOD_GEN_BENCH=128`), spec `summary=diag,summary_gamma=0.75,route_err=1,group_union=1,tile_union=1,prefill_route=16,prefill_pages=3` plus the setting below. All retrieval answers correct.

| setting | 64K, KV in VRAM (t/s) | 128K, KV in RAM, `table_q8=1,cache=3000` (t/s) |
|---|---|---|
| dense | 11.1 | - |
| route_count=16 | 34.5 | - |
| route_count=32 | 31.5 | 23.3 |
| route_count=64 | 30.2 | - |
| route_count=64,pages=128 | 30.7 | 25.7 |
| route_count=64,pages=170 | 29.1 | 24.6 |
| route_count=128,pages=128 | 28.4 | - |
| route_count=128,pages=170 | 27.5 | 23.3 |

Qwen3.5-0.8B end-to-end KL to dense (lod_e2e.py, HF model, last 2048 positions of 4 held-out Qwen3.5-27B chats, open-all floor 0.0007):

| setting | KL |
|---|---|
| route_count=16 | 0.00536 |
| route_count=32 | 0.00283 |
| route_count=32, 8 representatives per region | 0.00220 |
| route_count=32, static summary weights (lod_adapt) | 0.00233 |
| same, then 3 epochs end to end | 0.00217 |
| route_count=64 | 0.00157 |
| route_count=64, 8 representatives | 0.00131 |

Qwen3.5-0.8B prompt path (llama-lod-kld, -b 2048, first ~39K tokens of chat0 / chat3; llama-bench pp2048 at depth 32K, dense 10313 t/s). `prefill_pages` needs `pages=` too, else no page tables exist and it does nothing.

| setting | KL chat0 | KL chat3 | pp2048@32K (t/s) |
|---|---|---|---|
| prefill_route=8 | 0.00418 | 0.00511 | 9198 |
| prefill_route=16 | 0.00250 | 0.00293 | 8286 |
| prefill_route=16,pages=128,prefill_pages=3 | 0.00283 | 0.00321 | 9067 |
| prefill_route=32 | 0.00172 | 0.00185 | 7155 |
| prefill_route=32,pages=128,prefill_pages=3 | 0.00214 | 0.00218 | 7911 |
| prefill_route=64 | 0.00134 | 0.00149 | 7013 |

On the 0.8B at 32K the LoD prompt path is slower than dense flash attention in all settings; at this depth its attention is cheap.

Routing recall (Qwen3.5-0.8B, 4 held-out chats). A routing score trained for heavy-key recall from per-region statistics (lod_adapt.py `--route-target recall`, plus a max member key norm feature) does not help: heavy recall 0.9811 -> 0.9817 at route_count=32, and a rank-16 query transform overfits (0.9704). Two-stage routing does: score all regions as now, then rescore only the best m x route_count by max(base, best of 8 representative members) (lod_route.py `--rerank`, lod_e2e.py `--rerank`).

| routing | heavy recall rc16 | heavy recall rc32 | KL rc32 | KL rc64 |
|---|---|---|---|---|
| base | 0.938 | 0.971 | 0.00283 | 0.00157 |
| 8 reps, best 2 x rc | 0.958 | 0.983 | 0.00244 | - |
| 8 reps, best 4 x rc | 0.969 | 0.988 | 0.00226 | 0.00133 |
| 8 reps, all regions | 0.977 | 0.991 | 0.00220 | 0.00131 |

## Nanbeige per-layer error (2026-12-17)

Nanbeige4.3-3B Q6_K, defaults (`LLAMA_LOD=1`), prompt path, tail of a held-out Qwen3.5-27B document-QA chat (28.8K tokens, Nanbeige chat template), scored on 26.8K positions.

Noise: dense with flash attention vs without (F16 KV, 16K) gives KL mean 0.072, median 0.0012. The mean comes from ~1% of positions (73% of the mean from the top 1%), where the dense model's NLL of the next token is ~12 and top-1 flips. The same positions dominate for LoD. Use median and top-1 to rank settings on this model.

| LoD on | KL mean | median | top1 |
|---|---|---|---|
| all layers | 0.329 | 0.00596 | 0.894 |
| first loop (0-21) | 0.314 | 0.00389 | 0.900 |
| second loop (22-43) | 0.030 | 0.00266 | 0.954 |
| all, open_all (floor) | 0.103 | 0.00225 | 0.941 |

Per layer (LoD on one layer, minus the same layer with open_all), median excess x1e4: layer 0 4.5, 1 5.4, 2 2.5, 3 1.8, 4 1.4, 8 1.9, 11 1.1; other first-loop layers 0.1-1.1; second loop 0-1.8. Sum: first loop 0.0027, second loop 0.0015.

Replay of nb_mk4 (64K, last 64 queries, route 64): layer 0 keys collapse into a few regions of up to 13.7K keys; regions over max_region_size (1024) never open, so heavy recall is 0.68 and err 0.49 (layer 1 0.15, layer 2 0.07, layer 20 0.03). Splitting regions at 1024 keys gives err 0.05 but opens 39K keys per query; a size penalty on the assignment (resist 0.02-0.1) gives err 0.14-0.22. Layer 0 attention is broad, keep it dense.

More prompt routing does not fix the early layers: `pr_layers=0-2/32` median 0.00571, all layers 32: 0.00548.

| dense layers | KL mean | median | top1 | pp2048 @64K (t/s) |
|---|---|---|---|---|
| none | 0.329 | 0.00596 | 0.894 | 736 |
| 0 | 0.303 | 0.00542 | 0.897 | 711 |
| 0-1 | 0.248 | 0.00496 | 0.905 | |
| 0-2 | 0.210 | 0.00458 | 0.912 | 692 |
| 0-4 | 0.174 | 0.00414 | 0.919 | 666 |
| all (dense) | | | | 375 |

Default since then: `dense_first=-1` (first n_attn/12 attention layers dense: 0-2 on Nanbeige, none on Qwen3.5-0.8B). With `kv=host` the dense layers keep their KV cache in VRAM. Nanbeige 126K passkey, `table_q8=1,kv=host,cache=3000`: dense_first auto: prompt 669 t/s, decode 22.0 t/s, correct; dense_first=0: 716 t/s, 27.3 t/s, correct.

Summary adapter on Nanbeige (`lod_adapt.py --stages summary --route-count 64 --q-stride 32`), layers 3, 4, 8, 11, trained on 4 Qwen3.5-27B document-QA chats (Nanbeige template, 42-60K tokens), evaluated on 2 held-out chats. Attention output error vs dense: 0.0438 -> 0.0368 (-16%); per layer 3: 0.0566 -> 0.0482, 4: 0.0506 -> 0.0420, 8: 0.0428 -> 0.0368, 11: 0.0252 -> 0.0200. Heavy recall 0.998, so routing is not the problem in these layers. Not in the kernels yet, so no KL.

## Dense layers with an f16 cache (2026-12-18)

The GPU flash attention decode reads a q8_0 cache once per query head (vec kernel), an f16 cache once per kv group (mma kernel). Fully dense Nanbeige at 32K: q8_0 18.4 t/s, f16 28.7 t/s. `dense_f16=1` (default) gives the `dense_first` layers an f16 cache.

Nanbeige 64K, kv=host, table_q8=1, cache=3000, decode t/s (repeats 2-3): dense_first auto + f16 28.3, auto + q8_0 26.4, dense_first=0 29.5. KL (tail3, 32K, prompt path): f16 mean 0.2132 / median 0.00464, q8_0 0.2104 / 0.00458 (noise). VRAM cost at 128K: +0.8 GB.

Nanbeige 128K passkey, kv=host, table_q8=1, cache=3000: f16 pp 676 / tg 24.5 t/s, `dense_f16=0` 664 / 22.0, `dense_first=0` 716 / 27.3; all correct.

## Static summary adapter in the kernels (2026-12-18)

`summary_file=` scales the key variance tables per (layer, kv head, dim) on the host, so every kernel path uses it (routing too, through `route_err`). The ln(n) weight is left at 1: fixing it in training changes the eval error from 0.0368 to 0.0369 (Nanbeige layers 3,4,8,11).

KL, prompt path, 32K, held-out chats. The adapter does not help in the real path:

| model, chat | spec | KL mean | median |
|---|---|---|---|
| Nanbeige, chat 3 | default | 0.2132 | 0.00464 |
| | + summary_file (layers 3,4,8,11) | 0.2196 | 0.00478 |
| | + summary_file, summary_pages=0 | 0.2188 | 0.00480 |
| 0.8B, chat 0 | default | 0.00229 | 0.00135 |
| | + summary_file (static, all 6 layers) | 0.00243 | 0.00141 |
| | + summary_file, summary_pages=0 | 0.00247 | 0.00144 |
| | route_err=0 | 0.00262 | 0.00146 |
| | route_err=0 + summary_file | 0.00276 | 0.00154 |
| | route 16, no pages (two-tier) | 0.00209 | 0.00131 |
| | route 16, no pages + summary_file | 0.00219 | 0.00136 |
| 0.8B, chat 3 | default | 0.00298 | 0.00146 |
| | + summary_file | 0.00299 | 0.00149 |

The per-layer output error the trainer minimizes (-16% on Nanbeige) does not carry over to KL.

## Rejected: psel + psum fusion (2026-12-18)

Idea: psel scores every region for routing, psum scores them again for the closed summaries. A fused psel summed the mean values of all regions flash-style while routing (running max moved only by more than 10, so the subtracted terms match bit for bit), then subtracted the regions the 32-query tile opens. Numerically equivalent: closed mass error vs total summary mass max 3.5e-6, mean 2e-7 (Nanbeige 10K).

Upper bound from skipping psum's scoring: pp2048 @ 64K 737 -> 872 t/s. Measured: 659 t/s (slower). With 384 threads (6 query heads x 32 queries) the kernel is capped at 168 registers; the 64-register value accumulator goes to local memory (ncu: 4.4 GB DRAM writes per call, L2 read sectors 33M -> 193M). 16-query tiles fit in registers but halve occupancy and double the table reads.

## Region count (`state_growth`, 2026-12-18)

R = state_growth * sqrt(n) regions per kv head; routing and summary cost per query scale with R. Same route counts, prompt path, 32K:

| state_growth | 0.8B chat0 KL mean / median | Nanbeige tail3 KL mean / median / top1 | Nanbeige pp2048 @ 64K |
|---|---|---|---|
| 16 (default) | 0.00229 / 0.00135 | 0.2132 / 0.00464 / 0.911 | 730 |
| 12 | 0.00249 / 0.00137 | | 770 |
| 8 | 0.00235 / 0.00136 | 0.2541 / 0.00597 / 0.900 | 826 |
| 6 | 0.00253 / 0.00136 | 0.2797 / 0.00708 / 0.894 | |

The 0.8B does not see the coarser regions, Nanbeige loses 29% median KL at 8. Decode speed is unchanged. Default stays 16.

## KV cache cut and state load (2026-12-18)

A cut of the cache end (`llama_memory_seq_rm`, e.g. a server that reuses a prompt prefix) or a state load used to leave the regions stale. Now:

- if the regions cover only kept positions (cut after the archived part, or a load whose covered K rows hash the same), they stay; kv=host reloads the ring from the host cache;
- else the regions are rebuilt from the kept positions, with the same steps as a prompt in 2048-token ubatches (at the load itself for a state load, so the next ubatch does not pay it). Cost at 64K: about 10 s on Nanbeige.

kv=host: prompt ubatches that fit the ring no longer store into the host cache from the graph (F32 rows to the CPU, quantized there); flush() copies the ring rows. The CPU and CUDA q8_0 quantizers differ in a few bytes per 2048 rows, so before this a key changed slightly when it left the ring, and a rebuild could not match.

`lod-kld` with `LOD_KLD_ROLLBACK=8192` (real tokens to 8192, other tokens after them, cut back to 8192) vs `LOD_KLD_START=8192`, Nanbeige tail3 16K:

| spec | normal | rollback, 8192 other tokens (rebuild) | rollback, 300 other tokens (no rebuild) |
|---|---|---|---|
| default | 0.281462 / 0.004208 | same bits | same bits |
| kv=host,table_q8=1,cache=1000 | 0.287948 / 0.004507 | same bits | same bits |

The kv=host store change moved Nanbeige KL from 0.2929 / 0.00440 to 0.2879 / 0.00451 (noise for this model); the 0.8B is unchanged (0.002613 / 0.001587). llama-bench at 64K, kv=host: pp2048 682, tg32 31.0 t/s (the depth state is loaded before each repeat and keeps its regions).

## Decode with the KV cache in host RAM over long replies (2026-12-18)

llama-bench tg decodes random tokens; with kv=host it showed tg64 21-25 t/s at 64K (VRAM 29.9). Real text (`llama-lod-gen`, LOD_GEN_BENCH=640, greedy, `tg_win` = t/s of every 64 tokens), Nanbeige 64K passkey:

| KV cache | t/s over 640 | first 64 | later windows |
|---|---|---|---|
| VRAM (`LLAMA_LOD=1`) | 32.1 | 31.2 | 30.7-33.5 |
| host, cache=0 | 22.4 | 21.3 | 21.0-24.6 |
| host, cache=3000 | 31.5 | 27.0 | 30.7-33.6 |

With the VRAM cache, decode matches the all-VRAM speed after the first refresh. The exact kernel at 64K (nsys, per layer and token): VRAM 83 us, host without cache 440 us. First cache refresh after 4 tokens instead of 16 (then doubling up to cache_every): first window 27.0 -> 29.0 t/s; after every token 28.8.

128K (132K prompt), cache=3000: 26.9 t/s over 640, windows 23.8-28.2. cache=4500 and 6000 do not fit next to the 1.9 GB prompt compute buffer.

## Accuracy by domain, assistant tokens (2026-12-18)

Prompt path, `LLAMA_LOD=1` vs dense, q8_0 KV, `-c 20480`, positions 8192.. scored (`--no-escape`: llama-tokenize and `-f` unescape `\'` otherwise). Texts (`runs/lod/acc/render_eval.py`, chat template of each model): agent sessions (DeepSeek-V4 and GLM-5.2 pi sessions, tool calls and results), UltraChat chats chained to 100-150K characters, wikitext. Assistant tokens: from `<|im_start|>assistant\n` through `<|im_end|>` (`score_asst.py` on the `LOD_KLD_DUMP` per-position KL).

| model | text | assistant KL mean | median | top1 | other tokens KL mean |
|---|---|---|---|---|---|
| 0.8B | agent DeepSeek x4 | 0.0005-0.0021 | 0.000004-0.00066 | 98.3-99.5% | 0.0016-0.0025 |
| 0.8B | agent GLM x2 | 0.0010-0.0014 | 0.00004-0.0005 | 98.6-99.1% | 0.0006-0.0010 |
| 0.8B | chat x4 | 0.0011-0.0012 | 0.0007-0.0008 | 97.9-98.6% | 0.0014-0.0019 |
| 0.8B | wikitext x2 (all tokens) | 0.0017-0.0021 | 0.0010-0.0011 | 97.8% | |
| Nanbeige | agent DeepSeek x4 | 0.0010-0.0032 | 0.000001-0.0006 | 98.1-99.4% | 0.16-0.49 |
| Nanbeige | agent GLM x2 | 0.0020 | 0.00002-0.00004 | 98.6-98.9% | 0.11-0.23 |
| Nanbeige | chat x4 | 0.0032-0.0040 | 0.0016-0.0023 | 97.3-97.9% | 0.015-0.034 |
| Nanbeige | wikitext x2 (all tokens) | 0.19-0.34 | 0.006-0.007 | 88.7-90.6% | |

Nanbeige's large KL is on text it would not write (tool results, user turns, wikitext); on its own replies LoD is as close to dense as on the 0.8B.

## Open traces: which archived keys are read (2026-12-18)

`open_trace=FILE` counts, per key and KV head, the queries that read the key exactly (prompt and decode kernels); `examples/lod/lod_open_trace.py` reports pages (16 members of a region in member order).

- 0.8B, 16K prompts of five domains + 1024 decoded tokens: 3-7% of keys are never opened in the prompt; a decoded token reads about 8% of the pages, 1024 tokens touch 75%. Prompt counts predict decode reads poorly (the 50% of pages least opened in the prompt get 36-59% of decode reads).
- Nanbeige, 92K agent prompt, kv=host cache=3000 + 1024 decoded tokens: 56% of pages are not read in 1024 tokens; 90% of reads land in 17.8% of keys; the newest 20% of keys get 59% of reads, the oldest 40% get 10%.

About 89K page reads per token (41 layers x 8 heads x ~270), ~9K of them in the oldest 40% of keys: SSD eviction does not fit (a cold read every token), a lower-precision RAM tier for old keys does.

## KV cache types with LoD (2026-12-18)

`lod-kld` with `LOD_KLD_CTK`/`LOD_KLD_CTV` (cache types of the LoD context; the dense reference stays q8_0). KL mean over all scored tokens, one text per domain:

| model | KV | agent | chat | wikitext | docqa |
|---|---|---|---|---|---|
| 0.8B | dense q5_1 | 0.0020 | 0.0026 | 0.0026 | 0.0031 |
| 0.8B | dense q5_0 | 0.0023 | 0.0030 | 0.0031 | 0.0037 |
| 0.8B | dense q4_1 | 0.0062 | 0.0078 | 0.0083 | 0.0097 |
| 0.8B | dense q4_0 | 0.0074 | 0.0095 | 0.0100 | 0.0118 |
| 0.8B | LoD q8_0 | 0.0022 | 0.0013 | 0.0017 | 0.0025 |
| 0.8B | LoD q5_1 | 0.0034 | 0.0031 | 0.0035 | 0.0048 |
| 0.8B | LoD q5_0 | 0.0042 | 0.0034 | 0.0041 | 0.0056 |
| 0.8B | LoD q4_1 | 0.0076 | 0.0087 | 0.0092 | 0.0113 |
| 0.8B | LoD q4_0 | 0.0089 | 0.0097 | 0.0108 | 0.0132 |
| 0.8B | LoD iq4_nl | 0.0075 | 0.0087 | | 0.0135 |
| Nanbeige | dense q5_1 | 0.0149 | 0.0123 | 0.255 | 0.323 |
| Nanbeige | dense q5_0 | 0.0175 | 0.0145 | 0.284 | 0.355 |
| Nanbeige | dense q4_1 | 0.0329 | 0.0407 | 0.442 | 0.578 |
| Nanbeige | dense q4_0 | 0.0349 | 0.0493 | 0.478 | 0.625 |
| Nanbeige | LoD q8_0 | 0.0107 | 0.0076 | 0.192 | 0.252 |
| Nanbeige | LoD q5_1 | 0.0178 | 0.0129 | 0.254 | 0.348 |
| Nanbeige | LoD q5_0 | 0.0152 | 0.0143 | 0.292 | 0.377 |
| Nanbeige | LoD q4_1 | 0.0344 | 0.0300 | 0.396 | 0.526 |
| Nanbeige | LoD q4_0 | 0.0335 | 0.0407 | 0.440 | 0.555 |
| Nanbeige | LoD iq4_nl | 0.0300 | 0.0287 | 0.402 | 0.521 |

4-bit KV costs 3-5x the LoD error. On Nanbeige, LoD at q8_0 is closer to dense than dense at q5_x, and LoD adds about nothing on top of a quantized cache.

## Page-relative KV quantization and region-stat compression, offline (2026-12-18)

`runs/lod/acc/quant_sweep.py` on the 0.8B dump of a 59K chat (6 attention layers, 128 queries from the last 2048 positions, Hadamard-rotated like llama.cpp) with the real LoD regions of the same text (`open_trace`). Error: dense attention output |o_q - o| / |o|. Only keys in full LoD pages (16 members) are coded; the others (62% of keys are in full pages at 59K: partial pages and the recent tail) stay q8_0 in every row, so bits/value counts them at 8.5.

| scheme | bits/value | error |
|---|---|---|
| q8_0 | 8.50 | 0.0031 |
| q5_1 / q5_0 | 6.95 / 6.64 | 0.0057 / 0.0062 |
| q4_1 / q4_0 | 6.33 / 6.02 | 0.0095 / 0.0101 |
| 3-bit block-32 | 5.40 | 0.0193 |
| q4_0 levels fitted per layer (Lloyd) | 6.02 | 0.0122 |
| transform coding (KLT, bits by variance, score-weighted for K), 4 / 3 bits | 5.71 / 5.09 | 0.080 / 0.091 |
| minus block-of-16-positions mean (f16), q4_0 | 6.64 | 0.0074 |
| minus k-means-16 mean (f16), q4_0 | 6.64 | 0.0068 |
| minus LoD page mean (f16), q4_0 | 6.64 | 0.0070 |
| minus LoD page mean (q8_0), q4_0 / 3-bit / 2-bit | 6.35 / 5.73 / 5.11 | 0.0070 / 0.0121 / 0.0235 |
| minus LoD page mean (q8_0), per-page per-dimension scale, 4 / 3 bits | 6.66 / 6.04 | 0.0067 / 0.0121 |
| minus LoD page mean (q8_0), transform coding 4 / 3 / 2 bits | 6.04 / 5.42 / 4.80 | 0.0086 / 0.0132 / 0.0214 |

Subtracting a local mean saves about 0.3-0.5 bits per value at the same error, and the grouping hardly matters (consecutive positions do almost as well as LoD pages: the gain is the removed channel offset). Transform coding is the best below 4 bits but only with the mean removed (heavy tails otherwise). No quantizer change gets 3-bit keys near q4_0. Not worth a kernel yet.

Region statistics (stats part of the same script): LoD-like attention (top-64 regions exact by summary logit, gamma 0.75, the rest from summaries) with compressed statistics vs fp32 sums. LoD's own error vs dense here is 0.0153.

| statistics | bytes/region (dk=256) | added error |
|---|---|---|
| fp32 sums (key, squared key, value) | 3072 | 0 |
| f16 mean, variance, value mean | 1536 | 0.00001 |
| same, f16 running means (Welford, members in order) | 1536 | 0.00003 |
| bf16 | 1536 | 0.00009 |
| q8_0 means + f16 variance | 1056 | 0.00024 |
| q8_0 means + 8-bit log variance | 800 | 0.00026 |
| q8_0 means + 4-bit log variance | 672 | 0.0026 |
| q8_0 means, no variance | 544 | 0.0111 |

Implemented the f16 row: the host keeps per region the mean key, key variance and mean value in f16 (Welford update; was fp32 sums of keys, squared keys and values), and the same for the last page of a paged region. KL vs the fp32 build: prompt path 0.8B chat 0.001281 / 0.001295, Nanbeige chat 0.007969 / 0.007647, Nanbeige kv=host 0.007823 / 0.008339; decode (0.8B, 4 texts) 0.000470 / 0.000438, 0.000416 / 0.000441, 0.000453 / 0.000481, 0.000471 / 0.000472 (noise). Nanbeige 128K, kv=host, cache=1500: peak RSS 18.6 -> 17.1 GB, pp 641 / 666, tg 23.3 / 22.1 t/s. At 256K the region state goes from about 4.1 to 2.1 GB.

## Low-precision tier for old keys (`kv_old` test option, 2026-12-18)

kv=host, `kv_old=F,kv_old_type=T,kv_old_skip=S`: before each ubatch, the host K/V rows of positions from S up to F x position (and older than the VRAM ring, W = 4096) are rounded through T in place (q8_0 -> T -> q8_0). This measures the accuracy of such a tier without new storage. Prompt path KL vs dense, baseline is kv=host without rounding.

`-c 20480`, positions 8192.. scored (all tokens / assistant tokens):

| tier | 0.8B chat | 0.8B agent | Nanbeige chat | Nanbeige agent |
|---|---|---|---|---|
| none | 0.00132 / 0.00127 | 0.00250 / 0.00250 | 0.0078 / 0.0039 | 0.0085 / 0.0032 |
| oldest 40% q4_0 | 0.00201 / 0.00174 | 0.00291 / 0.00290 | 0.0105 / 0.0054 | 0.0131 / 0.0047 |
| oldest 80% q4_0 | 0.00217 / 0.00187 | 0.00318 / 0.00318 | 0.0104 / 0.0054 | 0.0140 / 0.0048 |
| oldest 60% q5_0 | 0.00157 / 0.00139 | 0.00275 / 0.00276 | 0.0089 / 0.0045 | 0.0108 / 0.0036 |
| oldest 80% q4_0, first 64 kept | 0.00142 | 0.00284 | 0.0085 | 0.0102 |
| oldest 80% q4_0, first 1024 kept | 0.00143 | 0.00316 | 0.0086 | 0.0108 |
| all but ring q4_1, first 64 kept | 0.00145 | 0.00311 | 0.0083 | 0.0134 |
| all but ring iq4_nl, first 64 kept | 0.00136 | 0.00308 | 0.0082 | 0.0136 |

Most of the 4-bit damage is the first positions (attention sink): keeping 64 of them at q8_0 brings an 80% q4_0 tier to +8-20% KL.

Long document-QA chats (answers at the end), first 64 kept, all tokens / assistant tokens:

| tier | 0.8B 59K (scored 51200..) | Nanbeige 60K (scored 52224.., -ub 1024) |
|---|---|---|
| none | 0.00731 / 0.00666 | 0.405 / 0.0113 |
| all but ring q4_0 | 0.00796 / 0.01003 | 0.448 / 0.0150 |
| oldest 80% q4_0 | 0.00803 / 0.00968 | 0.444 / 0.0154 |
| oldest 50% q4_0 | 0.00740 / 0.00881 | 0.429 / 0.0162 |

At 60K the whole text moves only ~10%, but the answers (about 1060 tokens each, so noisy) move 30-50%: retrieval reads old keys exactly. All-but-ring q4_0 would cut the Nanbeige 256K host KV from about 23.4 to 12.6 GB.

### Hot keys promoted back (`kv_old_promote=T`)

Emulation of a cold tier that promotes keys on use: the rounded rows' original values are kept aside; after each decoded token, the rounded rows of keys read exactly by that token get their original values back, and a key not read for T decoded tokens is rounded again. `lod-kld` with `LOD_KLD_DECODE_FROM` (positions from there on one token per batch, decode kernels). Long document-QA chats, q4_0 for all but the first 64 positions and the ring, last ~6K tokens decoded and scored. Rows are (key, KV head) pairs; hot share is of the rounded rows, averaged over the decoded tokens.

| tier | Nanbeige 60K all / assistant KL | rows promoted / token | hot share | 0.8B 59K all / assistant KL | rows / token | hot share |
|---|---|---|---|---|---|---|
| none | 0.2460 / 0.00730 | | | 0.00433 / 0.00266 | | |
| q4_0, no promotion | 0.2542 / 0.01167 | | | 0.00576 / 0.00622 | | |
| q4_0, T = 64 | 0.2484 / 0.00724 | 31487 | 0.31 | 0.00456 / 0.00275 | 1042 | 0.26 |
| q4_0, T = 256 | 0.2494 / 0.00724 | 10844 | 0.48 | 0.00460 / 0.00288 | 393 | 0.43 |
| q4_0, T = 1024 | 0.2426 / 0.00707 | 4012 | 0.66 | 0.00465 / 0.00311 | 149 | 0.60 |

The first read of a key at q4_0 costs nothing measurable; the loss came from keys read again and again (an answer rereads its passage). With T = 64 the answers are back at the q8_0 level. The cost: Nanbeige promotes ~31K rows (~2K 16-key pages, ~8.6 MB of q8_0 K+V) per token, and a third of the old rows is hot at any time.

### Permanent tiers by read rate (`kv_imp=P`), and 5-bit

`kv_imp=P`: every `kv_imp_every` (64) positions, the old rows (after the first 64, older than the ring) are ranked by exact reads per query since the key was written, and the least read are rounded through `kv_old_type` for good until a share P of them is rounded. Same 0.8B 59K document-QA decode test as above (all tokens / assistant tokens; baseline 0.00433 / 0.00266):

| tier | all KL | answer KL |
|---|---|---|
| q4_0, least read 50% | 0.00478 | 0.00445 |
| q4_0, oldest 50% | 0.00486 | 0.00533 |
| q4_0, least read 80% | 0.00490 | 0.00536 |
| q4_0, oldest 80% | 0.00516 | 0.00578 |
| q4_0, all old rows | 0.00576 | 0.00622 |
| q5_0, least read 80% | 0.00447 | 0.00335 |
| q5_0, all old rows | 0.00456 | 0.00397 |
| q5_1, all old rows | 0.00431 | 0.00337 |

Read rate beats age, but the keys an answer needs were cold before the answer, so no permanent 4-bit choice comes near the q4_0 + promotion result (0.00275). Permanent 5-bit costs +26-49% on the answers here (one chat, ~1055 answer tokens).

### Low-rank score correction for quantized keys (offline)

`runs/lod/acc/score_corr.py`: per layer and KV head, U = top-r eigenvectors of the query second moment (other chat); each key keeps c = U^T (k - k_q) in f16 and the score adds (U^T q).c. 0.8B chat dump, K quantized, V q8_0, dense attention error: the top 8 / 32 eigenvectors hold only 50% / 68% of the (post-RoPE) query energy, so the correction removes 8-28% of the error. q4_0 + r=16 (5.5 bits) 0.0250 vs q5_0 (5.5 bits) 0.0158: not worth it on post-RoPE keys.

### LOCKS-style low-rank region summaries (offline)

`runs/lod/acc/locks_sim.py`: per region the mean key, a rank-r basis of the centered keys and each key's r coefficients; region logit = log-sum-exp of the reconstructed key logits, used for routing (top route_count regions exact) and for the closed regions' mass (times their mean value). 0.8B 59K chat dump, real LoD regions (`open_trace`), attention error vs exact:

| regions (state_growth), opened | mean size | diag (now) | rank 4 | rank 8 | exact per-key logits |
|---|---|---|---|---|---|
| 16, 64 | 14.9 | 0.0153 | 0.0129 | 0.0085 | 0.0067 |
| 32, 128 | 7.5 | 0.0110 | 0.0072 | 0.0048 | 0.0046 |
| 64, 256 | 3.7 | 0.0072 | 0.0035 | 0.0026 | 0.0028 |

Floats per region: diag 3 dk, rank r (2 + r) dk + r x size. At equal summary memory more regions with the diag summary win: 2x regions diag (1536 floats per original region) 0.0110 vs rank 4 (1596) 0.0129; 4x regions diag (3072) 0.0072 vs rank 8 (2680) 0.0085. Rank r also costs r x dk per region in routing. The gain is in routing (rank 4 routing + diag closed: 0.0127).

## Qwen4 35B-A3B: QSA KV cache in host memory (`LLAMA_KV_SPARSE_HOST=1`)

Qwen4 has 10 QSA layers (2 KV heads x 256) and 30 Gated DeltaNet layers. QSA picks 512 blocks of 4 cells per token with its own indexer, so a decode reads ~2.3K cells per layer. With `LLAMA_KV_SPARSE_HOST=1` the QSA K/V live in pinned host memory: the GPU quantizes new rows and writes them there (`ggml_internal_host_scatter`), a decode gathers only the selected cells into a device buffer shared by the QSA layers, a prompt ubatch gathers the whole cache. The indexer cache stays in VRAM. Output is bit-identical to the normal path (q8_0 and f16 KV, prompt and decode KL exactly 0).

Q4_K_M, `-ncmoe 28 -fa on -ctk q8_0 -ctv q8_0 -ub 2048`, RTX A4000, llama-completion on real text:

| prompt | KV | prompt t/s (whole prompt) | decode t/s | VRAM |
|---|---|---|---|---|
| 127K | VRAM | 1553 | 45.5 | |
| 127K | host | 1516 | 42.4 | |
| 513K | VRAM | out of memory (KV allocation) | | |
| 513K | host | 1074 | 35.6 | 12.2 GB |

The root disk is an HDD: warm the model into page cache with one sequential read and keep mmap, or runs stall on page faults (looks CPU-bound, the GPU idles).

### Prompt and selection speedups (2026-12-19)

Same setup, KV in host memory, whole-prompt speed on real text. Each row adds one change to the row above:

| change | 127K prompt | 127K decode | 513K prompt | 513K decode | VRAM peak (513K) |
|---|---|---|---|---|---|
| start (ub 2048) | 1516 | 42.4 | 1074 | 35.6 | 12.2 GB |
| tensor core indexer kernel (4 heads x 128) | 1539 | 45.0 | | | |
| ub 4096 | 1994 | | 1699 | 36.7 | 14.0 GB |
| pool mask built on the device from per-token ranges | | | 1727 | | |
| logits for one output, ub 8192, selection scored in 256 MB chunks | 2396 | 44.7 | 1890 | 36.8 | 13.9 GB |
| next QSA layer's host KV copied during the layers before it, top-k in 3 reads | | | 1974 | 36.3 | 13.9 GB |

- Indexer kernel: 65536 keys x 2048 tokens, 31 ms -> 5-6 ms (f32 keys), 32 ms -> ~5 ms (q8_0). Its fp16 products change the scores a little: KL 0.0030 vs the fp32 kernel (98.7% same top token). The reference model runs in bf16.
- Output logits: `llama-completion` reserved logits for every token of a ubatch (3.9 GB at ub 4096, 248K vocab); it now reserves one per sequence. ub 16384 still runs out of memory in the cuBLAS pool.
- Range mask and chunking: bit-identical to the full mask; chunked vs unchunked selection KL 8e-6 (top-k ties).
- KV prefetch: bit-identical. Top-k: the same picks (checked against a lowest-column tie rule on causal, tie-heavy data, and all CUDA op tests), but a different list order: KL 0.0010 vs before, 99.3% same top token.
- At 400K depth (ub 4096, before the last row) one ubatch took ~2.4 s: expert uploads ~0.5 s of H2D per ubatch on the main stream, MoE mmq ~0.45 s, host KV copy ~0.22 s with nothing overlapping it, top-k ~0.28 s, indexer ~0.16 s, FA ~0.15 s, row lists ~0.07 s.
- Memory: a 513K run keeps ~8 GB of 64 GB free with the 31 GB model in page cache; anything that pushes the model out of the cache (KL runs with large logits files, builds) makes the next run read experts from the HDD. Warm it and check with `fincore` right before a run. A plain `cat` can fail when memory is fragmented (8 MB read-ahead wants large free blocks, kswapd evicts the file while it is read): use queued `posix_fadvise(WILLNEED)` after `FADV_RANDOM`, or load with `-lm dio`.
- Top-k race: the radix top-k of 2026-12-19 (370a3634c) could pick wrong cells and gave different results between equal runs. Fixed 2026-12-25 (b8c4d21ee). KL numbers of sparse attention models from the builds between are suspect, speed numbers are not.

### Pinned experts and the expert cache at 512K (2026-12-26)

Qwen4-35B-A3B-Chiseled IQ4_XS, llama-server, `-c 524288 -np 1 -b 8192 -ub 8192 -fa on -ngl 99 -ncmoe 99 -ctk q8_0 -ctv q8_0 -lm dio -lzm off --cache-ram 0`, RTX A4000 (also drives the display, VRAM is the whole GPU), one run per cell, prompt / decode t/s:

| KV | `--moe-cache-mib` | 19K prompt | 124K prompt | 500K prompt | VRAM peak |
|---|---|---|---|---|---|
| host | 6300 | 2765 / 69.5 | 2538 / 61.6 | 2051 / 47.4 | 15.0 GB |
| host | 7000 | 2563 / 69.9 | 2613 / 63.5 | 2107 / 48.0 | 15.8 GB |
| VRAM | 1900 | 2567 / 60.6 | 2493 / 54.1 | 2084 / 44.1 | 15.8 GB |
| VRAM | 2500 | 2608 / 63.0 | 2557 / 58.6 | out of memory | |

- Same output text in all setups at each length. Recall of four codes placed in the prompt: 4/4 at 124K, 3/4 at 500K (the one at 30% depth is missing with both KV placements).
- `-lm dio` puts the CPU experts in pinned RAM, which the in-graph expert cache lookup needs. With mmap they are never pinned on this machine: 1293 t/s prompt, 55-62 decode against 2350 / 77 (32K context, ub 4096, cache 6000).
- `-lzm off` keeps the 11.5 GB per-layer embedding table in RAM, else it is read from disk on demand.
- Built-in MTP (`--spec-type draft-mtp --spec-draft-n-max N`), 32K context, ub 4096, cache 8500, code / math / prose decode t/s: none 86 / 86 / 86, N=1 105 / 108 / 96, N=2 126 / 119 / 97, N=3 124 / 122 / 91, N=4 128 / 123 / 83. Not tested at 512K.
- The upstream merge of 2026-12-25 did not change the output: KL 0.000000 against the build before it, same top token on 4096 positions of an agent transcript (context 4096).

## NemoChonk Nano 95B-A7B (2026-12-25, 2026-12-26)

40 layers, 8 of them with attention (16 query heads per KV head). Past 2048 tokens these layers use the model's own top-2048 sparse selection, so LoD is off for this model (5d9f6a049). `LLAMA_KV_SPARSE_HOST=1` works like for Qwen4: K/V in pinned host memory (about 8 KB per token in f16, 4 GB at 512K), the GPU gathers the selected cells. The selection uses row lists instead of masks as wide as the context. It needs `-np 1`; more slots use the old path. `LLAMA_KV_ROWS_DISABLE=1` forces the old path.

Full 512K context, KV in host memory, `-c 524288 -np 1 -fa on -ngl 99 -ncmoe 40`, 517K-token prompt, all four codes recalled in every run:

| file | setup | prompt t/s | decode t/s | VRAM peak |
|---|---|---|---|---|
| IQ2_S | mmap, ub 2048, cache 7600 | 764 | 37.2 | 15.8 GB |
| IQ2_S | `-lm dio`, ub 8192, cache 4300 | 982 | 42.2 | 15.3 GB |
| IQ3_XXS | `-lm dio`, ub 8192, cache 4300 | 1011 | 41.1 | 14.3 GB |
| IQ3_XXS | `-lm dio`, ub 4096, cache 2400, MTP N=1 | 893 | 45.6 | 15.4 GB |

- Recommended: the IQ3_XXS row without MTP. At this length MTP pays back its slower prompt only after about 28K generated tokens.
- MTP with a 16K context (IQ3_XXS, draft file on the GPU, ub 2048, cache 5900): 70 / 71 / 64 t/s code / math / prose with N=1. On IQ2_S 71 / 71 / 65 against 60 / 60 / 60 without MTP (cache 9000). N >= 2 is slower: small batches cost too much.
- K/V in host memory is bit-identical to K/V in VRAM. Row lists against the old masks: KL 0.06, the same as a change of the batch size. This model is very sensitive to rounding, so small KL differences say little.
- Expert copies that start before the mixer (f7d92f2e4): same output, 1-2% faster decode. Fused softcap (d3a6a0e13): same output, prompt 1330 -> 1377 t/s (IQ2_S, 32K context, ub 8192).
- IQ1_M MMQ kernel (2472e0015): IQ2_S has one IQ1_M tensor, which used a fallback with 1.6 GB of scratch memory at ub 8192 that `--moe-cache-fit` did not count. With the kernel 1390 t/s and 13.9 GB instead of 1377 and 15.1 GB. KL to the old path 0.0647, against 0.0638 for a change of the batch size. `--moe-cache-fit` now works at 512K but peaks at 15.7 GB.
- ub 8192 at 512K ran out of graph nodes (score chunks), fixed in a48d9aff0.

### Open: compute buffer grows in the middle of a prompt

The compute buffer is reserved for a full context, but some partly filled contexts need more. Seen: NemoChonk +433 MiB (ub 4096, MTP), Qwen4 +479 MiB (ub 8192). With little free VRAM the run fails in the middle of the prompt (NemoChonk with MTP and cache 3000, Qwen4 with K/V in VRAM and cache 2500). Workaround: a smaller `--moe-cache-mib`, with about 0.5 GB left free after load. The likely cause is the packing of tensors of different sizes. A constant size of the score chunks did not help (same buffer size, prompt 1375 -> 1171 t/s) and was reverted. Not tried: reserve at several fill levels.
