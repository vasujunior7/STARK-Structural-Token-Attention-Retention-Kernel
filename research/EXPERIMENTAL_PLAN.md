# Experimental Plan

Date: 2026-11-20. Implements `RECOMMENDED_DIRECTION.md`. Budgets are stated as fraction
**removed** $R$; the brief's 50% / 20% / 10% kept correspond to $R$ = 0.50 / 0.80 / 0.90.

All compute figures are **estimates** made without running anything. Each is to be replaced by a
measurement before the corresponding phase starts.

---

## 0. Hardware: 3–4 × NVIDIA V100 32 GB

Stated by the project owner on 2026-11-20. The plan below assumes **3 cards** and treats a fourth
as headroom. Whether the cards are dedicated is not yet known: the old scripts pin `cuda:4` and
`cuda:5`, which suggests a shared multi-GPU machine.

**What the V100 changes** (checked against primary sources where marked)

| Fact | Consequence |
|---|---|
| No FlashAttention-2: its README lists "Ampere, Ada, or Hopper GPUs" only [checked] | Use PyTorch `sdpa` attention. Latency and throughput numbers are labelled "V100, no FlashAttention" and are not comparable with papers run on newer GPUs. Peak memory remains comparable. |
| No native bf16: `torch.cuda.is_bf16_supported()` returns true for compute capability ≥ 8 only, otherwise via emulation [checked in PyTorch source]; V100 is 7.0 | Run models in **fp16**; compute every KL, softmax-over-vocabulary and score accumulation in fp32. Models trained in bf16 can overflow fp16 activations; this is checked per model in the smoke test, not assumed. KVPress already guards one fp16 overflow case in its attention patch [checked]. |
| KVPress has no custom CUDA kernels; non-uniform budgets are applied by patching attention [checked in source] | Every KVPress baseline should run on a V100 with `sdpa`. Only `ObservedAttentionPress` (H2O-style) needs `eager` attention, i.e. a full N×N matrix, and `KVComposePress` switches to `eager` temporarily — both are limited to short contexts. |
| The official KVzip repository installs `flash-attn` and adapts an AdaKV CUDA kernel [checked] | Use KVPress's KVzip press, not the official repo. |
| 32 GB per card | An 8B model in fp16 is 16 GB of weights, leaving ≈ 14 GB for cache and activations. A 14B model (28 GB) needs two cards. A 70B model does not fit even on four cards in fp16. |
| ≈ 2.5–3.5× slower than an A100 for this workload (our estimate: ≈ 2.3× lower memory bandwidth, ≈ 2.5× lower fp16 tensor throughput, no FlashAttention) | All compute in §9 is in **V100-hours**, bracketed, and replaced by the smoke-test measurements. |

**The old 2,000-token limit does not apply.** It came from `output_attentions=True`, which
materialises every layer's N×N attention matrix (`engine/model_wrapper.py:25,97`). With `sdpa`
and per-layer scoring, memory is dominated by weights, cache and MLP activations.

**Expected context limits for an 8B model on one card** (to be confirmed by the smoke test): 4k
and 8k comfortable; 16k expected to fit; 32k possible with chunked prefill and last-token-only
logits; 128k not feasible. KVzip-style replay roughly doubles the live cache during scoring;
KVgrad needs a backward pass over the context — both are expected to hit the memory limit first.

**Step 0.0 — smoke test (half a day on the box, before anything else).** Measure, for
Llama-3.1-8B-Instruct and each candidate second model in fp16:
1. peak memory for prefill at 4k / 8k / 16k / 32k with `sdpa`, chunked and unchunked;
2. seconds per RULER-4k sample (full cache and SnapKV), and per LongBench sample;
3. fp16 against fp32 on 50 samples: logit KL and agreement of greedy answers (fp32 weights need
   two cards for an 8B model);
4. whether Goodfire's `CachedTail` replay and its attribution backward pass fit in 32 GB in fp16
   (the source used 80 GB GPUs and bf16), and whether gradients underflow;
5. throughput of single-entry knockouts at 8k.

Every V100 figure in this plan is a bracket until these five numbers exist.

---

## 1. Principles

1. **Harness before method.** No result is trusted until six public leaderboard cells are
   reproduced (gate G0).
2. **Real eviction, real generation.** Every score comes from generating with a physically pruned
   cache. The retention-proxy metric of the old repo is not used anywhere.
3. **Question hidden by default.** Question-visible results are reported in separate tables.
4. **Two budget types.** Uniform physical per-head budget (a dense tensor can store it) and global
   non-uniform budget (evaluated by masking). Both, for every method that supports them.
5. **Same harness for every number.** No baseline is imported from another paper. The full-cache
   score is printed in every table.
6. **Everything is logged.** Each run writes config, seed, git commit, library commits, and
   per-sample inputs, outputs and scores under `results/`. The previous runs kept none and cannot
   be recovered.
7. **Tune on dev only.** Hyperparameters are fixed on a development split disjoint from all
   reported benchmarks (§4.3).
8. **Controls are first-class.** Each claim has a named control that could defeat it (§8).

---

## 2. Phases

| Phase | Weeks | Content | Exit |
|---|---|---|---|
| **0. Smoke test, harness, oracle, gates** | 1–5 | Step 0.0 smoke test; KVPress setup; reproduce leaderboard cells; Behavior-Preserving KV re-implementation; mask-aware replay; gates G0–G8 on Llama-3.1-8B-Instruct | Outcome map in `RECOMMENDED_DIRECTION.md` §6 decides the fork |
| **1. Functional analysis (C1, C2)** | 5–10 | Read-path analysis and damage decomposition on Llama-3.1-8B-Instruct; targeted discovery on context-necessary prompts | Analysis tables and figures complete on one model |
| **2. Method** | 8–14 | Surviving fork(s) as KVPress presses; hyperparameters on dev; main matrix on Llama | Main results on one model |
| **3. Breadth and ablations** | 14–18 | Second model (results + targeted C1 replication); ablations; efficiency; extra benchmarks; 14B on two cards if capacity remains | All tables final |
| **4. Writing** | 18–22 | Draft; repeat the three novelty searches; internal review | Submission-ready |

Start 23 Nov 2026 → week 22 ends mid-April 2027, ahead of the estimated NeurIPS 2027 deadline
(early May, not yet announced). **Compute priority**, cut from the bottom if capacity runs out:
(1) smoke test and gates; (2) C1 and C2 on Llama; (3) one fork on Llama; (4) second model;
(5) ablations and extra benchmarks; (6) 14B. If the cards are shared and effective capacity falls
well below §9's figure, the realistic primary target moves to ICLR 2028 (late September 2027,
estimated), with the analysis paper as an earlier workshop submission.

---

## 3. Models

| Role | Model | Layers / KV groups / query heads | KV memory per token (fp16) | Fits on | Communities |
|---|---|---|---|---|---|
| Primary | meta-llama/Llama-3.1-8B-Instruct | 32 / 8 / 32 | 131 KB | 1 card | released for the base model (1,941); transfer tested; targeted discovery on context-necessary prompts |
| Second (one of) | Qwen/Qwen3-8B | 36 / 8 / 32 | 147 KB | 1 card | targeted discovery |
| | Qwen/Qwen2.5-7B-Instruct | 28 / 4 / 28 | 57 KB | 1 card | targeted discovery |
| Optional scale check | Qwen/Qwen2.5-14B-Instruct | 48 / 8 / 40 | 197 KB | 2 cards | none; end-task only |
| Analysis only | meta-llama/Llama-3.1-8B (base) | 32 / 8 / 32 | 131 KB | 1 card | released |

KV memory per token = 2 × layers × KV groups × 128 × 2 bytes. At 16k tokens: 2.1 / 2.4 / 0.9 /
3.2 GB; at 32k: 4.2 / 4.7 / 1.8 / 6.3 GB. 128k contexts and 70B models are out of reach.

**Choosing the second model.** Qwen3-8B is preferred because it is on the public leaderboard and in
the Expected Attention, KVzap and Behavior-Preserving tables. It is used only if the smoke test
shows fp16 is safe for it (step 0.0, item 3). Otherwise Qwen2.5-7B-Instruct, which the old repo
already ran in fp16 on these V100s (forward passes only, so output quality was never checked) and
whose 4 KV groups make it the cheapest cache to work with.

Rationale for Llama first, and the departure from the brief's Qwen2.5-first ordering:
`RECOMMENDED_DIRECTION.md` §5. The V100 budget strengthens it: Llama-3.1-8B is the only model with
released communities, so it is the only one that needs no discovery run.

---

## 4. Data

### 4.1 Evaluation benchmarks

| Benchmark | Use | Setting |
|---|---|---|
| **RULER** (13 sub-tasks) | main; separates methods above 75% removed | 4k (leaderboard-comparable) and 16k; 32k for the final top methods only if the smoke test allows. Sweeps use 100 samples per sub-task (1,300); reported cells use 500 per sub-task (6,500). Per-sub-task and category scores |
| **LongBench v1** (16 English tasks) | main | official prompts and metrics (F1 / ROUGE / accuracy / edit-sim); inputs truncated to 16k tokens (32k if feasible), stated in every table |
| **LongBench-v2** (503 multiple-choice) | long-context reasoning | only items that fit in 16–32k — a minority of the set, so treated as a small, noisy supplement |
| **SCBench** | multi-turn / multi-request reuse — the natural question-hidden setting | shared-context modes, subsets ≤ 32k |
| **Multi-query SQuAD** (KVzip protocol) | second-question accuracy after first-question compression | fills a stated gap: no paper tabulates this; short contexts, cheap |
| **NeedleBench multi-needle** | multi-item retrieval | 16k |
| ~~InfiniteBench~~ | 100k+ contexts | **dropped**: does not fit on a 32 GB card |
| **LongEval** (line retrieval) | legacy comparability | optional |
| **IFEval, multi-instruction** | instruction retention under eviction (after "Pitfalls") | 4k–8k system prompts |
| **MATH500 / AIME** with a reasoning model | decode-time eviction | only if gate G8 passes |

### 4.2 Analysis and calibration data

| Set | Use | Size |
|---|---|---|
| Oracle set | knockouts, read-path attribution, gates | ≈300 contexts in Phase 0; ≈1,000 in Phase 1; contexts ≤ 8k tokens; RULER sub-tasks, LongBench tasks, plain documents; 16 target tokens each |
| Discovery corpus | targeted community discovery | FineWeb-Edu / Wikipedia / FineMath mix as in the source work, filtered to context-necessary positions; 200k–500k prompts per model, documents ≤ 4k tokens (the source's own cap) |
| Calibration corpus | function statistics $(\mu_f,\Sigma_f)$, $\pi_f$, $c_n$ | ≈5M tokens, disjoint from all benchmarks |

### 4.3 Development split

RULER regenerated with different seeds and templates; LooGLE; a held-out slice of the discovery
corpus. No hyperparameter is chosen on any reported benchmark.

---

## 5. Baselines

All run in the same harness. "KVPress" = implementation available in the library.

| Regime | Methods | Source |
|---|---|---|
| Reference | full cache; random; StreamingLLM | KVPress |
| Question hidden | KVzip, KVzip+, **EchoPress**, Expected Attention (prompt statistics and offline statistics), KeyDiff, Knorm, TOVA, SnapKV, PyramidKV, KVgrad, KVzap, Compactor, CriticalKV, DuoAttention | KVPress, except EchoPress (fork) |
| Question visible | SnapKV, Ada-KV, PyramidKV, ChunkKV, DropKV, CriticalKV, **Behavior-Preserving KV**, CAOTE, HeadKV, CAKE, LaProx | KVPress; Behavior-Preserving, CAOTE, HeadKV, CAKE, LaProx re-implemented or from official repos |
| Decode-time (conditional) | R-KV, KVzap, TOVA, random with prompt kept, BeaconKV, ThinKV | mixed |
| Internal | **SubKV** and **GraphEviction** from this repo, re-run with real eviction; CommunityKV if code is available | this repo |
| Ours | fork A on each host; fork B; hybrids; every ladder rung and proxy control | — |

Re-implemented baselines are validated against at least two cells of their own paper before use.
Where a baseline cannot be reproduced within 2 points, that is reported, not hidden.

---

## 6. Budgets

- Main: $R\in\{0.50,\ 0.75,\ 0.80,\ 0.875,\ 0.90\}$ (kept 50 / 25 / 20 / 12.5 / 10%).
- Extreme: $R=0.9375$ on RULER only (where reconstruction scorers collapse).
- Fixed-token budgets {128, 512, 1024, 2048 per head} on LongBench, question visible, for
  comparability with CAKE / Ada-KV / LAVa style tables.
- Budget accounting: protected sink and recent tokens count inside the budget for every method.

---

## 7. Metrics

| Group | Metric | How |
|---|---|---|
| Task quality | benchmark-native scores; per-sub-task; relative to full cache | official scorers |
| Long-context retrieval | RULER retrieval categories; multi-needle recall | — |
| Generation fidelity | KL and top-1 agreement to the full-cache distribution on answer tokens (teacher-forced) | harness |
| Perplexity | NLL of the reference continuation under the evicted cache — only where a reference exists | not the old repo's "perplexity", which never used the evicted cache |
| Generation quality | ROUGE / F1 on summarisation and QA; output-length ratio (eviction is reported to lengthen outputs) | — |
| Causal fidelity | Spearman and precision@k against the knockout oracle; keep-set sufficiency $D_T(S)$ | C2 |
| Functional coverage | share of context-reading functions with function-level damage below threshold; $\mathrm{Rec}_f$ per function | C1 |
| Interpretability consistency | stability of the context-reading set across data halves and seeds (Jaccard / ARI); agreement between first-order attribution and causal restoration; base → Instruct transfer rate; replication across models | C1 |
| KV memory | retained entries; bytes; **peak allocated GPU memory during decode** with a physically pruned cache | `torch.cuda.max_memory_allocated` — comparable across hardware |
| Prefill latency | seconds per prompt, including any extra passes | V100 32 GB, `sdpa`, no FlashAttention, fp16; batch 1 and 4; 4k and 16k. Reported as relative cost against SnapKV and full cache; absolute times are not comparable with papers on newer GPUs |
| Selection overhead | scoring + selection + cache rebuild, seconds | same |
| Decode latency / throughput | ms per token; tokens per second | same |
| Offline cost | GPU-hours for discovery and statistics, per model | logged |

Statistics: paired bootstrap 95% intervals over samples for every reported difference; per-sub-task
tables alongside averages. With 6,500 samples the standard error on a RULER-4k average is about
0.3–0.6 points; with the 1,300-sample sweep subset, about 0.7–1.3 points — enough to rank methods
that differ by tens of points at high compression, not enough for 1-point claims, which are made
only on full-size runs.

---

## 8. Experiments

### 8.1 Phase 0 gates
Defined with thresholds in `RECOMMENDED_DIRECTION.md` §6 (G0–G8).

### 8.2 C2 — causal fidelity benchmark
For ≥12 published scores: rank agreement with the oracle by layer band, KV group, task type and
budget; sufficiency of each method's keep-set; the routing ceiling, split into prompt-end and decode-step attention (realised vs. predicted
attention).

### 8.3 C1 — functional read paths
1. Context dependence of every community; distribution by class and depth.
2. Head → community map; overlap with published retrieval-head lists.
3. Causal check: mask distant context; do context-reading communities fail necessity?
4. Damage decomposition $\mathrm{Rec}_f$ for every baseline at $R$ = 0.75 and 0.875, by RULER
   sub-task. Specific questions: does Expected Attention's needle failure fall on retrieval
   functions? does the reconstruction family's aggregation failure fall on different ones?
5. Replication on the second model (Phase 3), at reduced scale: targeted discovery (§9) and the
   context-dependence and damage-decomposition analyses on ≈300 contexts.
6. Measurements the literature lacks: near-duplicate rate and functional coverage of kept sets
   (H5 step i); how evicting at layer ℓ changes damage attributed to layers above (cross-layer).

### 8.4 Main results
Fork A: question hidden. Llama: RULER-4k sweep (1,300 samples) over five budgets for all methods;
full-size RULER-4k, RULER-16k and LongBench at $R$ = 0.75 and 0.875 for the main methods. Second
model: the same full-size cells for the six strongest methods.
Fork B: question visible, same pattern with RULER-4k and 8k.
Then SCBench, multi-query SQuAD, LongBench-v2 (fitting subset), IFEval, NeedleBench for the top
methods on Llama.

### 8.5 Ablations

| Component | Ablation |
|---|---|
| Community structure | all neurons · size-matched random neurons · attribution-selected unclustered · community neurons · shuffled dictionary (Goodfire's own control) |
| Conditioning variable (fork A) | function-conditioned · offline single Gaussian · long-range-attention proxy · k-means / farthest-point clusters · head weights only |
| Number of functions $|F|$, heads per function $m$ | sweeps |
| Prior $\pi_f$ | measured · uniform · class-weighted |
| Document adaptation | offline · additive shift · in-document statistics |
| Aggregation | max over functions vs. sum; max with host vs. additive |
| Payload | $\lVert W_Ov\rVert$ · $\lVert\bar v-v\rVert$ · unembedding read · static functional matrix (4.2) |
| Reader ladder (fork B) | R0–R7 |
| Selection | top-k vs. functional-coverage greedy (if H5's measurement favours it) |
| Allocation | uniform physical · per-layer · global with floor |
| Dictionary source | released (base) · targeted Instruct discovery; 200k vs. 500k prompts |
| Resolution | γ ∈ {64, 256, 1024} separately and pooled |
| Host | Expected Attention · EchoPress · KVzip |
| Robustness | context length 4k → 16k (→ 32k if feasible); calibration corpus changed; chat vs. raw format; fp16 vs. fp32 on a sample |

All ablations run on the 1,300-sample RULER-4k subset and a 500-sample LongBench subset, on Llama
only, at $R$ = 0.75 and 0.875.

### 8.6 Experiments that can disprove the central hypothesis

| Hypothesis under test | Experiment | Disproved if |
|---|---|---|
| Context reading is concentrated in identifiable functions | G3 | no concentration; restoring them recovers little |
| Functions, not just heads, determine what is read | G5 key discrimination; head-weights-only control | within-head precision does not improve |
| Function conditioning beats cheap proxies | proxy controls | any proxy matches |
| Community structure matters | random and unclustered neuron controls; shuffled dictionary | communities do not beat them |
| The MLP hop carries real effect | ladder R1 → R2; share of oracle damage explained | no gain, including in early layers |
| Functional signals transfer | base fp16 → base bf16-reported results; base → Instruct; Llama → second-model replication | transfer below 30%; findings do not replicate |
| Gains are not masking artifacts | uniform physical budget | gains vanish |
| Gains are not question leakage | question hidden | gains vanish |
| Old structural claim (SubKV) | SubKV in the new harness vs. token-level top-k with the same scorer | no difference — report it |

---

## 9. Compute and storage (estimates, V100 32 GB, fp16)

### 9.1 Capacity

| Cards | Weeks of experiments (Phases 0–3) | Utilisation | V100-hours available |
|---|---|---|---|
| 3 dedicated | 18 | 50% | ≈ 4,500 |
| 4 dedicated | 18 | 50% | ≈ 6,000 |
| 3 shared (≈ half available) | 18 | 50% | ≈ 2,300 |

50% allows for debugging, failed runs, queueing and idle time between phases.

### 9.2 Unit costs (brackets until the smoke test)

| Item | Estimate | Basis |
|---|---|---|
| Model weights in memory | 8B ≈ 16 GB (1 card); 14B ≈ 28 GB (2 cards); 70B does not fit | parameters × 2 bytes |
| Peak memory, 8B prefill at 16k | ≈ 22–28 GB | weights + cache + MLP activations; `sdpa`; logits for the last position only |
| One RULER-4k run, 6,500 samples | 3.5–6.5 V100-h; 2–3× for replay- or gradient-based scorers (KVzip, KVgrad) | ≈ 2–3.5 s per sample |
| One RULER-4k sweep run, 1,300 samples | 0.7–1.3 V100-h | — |
| One RULER-16k run, 1,300 samples | 3–6 V100-h | — |
| One LongBench run (16 tasks, ≤ 16k) | 5–10 V100-h | — |
| 1M single-entry knockouts at 8k | 6–12 V100-h | ≈ 25–50 variants/s, 16 target tokens |

### 9.3 Budget by phase

| Phase | Content | V100-h |
|---|---|---|
| 0 | smoke test; six full-size leaderboard reproductions; fp16-vs-fp32 check; 300-context oracle; released-community tests (base fp16, then Instruct); gates G3–G8; Behavior-Preserving validation | 150–300 |
| 1 | oracle at 1,000 contexts; read-path analysis; damage decomposition for 12 baselines × 2 budgets; causal-fidelity ranking; targeted discovery on Llama-3.1-8B-Instruct | 250–600 |
| 2 | Llama main matrix: sweep (≈ 20 methods × 5 budgets on 1,300 samples), full-size cells (≈ 12 methods × 2 budgets × RULER-4k, RULER-16k, LongBench), proxy and ladder controls | 650–1,300 |
| 3 | second model (six methods, full-size cells; targeted discovery and C1 replication); ablations; efficiency; extra benchmarks | 600–1,300 |
| 3 (optional) | Qwen2.5-14B-Instruct on two cards: three methods × two budgets, RULER-4k | 100–200 |
| **Total** | | **≈ 1,650–3,700** |

This fits 3 dedicated cards (≈ 4,500) with margin at the upper bracket, and 3 shared cards
(≈ 2,300) only at the lower bracket. If the smoke test lands at the top of every bracket on shared
cards, cut from the bottom of the compute priority list in §2.

### 9.4 Community discovery on a V100: targeted, not full

A full replication of the source pipeline (10M prompts, every community certified) is out of
reach. The plan uses a **targeted** variant:

1. Harvest attributions only at *context-necessary* positions (where masking distant context moves
   the next-token distribution by KL ≥ 0.7), 200k–500k prompts per model.
2. Build the co-attribution graph and run CPM-Leiden as in the source.
3. Run the expensive causal tests **only on communities that read-path attribution flags as
   context-reading** (expected tens to a few hundred), not on all of them.

| Stage | Per model, targeted | Notes |
|---|---|---|
| Finding context-necessary positions | 10–30 V100-h | one masked replay per candidate position |
| Attribution harvest | 15–50 V100-h | forward + backward at the target position with cached prefix; fp16 gradient underflow checked in the smoke test |
| Graph construction | 5–20 V100-h; ≈ 50–100 GB host RAM | 465 layer-pair tiles, 20 null replicates |
| Leiden | < 1 CPU-h | — |
| Causal tests on flagged communities | 20–100 V100-h | the stage that dominates a full run |
| **Total per model** | **≈ 50–200 V100-h** | |

The C1 claim is therefore scoped to **context-reading** communities. Whether the full dictionary
would contain further context readers that the targeted pass misses is stated as a limitation.

### 9.5 Storage

| Item | Estimate |
|---|---|
| Attribution incidence (500k prompts × 30 layers × 5) | ≈ 0.5 GB per model |
| Dense first-order oracle maps (1,000 contexts at 8k) | ≈ 4 GB |
| Per-sample outputs and logs | < 5 GB |
| Function statistics, static matrices | < 100 MB per model |
| Model weights cache | ≈ 60 GB |

### 9.6 Inference overhead of the methods

| | Estimate |
|---|---|
| Fork A | ≈ +25% of Expected Attention's scoring cost; no extra forward pass |
| Fork B | same per-candidate cost as Behavior-Preserving KV (1.2–2.0 s per example at 8k in that paper's table, on newer hardware; expect 2.5–3.5× on a V100) |
| Extra memory at inference | tens of MB |
| Training | none |

---

## 10. Success and failure criteria

**Analysis (C1 + C2) succeeds if**
- context dependence is concentrated (G3) on Llama-3.1-8B-Instruct, and its main features
  replicate on the second model in the reduced (targeted) analysis, and
- the damage decomposition distinguishes at least two method families by the functions they
  starve, with causal restoration confirming it.

**Method succeeds if** (pre-declared; paired bootstrap, 95%; full-size runs only)
- *Fork A:* with the question hidden at $R$ = 0.75 and 0.875, it improves its host by ≥ 3 RULER
  points on the sub-tasks the host fails, without losing more than 0.5 elsewhere, on Llama and on
  the second model; beats every proxy control on Llama; and holds under the uniform physical
  budget. A stronger outcome: within 2 points of KVzip at single-pass cost, or better than
  KVzip/EchoPress on aggregation.
- *Fork B:* with the question visible at $R$ = 0.75 and 0.90, it improves on the re-implemented
  Behavior-Preserving KV by ≥ 1.5 points on RULER 8k and is not worse on LongBench, on Llama and
  on the second model; with oracle agreement improved in early/middle layers.
- *"Community" in the claim* only if community neurons beat random and unclustered controls.

**Failure is reported as such.** Outcome map and fall-back framings:
`RECOMMENDED_DIRECTION.md` §6. A negative result for either fork, with its controls, goes in the
paper.

---

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Harness cannot reproduce public numbers | medium; higher on V100 because the leaderboard was very likely not run in fp16 on Volta | pin commits; start from leaderboard configs; set the G0 tolerance only after the fp16-vs-fp32 check; G0 blocks everything |
| fp16 overflow or degraded outputs for a model | unknown until the smoke test | per-model fp16-vs-fp32 check; switch the second model to Qwen2.5-7B-Instruct if Qwen3-8B fails; keep KL and score accumulation in fp32 |
| Attribution backward pass underflows in fp16 | medium | loss scaling; fp32 for the target-position tail; checked in the smoke test |
| Contexts above 16k do not fit on one card | medium | chunked prefill; last-position logits only; cap reported contexts at 16k and state it |
| GPU capacity lower than assumed (shared cards) | unknown | compute priority list in §2; 1,300-sample sweeps; second model reduced to six methods; move primary target to ICLR 2028 if needed |
| Reviewers expect larger models and 128k contexts | high for a method claim, lower for the analysis | state the hardware; two model families at 7–8B; optional 14B on two cards; lead with the analysis contribution |
| Released communities do not transfer to the Instruct model, or fail in fp16 | medium | G2 split into precision (base, fp16) and model (base → Instruct); targeted discovery on Instruct |
| Context reading not concentrated | medium | G3 early; fall back to C2 |
| Proxy controls match function conditioning | medium-high | the proxy becomes the method; analysis still explains it |
| EchoPress closes the gap first | medium | use it as host; target its failure slices |
| Concurrent work on communities × caches | medium (source is days old) | move Phase 0 fast; post analysis results early (workshop) |
| Targeted discovery misses context readers or costs more than estimated | medium | smoke-test the attribution pass; start at 200k prompts; certify only flagged communities; state the targeted scope as a limitation |
| Non-uniform budgets not physically realisable | known | report uniform physical budgets |
| Behavior-Preserving KV re-implementation differs from the paper | medium | validate on its own table; contact authors; report differences |
| Field moves before submission | high | repeat novelty searches in Phase 4 |
