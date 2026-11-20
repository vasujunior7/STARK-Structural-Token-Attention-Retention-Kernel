# Experimental Plan

Date: 2026-11-20. Implements `RECOMMENDED_DIRECTION.md`. Budgets are stated as fraction
**removed** $R$; the brief's 50% / 20% / 10% kept correspond to $R$ = 0.50 / 0.80 / 0.90.

All compute figures are **estimates** made without running anything. Each is to be replaced by a
measurement on a 1% pilot before the corresponding phase starts.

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
| **0. Harness, oracle, gates** | 1–5 | KVPress setup; reproduce leaderboard cells; Behavior-Preserving KV re-implementation; mask-aware replay; gates G0–G8 on Llama-3.1-8B-Instruct | Outcome map in `RECOMMENDED_DIRECTION.md` §6 decides the fork |
| **1. Functional analysis (C1, C2)** | 5–10 | Full read-path analysis; damage decomposition for all baselines; discovery on context-necessary prompts; discovery on Qwen3-8B | Analysis tables and figures complete on two models |
| **2. Method** | 8–14 | Surviving fork(s) as KVPress presses; hyperparameters on dev; main matrix | Main results on two models |
| **3. Breadth and ablations** | 14–18 | Third and larger model; ablations; efficiency; robustness; extra benchmarks | All tables final |
| **4. Writing** | 18–22 | Draft; repeat the three novelty searches; internal review | Submission-ready |

Start 23 Nov 2026 → week 22 ends mid-April 2027, ahead of the estimated NeurIPS 2027 deadline
(early May, not yet announced).

---

## 3. Models

| Role | Model | Layers / KV groups / query heads | KV memory per token (bf16) | Communities |
|---|---|---|---|---|
| Primary | meta-llama/Llama-3.1-8B-Instruct | 32 / 8 / 32 | 131 KB | released for the base model (1,941); transfer tested; discovery on context-necessary prompts |
| Second | Qwen/Qwen3-8B | 36 / 8 / 32 | 147 KB | discovery run required |
| Third | Qwen/Qwen2.5-7B-Instruct | 28 / 4 / 28 | 57 KB | discovery at reduced scale |
| Scale check | Qwen/Qwen2.5-14B-Instruct (or Llama-3.1-70B) | 48 / 8 / 40 | 197 KB | only if the surviving fork needs it |
| Analysis only | meta-llama/Llama-3.1-8B (base) | 32 / 8 / 32 | 131 KB | released |

KV memory per token = 2 × layers × KV groups × 128 × 2 bytes. At 32k tokens: 4.2 / 4.7 / 1.8 /
6.3 GB. At 128k: 16.8 / 18.9 / 7.3 / 25 GB.

Rationale for the order, and the departure from the brief's Qwen2.5-first ordering:
`RECOMMENDED_DIRECTION.md` §5. Qwen3 variants are included because they are the current public
comparison point (KVPress leaderboard; Expected Attention, KVzap, Behavior-Preserving tables).

---

## 4. Data

### 4.1 Evaluation benchmarks

| Benchmark | Use | Setting |
|---|---|---|
| **RULER** (13 sub-tasks) | main; separates methods above 75% removed | 4k (leaderboard-comparable), 8k, 16k, 32k; 500 samples per sub-task; per-sub-task and category scores |
| **LongBench v1** (16 English tasks) | main | official prompts, truncation and metrics (F1 / ROUGE / accuracy / edit-sim) |
| **LongBench-v2** (503 multiple-choice) | long-context reasoning | items fitting the model's window; Qwen3 with the settings used in published comparisons; flagged as noisy (small n) |
| **SCBench** | multi-turn / multi-request reuse — the natural question-hidden setting | shared-context modes |
| **Multi-query SQuAD** (KVzip protocol) | second-question accuracy after first-question compression | fills a stated gap: no paper tabulates this |
| **NeedleBench multi-needle** | multi-item retrieval | 32k |
| **InfiniteBench** | 100k+ contexts | Llama-3.1 only; reduced n |
| **LongEval** (line retrieval) | legacy comparability | optional |
| **IFEval, multi-instruction** | instruction retention under eviction (after "Pitfalls") | 4k–8k system prompts |
| **MATH500 / AIME** with a reasoning model | decode-time eviction | only if gate G8 passes |

### 4.2 Analysis and calibration data

| Set | Use | Size |
|---|---|---|
| Oracle set | knockouts, read-path attribution, gates | ≈300 contexts in Phase 0; ≈2,000 in Phase 1; RULER sub-tasks, LongBench tasks, plain documents; 16 target tokens each |
| Discovery corpus | community discovery | FineWeb-Edu / Wikipedia / FineMath mix as in the source work, filtered to context-necessary positions; 1–2M prompts first |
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
| KV memory | retained entries; bytes; **peak allocated GPU memory during decode** with a physically pruned cache | `torch.cuda.max_memory_allocated` |
| Prefill latency | seconds per prompt, including any extra passes | named GPU, batch 1 and 8, 8k and 32k |
| Selection overhead | scoring + selection + cache rebuild, seconds | same |
| Decode latency / throughput | ms per token; tokens per second | same |
| Offline cost | GPU-hours for discovery and statistics, per model | logged |

Statistics: paired bootstrap 95% intervals over samples for every reported difference; per-sub-task
tables alongside averages. With 6,500 samples the standard error on a RULER-4k average is about
0.3–0.6 points.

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
5. Replication on Qwen3-8B after discovery.
6. Measurements the literature lacks: near-duplicate rate and functional coverage of kept sets
   (H5 step i); how evicting at layer ℓ changes damage attributed to layers above (cross-layer).

### 8.4 Main results
Fork A: question hidden, RULER 4k/16k and LongBench, all budgets, on each host, two models.
Fork B: question visible, RULER 4k/8k and LongBench, all budgets, two models.
Then SCBench, multi-query SQuAD, LongBench-v2, IFEval, NeedleBench for the top methods.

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
| Dictionary source | released (base) · Instruct discovery · context-necessary discovery; 1M vs. 10M prompts |
| Resolution | γ ∈ {64, 256, 1024} separately and pooled |
| Host | Expected Attention · EchoPress · KVzip |
| Robustness | context length 4k → 32k; calibration corpus changed; chat vs. raw format |

### 8.6 Experiments that can disprove the central hypothesis

| Hypothesis under test | Experiment | Disproved if |
|---|---|---|
| Context reading is concentrated in identifiable functions | G3 | no concentration; restoring them recovers little |
| Functions, not just heads, determine what is read | G5 key discrimination; head-weights-only control | within-head precision does not improve |
| Function conditioning beats cheap proxies | proxy controls | any proxy matches |
| Community structure matters | random and unclustered neuron controls; shuffled dictionary | communities do not beat them |
| The MLP hop carries real effect | ladder R1 → R2; share of oracle damage explained | no gain, including in early layers |
| Functional signals transfer | base → Instruct; Llama → Qwen replication | transfer below 30%; findings do not replicate |
| Gains are not masking artifacts | uniform physical budget | gains vanish |
| Gains are not question leakage | question hidden | gains vanish |
| Old structural claim (SubKV) | SubKV in the new harness vs. token-level top-k with the same scorer | no difference — report it |

---

## 9. Compute and storage (estimates)

Hardware assumed: 80 GB-class GPUs (A100 / H100), bf16.

| Item | Estimate | Basis |
|---|---|---|
| Model weights in memory | 8B ≈ 16 GB; 14B ≈ 28 GB; 70B ≈ 140 GB (multi-GPU) | parameter count × 2 bytes |
| Peak GPU memory, evaluation at 32k | ≈ 25–35 GB for 8B models | weights + cache + activations |
| Peak GPU memory, discovery | 80 GB class | source repo's stated requirement |
| One evaluation run, RULER-4k (6,500 samples) | 1–2 GPU-h; 2–4 for multi-pass scorers | throughput assumption, to be measured |
| One run, RULER-16k | 4–8 GPU-h | — |
| One run, LongBench | 4–8 GPU-h | — |
| **Phase 0** | **≈100–150 GPU-h** | six reproduction cells; 300-context oracle; gates |
| Oracle, 1M single-entry knockouts | ≈3 GPU-h | ≈100 variants/s, 16 target tokens |
| C1 analysis, 2,000 contexts, 20 baselines | ≈100–200 GPU-h | replay + restoration runs |
| Discovery, 1–2M prompts, one model | ≈50–300 GPU-h | broken out by stage below |
| Discovery, 10M prompts, one model | ≈300–2,000 GPU-h | broken out by stage below |
| Main matrix, question hidden | ≈1,000 GPU-h | 12 methods × 2 models × (5 budgets on RULER-4k + 3 on RULER-16k and LongBench) |
| Main matrix, question visible | ≈900 GPU-h | 9 methods × 2 models, same pattern |
| Third and larger model, top methods | ≈600 GPU-h | — |
| Ablations | ≈150 GPU-h | ≈40 configs on subsets |
| Extra benchmarks | ≈300 GPU-h | — |
| **Total** | **≈3,300–5,500 GPU-h**, depending mainly on discovery scale | — |
| Training | none | methods are training-free |

**Community discovery, by stage** (per model). The source paper reports no compute cost, so every
figure is our estimate; the last row is the least certain.

| Stage | What it does | At 1–2M prompts | At 10M prompts |
|---|---|---|---|
| Attribution harvest | prefix forward per document; forward + backward at each target position; keep top-5 neurons per layer | 5–15 GPU-h | 30–100 GPU-h |
| Graph construction | co-occurrence counts over 465 layer-pair tiles (dense 14,336 × 14,336 blocks), plus 20 popularity-preserving null replicates and z-scores | 2–10 GPU-h; ≈50–100 GB host RAM | 10–40 GPU-h |
| Community detection | CPM-Leiden at 6 resolutions on at most 4.3 × 10⁵ nodes | under an hour, CPU | 1–3 CPU-h |
| Causal tests | necessity prefilter, then sufficiency and layer-necessity on every contiguous layer sub-span, per (community, prompt) pair, with per-community prompt caps | 40–250 GPU-h | 250–1,800 GPU-h |

Graph construction and Leiden are not the bottleneck; the causal tests are. The source repository
defaults to 512 shards on 80 GB GPUs, which points to the upper part of these ranges for a full
run. A 1% pilot (about one GPU-day) replaces this table before any full run is scheduled.
Storage: attribution incidence ≈ 1–9 GB; edge lists ≈ 1–10 GB.

| Storage | Estimate |
|---|---|
| Attribution top-k incidence for discovery (10M prompts × 30 layers × 5) | ≈ 9 GB |
| Dense first-order oracle maps (2,000 contexts) | ≈ 8 GB |
| Per-sample outputs and logs | < 5 GB |
| Function statistics, static matrices | < 100 MB per model |
| Model weights cache | ≈ 100 GB |

| Inference overhead of the methods | Estimate |
|---|---|
| Fork A | ≈ +25% of Expected Attention's scoring cost; no extra forward pass |
| Fork B | same per-candidate cost as Behavior-Preserving KV (≈ 1.2–2.0 s per example at 8k in that paper's table) |
| Extra memory at inference | tens of MB |

---

## 10. Success and failure criteria

**Analysis (C1 + C2) succeeds if**
- context dependence is concentrated (G3), replicates on a second model, and
- the damage decomposition distinguishes at least two method families by the functions they
  starve, with causal restoration confirming it.

**Method succeeds if** (pre-declared; paired bootstrap, 95%)
- *Fork A:* with the question hidden at $R$ = 0.75 and 0.875, it improves its host by ≥ 3 RULER
  points on the sub-tasks the host fails, without losing more than 0.5 elsewhere, on both primary
  models; beats every proxy control; and holds under the uniform physical budget. A stronger
  outcome: within 2 points of KVzip at single-pass cost, or better than KVzip/EchoPress on
  aggregation.
- *Fork B:* with the question visible at $R$ = 0.75 and 0.90, it improves on the re-implemented
  Behavior-Preserving KV by ≥ 1.5 points on RULER 8k and is not worse on LongBench, on both
  models; with oracle agreement improved in early/middle layers.
- *"Community" in the claim* only if community neurons beat random and unclustered controls.

**Failure is reported as such.** Outcome map and fall-back framings:
`RECOMMENDED_DIRECTION.md` §6. A negative result for either fork, with its controls, goes in the
paper.

---

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Harness cannot reproduce public numbers | medium | pin commits; start from leaderboard configs; G0 blocks everything |
| Released communities do not transfer to the Instruct model | medium | G2; discovery on Instruct |
| Context reading not concentrated | medium | G3 early; fall back to C2 |
| Proxy controls match function conditioning | medium-high | the proxy becomes the method; analysis still explains it |
| EchoPress closes the gap first | medium | use it as host; target its failure slices |
| Concurrent work on communities × caches | medium (source is days old) | move Phase 0 fast; post analysis results early (workshop) |
| Discovery cost higher than estimated | medium-high (the estimate spans a 6× range) | 1% pilot first; 1M prompts before 10M; the source reports usable coverage at 1M; cap prompts per community |
| Non-uniform budgets not physically realisable | known | report uniform physical budgets |
| Behavior-Preserving KV re-implementation differs from the paper | medium | validate on its own table; contact authors; report differences |
| Field moves before submission | high | repeat novelty searches in Phase 4 |
