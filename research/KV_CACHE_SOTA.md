# KV-Cache Eviction — State of the Art (as of 2026-11-20)

Sources are primary papers and official repositories. `arXiv:ID` means https://arxiv.org/abs/ID.

**How to read the numbers.** Papers use opposite budget conventions and different harnesses. Each
table states its own convention; nothing is converted. **R** = fraction of the cache *removed*,
**K** = fraction *kept*, **T** = fixed token count. **Q-hidden** / **Q-visible** = whether the
question was part of the text being compressed. Numbers from different blocks are **not
comparable**: the full-cache score for the same model on LongBench ranges from 39.96 to 49.94
across papers.

**Verification.**
- *Verified by me:* six KVPress leaderboard scores and their sub-task values, recomputed from the
  Space's raw `metrics.json` (exact match); the KVPress README method list; Behavior-Preserving KV
  method, tables and ablation (from its LaTeX source); Expected Attention's method (arXiv HTML);
  existence, title and date of every arXiv ID named in §3 and §6.
- *Agent-reported, sample-checked by the agent:* all other tables.
- *Unverified:* listed in §9.

---

## 1. Summary

1. **Two leaderboards exist, and they rarely meet.**
   - *Question hidden* (compress once, answer later): the **KVzip family** leads — KVzip / KVzip+
     (training-free, ≈2× prefill cost), KVgrad (gradient attribution, 3–4× prefill), and trained
     add-ons (KVzap, Fast KVzip, RestoreKV).
   - *Question visible* (compress after seeing the question): the frontier is output-aware scoring —
     DropKV, CriticalKV/DefensiveKV, LaProx, CAOTE, and **Behavior-Preserving KV**, the only paper
     found that tabulates against KVzip, Expected Attention and CAOTE together.
2. **Up to 50% removed, most good methods tie on RULER-4k.** Methods separate from 75% removed.
3. **The cheap training-free methods collapse at tight budgets when the question is hidden.** At
   87.5% removed on Llama-3.1-8B-Instruct (RULER-4k, full 95.69): KVzip 92.80, Expected Attention
   45.13, SnapKV 27.21. On Qwen3-8B (full 95.32): 92.24 / 72.78 / 22.02.
4. **The cheap-and-good slot is contested, not empty.** EchoPress (arXiv:2610.00412) claims to match
   KVzip from 50% to 90% removed on LongBench and RULER, training-free, by approximating KVzip's
   replay with prefill queries and reconstructing only the first chunk (1.7–19.6× lower overhead;
   abstract verified, results not independently reproduced, not on the leaderboard). What no paper
   was found to show is a method that fixes the *specific failures* of the reconstruction family —
   aggregation, collapse below ≈6% kept, and no decode-time use — or that does all this under a
   physically enforced uniform budget.
5. **Best-documented weakness:** dependence on the query. **Asserted but unmeasured:** redundancy
   among kept entries, and cross-layer dependency.
6. **Evaluation is unreliable across papers.** Non-uniform per-head budgets are often evaluated as
   attention masks over a full-size cache; enforcing a uniform physical per-head budget reportedly
   costs 14–62 points (arXiv:2608.25230).

---

## 2. Formulation and taxonomy

A decoder layer $\ell$ caches, for each position $i$ and key/value head group $g$,
$(k_i^{\ell g},v_i^{\ell g})$. A query at position $t$ in head $h$ attends with
$\alpha_{ti}^{\ell h}=\mathrm{softmax}_i(q_t^{\ell h}\!\cdot k_i^{\ell g(h)}/\sqrt d)$ and outputs
$o_t^{\ell}=\sum_h W_O^{\ell h}\sum_i\alpha_{ti}^{\ell h}v_i^{\ell g(h)}$.

Eviction chooses a keep-mask $M$ under a budget and is judged by how little the model's outputs
change. Every method is a choice along five axes:

| Axis | Options seen |
|---|---|
| **Routing** — whose attention? | observed prompt-end queries (SnapKV); accumulated over all steps (H2O); last query (TOVA); a replayed copy of the context (KVzip); an analytic or sampled model of future queries (Expected Attention, LORE-KV); none (KeyDiff, Knorm, LagKV) |
| **Payload** — how big is the removed term? | ignored; value norm $\lVert W_Ov\rVert$; exact removal $\lVert\bar v-v\rVert$; gradient norm; logit-space KL |
| **Aggregation** over queries | mean; max (KVzip, DefensiveKV); L2 (LaProx) |
| **Allocation** | uniform per head; per-layer shape (PyramidKV, CAKE); head-adaptive (Ada-KV, HeadKV, LU-KV); one global top-k (KVzip, LaProx) |
| **Cost / training** | single pass training-free; extra passes; trained surrogate; trained gates |

### 2.1 Scoring rules of the main methods

| Method | Source | Score for entry $i$ | Routing | Notes |
|---|---|---|---|---|
| H2O | NeurIPS 2023, arXiv:2306.14048 | $\sum_s\alpha_{si}$ accumulated over steps | all past queries | half heavy-hitters, half recent; favours early tokens |
| StreamingLLM | ICLR 2024, arXiv:2309.17453 | none: 4 sink tokens + recent window | — | authors: not suitable for long-document QA |
| TOVA | EMNLP 2024, arXiv:2401.06104 | last-query attention, head-averaged | last query | every step |
| SnapKV | NeurIPS 2024, arXiv:2404.14469 | attention from the last $L_{obs}$ prompt tokens, 1-D pooled, per-head top-k | prompt end | query-aware; collapses Q-hidden |
| PyramidKV | arXiv:2406.02069 | SnapKV score; arithmetic pyramid of layer budgets | prompt end | shape is model-dependent |
| Ada-KV | NeurIPS 2025, arXiv:2407.11550 | pool scores across heads in a layer; head budget = its share of the top-B | host's | allocation wrapper |
| CAKE | ICLR 2025, arXiv:2503.12491 | layer budget ∝ entropy × temporal variance; token score mean + γ·var | window | cascading re-eviction |
| HeadKV | ICLR 2025, arXiv:2410.19258 | offline head importance from retrieval/reasoning probes → head budgets | prompt end | sensitive to calibration set |
| DuoAttention | ICLR 2025, arXiv:2410.10819 | trained gate per KV head: retrieval heads keep all, others sink + recent | — | cliff past 50% removed |
| KeyDiff | NeurIPS 2025, arXiv:2504.15364 | $-\cos(\bar k,k_i)$ | none | attention-free |
| Knorm | EMNLP 2024, arXiv:2406.11430 | $-\lVert k_i\rVert$ | none | below random on Qwen3-8B at 25% removed |
| CriticalKV | ICML 2026, arXiv:2502.03805 | $(A_i+\epsilon)\lVert (VW_O)_i\rVert_1$, two-stage | host's | value-aware |
| DefensiveKV | arXiv:2510.13334 | worst-case (max) aggregation × value norm; joint across layers | prompt | — |
| CAOTE | arXiv:2504.14051 | $\frac{\alpha_i}{1-\alpha_i}\lVert V\!A^\top-v_i\rVert_2$ | host's | exact removal, pre-$W_O$, isotropic |
| DropKV | NeurIPS 2026, arXiv:2610.22130 | $\sum_t(\frac{p_i}{1-p_i})^2\lVert a_t-v_i\rVert_2^2$ | query window | same family as CAOTE |
| LaProx | NeurIPS 2026, arXiv:2605.07234 | $\lVert A_{:,i}\rVert_2\lVert VW_O[i]\rVert_2$, one model-wide top-K | prompt | global allocation |
| OBCache | ICML 2026, arXiv:2510.07651 | second-order saliency of an L2 attention-output objective | host's | isotropic |
| Expected Attention | arXiv:2510.00636 | $\hat z_i=\exp(\bar\mu_q^\top k_i/\sqrt d+k_i^\top\bar\Sigma_qk_i/2d)$; score $(\hat a_i+\epsilon)\lVert W_ov_i\rVert$ | **one Gaussian** over future queries | training-free, single pass |
| KVzip | NeurIPS 2025 oral, arXiv:2505.23416 | max attention received while the model repeats its own context | replayed context | ≈2× prefill; prefill only |
| KVzip+ / KVzap | arXiv:2601.07891 | $s^+_i=\max_j a_{ji}\lVert W_Ov_i\rVert/\lVert h_j\rVert$; KVzap: per-layer linear/MLP on hidden state predicts $\log s^+$ | replayed / learned | KVzap trained per model |
| KVgrad | ICML 2026 workshop; code in KVPress | $\max_p A_{p,i}\lVert v_iW_O\rVert\lVert\nabla_{a_p}\Phi\rVert$, $\Phi=\sum_p\lVert h_p^L\rVert^2$ | replayed | 3–4× prefill; paper not read |
| **Behavior-Preserving KV** | arXiv:2610.06479 | deletion + renormalisation → residual perturbation → **direct path through the unembedding** → KL to full-cache next-token distribution; greedy mask refinement | prompt end / recent generated | training-free; leaves MLP and later-attention paths as approximation error; ≈7× SnapKV's scoring time |
| LORE-KV | arXiv:2610.07643 | $\lVert W^O\Delta o\rVert^2$ averaged over sampled future queries | Monte-Carlo rollouts | reports prompt-side queries mismatch decode queries |
| EchoPress | arXiv:2610.00412 | approximates KVzip's reconstruction attention from prefill queries and keys; reconstructs only the first chunk to calibrate | approximated replay | training-free; claims parity with KVzip at 50–90% removed |
| GVote | arXiv:2509.03136 | samples synthetic queries from a diagonal Gaussian fitted to the input's hidden states; union of selected keys sets the budget | one Gaussian, sampled | adaptive budget |
| BeaconKV | ICML 2026, arXiv:2609.04971 | max attention from recent queries plus "beacon" queries representing clusters of distant-reading queries | clustered queries (farthest-point sampling) | decode-time, reasoning models |
| AgentKV | arXiv:2609.14872 | mean attention from per-phase query buffers (think / act / tool / other) | phase mixture from a chat-template parser | decode-time, agentic |
| ThinKV | ICLR 2026 oral, arXiv:2510.01290 | thought type per 128-token segment from attention-sparsity thresholds; earlier segments shrink on transitions | state-dependent | decode-time, reasoning models |
| TRIM-KV / IndexMem++ / "Make Each Token Count" | arXiv:2512.03324 / 2611.07605 / 2605.09649 | learned retention gates, distillation to full cache | learned | trained |
| R-KV | arXiv:2505.24133 | $\lambda I-(1-\lambda)R$, $R$ = key cosine redundancy | decode-time | reasoning models |

Orthogonal: quantisation (KIVI, ZipCache, CALFA-KV), channel pruning (ThinK), merging (CaM,
KVMerger, D2O), sparse *attention* without eviction (Quest).

Official implementations for ≈45 of these exist in one library, NVIDIA KVPress
(https://github.com/NVIDIA/kvpress) — verified from its README. Behavior-Preserving KV, HeadKV,
CAKE and DefensiveKV are not in it.

---

## 3. One consistent setting: the KVPress leaderboard

Source: https://huggingface.co/spaces/nvidia/kvpress-leaderboard (result files last modified
2026-10-05). RULER, 4,096-token contexts, 6,500 samples, 13 sub-tasks, greedy decoding. Score =
mean of the 13 sub-task `string_match` values. Columns = fraction **removed**. "NU" = non-uniform
per-head budget (see §7, masking caveat).

### Llama-3.1-8B-Instruct (no compression 95.69)

| Press | 0.25 | 0.50 | 0.75 | 0.875 | 0.9375 |
|---|---|---|---|---|---|
| **Question hidden** | | | | | |
| RestoreKV+ (trained; NU) | 95.58 | 95.59 | 95.48 | 94.85 | 88.21 |
| KVzip+ (NU) | 95.50 | 95.46 | 95.23 | 93.35 | 74.16 |
| KVzip (NU) | 95.47 | 95.43 | 95.24 | **92.80** ✓ | 74.37 |
| KVgrad (NU) | 95.57 | 95.50 | 95.08 | 93.05 | 84.35 |
| LU-KV budgets on Expected Attention (NU) | 95.62 | 95.45 | 95.06 | 91.83 | — |
| Expected Attention (AdaKV wrapper; NU) | 95.25 | 92.18 | **75.94** ✓ | **45.13** ✓ | — |
| KeyDiff | 91.59 | 85.46 | 72.90 | 63.34 | — |
| TOVA | 87.35 | 76.21 | 63.32 | 46.37 | — |
| SnapKV | 81.83 | **69.66** ✓ | 43.36 | 27.21 | — |
| PyramidKV | 82.76 | 69.08 | 43.39 | 27.15 | — |
| StreamingLLM | 79.77 | 59.23 | 37.69 | 26.73 | — |
| Observed attention (H2O-style) | 74.93 | 54.36 | 34.23 | 24.94 | — |
| Random | 61.94 | 6.88 | 0.56 | 0.18 | — |
| **Question visible** | | | | | |
| AdaKV + DropKV (NU) | 95.62 | 95.48 | 91.29 | 79.68 | — |
| DropKV | 95.59 | 94.32 | 83.24 | 73.59 | — |
| ChunkKV (SnapKV scorer) | 95.50 | 94.76 | 90.69 | 72.39 | — |
| SnapKV | 94.52 | **88.90** ✓ | 78.76 | 67.96 | — |

✓ = recomputed by me from `metrics.json`.

### Qwen3-8B (no compression 95.32)

| Press | 0.25 | 0.50 | 0.75 | 0.875 | 0.9375 |
|---|---|---|---|---|---|
| **Question hidden** | | | | | |
| RestoreKV+ (trained; NU) | 95.07 | 95.13 | 95.15 | 94.61 | 86.38 |
| KVzip+ (NU) | 95.32 | 95.25 | 95.20 | 93.73 | 75.97 |
| KVzip (NU) | 95.29 | 95.18 | 95.02 | 92.24 | 58.82 |
| KVgrad (NU) | 95.37 | 95.26 | 95.03 | 90.97 | 78.42 |
| Fast KVzip (trained; NU) | 95.24 | 95.23 | 94.78 | 88.78 | — |
| Expected Attention (NU) | 95.02 | 94.72 | 88.33 | 72.78 | — |
| KeyDiff | 89.40 | 78.57 | 64.44 | 45.51 | — |
| SnapKV | 84.05 | 55.71 | 33.06 | 22.02 | — |
| PyramidKV | 75.77 | 40.67 | 30.00 | 21.97 | — |
| Random | 89.94 | 50.83 | 12.43 | 4.23 | — |
| **Question visible** | | | | | |
| AdaKV + DropKV (NU) | 95.31 | 94.63 | 87.35 | 77.35 | — |
| SnapKV | 94.59 | 87.64 | 74.32 | 55.51 | — |

KVzap (trained surrogate, threshold-based): Llama, linear: 95.19 at 0.78 removed; Qwen3-8B, MLP:
93.54 at 0.83 removed.

### What fails first (Llama-3.1-8B-Instruct, sub-task scores)

| Run | cwe (aggregation) | niah_single_3 | niah_multikey_3 | qa_1 / qa_2 | vt (multi-hop tracing) |
|---|---|---|---|---|---|
| no compression | 99.62 | 100.0 | 99.8 | 87.8 / 62.4 | 99.88 |
| KVzip, 0.875 | 84.34 | 100.0 | 97.8 | 79.8 / 56.2 | 99.44 |
| Expected Attention, 0.75 | 95.86 | **11.4** | **28.2** | 58.8 / 50.6 | 96.92 |
| Expected Attention, 0.875 | 45.66 | **0.0** | **0.2** | — | — |
| SnapKV, 0.50, Q-hidden | 98.26 | 5.4 | 19.8 | — | — |
| SnapKV, 0.50, Q-visible | 97.72 | 37.2 | 85.0 | — | — |
| SnapKV, 0.75, Q-hidden | 84.4 | 2.4 | 1.6 | 56.2 / 37.6 | 59.8 |
| **SnapKV, 0.75, Q-visible** | 81.8 | **5.2** | **27.8** | 88.0 / 62.4 | 88.4 |
| AdaKV + SnapKV, 0.75, Q-visible | 94.8 | 5.8 | 47.0 | 87.8 / 61.6 | 94.8 |
| SnapKV, 0.875, Q-visible | 47.7 | 2.4 | 2.2 | 82.2 / 60.2 | 66.2 |
| KVzip, 0.75 | 98.7 | 99.8 | 100.0 | 84.4 / 61.0 | 99.8 |
| KeyDiff, 0.75 | 56.90 | 100.0 | 0.0 | 45.0 / 31.6 | 99.60 |

(Expected Attention, SnapKV, AdaKV + SnapKV and KVzip-0.75 rows recomputed by me from
`metrics.json`; others agent-reported.)

Other sub-tasks at 0.75 removed, for the same recomputed runs: `niah_single_1` and `niah_single_2`
stay at 99–100 for Expected Attention and for question-visible SnapKV; only `niah_single_3` and
`niah_multikey_3` collapse.

Readings **[our inference]**:
- Reconstruction scorers lose *aggregation* first; retrieval holds.
- Attention-based estimators lose two *specific* retrieval sub-tasks while the other needle tasks
  hold. With 25% of the cache left, Expected Attention retrieves 11% of `niah_single_3` needles
  that KVzip retrieves at 99.8%.
- **Seeing the question does not fix this.** Question-visible SnapKV scores 5.2 on `niah_single_3`
  at 0.75 removed, and 2.4 at 0.875. So this failure is *not* explained by the question being
  hidden, nor simply by averaging over local queries. A reading consistent with all rows: these
  sub-tasks need many tokens of the needle while the answer is being *generated*, and neither
  prompt-end attention nor a marginal query model predicts those decode-step reads, whereas
  reconstruction exercises exactly that kind of read. This is a hypothesis; the leaderboard does
  not test it.
- Multi-hop tracing is not the weak point for the leading family at this length.

---

## 4. Published numbers near 10%, 20% and 50% budgets

### 4.1 Question hidden

**Expected Attention, Tables 1 and 3 (arXiv:2510.00636).** Cells at 10 / 25 / 50 / 75 / 90%
removed.

| Model (full: RULER-4k / RULER-16k / LongBench) | Method | RULER 4k | RULER 16k | LongBench avg |
|---|---|---|---|---|
| Qwen3-8B (95.3 / 92.9 / 48.63) | Expected Attention | 95.3 / 95.0 / 94.7 / 88.3 / 65.4 | 93.1 / 93.2 / 92.7 / 85.6 / 62.7 | 48.30 / 50.25 / 50.1 / 48.06 / 39.71 |
| | SnapKV | 92.6 / 84.0 / 55.7 / 33.1 / 19.2 | 90.1 / 81.5 / 62.8 / 41.7 / 26.8 | 48.40 / 47.85 / 46.25 / 42.42 / 34.57 |
| | KeyDiff | 93.8 / 89.4 / 78.6 / 64.4 / 37.9 | 88.9 / 82.9 / 74.5 / 66.9 / 53.1 | 48.13 / 46.23 / 40.08 / 29.42 / 20.69 |
| Llama-3.1-8B (95.3 / 93.4 / 46.42) | Expected Attention | 95.7 / 95.3 / 92.2 / 75.9 / 30.6 | 93.4 / 92.8 / 86.0 / 66.4 / 25.5 | 46.59 / 46.8 / 47.91 / 44.04 / 33.97 |
| | KeyDiff | 94.7 / 91.6 / 85.5 / 72.9 / 61.1 | 92.1 / 88.4 / 82.6 / 74.9 / 66.5 | 46.45 / 48.01 / 46.9 / 42.24 / 35.51 |

**Budgets as fraction kept.**

| Source | Model, benchmark (full) | Kept | Values |
|---|---|---|---|
| Ada-KV, arXiv:2407.11550, T1 | Llama-3.1-8B, LongBench 16 tasks (49.20) | 10 / 20 / 40% | SnapKV 36.38 / 41.29 / 45.52; Ada-SnapKV 37.45 / 42.87 / 46.24 |
| DefensiveKV, arXiv:2510.13334, T2 | Llama-3.1-8B, LongBench (49.20) | 20 / 40 / 60 / 80% | SnapKV 40.21 / 44.92 / 47.65 / 48.60; CAKE 41.85 / 46.06 / 47.78 / 48.95; CriticalKV 43.88 / 47.67 / 48.98 / 49.41; DefensiveKV 46.68 / 49.21 / 49.43 / 49.40; Layer-DefensiveKV 48.01 / 49.46 / 49.52 / 49.26 |
| DefensiveKV T3 | Llama-3.1-8B, RULER 32K (89.97) | 20 / 40% | CriticalKV 66.57 / 84.51; DefensiveKV 84.91 / 89.91 |
| Compactor, arXiv:2507.08143, T1 | Llama-3.1-8B, LongBench (42.4) | 50 / 25 / 10 / 5% | Compactor 44.9 / 42.5 / 38.8 / 33.9; KeyDiff 43.9 / 40.0 / 33.1 / 27.7; SnapKV 41.2 / 38.5 / 33.3 / 29.7 |
| KV², arXiv:2610.03198, T4 | Qwen3-8B, RULER 16K (93.01) | 50 / 25 / 10 / 5% | KVzip 93.08 / 92.64 / 78.33 / 39.13; KV² 93.09 / 90.27 / 76.18 / 70.38; Expected Attention 92.63 / 85.42 / 62.82 / 45.77 |
| RestoreKV, arXiv:2608.01247, TD | LongBench 16 tasks; Qwen3-8B (48.2), Llama-3.1-8B (46.4) | 12.5 / 6.25% | Qwen3-8B KVzip 45.2 / 28.6; Llama KVzip 44.7 / 33.5 |
| KVzip, arXiv:2505.23416, T2 | **Qwen2.5-7B**, SQuAD multi-question | 30% | KVzip 94.37; SnapKV 32.15 |
| LagKV, arXiv:2504.04704 | **Qwen2.5-7B-Instruct**, RULER-16K (90.8) | 75 / 50 / 25 / 12.5% | LagKV 82.5 / 73.5 / 56.6 / 42.4; SnapKV 60.7 / 46.1 / 34.4 / 26.9 |
| ResKV, arXiv:2607.29591 | **Qwen2.5-7B**, RULER-4K (93.57), LongBench (48.14) | 10 / 20 / 30 / 40% | RULER SnapKV 16.81 / 25.42 / 30.56 / 34.99; LongBench SnapKV 33.22 / 39.02 / 42.08 / 43.98 |

### 4.2 Question visible

**Behavior-Preserving KV, Table 1 (arXiv:2610.06479; verified from source).** ρ = fraction
evicted; cells at ρ = 0.50 / 0.75 / 0.90.

*Setting caveats.* (i) The paper does not say in so many words whether the question is visible. It
scores at "prompt-end positions for prefill-time compression", and RULER and LongBench prompts end
with the question, so question-visible is **inferred**. (ii) Its budget accounting differs from
the KVPress leaderboard: "protected entries always count toward the retained budget", baselines
use uniform layer budgets, its own mask is per layer-token and "counted after expansion" to KV
heads. (iii) Its KVzip rows are far below the leaderboard's (61.2 of 80.2 at ρ = 0.75 on RULER 8K
here, versus 95.2 of 95.7 on RULER 4k there). Treat this table as internally consistent only; do
not set its numbers beside leaderboard numbers.

| Model | Benchmark (full) | SnapKV | KVzip | CAOTE | Behavior-Preserving |
|---|---|---|---|---|---|
| Qwen3-8B | LongBench avg (48.9) | 45.1 / 40.7 / 32.2 | 45.9 / 42.7 / 36.1 | 47.0 / 44.4 / 37.2 | 47.9 / 47.4 / 41.6 |
| Qwen3-8B | RULER 8K (86.1) | 78.8 / 62.7 / 47.9 | 81.8 / 66.2 / 52.4 | 82.3 / 70.1 / 56.7 | 83.0 / 75.4 / 66.2 |
| Llama-3.1-8B | LongBench avg (47.3) | 43.4 / 38.2 / 29.5 | 44.5 / 40.9 / 35.4 | 46.4 / 43.4 / 37.8 | 47.0 / 44.8 / 41.8 |
| Llama-3.1-8B | RULER 8K (80.2) | 71.5 / 56.8 / 41.2 | 74.3 / 61.2 / 46.8 | 75.2 / 63.1 / 51.0 | 76.0 / 73.8 / 61.2 |

Its ablation (Llama-3.1-8B, RULER 8K, ρ = 0.75): singleton logit-KL score 71.9; pool-refine 73.8;
all-candidate refinement 74.1 — against CAOTE 63.1 with the same removal term in an isotropic norm.
Compression time 1.68–1.97 s per example versus 0.24–0.29 s for SnapKV.
Caveat: its RULER-16K full score is 79.5 where others report ≈93, so its harness differs.

**Fixed token budgets, LongBench.**

| Source (budget) | Model (full) | Budgets | Values |
|---|---|---|---|
| CAKE, arXiv:2503.12491 (total = N·L) | Llama-3.1-8B (49.06) | 128L / 512L / 1024L | H2O 41.67 / 44.39 / 46.11; SnapKV 42.53 / 46.92 / 47.95; PyramidKV 41.94 / 46.59 / 47.69; CAKE 43.39 / 47.19 / 48.13 |
| CAKE T8 | **Qwen2.5-7B-Instruct** (48.87) | 128L / 1024L | H2O 38.30 / 44.14; SnapKV 40.09 / 47.27; PyramidKV 36.83 / 45.85; CAKE 41.68 / 47.70 |
| LAVa, arXiv:2509.09754, T6 | **Qwen2.5-7B-Instruct** (48.96) | 128 / 256 / 512 / 1024 per head | SnapKV 39.60 / 43.32 / 45.32 / 47.43; Ada-SnapKV 40.24 / 43.41 / 45.71 / 47.47; CAKE 40.26 / 43.53 / 45.45 / 47.47; LAVa 40.69 / 43.84 / 45.74 / 47.64 |
| LookaheadKV, arXiv:2603.10899, T14 | Qwen3-8B (49.46) | 64 / 128 / 512 / 1024 | SnapKV 35.05 / 42.13 / 47.64 / 48.45; LAQ 37.31 / 46.52 / 48.77 / 48.84; LookaheadKV 43.53 / 47.46 / 48.93 / 49.04 |
| LaProx, arXiv:2605.07234 | Qwen3-8B (46.17) | 128L / 256L / 512L / 1024L | SnapKV 38.33 / 42.09 / 44.46 / 45.13; CAKE 39.14 / 43.16 / 45.12 / 45.63; CriticalKV 39.15 / 42.97 / 44.82 / 45.02; LaProx 41.57 / 44.30 / 45.55 / 46.04 |
| DropKV, arXiv:2610.22130 | **Qwen2.5-7B-1M**, RULER 128K (87.01) | 5 / 10 / 30% kept | DropKV 83.77 / 85.31 / 86.25; CriticalKV 77.43 / 81.26 / 85.90; SnapKV 76.68 / 79.68 / 85.62; KeyDiff 57.36 / 67.81 / 75.60 |

### 4.3 Other benchmarks

| Benchmark | Source | Setting | Values |
|---|---|---|---|
| LongBench-v2 | CapKV, arXiv:2604.25975, T5 | Qwen3-8B, 118 samples at 32K–128K, full 44.5; "C.R." 0.5 / 0.75 / 0.9 | CapKV 43.7 / 47.9 / 44.8; Expected Attention 45.4 / 45.4 / 43.7; SnapKV 46.2 / 38.7 / 42.9. Several cells exceed the full score — noisy. |
| LongBench-v2 | InertiaKV, arXiv:2609.03515, T4 | Qwen2.5-7B, 90% removed, full 0.249 | InertiaKV 0.254; KVzip 0.235; SnapKV 0.229 |
| InfiniteBench | KV², T5 | Qwen2.5-7B-Instruct-1M, full 47.73; 2 / 5 / 10% kept | KeyDiff 34.16 / 36.74 / 38.05; KVzip 30.68 / 36.68 / 40.47 |
| LongEval | ZipCache, arXiv:2405.14256 | LLaMA3-8B, 200-line retrieval | FP16 100; H2O (2.5×) 0; KIVI 96 |
| SCBench (multi-turn / multi-request) | arXiv:2412.10319, T4 | Llama-3.1-8B, full 48.7 / 37.2 | SnapKV at 1/32 kept 20.9 / 15.2; PyramidKV 21.0 / 15.3; StreamingLLM 15.5 / 14.5 |
| Needle (NeedleBench) | CAKE T10–12 | Llama-3.1-8B, 32K, full 89.04; 1024L / 512L / 256L | H2O 77.37 / 66.00 / 51.75; SnapKV 86.22 / 75.35 / 59.61; CAKE 86.46 / 77.19 / 61.42 |
| Decode-time (AIME25) | IndexMem++, arXiv:2611.07605, T8 | Qwen3-8B, K = 2048 / 1024 tokens, full 0.700 | KVzap 0.446 / 0.183; R-KV 0.229 / 0.121; IndexMem++ 0.600 / 0.450 |

**Gaps in the published record.** LongBench-v2 has only three small tables and none covers the
classic methods. LongEval has one table. Most KVzip results are figures only. No Qwen 7B/8B numbers
were found for HeadKV, SCOPE or GemFilter.

### 4.4 Where our target models appear

| Model | Where |
|---|---|
| Llama-3.1-8B-Instruct | KVPress leaderboard; nearly every 2025–26 paper |
| Qwen3-8B | KVPress leaderboard; Expected Attention, KVzap, CapKV, KV², RestoreKV, LookaheadKV, LaProx, Behavior-Preserving |
| Qwen2.5-7B-Instruct (and -1M) | CAKE, LAVa, KVzip (one number), LagKV, ResKV, DropKV, Fast KVzip, KV², InertiaKV |

Method rankings change with the model: at 90% removed Expected Attention scores 65.4 on Qwen3-8B
and 30.6 on Llama-3.1-8B, while KeyDiff does the reverse (37.9 vs 61.1).

---

## 5. Fundamental weaknesses — what is documented

Evidence class: **E** = experiment with numbers; **F** = figure only; **A** = asserted. Mapped to
the eight candidate failures in the project brief.

| Candidate failure | Verdict | Evidence |
|---|---|---|
| **Context-dependent token importance** (query dependence) | **Documented, strongest** | E: SnapKV 88.90 Q-visible vs 69.66 Q-hidden at 50% removed (leaderboard, verified). E: SCBench — SnapKV 20.9 vs 48.7 full on multi-turn. E: KVzip T2 — SnapKV 32.15 vs 94.37. E: arXiv:2608.25230 — question-agnostic compression "lowers retrieval accuracy by 87.6 points". Theory: arXiv:2607.01520 — beating random sampling uniformly requires information about future queries (abstract only). |
| **Causal influence on generation** (attention ≠ importance) | **Documented, contested** | E: CriticalKV, OBCache, CAOTE, Behavior-Preserving all gain by replacing attention mass with output effect. E: Attic-KV — rehearsing the question with its answer keeps a 5% subset at 93.5 vs 37.8 for rehearsing the document. Against: arXiv:2605.08234 and arXiv:2512.12008 find value-aware scoring helps only on part of the grid; LORE-KV reports ≤0.09 LongBench change from swapping the error metric. |
| **Functional importance / internal computational roles** | **Not studied** | No paper found that asks *which model functions* lose their inputs under eviction. Nearest: head-role work (retrieval heads, DuoAttention, HeadKV), probing ("Binding Breaks First", ICLR 2027 submission, abstract only), and behavioural studies ("Pitfalls", ACL 2026: eviction "disproportionally targets certain instructions"). |
| **Redundant information** | **Asserted, not measured** | F: R-KV — repeated content gets disproportionate attention in reasoning traces. A: Compactor. No paper quantifies duplication or coverage of a top-k kept set. |
| **Complementary information** | **Asserted, not measured** | Mask-level refinement in Behavior-Preserving adds ≈1.9 points over singleton scoring (E), which is the only quantification found of set effects. |
| **Cross-layer dependencies** | **Partly documented** | E: joint selection across layers lifts DefensiveKV 46.68 → 48.01 at 20% kept. E: LU-KV global budgets lift SnapKV on RULER-16K from 43.82 to 83.70. No controlled measurement of how evicting at layer ℓ changes later layers' need for the token. |
| **Semantic relevance** | **Weakly supported as a gap** | Chunk/sentence methods exist (ChunkKV, SentenceKV, EpiCache). A program-evolution study attributes +67.2 RULER points to the scorer and ≈0.1 to chunk structure (arXiv:2608.14555, one cell, own baseline). |
| Per-head heterogeneity (not in brief) | Documented; costly to exploit | E: Ada-KV, HeadKV, LKV. E: arXiv:2608.25230 — enforcing equal physical per-head budgets costs 14.1–62.2 points. |
| Task dependence (not in brief) | Documented | E: arXiv:2502.01941 — 1-shot accuracy 0.5 → 0.05 as kept ratio goes 30% → 10%. E: sub-task table in §3. |
| Eviction during generation (not in brief) | Documented | E: IndexMem++ T8; DefensiveKV — retained importance averages 0.92 but falls to 0.34 at the worst step. |

---

## 6. Research gaps

**Supported by the evidence above**

1. **What future demand looks like, by function.** With the question hidden, the methods that work
   simulate one kind of future use — verbatim reconstruction (KVzip ≈2× prefill; EchoPress, a
   cheaper approximation) — or back-propagate (KVgrad, 3–4×), or are trained. They lose
   *aggregation* first (§3). The analytic alternative, Expected Attention, models all future
   queries in a head as one Gaussian fitted to the prompt's own queries, and loses two specific
   needle sub-tasks almost completely at 75% removed — as does SnapKV even when it sees the
   question (§3). Each estimator therefore protects the reads of some kinds of future computation
   and not others, and no paper characterises which. The question-visible failure matters: it
   says the missing information is about reads made *while generating*, not only about the
   question.
   Related: decode-time methods already model future queries as clusters or a phase mixture
   (BeaconKV, arXiv:2609.04971; AgentKV, arXiv:2609.14872), with components defined by query
   similarity or a chat-template parser — not by what the model is computing. LORE-KV
   (arXiv:2610.07643) reports that prompt-side queries mismatch decode-time queries.
2. **No functional account of eviction damage.** Nobody has shown which internal functions break,
   or why a score under-protects them.
3. **The MLP-mediated path is unused.** The strongest question-visible score follows only the
   direct path to the unembedding and states that MLP and later-attention responses are treated as
   error (arXiv:2610.06479).
4. **Unmeasured basics:** redundancy/coverage of kept sets; layer-to-layer propagation of an
   eviction.
5. **Causal ground truth at scale.** Knockout oracles exist only in small form (AvoKV-E: 892 and
   5,440 token-level candidates on one model; Behavior-Preserving: mask-level KL for validation).

**Not supported — do not claim**

- "Existing methods ignore structure, and structure is what matters." Chunk-, sentence- and
  community-level methods exist, and the one decomposition found credits the scorer.
- "Attention-based scores are simply wrong." Realised attention explains much of the damage; the
  problem is not knowing it in advance.
- "Bridge tokens are systematically evicted." No measurement of this was found, in the literature
  or in this repo.

---

## 7. Evaluation pitfalls a new paper must handle

1. **Question visibility.** Report Q-hidden by default and Q-visible separately. KVPress excludes
   the question because including it "would artificially favors methods such as SnapKV".
2. **Masking versus real eviction.** Non-uniform per-head budgets are evaluated in KVPress as
   attention masks on a full-size cache. Report a uniform physical per-head budget as well.
3. **Saturation.** RULER-4k does not separate methods below 50% removed. Use 75% and 87.5%, and
   longer contexts (16K+).
4. **Anchors.** Always print the full-cache score from the same harness; never import baselines
   from other papers.
5. **Per-sub-task results.** Averages hide opposite failure profiles (§3).
6. **Peak memory.** Post-prefill eviction does not reduce prefill memory; say which memory is
   saved, and measure it.
7. **Model dependence.** Rankings flip between Llama-3.1-8B and Qwen3-8B; one model is not enough.
8. **Baseline drift.** Expected Attention on Qwen3-8B RULER-4K at 75% removed is reported as 88.3,
   71.00 and 22.18 by three papers using the same library. Pin library commit and configs.

---

## 8. Baselines a submission must include

| Regime | Must have | Should have |
|---|---|---|
| Question hidden | KVzip / KVzip+, **EchoPress**, Expected Attention, KeyDiff, SnapKV, random, full cache | KVgrad, KVzap, Compactor, DefensiveKV or CriticalKV, GVote |
| Question visible | SnapKV, Ada-KV, CAKE or PyramidKV, DropKV or CAOTE, **Behavior-Preserving KV** | LaProx, HeadKV, DuoAttention, LookaheadKV/LAQ if learned methods are in scope |
| Decode-time | R-KV, KVzap, StreamingLLM, TOVA, random-with-prompt-kept (arXiv:2609.03430) | BeaconKV, ThinKV, AgentKV, IndexMem++/TRIM-KV, AvoKV-E |
| Internal | the repo's attention-chunk community method (SubKV), re-run in the new harness | CommunityKV, ChunkKV |

---

## 9. Conflicts, unverified items, and what was not covered

**Conflicts between sources**
- Expected Attention Table 1 prints SnapKV on Llama-3.1-8B RULER-4k as 88.8 / 81.8 / 63.2 at
  25 / 50 / 75% removed; the leaderboard files give 81.83 / 69.66 / 43.36. The file values are the
  ones I recomputed.
- KVzip on Qwen3-8B LongBench at 75% removed: 49.8 in one paper, 38.00 in another.
- CriticalKV on Llama RULER-32K at 20% kept: 66.57 (DefensiveKV's table) vs 58.26 (LaProx's).

**Unverified or weakly sourced**
- KVgrad: paper not read (OpenReview blocked); rule taken from the KVPress source.
- Venues from secondary sources only: PyramidKV (COLM 2025), DefensiveKV (ICLR 2026), LU-KV and
  CapKV (ICML 2026 per READMEs), Behavior-Preserving KV (EMNLP 2026 per the arXiv journal-ref
  field as reported by an agent).
- Abstract-only: SWIFT, "How Active Readout Paths Shape KV-Cache Sensitivity", "Binding Breaks
  First", "The risk of KV cache compression", KVDiagnosis.

**Not covered**
- About 100 of roughly 195 eviction-relevant 2025–26 arXiv papers were looked at.
- Figure-only results were not digitised (most of KVzip, Fast KVzip, the L2-norm paper).
- LongBench truncation lengths are not stated in most papers, so they are missing here.
- Architecture-venue work (ASPLOS/ISCA/MICRO/HPCA) on KV-cache hardware was not surveyed; it is
  outside the method question.

---

## 10. Source list

- KVPress library and leaderboard: https://github.com/NVIDIA/kvpress ;
  https://huggingface.co/spaces/nvidia/kvpress-leaderboard
- Classic: H2O 2306.14048 · Scissorhands 2305.17118 · StreamingLLM 2309.17453 · FastGen 2310.01801
  · TOVA 2401.06104 · SnapKV 2404.14469 · PyramidKV 2406.02069 · PyramidInfer 2405.12532 · Ada-KV
  2407.11550 · CAKE 2503.12491
- Head-level and second wave: HeadKV 2410.19258 · DuoAttention 2410.10819 · RazorAttention
  2407.15891 · DynamicKV 2412.14838 · SCOPE 2412.13649 · CriticalKV 2502.03805 · DefensiveKV
  2510.13334 · LAVa 2509.09754 · GemFilter 2409.17422 · Knorm 2406.11430 · Quest 2406.10774 · KIVI
  2402.02750 · ZipCache 2405.14256
- Query-agnostic: Expected Attention 2510.00636 · KVzip 2505.23416 · KVzap 2601.07891 · Fast KVzip
  2601.17668 · Compactor 2507.08143 · KeyDiff 2504.15364 · LagKV 2504.04704 · Q-Filters 2503.02812
  · DMS 2506.05345 · LU-KV 2602.08585 · CapKV 2604.25975 · RestoreKV 2608.01247 · KV² 2610.03198 ·
  Attic-KV 2610.12133 · EchoPress 2610.00412
- Future-query models: GVote 2509.03136 · BeaconKV 2609.04971 · AgentKV 2609.14872 · ThinKV
  2510.01290 · EchoPress 2610.00412 · LORE-KV 2610.07643
- Output-aware: CAOTE 2504.14051 · OBCache 2510.07651 · DropKV 2610.22130 · LaProx 2605.07234 ·
  ReST-KV 2605.08840 · Behavior-Preserving KV 2610.06479 · LORE-KV 2610.07643
- Learned: LookaheadKV 2603.10899 · TRIM-KV 2512.03324 · Make Each Token Count 2605.09649 ·
  IndexMem++ 2611.07605 · ForesightKV 2602.03203 · Locret 2410.01805
- Structure: ChunkKV 2502.00299 · CommunityKV 2610.00418 · PRKV 2611.24969 · SentenceKV 2504.00970
  · EpiCache 2509.17396 · R-KV 2505.24133
- Analyses and benchmarks: RULER 2404.06654 · SCBench 2412.10319 · Pitfalls 2510.00231 · risk of
  KV cache compression 2607.01520 · Trust the Mass 2608.25230 · query-visibility audit 2607.11942 ·
  program evolution 2608.14555 · Periodic Weak Spots 2609.36322 · Random Attention 2609.03430 ·
  What Matters for Decoding-Time Eviction 2609.03515 · AvoKV-E 2610.03007 · KVDiagnosis 2608.09412
  · value-aware diagnostic 2605.08234 · 2512.12008 · 2502.01941 · Yuan et al. 2407.01527 · Gao et
  al. 2503.24000 · survey 2603.20397
