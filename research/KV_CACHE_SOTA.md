# KV-Cache Eviction — State of the Art (as of 2026-11-20; updated 2026-11-21)

Sources are primary papers and official repositories, plus, where marked, the in-project review
files in `paper/review/`: S1–S4 are review reports, each an in-project AI reading, not peer
review; S5 is the Stage 5 change spec (`paper/review/S5_CHANGE_SPEC.md`), the lead's instructions for
these edits, not a review reading. `arXiv:ID` means https://arxiv.org/abs/ID.

**How to read the numbers.** Papers use opposite budget conventions and different harnesses. Each
table states its own convention; nothing is converted. **R** = fraction of the cache *removed*,
**K** = fraction *kept*, **T** = fixed token count. **Q-hidden** / **Q-visible** = whether the
question was part of the text being compressed. Numbers from different blocks are **not
comparable**: the full-cache score for the same model on LongBench ranges from 39.96 to 49.94
across papers.

**Verification.**
- *Verified by the lead:* the scores and sub-task values marked ✓ in §3, recomputed from the
  Space's raw `metrics.json`. All but one are lead-recomputed (2026-11-21, Space commit
  e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`): the script's `--assert` run
  recomputes the 13 means it checks and each matches the stated value (exit 0; a planted wrong
  value is caught), and the sub-task values are the ones the same run prints
  (`paper/review/checks/recompute_leaderboard_cells.out.txt`; S5 §10.1 R36). The exception, and the
  unmarked cells of the §3 rows named "as first tabulated", come from the lead's earlier
  recomputation (2026-11-20, exact match; §3 legend). Also verified by the lead: the KVPress
  README method list; Behavior-Preserving KV method, tables and ablation (from its LaTeX source);
  Expected Attention's method (arXiv HTML); existence, title and date of every arXiv ID named in
  §3 and §6 before 2026-11-21 (IDs added later carry their own source label where they appear).
- *Verified by the S4 council judge* (an in-project AI reading, not peer review): the leaderboard
  cells marked † in §3, at Space commit e81fc403a5 (`paper/review/S4_COUNCIL_REPORT.md` Appendix D); on
  cells also marked ✓ it is an additional check.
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
   45.13, SnapKV 27.21. On Qwen3-8B (full 95.32): 92.24 / 72.78 / 22.02. On Llama, LU-KV's
   offline per-head budgets on an Expected Attention scorer with settings different from that
   row's (ε 0.02, sink 4, window 1) reach 91.83 (its 0.875 row removes 0.880), so much of the
   collapse there looks like a head-budget effect, mixed with scorer settings (our inference; §3
   caveats; curve provenance open, §9).
4. **The cheap-and-good slot is contested, not empty.** EchoPress (arXiv:2610.00412) claims to match
   KVzip from 50% to 90% removed on LongBench and RULER, training-free, by approximating KVzip's
   replay with prefill queries and reconstructing only the first chunk (1.7–19.6× lower overhead;
   abstract verified, results not independently reproduced, not on the leaderboard). Within the
   reconstruction family, KVzip+'s output normalisation largely repairs the *aggregation* loss at
   87.5% removed (our inference from a cross-run comparison; §3). What no paper was found to show
   is a method that fixes the family's other *specific failures* — collapse below ≈6% kept, and no
   decode-time use — or that does this under a physically enforced uniform budget.
5. **Best-documented weakness:** dependence on the query. **Asserted but not found measured in
   the sources searched:** redundancy among kept entries, and cross-layer dependency.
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
| DuoAttention | ICLR 2025, arXiv:2410.10819 | trained gate per KV head: retrieval heads keep all, others sink + recent | — | cliff past 50% (unit not recorded: head fraction or entries; compare only by the fraction of entries removed, §3, S5 §10 R1) |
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
| TRIM-KV / *The Gating Mechanism of KV Cache Eviction* (its repository names the method IndexMem++) / "Make Each Token Count" | arXiv:2512.03324 / 2611.07605 / 2605.09649 | learned retention gates, distillation to full cache | learned | trained |
| R-KV | arXiv:2505.24133 | $\lambda I-(1-\lambda)R$, $R$ = key cosine redundancy | decode-time | reasoning models |

Orthogonal: quantisation (KIVI, ZipCache, CALFA-KV), channel pruning (ThinK), merging (CaM,
KVMerger, D2O), sparse *attention* without eviction (Quest).

Official implementations for ≈45 of these exist in one library, NVIDIA KVPress
(https://github.com/NVIDIA/kvpress) — verified from its README. Behavior-Preserving KV, HeadKV,
CAKE and DefensiveKV are not in it.

---

## 3. One consistent setting: the KVPress leaderboard

Source: https://huggingface.co/spaces/nvidia/kvpress-leaderboard (result files last modified
2026-10-05; cells marked ✓ or † re-checked at Space commit e81fc403a5, except one ✓ cell from the
lead's earlier recomputation, named in the legend below the table). RULER, 4,096-token contexts,
6,500 samples, 13 sub-tasks, greedy decoding. Score = mean of the 13 sub-task `string_match`
values. Columns = fraction **removed**. "NU" = non-uniform per-head budget (see §7, masking
caveat). "Question visible" is KVPress's query-aware mode, which appends the question to the
context before compression. Every leaderboard cell ran with `flash_attention_2` and dtype auto,
not with SDPA in fp16 on a V100; none has been reproduced in this project yet.

This RULER-4k set is in the project's report pool P (`configs/data_pools.yaml`, P_report). Its public
aggregates are already known to the authors (the S4 council used them when proposing the strata
and the QA 2×2, `paper/review/S4_COUNCIL_REPORT.md` Appendix C), and nothing in this section fixes a
design choice: the best rival, strata, n and n_max are fixed on pool G only (S5 §2.6;
`configs/gates.yaml`, G4_residual best_rival). G0 reads this set only for the harness verdict, with
sealed per-item outputs (G0_harness carve_out). Every gate decision, in any phase, uses pool G
only, never P; the exceptions are this G0 carve-out and the Phase 1 decisive test and residual
table, which run on pool P after the freeze commit. The best rival b* is selected on half A of
pool G; the venue-trigger residual and any "rivals suffice" interval at the decision meeting are
read on half B, outside the reserved slices (`B_reserve_1`, `B_reserve_2`); the confirmatory
residual is the pool-P residual table, whose 4k cells are read on reserved-seed RULER-4k items of
pool P that G0 did not run, not on this leaderboard set, and this is disclosed (S5 §10.3 R56, R59;
`configs/gates.yaml` version 2.4.1, G4_residual best_rival_halves; `configs/data_pools.yaml`
version 1.4.1, P_report). Pool P is analysed once, at the pre-declared n,
with no interim looks; no data are added on P, in the decisive test or elsewhere, and an
inconclusive result there gives no claim in either direction and is reported descriptively (S5
§10.1 R22, R27; §10.2 R39, R47; `configs/gates.yaml` version 2.4.1, global_rules pool and
pool_P_single_look, and G3_mediation phase1_decisive decision).

### Llama-3.1-8B-Instruct (no compression 95.69)

| Press | 0.25 | 0.50 | 0.75 | 0.875 | 0.9375 |
|---|---|---|---|---|---|
| **Question hidden** | | | | | |
| RestoreKV+ (trained; NU) | 95.58 | 95.59 | 95.48 | 94.85 | 88.21 |
| KVzip+ (NU) | 95.50 | 95.46 | 95.23 | 93.35 ✓ † | 74.16 ✓ † |
| KVzip (NU) | 95.47 | 95.43 | 95.24 | **92.80** ✓ | 74.37 ✓ † |
| KVgrad (NU) | 95.57 | 95.50 | 95.08 | 93.05 | 84.35 |
| LU-KV budgets on Expected Attention (NU) | 95.62 | 95.45 | **95.06** ✓ | **91.83** ✓ | — |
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

✓ = lead-recomputed (2026-11-21, Space commit e81fc403a5;
`paper/review/checks/recompute_leaderboard_cells.py`; S5 §10.1 R36): the script's `--assert` run
recomputes the 13 means it checks and each matches the stated value (exit 0; a planted wrong value
is caught); one of the 13 is the no-compression mean in the heading above (95.69). The
`niah_single_3`, `niah_multikey_3`, `cwe` and `qa_1` values are the ones the same run prints
(`paper/review/checks/recompute_leaderboard_cells.out.txt`) and are not asserted. The LU-KV and
DuoAttention on-the-fly cells were initially tabulated in `paper/review/S1_citation_check.md` (`cwe`
rounded to one decimal there). Exception:
SnapKV question visible at 0.50 (88.90) is not in that run; its ✓ is the lead's earlier
recomputation from `metrics.json` (2026-11-20; Space commit not recorded). † = verified by the S4
council judge from `metrics.json` at Space commit e81fc403a5 (`paper/review/S4_COUNCIL_REPORT.md`
Appendix D; the council is an in-project AI reading, not peer review); on a cell marked ✓ † it is
an additional check. Other cells are agent-reported. The leaderboard's path label for 0.875 is
"0.88". The KVzip 0.9375 cell and the KVzip+ 0.875 and 0.9375 cells use the model-id string
`Meta-Llama-3.1-8B-Instruct`; the other cells of that run use `Llama-3.1-8B-Instruct` (cross-run;
S5 §10.1 R36).
- **LU-KV** (offline per-head budgets on Expected Attention), at 0.75 and 0.875 removed:
  `niah_single_3` 100.0 and 92.6 ✓, against 11.4 and 0.0 for the Expected Attention row ✓;
  `niah_multikey_3` 99.8 and 95.2 ✓, against 28.2 and 0.2 ✓; `cwe` 98.66 and 83.26 ✓, against
  95.86 and 45.66 ✓ (see "What fails first"). Its 0.875 cell actually removes 0.880 of the cache.
  Its scorer settings differ from the Expected Attention row's (Readings, below).
- **KVzip+ vs KVzip** is a cross-run comparison at 0.875: the two cells use different model-id
  strings and config schemas (§9). At 0.875 (all ✓ †): KVzip+ mean 93.35, `cwe` 93.94, `qa_1`
  79.2; KVzip `cwe` 84.34, `qa_1` 79.8. At 0.9375 (all ✓ †): KVzip 74.37, KVzip+ 74.16; both
  cells use the model-id string `Meta-Llama-3.1-8B-Instruct`, as KVzip+ does at 0.875, so KVzip's
  own 0.875 and 0.9375 cells are cross-run (S5 §10.1 R36).
- **DuoAttention** is not in the columns: its `head_compression_ratio` is a fraction of KV heads,
  not of entries. All DuoAttention cells are reported and compared by the fraction of entries
  removed, with the nominal head fraction stated alongside (S5 §10 R1; `configs/gates.yaml`,
  G4_residual comparability). The leaderboard has two configurations; they differ, and neither
  stands in for the other (S5 §7, §10 R1, R15). Model-id keying and calibration data: §9.
  - *Released gates* (cells †; labelled released-gates in S5 §7): nominal head fraction 0.75,
    ≈ 0.68 of entries removed at L = 4,096 (the S4 council's arithmetic with the released config's
    sink 128 and recent 256, Appendix D) — mean 73.20 ✓ † (`niah_single_3` 96.2 ✓ †,
    `niah_single_1` 48.6 †); nominal head fraction labelled 0.88 (a path label, legend above), entry
    fraction not recorded in the sources — mean 26.50 ✓ †. These gates for Llama-3.1-8B-Instruct
    tie (57 of the 256 KV-group gates are exactly 1.0; 234 are ≥ 0.5; verified by the S4 council
    judge from the released `config.json`, Appendix D), so a small "retrieval head" set cannot be
    taken from them; LU-KV's curve is the head-level rival.
  - *On-the-fly gates*, labelled 0.75 in `paper/review/S1_citation_check.md` (unit not recorded there;
    DuoAttention's ratio is a head fraction, S4 Appendix D); entry fraction not recorded — mean
    93.71 ✓ (`niah_single_3` 99.8 ✓, `niah_multikey_3` 99.6 ✓, `cwe` 95.18 ✓). The name points to
    KVPress's experimental `on_the_fly_scoring`, which an S1 agent describes, from reading the code
    (not run), as an attention-statistic approximation, not the trained gates
    (`paper/review/raw/S1_head_level_literature.md`).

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
| no compression | 99.62 ✓ | 100.0 ✓ | 99.8 ✓ | 87.8 ✓ † / 62.4 † | 99.88 |
| KVzip, 0.875 | 84.34 ✓ † | 100.0 ✓ | 97.8 ✓ | 79.8 ✓ † / 56.2 | 99.44 |
| KVzip+, 0.875 (cross-run vs KVzip) | 93.94 ✓ † | — | — | 79.2 ✓ † / — | — |
| Expected Attention, 0.75 | 95.86 ✓ | **11.4** ✓ | **28.2** ✓ | 58.8 ✓ / 50.6 | 96.92 |
| LU-KV + Expected Attention, 0.75 | 98.66 ✓ | **100.0** ✓ | **99.8** ✓ | — | — |
| Expected Attention, 0.875 | 45.66 ✓ | **0.0** ✓ | **0.2** ✓ | — | — |
| LU-KV + Expected Attention, 0.875 (removes 0.880) | 83.26 ✓ | **92.6** ✓ | **95.2** ✓ | — | — |
| DuoAttention, on-the-fly gates, labelled 0.75 (entry fraction not recorded; DuoAttention note above) | 95.18 ✓ | 99.8 ✓ | 99.6 ✓ | — | — |
| SnapKV, 0.50, Q-hidden | 98.26 ✓ | 5.4 ✓ | 19.8 ✓ | 75.6 ✓ † / — | — |
| SnapKV, 0.50, Q-visible | 97.72 | 37.2 | 85.0 | 88.0 † / — | — |
| SnapKV, 0.75, Q-hidden | 84.4 | 2.4 | 1.6 | 56.2 / 37.6 | 59.8 |
| **SnapKV, 0.75, Q-visible** | 81.8 | **5.2** | **27.8** | 88.0 / 62.4 | 88.4 |
| AdaKV + SnapKV, 0.75, Q-visible | 94.8 | 5.8 | 47.0 | 87.8 / 61.6 | 94.8 |
| SnapKV, 0.875, Q-hidden | — | — | — | 36.2 † / — | — |
| SnapKV, 0.875, Q-visible | 47.7 | 2.4 | 2.2 | 82.2 † / 60.2 | 66.2 |
| AdaKV + SnapKV, 0.875, Q-visible | — | — | — | 84.2 † / — | — |
| AdaKV + DropKV, 0.875, Q-visible | — | — | — | 87.2 † / 62.8 † | — |
| KVzip, 0.75 | 98.7 | 99.8 | 100.0 | 84.4 / 61.0 | 99.8 |
| KeyDiff, 0.75 | 56.90 | 100.0 † | 0.0 † | 45.0 / 31.6 | 99.60 |

(Recomputed by the lead from `metrics.json`: the Expected Attention, SnapKV, AdaKV + SnapKV 0.75
and KVzip-0.75 rows as first tabulated (the lead's earlier recomputation, 2026-11-20), and the cells
marked ✓, lead-recomputed (2026-11-21, Space commit e81fc403a5;
`paper/review/checks/recompute_leaderboard_cells.py`; legend above). Cells marked † were verified by the
S4 council judge (legend above); on cells marked ✓ † both checks apply. The KVzip+ row and the
rows that carry only † cells were added from the council's check. Other cells are
agent-reported. "—" = not tabulated here.)

Other sub-tasks at 0.75 removed, for the same recomputed runs: `niah_single_1` and `niah_single_2`
stay at 99–100 for Expected Attention and for question-visible SnapKV; only `niah_single_3` and
`niah_multikey_3` collapse.

Readings **[our inference; suggestive only]** — these are public runs with `flash_attention_2` and
dtype auto, not V100 fp16 runs, and this project has not reproduced them:
- **Needles, question hidden: a head-budget (allocation) effect.** Attention-based estimators lose
  two *specific* retrieval sub-tasks while the other needle tasks hold: with 25% of the cache left,
  Expected Attention retrieves 11% of the `niah_single_3` needles that KVzip retrieves at 99.8%.
  LU-KV's offline per-head budgets on an Expected Attention scorer with different settings
  (caveats below) lift `niah_single_3` from 11.4 to 100.0 at 0.75 removed and from 0.0 to 92.6 at
  0.875, and `niah_multikey_3` from 28.2 to 99.8 and from 0.2 to 95.2 ✓. Caveats: the leaderboard
  Expected Attention row is AdaKV-wrapped (ε 0.01, alpha_safeguard 0.2, as summarised by the S4
  council judge, `paper/review/S4_COUNCIL_REPORT.md` Appendix C; not on its verified list), while LU-KV
  wraps Expected Attention with ε 0.02, sink 4 and window 1 (S5 §2.3b), so the lift mixes
  allocation with scorer settings; LU-KV's 0.875 cell removes 0.880; and which model and data built
  LU-KV's shipped curves is open, so this reading is conditional (§9).
- **Needles, question visible: a span effect (abstract only).** Seeing the question does not
  rescue SnapKV (5.2 on `niah_single_3` at 0.75 removed, 2.4 at 0.875), and online AdaKV
  allocation leaves it at 5.8 at 0.75 removed. Afterglow (OpenReview w2RJU9nP89, an ACL ARR
  October 2026 submission; abstract only) gives a span-by-head account of query-aware needle
  failures: attention scores mark where an answer span starts but fade over the rest of it, so
  later span tokens survive in only a few KV heads and are copied wrongly. Setting each token's
  score to the maximum of its own and its predecessors' decayed scores is reported, in the
  abstract, to lift four methods on Qwen3-8B and Llama-3.1-8B from 49–74 to 98–100 on needle
  retrieval at 87.5% removed, and by 17–30 points over the 13 RULER-4K tasks (abstract read via the
  OpenReview search API, S4 Appendix D; full text unread). Afterglow has no leaderboard cell.
- **Aggregation: largely a scoring artefact.** Reconstruction scorers lose *aggregation* first
  while retrieval holds (KVzip at 0.875: `cwe` 84.34). KVzip+, which divides by ‖h‖ and multiplies
  by ‖W_O v‖, scores `cwe` 93.94 at the same budget; the two cells are cross-run (§9).
- **The 4k QA shortfall is specific to question-hidden scoring.** At 0.875, KVzip and KVzip+ score
  `qa_1` 79.8 and 79.2 against 87.8 for the full cache, and question-hidden SnapKV scores 36.2.
  With the question visible, SnapKV scores 82.2, AdaKV + SnapKV 84.2 and AdaKV + DropKV 87.2
  (`qa_2` 62.8 against 62.4 for the full cache). At 0.50, SnapKV's `qa_1` is 75.6 question hidden
  and 88.0 question visible. In the query-aware mode the question's K/V are computed over the full
  cache before eviction, so "knowing the question" and "pre-fetching evicted content into the
  question's K/V" are confounded. Needles collapse in the same query-aware cells, and the budget
  base includes the question. The plan separates the two with a QA 2×2 (question used for scoring,
  yes / no × question K/V computed before / after compression); the margin that decides between
  "needs the question" and "missed for other reasons" is unset (set by the owner in a flagged
  commit before pool P opens) (S5 §2.3b, §10 R11; `configs/gates.yaml`, G4_residual
  axis1_b_vs_c_margin). This split is made for QA cells only (S5 §10.1 R33; `configs/gates.yaml`,
  G4_residual step0 split_b_vs_c).
- Multi-hop tracing is not the weak point for the leading family at this length.
- Withdrawn (2026-11-21): contradicted by the LU-KV + Expected Attention cells (question hidden) and
  by Afterglow's abstract (query-aware) — S2 M14 (Referee A, table row 4 and K2); S4 Appendix B.
  The reading was that these needle sub-tasks need reads made while the answer is generated, which
  neither prompt-end attention nor a marginal query model predicts. Full text in git history before
  this commit; the do-not-claim entry is in §6.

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
| Decode-time (AIME25) | *The Gating Mechanism of KV Cache Eviction*, arXiv:2611.07605, T8 (method named IndexMem++ in its repository) | Qwen3-8B, K = 2048 / 1024 tokens, full 0.700 | KVzap 0.446 / 0.183; R-KV 0.229 / 0.121; IndexMem++ 0.600 / 0.450 |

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
| **Context-dependent token importance** (query dependence) | **Documented, strongest** | E: SnapKV 88.90 Q-visible vs 69.66 Q-hidden at 50% removed (leaderboard; both recomputed by the lead, ✓ in §3). E: SCBench — SnapKV 20.9 vs 48.7 full on multi-turn. E: KVzip T2 — SnapKV 32.15 vs 94.37. E: arXiv:2608.25230 — question-agnostic compression "lowers retrieval accuracy by 87.6 points". Theory: arXiv:2607.01520 — beating random sampling uniformly requires information about future queries (abstract only). |
| **Causal influence on generation** (attention ≠ importance) | **Documented, contested** | E: CriticalKV, OBCache, CAOTE, Behavior-Preserving all gain by replacing attention mass with output effect. E: Attic-KV — rehearsing the question with its answer keeps a 5% subset at 93.5 vs 37.8 for rehearsing the document. Against: arXiv:2605.08234 and arXiv:2512.12008 find value-aware scoring helps only on part of the grid; LORE-KV reports ≤0.09 LongBench change from swapping the error metric. |
| **Functional importance / internal computational roles** | **Not found at the level of model functions** (within the searches of `paper/review/S1_LITERATURE_REPORT.md` §6; moderate confidence) | No paper found that asks *which model functions* lose their inputs under eviction. Nearest: head-role work (retrieval heads, DuoAttention, HeadKV), head-budget and span-by-head accounts of needle failures (LU-KV; Afterglow, abstract only; §3), probing ("Binding Breaks First", ICLR 2027 submission, abstract only), and behavioural studies ("Pitfalls", ACL 2026: eviction "disproportionally targets certain instructions"). |
| **Redundant information** | **Asserted; no measurement found** | F: R-KV — repeated content gets disproportionate attention in reasoning traces. A: Compactor. No quantification of duplication or coverage of a top-k kept set was found in the sources read (not specifically searched; `paper/review/S1_LITERATURE_REPORT.md` §5, H5 row). |
| **Complementary information** | **Asserted; one quantification found (E)** | Mask-level refinement in Behavior-Preserving adds ≈1.9 points over singleton scoring (E), which is the only quantification found of set effects. |
| **Cross-layer dependencies** | **Partly documented** | E: joint selection across layers lifts DefensiveKV 46.68 → 48.01 at 20% kept. E: LU-KV global budgets lift SnapKV on RULER-16K from 43.82 to 83.70. No controlled measurement of how evicting at layer ℓ changes later layers' need for the token was found in the sources read. |
| **Semantic relevance** | **Weakly supported as a gap** | Chunk/sentence methods exist (ChunkKV, SentenceKV, EpiCache). A program-evolution study attributes +67.2 RULER points to the scorer and ≈0.1 to chunk structure (arXiv:2608.14555, one cell, own baseline). |
| Per-head heterogeneity (not in brief) | Documented; costly to exploit | E: Ada-KV, HeadKV, LKV. E: arXiv:2608.25230 — enforcing equal physical per-head budgets costs 14.1–62.2 points. |
| Task dependence (not in brief) | Documented | E: arXiv:2502.01941 — 1-shot accuracy 0.5 → 0.05 as kept ratio goes 30% → 10%. E: sub-task table in §3. |
| Eviction during generation (not in brief) | Documented | E: *The Gating Mechanism of KV Cache Eviction* (arXiv:2611.07605; IndexMem++) T8; DefensiveKV — retained importance averages 0.92 but falls to 0.34 at the worst step. |

---

## 6. Research gaps

**Supported by the evidence above**

1. **What remains after the strongest repairs.** Three reported repairs largely remove 4k needle
   and aggregation failures (§3). Offline per-head budgets do so for the question-hidden needle
   failures on the leaderboard (LU-KV: `niah_single_3` 92.6 and `niah_multikey_3` 95.2 at 0.875,
   which removes 0.880, against 100.0 and 99.8 for the full cache; conditional on the open curve
   provenance and mixed with scorer settings, §3, §9). Span propagation is reported, in an abstract
   only, to remove query-aware needle failures (Afterglow; its four methods are not named there).
   Output normalisation narrows the aggregation loss (KVzip+, cross-run). What stays is mainly QA
   with the question hidden (a judgement of the S4 council): at 0.875 removed, KVzip and KVzip+ score
   `qa_1` 79.8 and 79.2 against 87.8 for the full cache. The sources read do not test whether this
   residual is recoverable by some subset keep-set at the same budget, or only by a selection that
   knows the question. All of it rests on public cells run with `flash_attention_2` and dtype
   auto, not V100 fp16. (This item replaces the earlier gap "what future demand looks like, by
   function", withdrawn with the needle reading it rested on: stub in §3, full text in git history
   before this commit. The models of future queries it cited — BeaconKV's query clusters, AgentKV's
   phase mixture, LORE-KV's sampled future queries — are listed in §2.1.)
2. **Not found within reach (moderate confidence): a neuron-level decomposition of eviction
   damage.** Head- and span-level accounts of the needle failures exist (LU-KV's head budgets;
   Afterglow's span-by-head account, abstract only). Searches of arXiv, OpenReview (search API),
   ACL Anthology, Semantic Scholar/OpenAlex and transformer-circuits found no earlier decomposition
   of KV-eviction damage over causally validated neuron groups. Blocked sources (the common list
   of S5 §10.1 R35): OpenReview note endpoints (403) for four close submissions
   (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) and Afterglow (w2RJU9nP89), whose full texts
   are unread; Google Scholar (403); DBLP (bot check); Semantic Scholar (429 on most calls); one
   arXiv export-API batch (searches, the four submissions and the indexes:
   `paper/review/S1_LITERATURE_REPORT.md` §5–§6; Afterglow: `paper/review/S4_COUNCIL_REPORT.md` Appendix D,
   "NOT RE-CHECKED", and `paper/review/raw/S1_gapfill_full.json`).
3. **No score found in the sources read models the MLP hop explicitly.** The strongest
   question-visible score follows only the direct path to the unembedding and states that MLP and
   later-attention responses are treated as error (arXiv:2610.06479). KVgrad's gradient of the
   final hidden-state norms passes through the MLPs implicitly (our reading of its rule in §2.1),
   and SWIFT's second-order score was read at abstract level only (`paper/review/S1_LITERATURE_REPORT.md`
   §3, C4 row).
4. **Not found measured in the sources searched:** redundancy/coverage of kept sets;
   layer-to-layer propagation of an eviction.
5. **Causal ground truth at entry granularity.** Causal intervention sets exist at head level
   (*Beyond Attention Entropy*: ≈1.5M single-head interventions; Zenodo preprint, not peer
   reviewed) and at block level (*Causal Evidence Sets*, arXiv:2607.21692: necessity / sufficiency
   by attention masking) (`paper/review/S1_LITERATURE_REPORT.md` §3, C2 row). The entry-level knockout
   sets found in the sources read are small (AvoKV-E: 892 and 5,440 token-level candidates on one
   model; Behavior-Preserving: mask-level KL for validation; arXiv:2610.17365: 150 decision points,
   agent-read, `paper/review/raw/S1_gapfill_full.json`). No count of entry-level studies was made (S1 §5).

**Not supported — do not claim**

- "Existing methods ignore structure, and structure is what matters." Chunk-, sentence- and
  community-level methods exist, and the one decomposition found credits the scorer.
- "Attention-based scores are simply wrong." Realised attention explains much of the damage; the
  problem is not knowing it in advance.
- "The needle failures show that these sub-tasks need reads made while the answer is generated,
  which neither prompt-end attention nor a marginal query model predicts." Withdrawn as §3's
  reading (stub in §3): offline head budgets largely remove the question-hidden failure on the
  leaderboard (LU-KV; conditional on its curve provenance, §9), and span propagation is reported,
  in an abstract only, to remove query-aware needle failures of this kind (Afterglow).
- "Bridge tokens are systematically evicted," as a finding of this project. BridgeBench
  (*Bridges over Heavy Hitters*, OpenReview BBTGt5IzyY, ICLR 2027 submission; abstract only) is a
  counterfactual benchmark with known bridges and physical eviction; cite it, and do not restate
  its results from the abstract.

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

This project's set, cut to 8 plus references, copied from `paper/review/S5_CHANGE_SPEC.md` §4 (it
replaces the earlier regime-by-regime list). The copied text includes lead resolutions made after
the editor pass (S5 §10 R1, R7, R9, R13); owner sign-off on them is pending (S5 §8, §10). "Fork B"
is the optional output-aware method branch (optional, deferred; not in Phase 0;
`RECOMMENDED_DIRECTION.md` §4.4); "S3" is `paper/review/S3_FEASIBILITY_REPORT.md`.

References (not counted): full cache; random.

| # | Method | Family | Regime | Source |
|---|---|---|---|---|
| 1 | StreamingLLM | structural (sinks + window) | both | KVPress |
| 2 | SnapKV | observation-window attention | question visible | KVPress |
| 3 | Expected Attention (uniform budgets, ε 0.02, sink 4, window 1) | analytic future query | question hidden | KVPress |
| 4 | **LU-KV + Expected Attention** | head-level allocation (mandatory rival) | question hidden | KVPress |
| 5 | **DuoAttention** (released gates, plus the on-the-fly-gates variant; reported by the fraction of entries removed, nominal head fraction stated) | head-level retrieval/streaming | both | KVPress |
| 6 | KVzip | reconstruction | question hidden | KVPress |
| 7 | **KVzip+** | reconstruction with output normalisation (rival repair for aggregation) | question hidden | KVPress |
| 8 | Behavior-Preserving KV (**conditional**: main table only if fork B runs; otherwise the question-visible appendix table) | output-aware (direct path) | question visible | re-implemented |

Rival-repair wrapper, not a standalone baseline: Afterglow, query-aware regime only, configured as
KVPress's registry entry `critical_adakv_snapkv_afterglow` (the leaderboard snapshot has no
Afterglow cell; S4 App. D).
**Owner decision (flagged):** KVzip+ replaces KeyDiff in the 8 on the council's recommendation
(KVzip+ cwe 93.94 vs KVzip 84.34 at 0.875, verified cells); KeyDiff moves to the appendix.
Appendix only: SubKV and GraphEviction (v1 project code, ported and run once in the new harness),
KeyDiff. Dropped from main tables: EchoPress, KVgrad, KVzap, Compactor, CriticalKV, DropKV,
PyramidKV, Ada-KV, HeadKV, CAKE, LaProx, TOVA, Knorm, ChunkKV, R-KV, BeaconKV, ThinKV, CommunityKV,
CAOTE, DefensiveKV, GVote, LookaheadKV / LAQ, AgentKV, TRIM-KV, and Expected Attention with offline
statistics (a fork-A proxy control, withdrawn with fork A). "Random with the prompt kept" is a
variant of the random reference. `ObservedAttentionPress` and `KVComposePress` are not used
(memory, S3).
C2's score set (the causal-fidelity benchmark of eviction scores) is the scoring rules of these 8
plus the appendix entries; it replaces "≥ 12 published scores" (lead decision; the owner may widen
it).

Notes outside the copied text: the KVzip+ vs KVzip comparison is cross-run (§9); the provenance of
the Afterglow configuration is in §9. Not assigned by the change spec: AvoKV-E (a knockout oracle,
§6 item 5) and the method of arXiv:2611.07605 (*The Gating Mechanism of KV Cache Eviction*;
repository name IndexMem++), both on the earlier decode-time list; their status is unset (set by
the owner in a flagged commit before the run it governs, and before pool P opens if it affects
pool P) (the default event, S5 §10.2 R48; `configs/gates.yaml` version 2.4.1, global_rules
default_event).

---

## 9. Conflicts, unverified items, and what was not covered

**Conflicts between sources**
- Expected Attention Table 1 prints SnapKV on Llama-3.1-8B RULER-4k as 88.8 / 81.8 / 63.2 at
  25 / 50 / 75% removed; the leaderboard files give 81.83 / 69.66 / 43.36. The file values are the
  ones used here; of the three, 69.66 is lead-recomputed (2026-11-21, ✓ in §3).
- KVzip on Qwen3-8B LongBench at 75% removed: 49.8 in one paper, 38.00 in another.
- CriticalKV on Llama RULER-32K at 20% kept: 66.57 (DefensiveKV's table) vs 58.26 (LaProx's).

**Leaderboard caveats** (`paper/review/S4_COUNCIL_REPORT.md` Appendix D)
- Every cell ran with `flash_attention_2` and dtype auto. This project's V100 runs use SDPA in
  fp16, so no cell is a V100 anchor until G0 reproduces it.
- KVzip vs KVzip+ at 0.875 is cross-run: the two cells use different model-id strings and config
  schemas, so their difference (§3) is not a controlled comparison. At 0.9375 both cells use the
  KVzip+ string (§3 legend; S5 §10.1 R36).
- LU-KV curve provenance is open: which model (base or Instruct) and which data built the shipped
  curves is unknown. The LU-KV repository's default calibration file is one Chinese novel (5,257
  characters, 30 questions); whether the shipped curves came from it is open. Any "rivals
  suffice" reading is worded conditionally until the authors answer (the owner asks them). The
  rule for when the plan may declare "rivals suffice" is S5 §10.1 R18 as amended by §10.2 R43;
  at the decision meeting its interval is read on half B of pool G, outside the reserved slices
  (§3), with the best rival selected on half A (§10.3 R56) (`configs/gates.yaml` version 2.4.1,
  G4_residual rivals_suffice_rule and best_rival_halves).
- DuoAttention keying: in KVPress main (fetched 2026-11-21, not a pinned commit)
  `DuoAttentionPress` keys its patterns on `meta-llama/Meta-Llama-3.1-8B-Instruct` and `LUKVPress`
  its curve on `meta-llama/Llama-3.1-8B-Instruct`, so one model load serves both only with patched
  keys. The leaderboard's DuoAttention cell ran under a model id that main's `PATTERNS_DICT` does
  not key, so leaderboard-era code differs from main. Appendix D does not record which of the
  leaderboard's DuoAttention cells (released gates or on-the-fly, §3) this refers to.
- DuoAttention calibration: the released gates were calibrated on BookSum plus 10 passkeys at
  1k–128k context (released `config.json`; verified by the S4 council judge, Appendix D;
  `configs/data_pools.yaml`, external_calibration_data), outside the project's pools.
- Afterglow configuration: an earlier draft of the change spec called
  `critical_adakv_snapkv_afterglow` a leaderboard cell; the S4 council judge found no Afterglow
  cell among the Space's 266 `metrics.json` files at e81fc403a5 and that name only as a KVPress
  registry entry (main, fetched 2026-11-21); corrected in S5 §4 (§10 R9).

**Unverified or weakly sourced**
- Afterglow (OpenReview w2RJU9nP89): abstract only; the OpenReview full text returned a 403
  challenge. Unknown: which four methods it improves, how "only a few KV heads" was measured, and
  whether the full text has a question-hidden or value-length analysis. A person with a browser
  should fetch it before any novelty or priority wording that depends on it (S4 "What the judge
  says still needs a human", item 1; S4 Appendix A, Change 1, item 8; S5 §8). Until then every
  Afterglow statement in §3, §5 and §6 stays labelled "abstract only".
- KVgrad: paper not read (OpenReview blocked); rule taken from the KVPress source.
- Venues from secondary sources only: PyramidKV (COLM 2025), DefensiveKV (ICLR 2026), LU-KV and
  CapKV (ICML 2026 per READMEs), Behavior-Preserving KV (EMNLP 2026 per the arXiv journal-ref
  field as reported by an agent).
- Abstract-only: SWIFT, "How Active Readout Paths Shape KV-Cache Sensitivity", "Binding Breaks
  First", "The risk of KV cache compression", KVDiagnosis, Afterglow, BridgeBench.

**Not covered**
- About 100 of roughly 195 eviction-relevant 2025–26 arXiv papers were looked at.
- Figure-only results were not digitised (most of KVzip, Fast KVzip, the L2-norm paper).
- LongBench truncation lengths are not stated in most papers, so they are missing here.
- Architecture-venue work (ASPLOS/ISCA/MICRO/HPCA) on KV-cache hardware was not surveyed; it is
  outside the method question.

---

## 10. Source list

- KVPress library and leaderboard: https://github.com/NVIDIA/kvpress ;
  https://huggingface.co/spaces/nvidia/kvpress-leaderboard (cells marked ✓ or † checked at Space
  commit e81fc403a5, except one ✓ cell from the lead's earlier recomputation; §3 legend)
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
- Query-aware span propagation: Afterglow, *Propagating Importance Forward to Retain Answer Spans
  in Query-Aware KV Cache Eviction*, OpenReview w2RJU9nP89 (ACL ARR October 2026 submission;
  abstract only)
- Learned: LookaheadKV 2603.10899 · TRIM-KV 2512.03324 · Make Each Token Count 2605.09649 ·
  *The Gating Mechanism of KV Cache Eviction* 2611.07605 (method named IndexMem++ in its
  repository) · ForesightKV 2602.03203 · Locret 2410.01805
- Structure: ChunkKV 2502.00299 · CommunityKV 2610.00418 · PRKV 2611.24969 · SentenceKV 2504.00970
  · EpiCache 2509.17396 · R-KV 2505.24133
- Analyses and benchmarks: RULER 2404.06654 · SCBench 2412.10319 · Pitfalls 2510.00231 · risk of
  KV cache compression 2607.01520 · Trust the Mass 2608.25230 · query-visibility audit 2607.11942 ·
  program evolution 2608.14555 · Periodic Weak Spots 2609.36322 · Random Attention 2609.03430 ·
  What Matters for Decoding-Time Eviction 2609.03515 · AvoKV-E 2610.03007 · KVDiagnosis 2608.09412
  · value-aware diagnostic 2605.08234 · 2512.12008 · 2502.01941 · Yuan et al. 2407.01527 · Gao et
  al. 2503.24000 · survey 2603.20397 · BridgeBench (*Bridges over Heavy Hitters*), OpenReview
  BBTGt5IzyY (abstract only)
- Causal interventions (added 2026-11-21 from the S1 reports; access as labelled there): *Beyond
  Attention Entropy*, Zenodo 10.5281/zenodo.23687858 (preprint, not peer reviewed) · *Learning
  What Matters: Causal Evidence Sets for Global Context Pruning* 2607.21692 · *When Goals Leak
  Across Relationships* 2610.17365 (agent-read) · SWIFT, *Second-order Weighted Importance For
  Tokens*, OpenReview mzHYHjcJev (abstract only)
