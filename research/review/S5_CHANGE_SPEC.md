# Stage 5 — Change specification for the plan documents

Date: 2026-11-21. This file is the single source of truth for Stage 5 edits. Every editor works
from it; every change is logged in `research/NOTES.md` with its source (S1/S2/S3/S4 report and
issue id) and verification status. Sections marked **[S4]** are filled from the Stage 4 council.

## 0. Ground rules for editors

- Change only what this spec lists for your file. Do not invent results, citations or numbers.
- Quote numbers only from: `review/S1_*`, `review/S2_*`, `review/S3_*`, `review/S4_*`, or the
  existing plan files. Label estimates as estimates.
- Wording rules (Research integrity): no "first", "novel", "largest", "no prior work" except in
  the form "Searches of X found no earlier statement; Y could not be opened." Every review is
  "an in-project AI reading, not peer review".
- Keep the documents' existing style: plain declarative sentences, tables, no hype.
- Numeric thresholds in `configs/gates.yaml` stay as they are **unless this spec lists the
  change in §3 "Flagged threshold changes"**. The gates rewrite is a separate, flagged commit.

## 1. Central claim and contributions **[S4]**

(Filled after the Stage 4 council: the reframed thesis, the contribution table, what is
withdrawn, and the venue recommendation.)

Fixed regardless of Stage 4:
- C1 is narrowed to: *does KV-eviction damage factor through causally validated neuron
  communities beyond what attention heads explain, and which communities does each method family
  starve?* The machinery (neuron-level QK/OV attribution) is cited as prior work.
- C2 is an instrument: entry-granular causal benchmark with set-level tests, certified against the
  physical-pruning harness. No "largest".
- Fork A (C3) **as specified is withdrawn** (Stage 2 M14; LU-KV + EA removes its motivating
  failure). Any successor must be a gain over LU-KV + EA under both budget modes.
- Fork B (C4) is optional and secondary.

## 2. Oracle, relay, heads, nulls, data pools (Stage 2 kill-level fixes)

### 2.1 Oracle segments and equivalence (M01, M07, M16)
Per regime, the token sequence is split into:
- **P** — BOS and sink tokens; never masked.
- **C** — maskable context; K/V from one full prefill at the harness's position ids. In the
  question-visible regime C also contains the question.
- **Q** — everything the harness feeds after compression and before generation (question in the
  hidden regime, chat-template suffix, answer prefix). Never masked, **recomputed under the mask**,
  never scored.
- **A** — the full-cache greedy answer, teacher-forced and recomputed under the mask. Targets
  T = A.
Q and A are replayed as one causal block at every layer with the harness's position ids. The
replay starts at the lowest layer that has a removed entry (or from the embeddings if layer 0 is
masked); `split_layer` is replaced by this asserted invariant.
Method keep-set labels (C2 sufficiency, G4, Rec baselines) come from the harness's own physically
pruned, teacher-forced pass (**B1-TF**). The replay (B3) is used for counterfactual masks at scale
(single entries, positions, random sets, first-order maps, restoration), where G1b certifies it.
B3 may label only presses that keep a subset of full-prefill entries at their original positions,
prefill in one pass, and never compress during decoding.

### 2.2 New gate G1b — oracle ≡ harness
Tier 1: a small Llama-architecture model (≥ 10 layers, GQA) in fp64 through the real KVPress path;
clean build max per-row KL(B3 ‖ B1-TF) ≤ 1e-10. Tier 2: Llama-3.1-8B-Instruct fp16 both sides, KL
in fp32; τ = max(1e-3, 10 × q99.9 of the per-row KL between two B1-TF computations of the same
thing); ≥ 200 context-necessary items, both regimes, both budget modes, keep-sets {sinks-only,
EA@0.75, EA@0.875, LU-KV+EA@0.875, KVzip@0.875, one uniform-physical press}; pass = 99th-percentile
answer-token KL ≤ τ. Planted faults that must FAIL (every item in tier 1; ≥ 90% of needle-lost
items in tier 2): F1 question/template/answer-prefix rows read full-prefill K/V; F2 single-row
replays with earlier tail rows frozen; F3 tail starts at layer 1; F4 split_layer = 8 on a keep-set
evicting only in layers 0–7; F5 position ids re-indexed in one pipeline only; F6 mask applied to
the wrong query heads (h % 8 instead of h // 4). Anchor: B1-TF fed B1's own greedy tokens
reproduces B1's generation-time logits row by row. Est. 5–10 V100-h.

### 2.3 New gate G3b — relay share (M02, M03)
Before F, B, Δ or μ_f/Σ_f exist, on held-out half B: masks on answer positions only (D_ans), on
Q positions only (D_q), on both (D_both). Report the two-player Shapley split
φ_dir = ½(D_ans + D_both − D_q), φ_rel = ½(D_q + D_both − D_ans) and the interaction, per sub-task
× regime, ≥ 50 context-necessary items per family. Validate on hand-wired 2-layer CPU circuits
(relay, direct, redundant, synergistic) — each must be classified correctly. Rule: C1 claims about
"read paths at the answer" are allowed only where the lower 95% bound of φ_dir/D_both ≥ 0.5;
where φ_rel/D_both ≥ 0.2, the analysis must also run at Q positions.

### 2.4 Head-level arm and gate G3-heads (M13, M14, M15)
- **Rec_h**: per KV group (256 groups) and per query head in the top-16 groups chosen on pool G:
  (i) *unmask* — the group gets the full cache under M; (ii) *out-patch* — clean outputs of the
  group's heads patched at every tail position. Same items, methods, budgets and sub-tasks as
  Rec_f. External head sets: LU-KV's KVPress curve, DuoAttention gates.
- **G3-heads**: nested, cross-validated incremental R² of the community profile given the head
  profile for predicting D_T(M) on held-out contexts; pass = CI lower bound > 0.02 (new margin,
  flagged). Must FAIL: a head-anchored readout dictionary (neurons chosen only by value-side
  attribution from the heads carrying ≥ 80% of each community's B mass, same sizes) and Goodfire's
  shuffled dictionary. If HRD passes, the statistic measures dimensionality, and the community
  claim is withdrawn.

### 2.5 G3 rewrite (M04, M10, M17, M39)
- Freeze halves A and B of the oracle set by hash, stratified by sub-task × length. Fix on half A
  only: Δ (or a pre-declared value), sink exclusion (positions 0–3), flagging (→ F), top-k
  ranking, every null set with seeds, the head comparator, and a power calculation for n.
- Evaluate only on half B; resample contexts; paired bootstrap 95% CI.
- **G3-read**: denominator = centred, sink-excluded long-range direct-path input attribution into
  all MLP neurons in layers 0–29. Pass = top-10% community share ≥ 0.50 (threshold unchanged) **and**
  its CI lower bound exceeds the 95th percentile of each null.
- **G3-matter**: mean KL recovered by restoring context-reading communities on baseline failures
  ≥ 0.30 (threshold unchanged) **and** CI lower bound above each null.
- G3 passes only if G3-read AND G3-matter AND G3-heads pass, on the dictionary Phase 2 will load
  (checked by hash).
- Nulls (must fail): Goodfire's shuffled dictionary; size-, layer- and frequency-matched random
  neuron sets; the head-anchored readout dictionary; wrong-context controls. Positive control
  (must pass flagging): the in-context-copy community (L23–L27, ≈ 7 neurons).

### 2.6 Data pools and the FunctionSet data-flow rule (M05, M06, M21)
Four pools, frozen by content hash before Phase 0, recorded in `configs/data_pools.yaml`:
| Pool | Contents | Used for |
|---|---|---|
| **E** estimation | discovery and calibration web text (FineWeb-Edu / Wikipedia / FineMath mix); no synthetic retrieval data; no item from any reported benchmark | communities, F, B, top_heads, μ_f, Σ_f, π_f, c_n |
| **G** gates & design | RULER regenerated with fresh seeds (same generator settings), LooGLE; not LongBench | all gates; Δ, \|F\|, m, γ pooling, payload, aggregation, prior, fork, host, target sub-tasks |
| **D** dev | fresh-seed RULER, separate split | λ, T |
| **P** report | the leaderboard RULER-4k set, reserved-seed RULER-16k, all LongBench, SCBench etc. | reported results only, after freezing |
Rules: every estimated object and every design decision maps to exactly one pool; report-pool runs
happen only after a freeze commit; any ablation that picks a design runs on G or D. Check:
format-prior holdout — FunctionSet from E vs E + G, each evaluated once on P on pre-registered
target sub-tasks; the claimed gain must exceed the measured inflation.

## 3. Gates file (second commit, flagged)

### 3.1 Global rules added to every gate
One endpoint; n from a power calculation on pool G; contexts as the resampling unit; decision on
the 95% CI bound (lower bound for "≥", upper for "≤"); Holm correction within a gate; a named null
that must fail, with its result recorded; planted faults recorded; pool G only (never P); zones
pass / fail / inconclusive (inconclusive → add data up to n_max, then fail).

### 3.2 Flagged threshold and rule changes
| Gate | Change | Reason (source) |
|---|---|---|
| all | point estimates → 95% CI bounds | M19, M20 |
| G0 | tolerance capped at 2.0 points; reference cells added: LU-KV+EA 0.75 (95.06), LU-KV+EA 0.875 (91.83), EA 0.875 (45.13); sub-task floors niah_single_3 / niah_multikey_3 ≥ 95 at 0.75 and ≥ 87 at 0.875 for LU-KV+EA | M22, M14 (values recomputed by the lead from `metrics.json`) |
| G1 | add precision@k on the top-decile entries (k = 1% of entries) ≥ 0.5 alongside Spearman | M23 |
| G1b | new | M01 |
| G2a | redesigned: paired fp16 vs fp32 on the same released (truncated) prompts; threshold 0.80 unchanged | S3 (prompts truncated) |
| G2b | redesigned: paired Instruct vs base, both fp16; threshold 0.60 unchanged; 0.30–0.60 = inconclusive → only communities that transfer are used, claims scoped | S3, M25 |
| G3 | rewritten as §2.5; numeric thresholds unchanged; nulls, halves, denominator, AND rule added | M04 |
| G3b, G3-heads | new (G3-heads margin 0.02 is new) | M02, M13 |
| G4 | allocation held identical across arms + an allocation-only arm; target sub-tasks pre-registered: niah_single_3, niah_multikey_3, cwe | M12 |
| G5 | all-of rule explicit; evaluated on heads not selected by the method; k = needle span length | M26 |
| G6 | community claim requires R5 − R4 ≥ 0 (was ≥ −0.01); primary endpoint overall R2 − R1 ≥ 0.05, layers 0–15 secondary | M27 |
| G7, G8 | moved out of Phase 0 | S3 cuts |
| success: fork A | marked withdrawn as specified | M14 |
| success: fork B | Behavior-Preserving re-implementation must match two paper cells within 1.0 point, else margin raised to 2.5 | M32 |

## 4. Baselines — cut to 8 (+ references)

References (not counted): full cache; random.
| # | Method | Family | Regime | Source |
|---|---|---|---|---|
| 1 | StreamingLLM | structural (sinks + window) | both | KVPress |
| 2 | SnapKV | observation-window attention | question visible | KVPress |
| 3 | Expected Attention | analytic future query | question hidden | KVPress |
| 4 | **LU-KV + Expected Attention** | head-level allocation (mandatory) | question hidden | KVPress |
| 5 | **DuoAttention** (released gates) | head-level retrieval/streaming | both | KVPress |
| 6 | KVzip | reconstruction | question hidden | KVPress |
| 7 | KeyDiff | key geometry | question hidden | KVPress |
| 8 | Behavior-Preserving KV | output-aware (direct path) | question visible | re-implemented |
Appendix only: SubKV (v1, re-run once in the new harness). Dropped from main tables: KVzip+,
EchoPress, KVgrad, KVzap, Compactor, CriticalKV, DropKV, PyramidKV, Ada-KV, HeadKV, CAKE, LaProx,
TOVA, Knorm, ChunkKV, R-KV, BeaconKV, ThinKV. `ObservedAttentionPress` and `KVComposePress` are
not used (memory, S3).

## 5. Phase 0 order (four places must agree)
Weeks as in `review/S3_FEASIBILITY_REPORT.md` §3: W1 smoke test + segment-aware oracle + G2a +
harness setup (gates commit first); W2 G1, G2b, G0 (incl. LU-KV + EA); W3 G1b; W4 G3, G3b,
G3-heads on half B; W5 buffer + decision meeting (+ G4 only if G3 passes). G6 after G3; G7, G8
out of Phase 0. Places: `MASTER_RESEARCH_PLAN.md` §4, `EXPERIMENTAL_PLAN.md` §2,
`ARCHITECTURE.md` §7, `RECOMMENDED_DIRECTION.md` §6.

## 6. Feasibility fixes (S3)
- `EXPERIMENTAL_PLAN.md` §0 and `ARCHITECTURE.md` B0: the SDPA GQA fix (patch `use_gqa_in_sdpa`
  → False) and smoke assertions: efficient-only backend context; peak(8k) − peak(4k) < 2 GB; SDPA
  spy; finite activations < 32,752; fp16 gradient underflow < 1% vs fp32 with top-5 agreement;
  prefill ≤ 18 / 22 / 27 GB at 4k / 16k / 32k (estimates to be replaced by measurements); G1b
  anchors.
- Goodfire loader: fp16 instead of bf16; cap/remove crosscheck; lower the 49k sub-batch.
- Census: CPU-only, ≥ 128 GB Linux host (new owner decision); remove "V100-h" for graph build.
- Compute: Phase 0 ≈ 90–240 V100-h; programme ≈ 1,750–4,070 (≈ 1,535–3,640 with the RULER-16k
  cut); all estimates.

## 7. Literature and wording fixes (S1)
- Priority sentences: apply `review/S1_LITERATURE_REPORT.md` §5 table verbatim (withdraw "first
  identification…", "largest…", "single-pass interpretable score"; keep "first decomposition…" only
  with the search statement).
- Closest prior work to add (NOVELTY_AUDIT §2–3, GOODFIRE_ANALYSIS, RESEARCH_HYPOTHESES H1):
  Cammarata *Already Clean* (essay); Tigges et al. *Neurons as an Interpretable Basis*; Neo et al.
  2402.15055; *Every Component Is a Lookup* 2605.23393; *Few Neurons, Many Roles* (lsAebgJ9sd,
  abstract only); ERASER 1911.03429; *Learning What Matters: Causal Evidence Sets* 2607.21692;
  *Beyond Attention Entropy* (Zenodo, not peer reviewed); *Lost in a Few Heads* 2611.21917;
  LU-KV 2602.08585 (closest prior to fork A's head weights).
- Citation fixes: 2611.07605 cited by title (*The Gating Mechanism of KV Cache Eviction*);
  2509.04479 described as neuron-influence and graph-based clustering analyses.
- `KV_CACHE_SOTA.md`: LU-KV row ✓ with sub-task scores; DuoAttention on-the-fly row; §3
  "Readings" rewritten (needle failure is a head-budget effect); §6 bridge-token sentence replaced
  (BridgeBench exists, abstract only).
- `GOODFIRE_ANALYSIS.md`: anchor paper is ICLR 2027 submission eU753ZhN5y; OpenReview abstract
  coverage 13.9 / 11.8 / 4.2% vs arXiv v1 10.3 / 8.7 / 3.3%; released prompts truncated (S3).
- Unverified statements to relabel: H5 "nobody has published"; EXPERIMENTAL_PLAN multi-query
  SQuAD "no paper tabulates this".

## 8. New owner decisions to list (MASTER §6)
- Sign off the flagged gate changes (§3.2) before any gated run.
- Confirm a ≥ 128 GB Linux host for the census.
- A person with a browser fetches the four blocked OpenReview papers (t8K5QVa4lU, IhsolEaSIb,
  eAMLpW74rV, mzHYHjcJev) before the novelty claims are finalised.
- **[S4]** central claim and venue.
