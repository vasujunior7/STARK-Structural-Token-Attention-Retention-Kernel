# Stage 5 — Change specification for the plan documents

Date: 2026-11-21. This file is the single source of truth for Stage 5 edits. Every editor works
from it; every change is logged in `research/NOTES.md` with its source (S1/S2/S3/S4 report and
issue id) and verification status. Sections marked **[S4]** are filled from the Stage 4 council.

## 0. Ground rules for editors

- Change only what this spec lists for your file. Do not invent results, citations or numbers.
- Quote numbers only from: `paper/review/S1_*`, `paper/review/S2_*`, `paper/review/S3_*`, `paper/review/S4_*`, or the
  existing plan files. Label estimates as estimates.
- Wording rules (Research integrity): no "first", "novel", "largest", "no prior work" except in
  the form "Searches of X found no earlier statement; Y could not be opened." Every review is
  "an in-project AI reading, not peer review".
- Keep the documents' existing style: plain declarative sentences, tables, no hype.
- Numeric thresholds in `configs/gates.yaml` stay as they are **unless this spec lists the
  change in §3 "Flagged threshold changes"**. The gates rewrite is a separate, flagged commit.
- This spec overrides the Stage 4 council report wherever they differ (for example, the Wu et al.
  verdict in S4 Appendix A/D is overruled, §9).
- **Withdrawn material** (fork A: H3; RECOMMENDED_DIRECTION §4.3; `FunctionDemandPress` and the
  fork-A uses of `FunctionSet`; the fork-A walk-through in ARCHITECTURE §5; the old G4 routing
  ceiling; G5) is not deleted silently. Replace its body with a stub of at most five lines:
  "Withdrawn (2026-11-21): <reason> — <source>", the one-sentence idea, and "full text in git
  history before this commit". Fork B material (H4, §4.4, G6) stays, labelled "optional,
  deferred; not in Phase 0". The old names G2a, G2b and "G4 routing ceiling" appear only in a
  one-line rename note.
- **Unset values** are written as "unset (set by the owner in a flagged commit before <event>)".
  Never invent a number for them.
- Gate names and keys must match `configs/gates.yaml` (version 2); pool names must match
  `configs/data_pools.yaml`.

## 1. Central claim and contributions **[S4 — council decision, adopted as default; owner sign-off pending]**

**Thesis (replaces the old one everywhere):** *A two-axis audit of question-hidden KV-eviction
damage on Llama-3.1-8B-Instruct.*
- **Axis 1 — why selection fails.** After the strongest training-free repairs (token-level span
  propagation; head-level offline budgets, LU-KV; KVzip+ scoring normalisation), is the remaining
  damage (a) not recovered by an answer-aware subset keep-set search at that budget, (b)
  recoverable only by a selection that knows the question, or (c) recoverable and missed for
  other reasons? (Lead correction to the council wording "not recoverable by any subset": a search
  gives a lower bound on recoverability. It can show that damage is recoverable, never that no
  subset recovers it.)
- **Axis 2 — where the recoverable remainder is mediated.** By head-output directions; by MLP
  neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
  (diffuse).
- A pre-registered two-sided test with planted organisms and nulls decides; every outcome is
  reportable. The word "community" appears only if the coverage screen (G2) passes.
- Stated prior (from verified public cells, not V100 fp16): the most likely 4k answer is "rival
  accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench.

**Contribution table (replaces RECOMMENDED_DIRECTION §1 table and MASTER §3 table):**
| | Contribution | Status |
|---|---|---|
| **C1** (lead) | The two-axis audit above: rival-repair residual (Axis 1) and the two-sided, dimension-matched mediation test (Axis 2) | analysis; publishable on every branch |
| **C2** (instrument) | Segment-aware oracle certified equal to the physical-pruning harness (G1b), and entry-granular causal labels with set-level tests | instrument; no "largest" |
| **Rival-repair table** | Strongest training-free repairs of question-hidden eviction on one model family, with per-sub-task residuals | result; candidate for an early workshop paper |
| C3 (fork A) | **Withdrawn as specified** (M14). A successor only if it beats LU-KV + EA under both budget modes | withdrawn |
| C4 (fork B) | Neuron-mediated path in output-aware scoring | optional, deprioritised |

**Venue (replaces the NeurIPS-unconditional wording):** NeurIPS 2027 main track only if the
Phase 0 trigger holds: on fresh-seed pool G under V100 fp16, (i) the best-rival residual exceeds
the measured noise floor in ≥ 2 task families with reachable n, (ii) Step 0 shows the residual is
recoverable by a subset keep-set, (iii) a testable neuron arm remains. Otherwise TMLR (best fit),
ICLR 2028 (late Sept 2027, estimated) with 16k / LongBench and a second model family, and an
ICML 2027 workshop paper from the rival-repair table plus the coverage measurement. Novelty 4/10;
main-track odds ≈ 10–20% overall (judgement, not data). The trigger's quantities (the margin
above the noise floor, "reachable n" = n_max from the pool-G power pilot, and what counts as a
"testable neuron arm") are **unset**; the owner fixes them in a flagged commit before the decision
meeting.

**Novelty wording (all files):** C1a and C1b_i are cited, not claimed. The one distinctive element
is a restoration-based decomposition of KV-eviction damage over neuron units vs heads vs same-space
subspaces — "not found within reach (moderate confidence); four close OpenReview papers and
Afterglow's full text unread". No "first".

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
reproduces B1's generation-time logits row by row; the anchor must FAIL the common-mode faults
F7 (a helper shared by B3 and B1-TF puts the answer prefix into the compressed segment) and F8
(scored rows shifted by one). Power: the smallest F1 KL on needle-lost items must exceed τ by
≥ 10×, otherwise tier 2 is redone in fp32. Strata are chosen with the harness, never with the
replay under test. Est. 5–10 V100-h. (All from S2 M01, `raw/S2_verification_full.json`.)

### 2.3 New gate G3b — relay share (M02, M03)
Before F, B, Δ or μ_f/Σ_f exist, on held-out half B: masks on answer positions only (D_ans), on
Q positions only (D_q), on both (D_both). Report the two-player Shapley split
φ_dir = ½(D_ans + D_both − D_q), φ_rel = ½(D_q + D_both − D_ans) and the interaction, per sub-task
× regime, ≥ 50 context-necessary items per family. Validate on hand-wired 2-layer CPU circuits
(relay, direct, redundant, synergistic) — each must be classified correctly. Rule: C1 claims about
"read paths at the answer" are allowed only where the lower 95% bound of φ_dir/D_both ≥ 0.5;
where φ_rel/D_both ≥ 0.2, the analysis must also run at Q positions.

### 2.3b Axis 1 — rival-repair residual and Step 0 (S4 Change 1)
- **Pilot (Phase 0, pool G, question hidden, 0.75 and 0.875 removed, per-item outputs, B1-TF
  labels; est. 3–8 V100-h):** arms EA with uniform budgets as LU-KV's inner scorer (ε 0.02, sink 4,
  window 1), LU-KV + EA, KVzip, KVzip+. The leaderboard AdaKV-EA row is an anchor only (different
  scorer settings and allocation).
- **Residual table (Phase 1, ≈ 25–35 cells, est. 8–15 V100-h):** the best rival per sub-task is
  fixed on pool G and the residual is measured once on pool P. Afterglow runs only in the
  query-aware regime. A 2×2 on the QA cells: question used for scoring (yes / no) × question K/V
  computed before or after compression. Branch (b) "needs the question" vs (c) "missed for other
  reasons" is read from this 2×2's contrasts with a pre-declared margin — **unset** (set before
  pool P opens).
- **Step 0 (before Axis 2):** an answer-aware subset keep-set search at the same budget splits
  damage into "recovered by the search" (recoverable) and "not recovered by the search" (a lower
  bound; possibly budget-limited). The search procedure is **unspecified** (flagged; to be fixed
  before week 3). Positive control (must pass): on the same pool-G items, the search recovers at
  least as much as LU-KV + EA's keep-set at the same budget; a search that loses to a fixed
  published keep-set is broken. LU-KV's public 92.6 on niah_single_3 at 0.875 (leaderboard set,
  pool P) only motivates this control; it is not its target.
- Known engineering limits (verified by the council judge, KVPress main): `LUKVPress` keys curves
  by press type, so `LUKVPress(AfterglowPress(...))` raises `KeyError`; `AfterglowPress` asserts
  0 < γ < 1 and fails on negative scores (KeyDiff scores are negative).
- Comparability rules (council): compare all arms at the same retained fraction (LU-KV's row for
  0.875 actually removes 0.880); report DuoAttention by the fraction of **entries** removed, not of
  heads; pin the kvpress commit and patch the model-id keys so one model load serves LU-KV and
  DuoAttention (they key on different id strings); Holm across the hypothesis hierarchy.
- Planted fault for the Afterglow wrapper: at γ = 1e-3 the keep-sets must be near-identical to
  the unwrapped press within a pre-declared overlap tolerance (γ = 0 cannot run).
- Pre-declared move: if no 4k residual exceeds the measured fp16 floor, go to 0.9375 removal
  (verified cells: KVzip 74.37, KVzip+ 74.16) or to 16k / LongBench. The value-length arm (1 / 8 /
  32 tokens) runs only if the pilot leaves a needle residual above the floor.
- Secondary only: the retrieval-vs-readout taxonomy, with R defined by threshold (gate = 1.0: 57
  groups) or by the continuous LU-KV curve or on half A; classes named "R-repairable /
  non-R-repairable"; a size-matched random-complement null and a size-only null.
- LU-KV curve regeneration is deferred; record which model and data built the shipped curves and
  word any "rivals suffice" verdict conditionally on that.

### 2.4 Axis 2 — two-sided, dimension-matched mediation test (S4 Change 2; replaces "G3-heads" as the primary)
- **Space and rows:** restoration at the answer rows (and Q rows where G3b requires), in three
  bands of four layers each, placed within layers ≤ 25 on pool G.
- **Endpoint:** teacher-forced answer-token ΔNLL. Rec(arm) = share of an item's ΔNLL removed by
  restoring the arm's units to their full-cache values. An item counts only if its ΔNLL exceeds a
  margin above the measured fp16 floor (council proposal: 3 × the floor at the m-row tail shape;
  unset until signed).
- **Arms at matched rank k ∈ {8, 16, 32, 64, 128}:** (a) head-output directions; (b) **primary
  unit arm: unclustered attribution-selected MLP neurons, fixed on pool G**; (c) certified
  communities — secondary, only if G2 coverage passes; (d) **same-space PLS / PCA directions**
  (non-neuron competitor; controls for fan-in); nulls: random neurons at matched depth, random
  rotated directions, Goodfire's shuffled dictionary; ceilings: per-item oracle top-k, all neurons
  in the band. Hubs excluded from every arm.
- **Primary endpoint:** recovery at one rank r* fixed on pool G from the band-ceiling curves
  (default 32); AUC secondary; full curves reported. Equivalence zone ±δ and a recovery floor,
  both fixed in a flagged commit before pool P opens.
- **Primary cells:** the residual after the best rival (§2.3b), fixed on pool G. Plain EA / SnapKV
  failures are used only to validate the instrument (it must classify LU-KV-repairable needle
  damage as head-sparse).
- **Organisms (must be classified correctly before any real reading):** O1 head-sparse damage →
  "heads suffice"; O2 cross-head integrator (neuron-aligned) → "neurons beyond heads"; O3 diffuse
  damage → "not sparse". Plus: a rank-1 rotated-direction injection that PLS must recover; the
  in-context-copy community zeroed, which neuron arms must recover; wrong-context restoration ≤ 0.05.
- **Decision (at r* only; Holm over bands × strata; the k-curves are secondary):**
  - *neurons beyond heads and beyond PLS*: the Holm-adjusted 95% CI lower bounds of both
    Rec(neuron arm) − Rec(head arm) and Rec(neuron arm) − Rec(PLS arm) are > 0;
  - *heads suffice*: the 90% CI of Rec(neuron arm) − Rec(head arm) lies inside ±δ **and** the head
    arm recovers at least the floor; *(superseded by erratum E3, §10.4: one-sided — the 95% CI upper
    bound of Rec(neuron arm) − Rec(head arm) below δ, and the head arm's 95% CI lower bound ≥ the
    floor)*
  - *diffuse*: every arm is below the floor; *(superseded by R53 and E3: every arm's 95% CI upper
    bound below the floor, and the all-neurons-in-band ceiling clears the floor)*
  - anything else is *inconclusive* (add data up to n_max, then report descriptively).
- Space: the neuron arm restores k scalars of the MLP hidden activation (the `down_proj` input) at
  the chosen rows, k split equally over the band's layers; PCA / PLS directions are fitted per
  layer in that same space on pool G (components and ridge by cross-validation, whitening
  declared); the head arm restores head-output directions (rank-1 principal directions of each
  head's clean-minus-evicted output, fitted on pool G), counted one rank each.
- **Phase placement:** organisms and power pilot in Phase 0 (pool G); the decisive held-out test
  in Phase 1.
- **Harmonised definitions (council):** one band definition within layers ≤ 25; one k grid; one
  pool scheme; one endpoint; one row set (from G3b). The head arm states its rank (a whole KV group
  is 4 × 128 = 512 directions per row) and is also run at matched rank; per-item oracle head sets
  are an upper bound. No maximum is taken over unit families. A residual-stream-direction arm is
  optional if the smoke test shows it is cheap.
- **Void rule:** if O1–O3 or the planted rank-1 / rank-16 / neuron-sparse cases are misclassified,
  the test is void and no Axis-2 reading is reported.
- **Strata and n:** QA vs aggregation (cwe / fwe); needles only if non-empty after the best rival;
  the moderator is exploratory unless powered. n is set from per-item damage measured on pool G
  (oversampling damaged sub-tasks; powered on ΔNLL above the floor). The source of n (4k QA with
  fresh seeds, 0.9375 removal, or 16k / LongBench) and n_max are declared before pool P opens; if
  n_max cannot be reached the residual results are descriptive, as declared in advance.
- **Dependencies:** needs G1b (oracle ≡ harness) and G3b (row set).
- The owner signs δ, the floor, r*, bands, strata, the source of n and n_max in a flagged
  `gates.yaml` commit before pool P opens; until then the harness refuses to evaluate the gate.

### 2.4a Head-level arm (kept; feeds §2.4 arm (a))
- **Rec_h**: per KV group (256 groups) and per query head in the top-16 groups chosen on pool G:
  (i) *unmask* — the group gets the full cache under M; (ii) *out-patch* — clean outputs of the
  group's heads patched at every tail position. Same items, methods, budgets and sub-tasks as
  Rec_f. External head sets: LU-KV's KVPress curve, DuoAttention gates.
- **G3-heads (secondary, descriptive)**: nested, cross-validated incremental R² of the neuron
  profile given the head profile; reported, not decisive (the two-sided test in §2.4 decides).
  The head-anchored readout dictionary and Goodfire's shuffled dictionary must fail it.
- DuoAttention gates for Llama-3.1-8B-Instruct tie (57 KV groups exactly 1.0; 234 of 256 ≥ 0.5;
  verified by the council judge), so a small "retrieval head" set cannot be taken from them;
  report DuoAttention by the fraction of entries removed (its nominal head fraction stated alongside)
  and use LU-KV's curve as the head-level rival.

### 2.4b Coverage screen G2 (S4 Change 3; replaces the truncated-prompt G2a/G2b as the community gate)
- A unit covers an item only if it passes necessity AND sufficiency AND layer necessity at the
  context-necessary first content token of the gold answer (located by teacher-forcing the clean
  answer and skipping any preamble), on the Instruct model, with KL thresholds recalibrated on an
  Instruct slice of pool G, a fixed resample-ablation donor rule, and the hub list asserted for the
  Instruct model id.
- Coverage split by Goodfire class, and reported as a share of damaged items. Nulls: shuffled
  dictionary; matched random neurons.
- Branches fixed in a flagged commit before any G2 result: pass → communities are arm (c);
  fail → "drop community, keep neurons" (arm (b) stays primary); the word "community" leaves the
  title and abstract.
- Needs no oracle; runs in weeks 1–2. The fp16-vs-fp32 paired check on the released prompts
  (G2-precision) stays as a precision test only.
- Context (verified): 34 of 1,941 released communities are "retrieval and computation"; only two
  are named copy units (180900: L23–27, 7 neurons, 135 prompts; 224555: main span L17–23,
  24 neurons, 43 prompts — whole community 44 neurons over L15–29). Layers and sizes re-checked by
  the lead from `index.json` (release 2026-11-12-4c7e9dd) on 2026-11-21.
- **Positive control (must pass):** community 180900 ("copy the title term from earlier in the
  document") on planted title-term copies, in chat format, at increasing distance. Needle answer
  tokens are a coverage test, not a control.
- Dose-response only on units that pass: planted sources plus source-mask and source-swap; grid
  L ∈ {128, 1k, 4k} × d ∈ {16, 1k, 4k}, Instruct vs base. The old construction (b) (moving the
  first part of a released prompt to distance d) is exploratory only.
- P3 (full-prefix re-certification) is a CPU-only manifest-match pilot; it gets GPU time only if
  the match rate is ≥ 0.99, there are ≥ ≈ 200 re-certified context-necessary pairs, and coverage
  fails on Instruct but passes on base. Presses are called directly as context managers (the
  pipeline always appends a suffix).
- G2-precision is scoped to prompts of ≤ 121 tokens. A failed coverage screen is a reportable
  finding. Cost est. 3–13 V100-h (seat estimates, unmeasured).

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
- These concentration checks are **secondary**: the G3 decision is the two-sided test of §2.4.
  A community-level claim additionally requires G2 pass, arm (c) meeting the §2.4 "beyond heads
  and beyond PLS" rule, and G3-read AND G3-matter passing with every null failing, on the
  dictionary later phases will load (checked by hash).
- Nulls (must fail): Goodfire's shuffled dictionary; size-, layer- and frequency-matched random
  neuron sets; the head-anchored readout dictionary; wrong-context controls. Positive control
  (must pass flagging): the in-context-copy community (L23–L27, ≈ 7 neurons).

### 2.6 Data pools and the FunctionSet data-flow rule (M05, M06, M21)
Four pools, frozen by content hash before Phase 0, recorded in `configs/data_pools.yaml`:
| Pool | Contents | Used for |
|---|---|---|
| **E** estimation | discovery and calibration web text (FineWeb-Edu / Wikipedia / FineMath mix); no synthetic retrieval data; no item from any reported benchmark | communities (targeted discovery, if run), B, top_heads, μ_f, Σ_f, π_f, c_n |
| **G** gates & design | RULER regenerated with fresh seeds (same generator settings), LooGLE; not LongBench | all gates; F and Δ (fixed on half A, §2.5); \|F\|, m, γ pooling, payload, aggregation, prior, fork, host, target sub-tasks |
| **D** dev | fresh-seed RULER, separate split | λ, T |
| **P** report | the leaderboard RULER-4k set, reserved-seed RULER-16k, all LongBench, SCBench etc. | reported results only, after freezing |
Objects estimated for the audit (added after the council; all on **pool G**, halves A/B where a
Phase 0 held-out check needs them): the best rival per sub-task × budget; Axis-2 arm membership
(attribution-selected neurons, PCA / PLS directions, head-output directions); band placement; r*;
proposals for δ and the floor; strata; n and n_max (power pilot); the G2 KL-threshold
recalibration (Instruct slice) and the resample-ablation donor rule; the Step 0 search settings.
External calibration data outside our pools (recorded, not controlled): DuoAttention gates (BookSum
plus passkeys, verified by the council judge); LU-KV curves (model and data unknown — owner asks
the authors).
**G0 carve-out:** G0 reproduces public cells, so it runs on the leaderboard RULER-4k set (pool P).
It runs published baselines only; it is read only for the harness verdict; its per-item outputs are
sealed (hash recorded) and no design choice may read them; the best rival is chosen on pool G only.
The public leaderboard aggregates are already known to us; this is stated wherever P results on
those cells are reported.
Rules: every estimated object and every design decision maps to exactly one pool; report-pool runs
happen only after a freeze commit; any ablation that picks a design runs on G or D. Check:
format-prior holdout — FunctionSet from E vs E + G, each evaluated once on P on pre-registered
target sub-tasks; the claimed gain must exceed the measured inflation (applies only if fork B or a
fork-A successor revives the FunctionSet).

## 3. Gates file (second commit, flagged)

### 3.1 Global rules added to every gate
One endpoint; n from a power calculation on pool G; contexts as the resampling unit; decision on
the 95% CI bound (lower bound for "≥", upper for "≤"); Holm correction within a gate; a named null
that must fail, with its result recorded; planted faults recorded; pool G only (never P), except
G0 under the carve-out of §2.6; zones pass / fail / inconclusive (inconclusive → add data up to
n_max, then fail; for G3_mediation "fail" means no claim in either direction and the results are
reported descriptively, as declared in advance); a gate with an unset threshold cannot be
evaluated. Gates without a natural null get a planted fault instead (configs/gates.yaml v2.1).

### 3.2 Flagged threshold and rule changes
| Gate | Change | Reason (source) |
|---|---|---|
| all | point estimates → 95% CI bounds | M19, M20 |
| G0 | tolerance capped at 2.0 points; reference cells added: LU-KV+EA 0.75 (95.06), LU-KV+EA 0.875 (91.83), EA 0.875 (45.13), KVzip+ 0.875 (93.35; cross-run vs KVzip); KeyDiff 0.75 (72.90, agent-reported; no recomputation recorded) leaves G0 with KeyDiff's move to the appendix — nine gating cells; sub-task floors niah_single_3 / niah_multikey_3 ≥ 95 at 0.75 and ≥ 87 at 0.875 for LU-KV+EA | M22, M14, S4 Change 1 (LU-KV/EA values recomputed by the lead from `metrics.json`; KVzip+ verified by the council judge at Space commit e81fc403a5; every leaderboard cell ran with flash_attention_2, dtype auto) |
| G2 floor; Axis-2 δ, floor, r*, bands, strata, n source, n_max; Axis-1 (b)/(c) margin; venue-trigger margin, "reachable n", "testable neuron arm"; Step 0 search procedure; G1 top-1% margin; Afterglow overlap tolerance | **unset** in this commit; set in later flagged commits (G2: before any G2 result; Axis 2 and the Axis-1 (b)/(c) margin: before pool P opens; trigger: before the decision meeting; Step 0: before week 3; G1 margin: before G1 runs; Afterglow tolerance: before the Afterglow wrapper runs, Phase 1); the harness refuses to evaluate a gate with an unset threshold | S4; advisor review of this spec; editor pass |
| G3 in Phase 0 (pilot) | three outcomes: instrument valid (O1–O3 and planted cases classified correctly; wrong-context restoration ≤ 0.05) and n_max reachable → proceed to the Phase 1 decisive test; any organism or planted case misclassified → Axis 2 void (report Axis 1 only, or fix and re-run the pilot); n_max unreachable → Axis 2 descriptive only and venue-trigger item (iii) fails | S4 Change 2; advisor review |
| G1 | add precision@k and Spearman within the top 1% of entries by exact damage; the first-order map must beat attention × ‖W_O v‖ there by a margin (unset); planted fault: a sign-flipped map must fail. (An earlier draft of this row said "precision@k ≥ 0.5"; that number had no source and is withdrawn.) | M23 (Referees A and B) |
| G1b | new | M01 |
| G2a → G2-precision | redesigned: paired fp16 vs fp32 on the same released (truncated) prompts; threshold 0.80 unchanged; now a precision test only | S3 (prompts truncated) |
| G2b → G2 coverage screen | replaced by §2.4b; the old 0.60 / 0.30 transfer thresholds are retired; the coverage floor and branches are set in a flagged commit **with owner sign-off before any G2 result** | S3, M25, S4 Change 3 |
| G3 | becomes the two-sided mediation test (§2.4); Phase 0 runs its organisms and power pilot on pool G, the decisive held-out test is Phase 1. The old concentration criteria (≥ 0.50 share, ≥ 0.30 recovery) are kept as secondary checks with nulls, halves and the all-neuron denominator (§2.5) | M04, S4 Change 2 |
| G3b | new (relay share) | M02 |
| G3-heads | new, secondary / descriptive (margin 0.02, flagged) | M13 |
| G4 | the fork-A routing ceiling is **retired** with fork A; replaced by G4-residual: the rival-repair pilot and Step 0 (§2.3b), which also define the venue trigger | M12, M14, S4 Change 1 |
| G5 | **retired** with fork A | M14 |
| G6 | deferred with fork B (optional); if run, community claim requires the 95% CI lower bound of R5 − R4 > 0 (was point ≥ −0.01); primary endpoint overall R2 − R1 ≥ 0.05, layers 0–15 secondary (no "or") | M27 (Referee B's form) |
| G7, G8 | moved out of Phase 0 | S3 cuts |
| success: fork A | withdrawn as specified | M14 |
| success: fork B | if run: the Behavior-Preserving re-implementation must reproduce ≥ 4 cells of the original table within ±1.0, including its full-cache anchor, or fork B's end-task claim is dropped; the margin becomes the re-implementation error + 1.5 (was a flat 1.5) | M32 (Referee A's fix and check, verbatim in substance; corrects an earlier draft of this row) |
| success: C1 | replaced by the two-sided decision rule of §2.4 (every branch reportable) | S4 |

## 4. Baselines — cut to 8 (+ references)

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

## 5. Phase 0 order (four places must agree) — G2/G3 right after G0/G1
| Week | Card A | Card B | Card C | Decided |
|---|---|---|---|---|
| 1 | Smoke test; segment-aware oracle build | G2 coverage screen part 1 (Instruct recalibration slice; G2-precision paired fp16/fp32) | KVPress env; harness B1; G0 cells | gates commit (flagged) lands first; G2-precision |
| 2 | G1 (replay vs naive) and fp16 noise floor | G2 coverage screen part 2 (nulls; branches) | G0: nine cells incl. LU-KV + EA 0.75/0.875, EA 0.875, KVzip, KVzip+ | **G0, G1, G2** |
| 3 | G1b with planted faults F1–F8 | G3b relay split pilot (pool G) | G4-residual pilot (8 cells) + Step 0 pilot | **G1b, G3b** |
| 4 | G3 organisms O1–O3 and power pilot (pool G) | G3 secondary concentration checks with nulls (half B of pool G) | spare / reruns | **G3 (pilot), G4-residual** |
| 5 | Buffer; decision meeting with the venue trigger | | | decision |
Why G1b and G3b sit between G2 and G3: the G3 pilot depends on both (G1b certifies the oracle that
G3's restoration uses; G3b fixes the row set). G4-residual (week 3) defines the residual cells
that G3's primary test uses. Nothing else (no method work, no G6–G8) sits between G0/G1 and G2/G3.
**The decisive held-out G3 test is no longer in Phase 0**: Phase 0 runs only the G3 pilot
(organisms, instrument validation, power), with three outcomes (§3.2); the decisive test runs on
pool P in Phase 1.
Out of Phase 0 (council): the full rival factorial, KeyDiff × Afterglow, LU-KV curve regeneration,
construction (b) of the old G2, P3 GPU work; G6 (fork B) deferred; G7, G8 out. Places:
`MASTER_RESEARCH_PLAN.md` §4, `EXPERIMENTAL_PLAN.md` §2, `ARCHITECTURE.md` §7,
`RECOMMENDED_DIRECTION.md` §6.

## 6. Feasibility fixes (S3)
- `EXPERIMENTAL_PLAN.md` §0 and `ARCHITECTURE.md` B0: the SDPA GQA fix (patch `use_gqa_in_sdpa`
  → False) and smoke assertions: efficient-only backend context; peak(8k) − peak(4k) < 2 GB; SDPA
  spy; finite activations < 32,752; fp16 gradient underflow < 1% vs fp32 with top-5 agreement;
  prefill ≤ 18 / 22 / 27 GB at 4k / 16k / 32k (estimates to be replaced by measurements); G1b
  anchors.
- Goodfire loader: fp16 instead of bf16; cap/remove crosscheck; lower the 49k sub-batch.
- Census: CPU-only, ≥ 128 GB Linux host (new owner decision); remove "V100-h" for graph build.
- Compute: Phase 0 ≈ 90–240 V100-h; programme ≈ 1,750–4,070 (≈ 1,535–3,640 with the RULER-16k
  cut); all estimates, made by S3 before the Stage 4 changes and not re-derived (one Stage 4
  proposer estimated ≈ 60–125 V100-h for all five proposals together).
- Oracle contexts are capped at 8k in Phase 0; a 16k oracle subset is built only if the
  pre-declared move to 16k is taken, with its cost re-estimated after the smoke test.

## 7. Literature and wording fixes (S1)
- Priority sentences: apply `paper/review/S1_LITERATURE_REPORT.md` §5 table verbatim (withdraw "first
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
  (BridgeBench exists, abstract only). Cells (lead-recomputed, `paper/review/S1_citation_check.md`,
  niah_single_3 / niah_multikey_3 / cwe / mean): LU-KV + EA 0.75: 100.0 / 99.8 / 98.7 / 95.06;
  0.875: 92.6 / 95.2 / 83.3 / 91.83; DuoAttention on-the-fly gates 0.75: 99.8 / 99.6 / 95.2 /
  93.71. The released-gates DuoAttention cells (0.75 mean 73.20; 0.88 mean 26.50; S4 App. D) are a
  different configuration; label both.
- `GOODFIRE_ANALYSIS.md`: anchor paper is ICLR 2027 submission eU753ZhN5y; OpenReview abstract
  coverage 13.9 / 11.8 / 4.2% vs arXiv v1 10.3 / 8.7 / 3.3%; released prompts truncated (S3).
- Unverified statements to relabel: H5 "nobody has published"; EXPERIMENTAL_PLAN multi-query
  SQuAD "no paper tabulates this".

## 8. New owner decisions to list (MASTER §6)
- Sign off the flagged gate changes (§3.2) before any gated run.
- Confirm a ≥ 128 GB Linux host for the census.
- A person with a browser fetches the four blocked OpenReview papers (t8K5QVa4lU, IhsolEaSIb,
  eAMLpW74rV, mzHYHjcJev) before the novelty claims are finalised.
- Confirm the council's reframed central claim (§1) and the conditional venue rule.
- Confirm KVzip+ replacing KeyDiff in the 8 baselines (§4).
- Approve the Phase 0 displacement list (§5).
- Also fetch Afterglow's full text (w2RJU9nP89).
- Ask the LU-KV authors which model (base or Instruct) and data built the shipped curves; any
  "rivals suffice" verdict is worded conditionally until then.
- Decide whether to publish the rival-repair table early as a workshop paper (Goodfire race).
- GPU access (SSH pending) for the smoke test, the per-item fp16 noise floor and V100 reproduction
  of the anchor cells.
- Fix the unset quantities (§3.2): the G2 coverage floor and branches; Axis-2 δ, floor, r*, band
  placement, strata, source of n and n_max; the Axis-1 (b)/(c) margin; the venue-trigger margin,
  "reachable n" and "testable neuron arm"; the Step 0 search procedure; the G1 top-1% margin; the
  Afterglow overlap tolerance.
- Confirm the lead resolutions of §10 (DuoAttention variants and reporting unit, GraphEviction in
  the appendix, the C2 score set, F on pool G).

## 9. Wording correction carried from Stage 4
- Wu et al. (2404.15574) **do** argue in their full text that compression methods fail by removing
  retrieval heads (Introduction; read by the lead) — keep that sentence, adding "supported by head
  masking, not by eviction experiments". The council judge's "contradicted" verdict on it was based
  on the abstract only and is overruled.
- Afterglow (w2RJU9nP89, abstract only) already gives a span-by-head account of query-aware needle
  failures; cite it next to LU-KV wherever needle failures are explained.

## 10. Lead resolutions after the editor pass (2026-11-21)

The nine editors reported contradictions inside this spec. The lead resolved them as below; the
spec text above is already corrected. Every document must follow these. Owner sign-off pending.

| # | Issue the editors found | Resolution |
|---|---|---|
| R1 | DuoAttention: "head-fraction budget" (§4, §2.4a) vs "fraction of entries removed" (§2.3b, gates.yaml) | Report and compare by the fraction of **entries** removed, the nominal head fraction stated alongside (council: "not the fraction of heads"). Run the released gates and the on-the-fly-gates variant (verified cell 0.75: 93.71, `S1_citation_check.md`) |
| R2 | G6: "R5 − R4 ≥ 0" vs gates.yaml "CI lower bound > 0" | CI lower bound of R5 − R4 > 0 (S2 M27, Referee B) |
| R3 | G3 "inconclusive → descriptive" vs global "inconclusive → fail" | Global rule stands; for G3_mediation "fail" means no claim in either direction, reported descriptively, as declared in advance |
| R4 | Several gates had no named null or on-fail action | gates.yaml v2.1 adds them (G0 planted question-visible cell, S2 M22; G2_precision shuffled-dictionary null; G6 seeded-R3 null, S2 M27; G7 null unset; G3b, G3_heads, G4_residual on-fail actions) |
| R5 | Afterglow overlap tolerance had no event | Unset, set before the Afterglow wrapper runs (Phase 1) |
| R6 | G0 key `kvzip_0.88` vs ratio 0.875 everywhere else | Key renamed `kvzip_0.875`; value 92.80 unchanged |
| R7 | Old baseline entries not named in §4 (GraphEviction, CommunityKV, CAOTE, EA with offline statistics, DefensiveKV, GVote, LookaheadKV / LAQ, AgentKV, TRIM-KV, random with prompt kept) | GraphEviction joins SubKV in the appendix (v1 project code); the others are dropped from main tables; "random with prompt kept" is a variant of the random reference (§4) |
| R8 | F on pool E (§2.6) vs F fixed on half A of pool G (§2.5) | F and Δ are fixed on half A of pool G; pool E keeps discovery statistics (communities, B, top_heads, μ_f, Σ_f, π_f, c_n) |
| R9 | "the leaderboard's `critical_adakv_snapkv_afterglow` cell" — the snapshot has no Afterglow cell | It is a KVPress registry entry used as the configuration; no leaderboard anchor exists |
| R10 | 8k oracle cap vs the pre-declared move to 16k | 8k cap in Phase 0; a 16k oracle subset only if the move is taken, cost re-estimated after the smoke test |
| R11 | No rule separating Axis-1 branch (b) from (c) | The QA 2×2's contrasts with a pre-declared margin, unset (before pool P opens) |
| R12 | §5 paragraph said "no G5–G8" (G5 is retired) | "no G6–G8"; the table's week-3 cell now reads "F1–F8" (G1b includes the anchor's common-mode faults F7, F8) |
| R13 | "≥ 12 published scores" for C2 vs the cut to 8 | C2 scores = the scoring rules of the 8 plus the appendix entries |
| R14 | Phase 0 compute predates Stage 4 | State: S3 estimate made before the Stage 4 changes, not re-derived |
| R15 | LU-KV sub-task cells and the DuoAttention on-the-fly row were missing | Use the lead-recomputed cells in §7 |
| R16 | MASTER header ("eight documents"; date) and "22 passing unit tests" | Count the documents actually listed; unit tests: 22 passed at audit time, 17 after the cleanup (REPOSITORY_AUDIT §13) |
| R17 | Goodfire coverage 13.9% (OpenReview abstract) vs 10.3% (arXiv v1) | Use 10.3 / 8.7 / 3.3% (arXiv v1). One S1 checker read the OpenReview forum and quotes a signed author response (Official_Comment mbE9j8ija6, 2026-11-16): the 13.9% came from "a bug in our data processing pipeline" and the corrected headline is 10.3%; the abstract field was not updated. Another checker found the forum blocked; the lead has not re-read it (agent-read, `raw/S1_gapfill_full.json`) |

### 10.1 Second set of lead resolutions (after the review-and-fix pass, 2026-11-21)

The adversarial reviewers (one per document, plus a cross-document checker) found loopholes and
cross-file disagreements that the fixers could not settle inside one file. The lead resolved them
as below. gates.yaml v2.2 and data_pools.yaml v1.2 carry the config parts. Owner sign-off pending.

| # | Issue | Resolution |
|---|---|---|
| R18 | Files disagreed on when "rivals suffice" is declared | Only **after** the pre-declared move: no best-rival residual exceeds the measured fp16 floor (by the trigger margin) in any task family with reachable n, at 4k **and** after the move. At 4k alone, "no residual above the floor" triggers the move, not the verdict |
| R19 | Trigger quantities were set "before the decision meeting" (week 5), after the pilots whose results they judge (weeks 3–4) — a p-hacking path | The trigger **rules** are fixed in a flagged commit **before the G4-residual pilot runs (week 3)**: the margin over the noise floor; how "reachable n" is computed from the power pilot; what counts as a "testable neuron arm"; what counts as a task family (proposal: RULER's own task categories — from memory, check against the RULER paper); how cells are aggregated for item (ii). The pilots then supply the values; the decision meeting only applies the rules |
| R20 | The move's branch (0.9375 vs 16k / LongBench) was undeclared | Declared with the trigger rules, before week 3. Lead proposal: 0.9375 removal first (no new data; public cells KVzip 74.37, KVzip+ 74.16), then 16k / LongBench only if still empty |
| R21 | n_max had two events ("before pool P opens" vs "reachable n before the decision meeting") | The power rule (target power, α, effect size) is fixed before the G3 pilot runs (week 4); the pilot supplies n_max; n_max and "reachable n" are the same quantity, reported at the decision meeting and signed before pool P opens |
| R22 | "Inconclusive → add data up to n_max" implied interim looks at pool P | Pool P is analysed **once** at the pre-declared n; adding data applies only to gates on pool G. On P, inconclusive → no claim, reported descriptively |
| R23 | The best rival had no selection endpoint or tie rule | Unset (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule), set before the G4-residual pilot runs |
| R24 | Step 0 had no definition of "recoverable" | The share of an item's damage the search must recover is unset, set with the Step 0 search procedure (before week 3) |
| R25 | A failed G2 screen could be reported as a finding even if the instrument was broken; no primary coverage statistic | A failed screen is a reportable finding **only if** the positive control (180900) passes and the nulls fail; otherwise the screen is void (fix the instrument). The primary coverage statistic is named with the floor, before any G2 result |
| R26 | A no-op Afterglow wrapper would pass the γ = 1e-3 near-identity fault | Second planted fault: at the configured γ, keep-sets must differ from the unwrapped press beyond the overlap tolerance on at least one needle sub-task, or the wrapper is treated as broken (tolerances unset, before the wrapper runs) |
| R27 | gates.yaml global pool rule named only the G0 exception, while G3_mediation's decisive test runs on P | Phase 0 gate decisions use pool G only; exceptions: the G0 carve-out, and the Phase 1 decisive test and residual table, which run on pool P after the freeze commit |
| R28 | Three versions of the Behavior-Preserving appendix check | Appendix use (fork B not run): the pre-edit EXPERIMENTAL_PLAN §5 rule — at least two cells of the original table within 2 points; a failure is reported, not hidden. Fork-B use: the S2 M32 rule (≥ 4 cells within ±1.0, including the full-cache anchor) |
| R29 | Four conditions for building the head → community map B | B is built only if G2 passes (community arm) or fork B runs; the Axis-2 head arm does not need it |
| R30 | Pools for multi-query SQuAD / IFEval and for the oracle-set scale-up | Their reported runs belong to pool P (added to data_pools.yaml). The oracle set's scale-up to ≈ 1,000 contexts uses pool G (halves A/B) for gates and design, and pool P only for Phase 1 reported results |
| R31 | Targeted-discovery compute quoted three ways | Use S3's ≈ 35–150 V100-h per model (conditional on batched screening and a prefix-shared harvest), else ≈ 45–180 (sum of EXPERIMENTAL_PLAN §9.4's GPU rows). The old ≈ 50–200 is retired (it priced the CPU-only graph build in V100-h) |
| R32 | Prefill-memory bounds: asserted, or replaced by measurements? | The smoke test asserts the pre-declared bounds (≤ 18 / 22 / 27 GB at 4k / 16k / 32k); a breach fails the smoke test. Measurements replace only the planning estimates in the compute plan |
| R33 | No (b)/(c) rule for non-QA cells | The (b)/(c) split is for QA cells only; non-QA cells report "recovered by the search" vs "not recovered by the search" |
| R34 | The retrieval-head set R (secondary taxonomy) had three definitions joined by "or" | Its primary definition is unset, declared before the Phase 1 residual table runs |
| R35 | Blocked-source lists differed | Every file uses one list: OpenReview note endpoints (403) for t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev and Afterglow w2RJU9nP89 (full texts unread); Google Scholar (403); DBLP (bot check); Semantic Scholar (429 on most calls); one arXiv export-API batch |
| R36 | Provenance of the anchor cells ("lead-recomputed" vs "agent-recomputed") | **Re-computed by the lead on 2026-11-21** from the Space's raw `metrics.json` at commit e81fc403a5 with `paper/review/checks/recompute_leaderboard_cells.py --assert` (exit 0; a planted wrong value is caught). All reproduce: 95.69; EA 75.94 / 45.13; LU-KV + EA 95.06 / 91.83 (sub-tasks 100.0 / 99.8 / cwe 98.66; 92.6 / 95.2 / 83.26); KVzip 92.80 (0.875) and 74.37 (0.9375); KVzip+ 93.35 (cwe 93.94, qa_1 79.2) and 74.16; DuoAttention 73.20 / 26.50; DuoAttention on-the-fly 0.75 93.71; SnapKV 0.50 hidden 69.66. Label them "lead-recomputed (2026-11-21)". The leaderboard's path label for 0.875 is "0.88"; the KVzip 0.9375 and KVzip+ cells use the model-id string `Meta-Llama-3.1-8B-Instruct` (cross-run) |
| R37 | gates.yaml used a bare `null:` key (YAML reads it as an empty key) | Renamed `named_null:` |
| R38 | Nits | RESEARCH_HYPOTHESES has H0–H10 (H3 withdrawn, H4 optional); MASTER's ICML 2027 workshop wording follows PUBLICATION_STRATEGY (deadline not announced); G3-heads runs on held-out contexts of pool G, never P |

### 10.2 Third set of lead resolutions (after the final cross-document check, 2026-11-21)

A read-only final checker found that R1–R38 are applied consistently, and found five remaining
ways a rule could be chosen after the data it judges, plus smaller gaps. Resolved as below;
gates.yaml v2.3 and data_pools.yaml v1.3 carry the config parts. Owner sign-off pending.

| # | Issue | Resolution |
|---|---|---|
| R39 | gates.yaml `G3_mediation.phase1_decisive.decision.inconclusive` still allowed adding data on pool P | "No claim in either direction, reported descriptively; pool P is analysed once at the pre-declared n; no data added" |
| R40 | The power rule and the per-item ΔNLL margin behind "reachable n" were fixed only after the week-3 residuals were visible; reachable n was signed after the decision meeting | Both are **trigger rules**, fixed before the G4-residual pilot runs (week 3) (supersedes R21's "before the G3 pilot"). Reachable n (= n_max) is the value computed under those rules from the pilots and is signed in a flagged commit **before the decision meeting** (week 5); pool P's n_max is that signed value |
| R41 | The G3 pilot's organism check needs δ, the recovery floor, r* and the bands, which were unset until pool P opens, so the void rule could not fail in week 4 | δ, the recovery floor, the r*-selection rule and the band-placement rule are fixed in a flagged commit **before the G3 pilot runs (week 4)** (explicit pilot values allowed). Any later change must be re-checked on the organisms before pool P opens *(superseded by E5, §10.4: a later change counts as a repair under the re-run rule)* |
| R42 | Whether a residual that appears only after the move counts for trigger item (i) had no event | A trigger rule, fixed before the G4-residual pilot runs (week 3) (`post_move_residual_counts`) |
| R43 | "Rivals suffice" could be declared vacuously (no family with reachable n) or from underpowered data | Requires at least one task family with reachable n; in every such family the 95% CI upper bound of the best-rival residual must be ≤ floor + trigger margin, at 4k and after the move. Families without reachable n are reported as inconclusive; if no family has reachable n, the verdict is "inconclusive", never "rivals suffice" (amends R18) |
| R44 | The residual's endpoint and unit, and the noise floor it is compared with, were undefined | Trigger rules (before week 3): the endpoint and unit (per-sub-task task-score points or per-item answer-token ΔNLL) and the floor's definition and measurement procedure (the floor is measured in week 2) (`residual_endpoint_and_floor`) |
| R45 | The G1b anchor had no tolerance, so whether it "reproduces" was judged after seeing the numbers | `anchor.tolerance`: unset (set before the smoke test; e.g. a per-row KL bound plus argmax agreement) |
| R46 | Pool G's context lengths were not stated, so the move's 16k branch had no guaranteed pool-G data | Pool G: fresh-seed RULER at 4k, 8k and 16k (8k for the oracle's 8k subset; 16k used only if the move goes to 16k) and LooGLE. LongBench stays in pool P; the 16k branch reads pool-G 16k items, and LongBench is pool-P reporting only |
| R47 | The pool rule covered only Phase 0 gate decisions | Every gate decision, in any phase, uses pool G only, never P. Exceptions: the G0 carve-out; `G3_mediation.phase1_decisive` and the G4-residual residual table, which run on pool P after the freeze commit. G3-heads uses held-out contexts of pool G |
| R48 | Several open choices had no event | Default: "unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P)". Specific: what a failed G3-concentration positive control means, and whether G3-concentration runs after a G2 fail — before G3-concentration runs (week 4) |
| R49 | A failed control (Step 0, G2 void, G3-pilot void, G1b) could be repaired and re-run on the same items until it passed | A repair is a new flagged commit that records the failed run; the deciding reading is then taken on pool-G items not used in the failed run (a reserved slice of half B, `G_gates_and_design.halves.B_reserve` in data_pools.yaml) |
| R50 | Nits | MASTER's Phase 0 flagged-commit paragraph points to §6 items 17 and 19 for the full list; ARCHITECTURE B0: the smoke test's top-5 agreement rate is unset (before the smoke test); the G2 branches are drafted in gates.yaml and signed with the floor; RECOMMENDED_DIRECTION's fork-B Q storage is ≈ 64 MB at fp32 (≈ 2 MB per layer; lead arithmetic: 1,024 matrices × 128 × 128 × 4 bytes); the Phase 0 share is "≈ 7–19%" (90–240 of 1,260 V100-h; lead arithmetic on S3's capacity), not "≤ 19%"; gates.yaml reference-cell comments say "lead-recomputed (2026-11-21, Space commit e81fc403a5)" |

### 10.3 Fourth and last set of lead resolutions (2026-11-21)

The final read-only check after R39–R50 confirmed R1–R50 are applied consistently and found four
remaining ways to choose a rule after seeing the data it judges, plus smaller gaps. Resolved below;
gates.yaml v2.4 and data_pools.yaml v1.4 carry the config parts. **Stopping rule:** this is the
last resolution round in Stage 5; anything a later check finds is listed for the owner in NOTES.md
and `paper/review/FINAL_SUMMARY.md`, not iterated. Owner sign-off pending.

| # | Issue | Resolution |
|---|---|---|
| R51 | The noise floor's definition was due "before week 3", but the floor is measured in week 2 | The floor's definition and measurement procedure, the residual's endpoint and unit, and the form of the per-item margin relative to the floor are fixed in the week-1 gates commit, **before the floor is measured** (supersedes R44's event for these) |
| R52 | The Axis-2 item set and the rule for cells whose best rival B3 cannot label decide reachable n, but were deferred to pool P | Both are trigger rules, fixed before the G4-residual pilot runs (week 3) (`axis2_item_set`, `unlabellable_best_rival_cells`); reachable n is computed under them |
| R53 | The four Axis-2 verdicts could overlap, with no precedence and no rule for combining bands | Made mutually exclusive: "neurons beyond heads and beyond PLS" also requires the point estimate of Rec(b) − Rec(a) ≥ δ and the 95% CI lower bound of Rec(b) ≥ the floor (so it cannot co-occur with equivalence); "diffuse" requires every arm's 95% CI upper bound < the floor. The headline verdict is read in a primary band declared with the band-placement rule (before the G3 pilot, week 4); other bands are secondary |
| R54 | The re-run rule did not cover a second failure and had one reserved slice | The deciding reading uses pool-G items not used in **any** earlier run of that control; at most two repairs per control (lead proposal, fixed at the pool freeze); `B_reserve` is split into two hashed slices; when they are used up, the last failure stands |
| R55 | A gate could pass while its null passed or its positive control failed (e.g. G2) | Global: a gate whose named null passes, or whose planted fault is not caught, cannot pass; it is void and the re-run rule applies. G2 passes only if coverage clears the floor AND the positive control passes AND both nulls fail |
| R56 | The best rival was selected and its residual read on the same pool-G items (winner's curse at the decision meeting) | b* is selected on half A of pool G; the trigger residual and any "rivals suffice" interval at the decision meeting are read on half B (outside the reserved slices); the confirmatory residual is the pool-P table |
| R57 | Adding data on pool G allowed repeated looks with no correction | Pool-G gates that add data: at most two looks (the initial n and n_max), Bonferroni over looks (α/2 each). Venue-trigger items: one look at the signed n |
| R58 | One "v2.1" citation left in RECOMMENDED_DIRECTION §6; the checker's exemptions were too broad | Citation fixed; exemptions narrowed (a version citation must carry "added in v2.x"; the R19 exemption applies only where the sentence is about reachable n / n_max) |
| R59 | G0 runs the rival arms on the leaderboard RULER-4k items, so the pool-P residual table would re-read those items | Pool P gains reserved-seed RULER-4k; the confirmatory 4k residual cells come from items G0 did not run, and this is disclosed |
| R60 | What happens if the trigger cannot be evaluated had no event | Recorded now: a trigger that cannot be evaluated has not held |
| R61 | gates.yaml's `pools:` comment and data_pools.yaml's `used_for` kept the pre-R47 wording | Updated to R47 (every gate decision in any phase uses pool G, with the stated exceptions) |

### 10.4 Errata after the last check, and items listed for the owner (2026-11-21)

Under the stopping rule (§10.3) no further resolution round was run. The lead corrected only the
contradictions the last read-only check found in the rules themselves (E1–E5; gates.yaml v2.4.1,
data_pools.yaml v1.4.1; the documents' restatements updated). Everything else that check found is
listed below for the owner. Owner sign-off pending.

| # | Contradiction | Correction |
|---|---|---|
| E1 | gates.yaml v2.4 `G2_coverage.pass_requires` made every non-pass void, contradicting its own `branches.fail` and all eight documents | Three outcomes: pass (coverage ≥ floor, positive control passes, nulls fail); fail (coverage below the floor with the control passing and the nulls failing — a reportable finding); void (the control fails or a null passes — re-run rule) |
| E2 | The void rule sent every void gate to the re-run rule, which contradicts the single look on pool P | Scoped by pool: pool-G gates re-run; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail |
| E3 | "Heads suffice" was an equivalence test, so a result where heads beat neurons by more than δ had no verdict — contradicting the thesis that Axis 2 can conclude "head-output directions" | "Heads suffice" = the 95% CI upper bound of Rec(neuron) − Rec(head) below δ AND the head arm's 95% CI lower bound ≥ the floor. "Diffuse" also needs the all-neurons-in-band ceiling to clear the floor; otherwise inconclusive (not recovered in these bands). Exclusivity holds because intervals must contain their point estimates |
| E4 | No criterion for when a null "passes", so void vs verdict could be chosen after the data | `null_failure_criterion`: unset for G2 (before any G2 result) and for the decisive test (before pool P opens); for G3-concentration, "not above the null" is a fail (no community claim), not a void |
| E5 | δ, the floor, the r* rule and the band rule could change after the G3 pilot outside the repair cap | Any such change counts as a repair under the re-run rule (flagged commit recording the pilot run and the arm recoveries seen; organisms re-run on unused reserved items; within the two-repair cap) |

**Listed for the owner, not iterated** (found by the last check; each needs a decision before the
event shown):
- A primary stratum, or a rule that every stratum's verdict is reported in the primary band — before pool P opens.
- The source of n and the strata under which reachable n is computed — with the trigger rules (before week 3), or sign reachable n per candidate source.
- The half of pool G used by the power pilot and by Step 0's settings (half A proposed), and that trigger item (ii) is read on the same half-B items as item (i).
- The decisive test's pool-P items should exclude the items G0 ran; give each n_source option a pool-P counterpart (reserved-seed RULER-4k or -16k) or drop LooGLE from n_source.
- Gates that may add data use the 1 − α/2 interval at both looks; give each such gate an n_max, or state one look.
- Require strict inequalities and intervals that contain their point estimates; name the 95% lower bound for "Rec(a) ≥ floor" (done in E3).
- A null or a recorded exception for the G4-residual reading (e.g. a second fp16 run of the same keep-set must not exceed floor + margin).
- Each reserved slice must hold at least the largest item minimum among the controls it serves (e.g. G1b tier 2 needs ≥ 200 items).
- Move the task-family definition and the cell aggregation for item (ii) into the week-1 gates commit (G0 reads V100 sub-task scores in week 2), or disclose that they were set after.
- Canonical "unset (…)" phrasing in GOODFIRE_ANALYSIS and NOVELTY_AUDIT (cosmetic).
- `check_s5_docs.py` matches versions only on one line and has no patterns for R51–R57 / R59–R61; their consistency rests on the last read-only check, not on the script.
