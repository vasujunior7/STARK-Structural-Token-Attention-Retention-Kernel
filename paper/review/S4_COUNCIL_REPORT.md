# Stage 4 — Strengthening the idea: proposals, scoring, LLM council

Date: 2026-11-21. **An in-project exercise by AI sessions; not peer review and not an outside
opinion.** Full outputs: `raw/S4_council_full.json`.

## What kind of council this was

| Step | Agents | Model |
|---|---|---|
| Proposers (novelty-first, defensibility-first, value-per-V100-hour) | 3 | session model (Opus) |
| Merge (deduplicate to 10 candidates) | 1 | Opus |
| Scoring judges (area chair for efficient inference; interpretability researcher; ML-systems lead) | 3 | Opus |
| **Council seats** — same prompt, fresh contexts, no access to each other | 3 | **Opus, Fable, Sonnet** |
| Council judge — anonymised seats (A, B, C) | 1 | Opus |

The seats ran on three different models, which is better than three stances of one model, but
all three are Anthropic models with related training; their agreement is weaker evidence than
agreement between independent labs. Following the skill's rule, only *verifiable* claims count as
evidence; the judge re-checked many with tools (Appendix D).

**One correction by the lead after the council.** The judge marked as "contradicted" the S1
sentence that Wu et al. (Retrieval Head, arXiv:2404.15574) explain compression failure, because
the arXiv abstract mentions KV compression only as future work. The full text (arXiv HTML v1,
Introduction) says the finding "explains why certain context-compression methods fail to keep
factuality (because they removes the retrieval head, e.g., in Xiao et al.)" and has a section on
applications to KV-cache compression. The S1 sentence is supported **[full, read by the lead]**;
note that Wu et al. support it with head masking, not with eviction experiments.

## Ranking of the ten candidates

The top three by the judges' weighted score (0.35 novelty + 0.35 defensibility + 0.2 feasibility
− 0.1 null risk):

1. **CAND-03 — Rival accounts first.** Test the token-level and head-level explanations of the
   motivating failures (span propagation, offline head budgets, reconstruction scoring) before any
   neuron account; neurons get only the residual.
2. **CAND-01 — Two-sided, dimension-matched test.** Replace the G3-heads gate with a test that
   compares head-output directions, MLP neurons and a learned non-neuron subspace in the same
   space at matched rank, on the residual damage, with an equivalence zone, a recovery floor and
   planted "organisms".
3. **CAND-02 — Certify the units where the claims live.** Measure whether the released
   communities cover the gold-answer positions on the Instruct model at all, with Goodfire's three
   tests recalibrated, before C1 uses them (replaces the truncated-prompt G2 tests).

All ten candidates with scores: Appendix E.

## Council verdict

| Seat (model) | Change 1 (rivals first) | Change 2 (two-sided test) | Change 3 (certify units) | Novelty | NeurIPS 2027 main odds (seat's judgement) |
|---|---|---|---|---|---|
| A (Opus) | adopt with changes · 0.70 | adopt with changes · 0.65 | adopt with changes · 0.75 | 4/10 | 10–20% |
| B (Fable) | adopt with changes · 0.74 | adopt with changes · 0.70 | adopt with changes · 0.80 | 5/10 | 15–25% |
| C (Sonnet) | adopt with changes · 0.65 | adopt with changes · 0.55 | adopt with changes · 0.70 | 4/10 | 12–25% |
| **Judge** | **adopt with changes · 0.70** | **adopt with changes · 0.60** | **adopt with changes · 0.75** | **4/10** | **≈ 10–20% overall** |

None of the seats rejected a change; none adopted one as written.

### Strongest objections the seats raised

- **Change 1:** the "residual after the best rival" is selected on outcome — a winner's curse
  unless the rival is fixed on pool G and the residual is measured once on pool P. The full
  ~100-cell factorial does not fit a calendar-limited Phase 0. Verified by the judge: KVPress's
  `LUKVPress(AfterglowPress(...))` raises a `KeyError` (curves are keyed by press type), and the
  DuoAttention gates for Llama-3.1-8B-Instruct tie (57 KV groups exactly 1.0; 234 of 256 ≥ 0.5),
  so a small "retrieval head" set is decided by sort order.
- **Change 2:** "restored rank" is not a unit-neutral currency — neurons sit downstream of heads
  (fan-in), so a neuron "win" at matched rank can be convergence, not function. Hence the required
  same-space PLS/PCA arm. Power is thin after the best rival (LU-KV + EA is 3.86 points below full
  cache at 0.875 removed).
- **Change 3:** the released dictionary is mostly local — 34 of 1,941 communities are
  "retrieval and computation" and only two are named copy units (verified by the judge from
  `index.json`); 1,842 of the 1,941 example prompts are cut. The community arm may be untestable.

### The reframed central claim (judge's synthesis)

**A two-axis audit of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct.**
- *Axis 1 — why selection fails.* After the strongest training-free repairs (token-level span
  propagation; head-level offline budgets; KVzip+ scoring normalisation), is the remaining damage
  (a) not recoverable by any subset keep-set at that budget, (b) recoverable only by a selection
  that knows the question, or (c) recoverable and missed for other reasons?
- *Axis 2 — where the recoverable remainder is mediated.* By head-output directions; by MLP
  neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
  (diffuse).
- A pre-registered two-sided test with planted organisms and nulls decides; every outcome is
  reportable. The word "community" appears only if the coverage screen passes.
- The public cells suggest the most likely 4k answer is "rival accounts suffice"; a neuron result,
  if any, has to come from 0.9375 removal or 16k / LongBench.

### Novelty re-score and venue

- **Novelty: 4/10** (seats 4, 5, 4). The one distinctive element left is C1b_ii: a
  restoration-based decomposition of KV-eviction damage over neuron units vs heads vs same-space
  subspaces — not found within reach, moderate confidence. Conditional: ≈ 6/10 if a held-out,
  band-matched neuron effect survives.
- **Venue:** NeurIPS 2027 main track **only under a hard trigger at the Phase 0 decision
  meeting** — on fresh-seed pool G, under V100 fp16, the best-rival residual exceeds the measured
  noise floor in ≥ 2 task families with reachable n; Step 0 shows the residual is recoverable by a
  subset keep-set; a testable neuron arm remains. Otherwise: **TMLR** (best fit), **ICLR 2028**
  (late September 2027, estimated) if 16k / LongBench and a second model family are added, and an
  **ICML 2027 workshop** paper from the rival-repair table plus the coverage measurement.
- Main-track odds, all judgement not data: ≈ 10–20% overall; ≈ 25–35% if the neuron effect
  holds.

### What the judge says still needs a human

1. Read the full texts of Afterglow (w2RJU9nP89), t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV and mzHYHjcJev
   (OpenReview blocks automated access) before any novelty wording.
2. Sign a flagged `gates.yaml` commit: the coverage floor and branches before any G2 result; δ,
   recovery floor, r*, bands, strata, source of n and n_max before pool P opens.
3. Decide whether KVzip+ returns as a rival (it conflicts with the 8-baseline cut in
   `S5_CHANGE_SPEC.md` §4) and how DuoAttention's head-fraction budget is reported.
4. Approve the Phase 0 displacement list (in: smoke test, G1b, coverage screen, 8-cell pilot,
   Step 0 pilot, organisms and power pilot on pool G; out: full factorial, KeyDiff × Afterglow,
   LU-KV curve regeneration, construction (b), P3 GPU work; Change 2's held-out test moves to
   Phase 1).
5. GPU access (SSH pending) for the smoke test, the per-item fp16 noise floor and V100
   reproduction of the anchor cells.
6. Ask the LU-KV authors which model (base or Instruct) and data built the shipped curves; any
   "rivals suffice" verdict is conditional on the answer.
7. Decide whether to publish the rival-repair table early (workshop), given the Goodfire race.
8. Confirm a ≥ 128 GB Linux host (only if targeted discovery becomes necessary).
9. Make the venue decision at the Phase 0 meeting using the trigger.

## Appendix A — Judge's final decision per change (verbatim from the council judge)

### Change 1: test head- and token-level rival accounts first (repair factorial; retrieval-vs-readout taxonomy); neurons get only the residual

**Decision:** Adopt with changes. The base, staged and cut down to a residual table, fills the slot. The P2 taxonomy is demoted to a re-specified secondary analysis. (confidence 0.7)

**Required modifications:** 1) Stage 1 is a pilot on pool G, question-hidden, at 0.75 and 0.88, with per-item outputs and B1-TF labels (est. 3-8 V100-h, unmeasured). Arms: EA at uniform budgets as LU-KV's inner scorer (eps 0.02, sink 4, window 1), LU-KV+EA, KVzip and KVzip+. The leaderboard AdaKV-EA row is an anchor only, because its scorer settings and allocation differ. 2) Stage 2 is a residual table (est. 25-35 cells, 8-15 V100-h). Afterglow runs only in the query-aware regime, anchored on critical_adakv_snapkv_afterglow. LU-KV x Afterglow uses the official SnapKV curve with a patched key, labelled as transplanted. A 2x2 on the QA cells is required: question used for scoring (yes/no) x question K/V computed before or after eviction. The value-length arm (1/8/32 tokens) runs only if the pilot leaves a needle residual above the fp16 floor. 3) Compare all arms at the same retained fraction: LU-KV at 0.875 actually removes 0.880. Report DuoAttention by the fraction of entries removed, not the fraction of heads. Pin the kvpress commit, and patch the model-id keys so that one model load serves LU-KV and DuoAttention. 4) Fix the best rival per sub-task x budget on pool G and measure it once on P. Apply Holm correction across the hypothesis hierarchy. 5) Planted fault: test that keep-sets are near-identical at a small gamma (e.g. 1e-3) within a pre-declared overlap tolerance, because gamma = 0 cannot run. 6) Drop from Phase 0: the KeyDiff x Afterglow block (any score transform changes Afterglow's propagation), regeneration of the LU-KV curve (deferred), and the 8k/16k extras. 7) P2 is secondary only. Define R by thresholds (gate == 1.0: 57 groups; >= 0.99: 77), by the continuous LU-KV curve, or from data on half A. Add Seat C's size-matched random-complement null and a size-only null. Rename the classes 'R-repairable / non-R-repairable', and use 'readout failure' only with a separate test that the content is present. Drop the flip-prediction AUROC, and use per-(head, value-token) retention plus attention mass as the cheaper readout. 8) Wording: replace the Wu et al. sentence with what its abstract supports. Cite Afterglow, PZDTTxXJ36 and KI4Zhu4F05 as prior span-by-head and retrieval-vs-readout accounts. Fix the [abs] labels for IhsolEaSIb and eAMLpW74rV. Write no priority sentence about the value-length crossing until Afterglow's full text is read. 9) Restore KVzip+ as a rival, which conflicts with C:\Users\Kundan kumar\Desktop\ML\STARK\research\review\S5_CHANGE_SPEC.md section 4 (owner flag). Add KVzip and KVzip+ at 0.875 to G0, because their leaderboard cells are cross-run. 10) Pre-declare the move if no 4k residual exceeds the fp16 floor: to 0.9375 (the LU-KV curve has the rows; KVzip 74.37, KVzip+ 74.16) or to 16k/LongBench. 11) Effort is about 1 person-week of engineering (a seat estimate).

### Change 2: two-sided, dimension-matched replacement for the G3-heads gate (heads vs neuron units vs non-neuron subspaces)

**Decision:** Adopt with changes. The base two-sided frame is the slot design. P4's Step 0 runs first, and P1's same-space PLS/PCA arm is the pre-registered secondary. Phase 0 runs only organisms, instrument validation and a power pilot on pool G; the decisive held-out test moves to Phase 1. (confidence 0.6)

**Required modifications:** 1) Step 0 first: an answer-aware subset keep-set oracle at the same budget. It separates damage that no subset can recover (budget-limited) from damage a subset can recover. Change 1's regime 2x2 then splits recoverable damage into 'needs the question' and other selection failures. RestoreKV(+) is not a subset keep-set and cannot be the positive control; the needle positive control is LU-KV's 92.6 at 0.88. 2) The primary cells are Change 1's residual after the best rival, fixed on pool G. Plain EA/SnapKV failures serve only as instrument validation: the instrument must classify LU-KV-repairable needle damage as head-sparse. Declare where n comes from before pool P opens: 4k QA with fresh seeds, 0.9375, or 16k/LongBench. Set n from per-item damage measured on G, oversampling damaged sub-tasks, and power the test on dNLL above the floor. If n_max cannot be reached, the residual results are descriptive, as declared in advance. 3) Arms: one primary unit arm, unclustered attribution-selected neurons. Head-output directions and whole KV groups, with the rank stated (4 x 128 = 512 per row). PLS/PCA in MLP hidden space at the same rows and layers, with hubs excluded and whitening declared. Per-item oracle head sets as an upper bound. Certified communities enter as a secondary arm only if Change 3 passes. Do not take a maximum over unit families. 4) One primary endpoint: recovery at r*, fixed on pool G from the band-ceiling curves (default 32). AUC is secondary, and full curves are reported. This is the judge's call. 5) Harmonise one band definition (layers <= 25, per P4), one k grid, one pool scheme, one endpoint and one row set. If organisms O1-O3 or P1's planted rank-1 / rank-16 / neuron-sparse cases are misclassified, the test is void. 6) Strata: QA vs aggregation (cwe/fwe). Include needles only if they are non-empty after the best rival. The moderator is exploratory unless powered. 7) The test depends on G1b and on G3b's choice of row set; the merge must not drop either. 8) The owner signs delta, floor, r*, bands, strata, n source and n_max in a flagged gates.yaml commit before pool P opens. Delete 'first'.

### Change 3: certify units where the C1 claims live (answer-position coverage, length x distance on Instruct, full-prefix re-certification)

**Decision:** Adopt with changes. P2's coverage screen at answer positions is the deciding test (weeks 1-2, no oracle). The base dose-response runs only on units that pass, with planted sources. P3 shrinks to a CPU-only pilot. (confidence 0.75)

**Required modifications:** 1) A unit covers an item only if it passes necessity AND sufficiency AND layer necessity at the context-necessary first content token of the gold answer. That token is located by teacher-forcing the clean answer and skipping any preamble, on Instruct. Recalibrate the KL thresholds on an Instruct slice, fix the resample-ablation donor rule on pool G, and assert that the hub list is loaded for the Instruct model id. Split coverage by Goodfire class, and report it as a share of damaged items as well. The nulls are the shuffled dictionary and matched random neurons. The floor and the branches are set in a flagged commit, with owner sign-off, before any G2 result. 2) Add a 'drop community, keep neurons' branch: a failed screen ends only the community arm, and Change 2's unclustered-neuron arm proceeds. 3) The positive control is 180900 on planted title-term copies, in chat format, at increasing distance, since that is its labelled function. Needle answer tokens are a coverage test, not a control. 4) Run the dose-response only on units that pass, with planted sources plus source-mask and source-swap. Demote construction (b) to exploratory. Trim the grid to L in {128, 1k, 4k} x d in {16, 1k, 4k}, Instruct vs base. 5) P3 runs as a CPU-only manifest-match pilot. It gets GPU time only if the match rate is >= 0.99, there are >= ~200 re-certified context-necessary pairs, and coverage fails on Instruct but passes on base. Presses are called directly as context managers, because the pipeline always appends a suffix. 6) Keep G2a as the fp16 precision check, scoped to prompts of <= 121 tokens. 7) Est. 3-13 V100-h (seat estimates, unmeasured). 8) State in the plan that a failed coverage gate is a reportable finding.

## Appendix B — Judge's central claim, novelty re-score and venue fit (verbatim)

**Central claim.** A two-axis audit of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct.

Axis 1 asks why selection fails. After the strongest training-free repairs (span propagation at the token level, offline budgets at the head level, KVzip+ normalisation of scoring), is the remaining damage:
(a) not recoverable by any subset keep-set at that budget;
(b) recoverable, but only by a selection that knows the question; or
(c) recoverable and missed for other reasons?

Axis 2 asks where the recoverable remainder is mediated:
- by head-output directions;
- by MLP neurons, beyond heads and beyond a learned subspace of the same space at matched rank; or
- by none of these (diffuse).

A pre-registered two-sided test with organisms and nulls decides, and every outcome is reportable. 'Community' appears only if the coverage screen passes.

The prior from the verified public cells is suggestive only, since those runs were not V100 fp16:
- needle failures are allocation artefacts in the question-hidden regime (LU-KV) and span artefacts in the query-aware regime (Afterglow);
- aggregation is largely a scoring artefact (KVzip+);
- the 4k QA shortfall is specific to question-hidden scoring.

The most likely 4k answer is therefore 'rivals suffice'. A neuron result, if there is one, has to come from 0.9375 or 16k/LongBench.

Wording rules: no 'first'. C1a and C1b_i are cited, not claimed. Fork A stays withdrawn; fork B is optional.

**Novelty re-score.** 4/10 (judge's judgment; the seats gave 4, 5 and 4).

The one distinctive element left is C1b_ii: a restoration-based decomposition of KV-eviction damage over neuron units vs heads vs same-space subspaces. Within reach, nobody has published it, at moderate confidence.

Verified neighbours narrow the rest:
- Afterglow already gives a span-by-head account of needle failures.
- PZDTTxXJ36 and KI4Zhu4F05 frame the retrieval-vs-readout question.
- 4X3mMoAJwr poses the unit-vs-subspace modularity question in general.
- Pinpoint Quantization compares heads and MLP neurons as loci of damage, with sparse restoration, for quantization.
- LU-KV, Lost in a Few Heads and Beyond Attention Entropy make the head-level account strong.
- Equivalence testing is standard, and C2's protocol has ERASER and Causal Evidence Sets as ancestors.

Conditional scores: about 6/10 if a held-out, band-matched neuron effect survives both the head arm and the PLS arm on a non-needle residual and replicates on a second model family; about 3/10 for a 'rivals suffice' result.

The full texts of four close OpenReview papers and of Afterglow are unread.

**Venue fit.** NeurIPS 2027 main track (deadline about early May 2027, estimated) fits only under a hard trigger at the Phase 0 decision meeting. The trigger:
- on fresh-seed pool G, under V100 fp16, the best-rival residual exceeds the measured noise floor in at least two task families, each with a reachable n;
- Step 0 shows that the residual is recoverable by a subset keep-set;
- a testable neuron arm remains (communities are not required).

If the trigger fails, the result is a careful single-family 8B audit at 16k or less:
- TMLR fits best;
- ICLR 2028 (late September 2027, estimated) is possible if 16k/LongBench and a second model family can be added;
- the rival-repair table plus the coverage measurement would make an ICML 2027 workshop paper.

Main-track odds if executed well (judgment, not data; the base acceptance rate was not verified):
- about 10-20% overall;
- about 25-35% if the neuron effect survives both competitors and replicates;
- under 10% for 'rivals suffice' with communities untestable.

## Appendix C — Disagreements between seats (judge's summary)

- **Who fills the Change 1 slot: the base cut to a residual table, with P2 as a secondary analysis (Seats A and B), or the P2 classifier with a slim base (Seat C).**  
  For: For the base: the gate-file tie is verified. 57 groups tie at exactly 1.0 and 234/256 are >= 0.5, so any R below 57 groups is set by argsort order (np.argsort's default sort is not stable). C's |R| dose curve does not fix membership inside the tie. The verified abstracts show that the retrieval-vs-readout frame is already published. PZDTTxXJ36 reports a recovery-decision gap in 45/144 queries, tested with equal-byte restoration and a sham. KI4Zhu4F05 reports that a vote by 20 frozen retrieval heads recovers 71-96% of failures. The base, by contrast, defines the residual cells that Change 2 needs.  
  Against: For P2 (Seat C): the classifier asks the question C1 actually needs (did the content reach the answer and get lost, or never arrive?) at low cost per item. C's size-matched random-complement null is the one control that makes complement shares interpretable. The factorial only re-tests published repairs. RESOLUTION: the base wins. P2 survives as a secondary analysis with a threshold-defined R, C's complement null and renamed classes.
- **The question-regime / pre-fetch factor in Change 1: an optional SnapKV-only mini-study (Seat A), or a required arm (base design; the judge's position).**  
  For: For optional: calendar and cell count. LU-KV repairs the question-hidden needle failure without this factor, and the regime effect is already public (SnapKV at 0.50: 69.66 question-hidden vs 88.90 query-aware; verified by the judge).  
  Against: For required, from the judge's recomputation of leaderboard cells at commit e81fc403a5. At 0.875 the best question-hidden subset presses score qa_1 76.8-79.8 vs 87.8 for the full cache. Query-aware AdaKV-DropKV scores 87.2 (qa_2 62.8 vs 62.4 full), and SnapKV moves from 36.2 question-hidden to 82.2 query-aware. QA is the main 4k residual, which is Seat A's own finding. In KVPress query-aware evaluation the question is appended to the context, so its K/V are computed over the full cache before eviction. 'Knowing the question' and 'pre-fetching evicted content into the question's K/V' are therefore confounded, and without a 2x2 on the QA cells the QA residual cannot be attributed. This is suggestive only: needles collapse in those same cells, the budget base includes the question, and the runs were not V100 fp16. RESOLUTION: required, SnapKV scorer, QA cells plus a needle check.
- **Change 1's first step: an 8-cell pilot (Seat B), a 25-35-cell residual table (Seat A), or 30-40 cells (Seat C).**  
  For: For the pilot: it is the cheapest (3-6 V100-h, a seat estimate) and shows whether any residual exists before a person-week goes into value-length generators.  
  Against: As written, the pilot leaves the EA arm unspecified. The leaderboard EA row is AdaKV(EA eps 0.01, alpha_safeguard 0.2), while LU-KV wraps EA with eps 0.02, sink 4 and window 1, so the 11.4 -> 100 lift mixes allocation with scorer settings. The pilot also runs Afterglow in the question-hidden regime that its docstring excludes ('Only meaningful in the query-aware setting'), needs a patch for LU-KV x Afterglow, and omits KVzip and KVzip+, the strongest question-hidden rivals. RESOLUTION: stage it. Run the pilot first with EA at uniform budgets as LU-KV's inner scorer, LU-KV+EA, KVzip and KVzip+, then build A's table.
- **Regenerating the LU-KV curve on pool E: required or re-costed (base, Seat B), or deferred (Seats A and C).**  
  For: For regenerating: symmetric leakage. If the shipped curve was fitted on benchmark-like data, the head-level rival is stronger than a fair one would be. In a two-sided design that inflates the 'rivals suffice' verdict. A's argument that deferral is conservative holds only for the neuron-superiority direction.  
  Against: For deferring, verified from the LU-KV repository: the official pipeline needs questions for every context, eager attention (which caps context length on a V100), sampling at temperature 0.7 and a Chinese answer suffix. Its default dataset is one Chinese novel (5,257 characters, 30 questions). Pool E has no questions, and regeneration is stochastic. RESOLUTION: defer. Record which model and data built the shipped curves, and word any 'rivals suffice' result conditionally on that.
- **Where Change 2's primary test runs: on the residual left by the best rival (Seats A and C), or on plain EA/SnapKV failures with the residual as a second stratum (Seat B).**  
  For: For the residual: the claim is 'beyond heads'. Damage that LU-KV removes (niah_single_3 0.0 -> 92.6) cannot support it, and a neuron win there would only re-describe a head-allocation failure.  
  Against: For plain failures (Seat B): damage is plentiful on plain EA (mean 45.13 at 0.875) and thin after the best rival (0.45-0.63 points at 0.75; 2.3-3.9 points at 0.875, verified), so a residual-only primary will often be inconclusive. RESOLUTION: the residual is primary, with a pre-declared source of n and a pre-declared descriptive fallback. Plain-EA failures serve as instrument validation: the instrument must classify LU-KV-repairable damage as head-sparse.
- **Change 2's single primary endpoint: recovery at one pre-registered rank r*, with full curves reported (Seat A, base), or the area under the recovery-vs-k curve (Seat B).**  
  For: For r*: the equivalence zone and the recovery floor are defined at a rank. AUC would need its own margin, and it is dominated by large k, where every arm recovers.  
  Against: For AUC: it avoids an arbitrary rank (32 has no derivation) and uses the whole curve. RESOLUTION (a judgment call): r* is fixed on pool G from the band-ceiling curves (default 32), AUC is secondary, and full curves are reported.
- **Change 2's control for fan-in and depth: a same-space PLS/PCA arm in MLP hidden space (Seats A and C), or residual-stream directions read at the same layer (Seat B).**  
  For: For PLS: at the same rows and layers, PLS gives non-neuron directions the same fan-in as neurons, so it separates neuron alignment from position in the graph. 4X3mMoAJwr (verified abstract, NeurIPS 2026 poster) finds subspace modularity where units show none, which is the outcome this arm detects.  
  Against: For residual-stream directions: they test depth more directly and include that layer's attention output. RESOLUTION: PLS is required; the residual-stream arm is optional if the smoke test shows it is cheap.
- **Change 2's strata and moderator: needle vs aggregation (Seat C), QA vs needle (Seat A), or the base's 'aggregation favours units'.**  
  For: For needle vs aggregation: these are the sub-tasks where method families fail differently on the leaderboard.  
  Against: Verified 0.875 cells: after the best question-hidden rival the needle stratum is almost empty (KVzip and KVzip+: niah_single_3 100, multikey_3 97.8). KVzip+ cuts the cwe gap from 15.3 to 5.7 points; that comparison is cross-run, since the two cells use different model-id strings and config schemas. The qa_1 gap of 8-11 points persists across the subset presses, and the released dictionary has no aggregation or QA units. RESOLUTION: stratify QA vs aggregation, and include needles only if they are non-empty after the best rival. The moderator is exploratory unless powered.
- **Change 3 stimuli: keep the base's construction (b) (cut the released prompt and move its first part to distance d), and use the copy community on needle answer tokens as a positive control (Seat A) or as a kill test (Seat C); or drop (b) (Seat B).**  
  For: For keeping: construction (b) uses real web-text predictions of the kind the communities were certified on, and needle answer tokens are where C1's claims live.  
  Against: The released prompts are already the last ~200 characters of longer prefixes, so there is no ground truth that the evidence sits in the moved part. Community 180900 is labelled 'Copy the title term from earlier in the document' (verified). If it fails on UUID needles, that may mean it is not a general copier rather than that the test is broken, and a positive control must be expected to pass. RESOLUTION: demote (b) to exploratory. The positive control is 180900 on planted title-term copies at increasing distance; needle tokens are a coverage test, not a control.
- **Novelty 4/10 (Seats A and C) or 5/10 (Seat B); main-track odds 10-20% (A), 15-25% (B) or 12-25% (C).**  
  For: For 5: C1b_ii remains unexplored within reach, and a two-sided test with organisms and nulls is more rigorous than the neighbouring work.  
  Against: Verified abstracts narrow it. Afterglow gives a span-by-head account; PZDTTxXJ36 and KI4Zhu4F05 frame retrieval vs readout; 4X3mMoAJwr compares unit and subspace modularity; Pinpoint Quantization compares heads and MLP neurons as loci of quantization damage. The verified public cells make 'rivals suffice' the likely 4k outcome. RESOLUTION: 4/10; odds about 10-20% (judgment).

## Appendix D — Claims the judge verified, contradicted or left open (verbatim)

- VERIFIED BY JUDGE [GitHub raw mit-han-lab/duo-attention, sha256 9e615b9a...; config.json]: the gates are 32 x 8 (KV groups). 57 are exactly 1.0, 77 are >= 0.99, 165 are >= 0.9, 234 are >= 0.5, 7 are 0, and there are 84 distinct values. Layers 0, 5, 12, 19 and 31 have no gate >= 0.99; layer 30 has 7 of 8. Config: BookSum, 10 passkeys, 1k-128k context, sink 128, recent 256, threshold 0.5. This settles Seat C's open question about granularity.
- VERIFIED BY JUDGE [GitHub baidu-baige/LU-KV]: three llama-3.1-8b curves ship (EA sha256 86a9969c..., KeyDiff, SnapKV), each of shape (99, 32, 8). Mean prune is 0.750 at index 74 and 0.880 at index 87. EA prunes 53 / 86 KV groups to the 0.99 cap. The within-layer variance share is 0.71-0.78. Cross-scorer Pearson is 0.95-0.98, and 0.95-0.98 on within-layer residuals. The EA curve has 205 distinct keep values at 0.75 (Seat A said 203).
- VERIFIED BY JUDGE [computed]: between the DuoAttention gates and LU-KV EA keep fractions, Spearman is 0.548 (0.75) and 0.525 (0.88), and Pearson is 0.391 and 0.313. Seats A and B are both right; they used different statistics. A's '0.50-0.55 across ratios' holds for ratios 0.50-0.94 only (0.19-0.55 over all 99 rows). LU-KV's top-26 heads include 15 of the 57 tied heads (chance: 5.8).
- VERIFIED BY JUDGE [LU-KV repository files]: the default calibration file novel.jsonl is one record of 5,257 characters (4,111 CJK) with 30 questions. step1_llama.py uses eager attention, do_sample=True at temperature 0.7 and a Chinese answer suffix; MODEL_PATH is /ssd1/models/llama-3.1-8b. Whether the shipped curves came from this file, and from base or Instruct, is OPEN.
- VERIFIED BY JUDGE [kvpress main, fetched 2026-11-21, not the project's pinned commit]: LUKVPress keys curves on (name_or_path, type(press).__name__), with one EA entry. The curve index is round(100*ratio)-1, so 0.875 maps to row 87 (0.880 removed). AfterglowPress asserts 0 < gamma < 1, raises on negative scores (its error message suggests scores.exp()), and its docstring says 'Only meaningful in the query-aware setting'. The only Afterglow registry entry is critical_adakv_snapkv_afterglow. KeyDiff's score is -cosine. DuoAttentionPress keys on 'meta-llama/Meta-Llama-3.1-8B-Instruct', LU-KV on 'meta-llama/Llama-3.1-8B-Instruct'. head_compression_ratio is a head fraction; the entry fraction is about 0.68 at L = 4,096. KVzip+ divides by ||h|| and multiplies by ||W_O v||. RestoreKV adds 8 LoRA-encoded restore tokens computed over the full cache. Query-aware evaluation appends the question to the context. The pipeline always appends a suffix and answer prefix. CAVEAT: the leaderboard's DuoAttention cell ran under a model id that main's PATTERNS_DICT does not key, so leaderboard-era code differs from main.
- VERIFIED BY JUDGE [HF Space nvidia/kvpress-leaderboard at e81fc403a5; 266 metrics.json; no Afterglow cell]: full cache 95.69. EA 75.94 / 45.13. LU-KV+EA 95.06 / 91.83. niah_single_3 11.4 -> 100.0 and 0.0 -> 92.6. At 0.875: KVzip cwe 84.34, qa_1 79.8; KVzip+ cwe 93.94, qa_1 79.2, mean 93.35; KVgrad cwe 84.02, qa_1 76.8; RestoreKV / RestoreKV+ cwe 94.88 / 96.64, qa_1 84.6 / 84.2. DuoAttention 0.75: mean 73.20, niah_single_3 96.2, niah_single_1 48.6; DuoAttention 0.88: mean 26.50. KeyDiff 0.75: niah_single_3 100, multikey_3 0.0. At 0.9375: KVzip 74.37, KVzip+ 74.16. Every cell ran with flash_attention_2 and dtype auto. The KVzip and KVzip+ cells use different model-id strings and config schemas (cross-run).
- VERIFIED BY JUDGE [same Space; no seat used this]: at 0.875, query-aware AdaKV-DropKV scores qa_1 87.2 and qa_2 62.8 (full 87.8 / 62.4); AdaKV-SnapKV scores 84.2 and SnapKV 82.2, vs 36.2 for question-hidden SnapKV. SnapKV at 0.50: qa_1 75.6 question-hidden vs 88.0 query-aware. The 4k QA shortfall is specific to question-hidden scoring. Suggestive only: needles collapse in those cells, the budget base includes the question, and the runs were not V100 fp16.
- VERIFIED BY JUDGE [Goodfire index.json]: 1,941 communities; classes 786 / 661 / 211 / 201 / 48 / 34; coverage 10.3 / 8.7 / 3.3%. The retrieval class sums to 1,623 prompts, but that is a non-deduplicated sum: the all-community sum is 502,890 against 406,762 deduplicated explained prompts, so Seat A's ratio mixes denominators (the share is under 0.5% either way). Only 180900 and 224555 are named copy units. 1,842 of 1,941 index examples are cut and capped at 200 characters.
- VERIFIED BY JUDGE [OpenReview search-API abstracts]: Afterglow w2RJU9nP89 (ACL ARR Oct 2026, query-aware): 49-74 -> 98-100 on needles at 87.5% removed; +17-30 points over 13 RULER-4K tasks. PZDTTxXJ36: 45/144 recovery-decision gap, equal-byte restoration, sham. KI4Zhu4F05: desk rejected; 20 frozen retrieval heads recover 71-96%. 4X3mMoAJwr: NeurIPS 2026 poster. mcts2oO1Og: heads undergo direction shifts and MLP neurons magnitude suppression; restoring a sparse set of modules recovers most of the loss.
- VERIFIED BY JUDGE [arXiv API]: Wu et al. 2404.15574 names KV compression only as a future direction. Seat C is right: the sentence 'compression fails because it removes the retrieval head (Wu et al.)' is unsupported, and C:\Users\Kundan kumar\Desktop\ML\STARK\research\review\S1_LITERATURE_REPORT.md section 7, item 2 needs the same fix. Also confirmed: 2611.21917 (sparse attention, three blind heads, 54.1 -> 97.5); the 2607.21692 v5 abstract lacks the 0.50-0.67 / -0.29-0.14 numbers; 2611.23112 coverage; 2601.22594 (neurons as sparse as SAEs); 2608.01247 (learned restore tokens).
- VERIFIED BY JUDGE [Zenodo 23688548]: Beyond Attention Entropy covers Qwen2.5-1.5B, SmolLM2-1.7B and Mistral-7B-v0.3 (not Llama-3.1-8B), 137 prompts, about 1.5M single-head interventions, AUROC 0.93-0.96. It is a preprint.
- VERIFIED BY JUDGE [S1 gap-fill JSON]: Seat A's label mismatch is real. The IhsolEaSIb details (110 KV heads, 3 contexts) and the eAMLpW74rV detail (evicted information detectable in a later residual) come from rebuttal and revision notes, not from the abstracts.
- CONTRADICTED: Change 1's failure-mode text 'the LU-KV curve exists only for EA'. The official repository ships EA, SnapKV and KeyDiff curves; KVPress registers only EA.
- CONTRADICTED (with a cross-run caveat): P4's 'shared cwe floor of the strongest training-free presses'. KVzip+ scores 93.94 vs KVzip's 84.34 at 0.875.
- CONTRADICTED as a measurement: Seat A's power arithmetic. cwe, fwe, vt, multiquery and multivalue are partial-credit scores, so '58/77 failures per 2,000' and '5-7.5k contexts' are illustrative only. Set n from per-item damage measured on pool G.
- NOT RE-CHECKED: the full texts of Afterglow, t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV and mzHYHjcJev (the OpenReview note endpoint returned a 403 challenge); the OpenReview coverage figures 13.9 / 11.8 / 4.2; L23:6134 KL 0.05 -> 7.37; Tigges et al. '~15% stop firing'; the Causal Evidence Sets full-text numbers; the venue status of Arora et al. (ICML spotlight) and Wu et al. (ICLR 2025 oral).
- NOT RE-CHECKED: every V100 throughput, memory and V100-hour figure, including all seat cost estimates; the SDPA math-kernel fallback (checked by the lead in S3, not by the judge); sm_70 support in PyTorch >= 2.14.
- OPEN: whether any anchor cell reproduces on V100 in fp16 with SDPA, and the per-item fp16 noise floor.
- OPEN: whether Afterglow's full text already contains a value-length or question-hidden analysis.
- OPEN: coverage of the released communities at gold-answer positions on Instruct.
- OPEN: the best rival and the residual at 0.9375. The LU-KV curve has the rows, but there is no leaderboard cell for it.
- OPEN: the NeurIPS 2027 dates and acceptance rate.

## Appendix E — All ten candidates with judge scores

| Rank | ID | Candidate | Novelty | Defensibility | Feasibility | Null risk | Raised by |
|---|---|---|---|---|---|---|---|
| 1 | CAND-03 | Test the head- and token-level rival accounts before any neuron account: a repair factorial on the motivating needle failure and a retrieval-vs-readout failure taxonomy with an external head set; neurons get only the residual | 3.7 | 7.7 | 6.0 | 3.3 | defensibility-first, novelty-first |
| 2 | CAND-01 | Two-sided, dimension-matched replacement for the G3-heads gate: heads vs neuron units (and neurons vs non-neuron subspaces) on residual or recoverable eviction damage, with equivalence zone, recovery floor, strata and planted controls | 4.7 | 7.7 | 5.0 | 7.7 | defensibility-first, value-per-V100-hour, novelty-first |
| 3 | CAND-02 | Certify units where the C1 claims live, before C1 uses them: length x source-distance re-certification on Instruct, coverage at task answer positions, and full-prefix re-certification with eviction of the certified predictions (replacing the truncated-prompt G2 tests) | 2.7 | 8.0 | 6.3 | 7.7 | defensibility-first, value-per-V100-hour, novelty-first |
| 4 | CAND-04 | Turn G3b into a result: which positions still read the evicted context (question rows vs answer rows), plus a latent-relay factor validated separately | 3.7 | 4.3 | 7.7 | 3.7 | novelty-first |
| 5 | CAND-10 | Cleaner claim: drop the method main matrix, keep a small diagnostic matrix, and spend the savings on replicating the decisive test | 2.0 | 6.7 | 7.7 | 6.3 | value-per-V100-hour |
| 6 | CAND-05 | Damage-side null: KL-matched non-eviction perturbations, to separate starvation from output bottlenecks | 2.3 | 6.3 | 7.3 | 6.0 | defensibility-first |
| 7 | CAND-07 | Make answer-level endpoints (order-free for list tasks) the primary damage measure, calibrated item by item | 1.3 | 6.0 | 8.3 | 4.0 | value-per-V100-hour |
| 8 | CAND-06 | A consequence on the eviction decision itself: swaps of the keep-set at a fixed budget, chosen by each account | 4.0 | 4.7 | 5.7 | 7.3 | value-per-V100-hour |
| 9 | CAND-08 | Prospective, hash-committed prediction of failures in eviction methods never run before the account is frozen | 2.7 | 4.7 | 5.0 | 7.0 | defensibility-first |
| 10 | CAND-09 | Re-scope C2 (benchmark angle): a benchmark that scores interpretability units by how much realistic eviction damage they carry at matched dimension, replacing the entry-granular benchmark of eviction scores | 3.3 | 2.3 | 4.0 | 6.0 | novelty-first |