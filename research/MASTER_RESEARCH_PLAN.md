# Master Research Plan

Date: 2026-11-20; revised 2026-11-21 (Stage 5). Consolidates the ten documents listed below. Read
this one first.

| Document | Content |
|---|---|
| `REPOSITORY_AUDIT.md` | What the repo implements and what its numbers mean |
| `GOODFIRE_ANALYSIS.md` | Neuron Communities and the Neuron Atlas: methods, limits, what transfers |
| `KV_CACHE_SOTA.md` | Methods, formulas, benchmark numbers, documented weaknesses, gaps |
| `RESEARCH_HYPOTHESES.md` | Hypotheses H0–H10 with verdicts; H3 withdrawn, H4 optional and deferred |
| `NOVELTY_AUDIT.md` | Closest prior work, comparison table, reviewer objections |
| `RECOMMENDED_DIRECTION.md` | Thesis, exact method, Phase 0 gates |
| `EXPERIMENTAL_PLAN.md` | Models, data, baselines, metrics, ablations, compute, criteria |
| `ARCHITECTURE.md` | Block-by-block implementation design (B0–B7), diagrams, interfaces, build order |
| `PUBLICATION_STRATEGY.md` | Venues and deadlines |
| `NOTES.md` | Running log: what was checked, by whom, against which source |

---

## 1. Where the project stands

**What exists** (`REPOSITORY_AUDIT.md`)
- A prototype that builds a graph over 32-token chunks from one layer's attention, runs Louvain,
  and keeps or drops whole clusters ("SubKV"); a betweenness variant; simplified baselines; a demo.
- Unit tests of data structures and selection logic: 22 passed at audit time, 17 after the cleanup
  (the five block-manager tests left with `kv_cache/`; `REPOSITORY_AUDIT.md` §13).

**What does not exist**
- Real KV-cache eviction. No code edits `past_key_values`; no policy acts per layer or head.
- Generation-based evaluation. Reported "accuracy" is whether the answer string survives in the
  kept text, with context cut to 2,000 tokens.
- Any neuron-level, MLP or interpretability code.
- Run logs. They were on a remote server and cannot be recovered.

**What follows**
- No empirical claim about task quality under eviction is currently validated.
- Differences between SubKV and the SnapKV stand-in (0.5–1.0 points at n = 200) are within noise.
- The manuscript states things the code does not do (a decoding metric, a scoring formula, a
  latency table, proportional allocation). These must be removed before anything is submitted.
- The Goodfire-inspired direction starts from zero and is unconstrained by existing code.

**Adversarial review (2026-11-21)**
- A five-stage review checked the literature (Stage 1), the plan's logic (Stage 2: 51 issues,
  five of them kill-level), feasibility on the V100s (Stage 3), and alternatives through an LLM
  council on three models (Stage 4); Stage 5 turned the findings into a change specification. The
  reports are in `paper/review/`. Each is an in-project AI reading, not peer review.
- Result: the project is reframed as a two-axis audit of question-hidden KV-eviction damage on
  Llama-3.1-8B-Instruct (§3). Fork A is withdrawn as specified, because LU-KV's offline head
  budgets remove the needle failure that motivated it on the leaderboard's RULER-4k cells
  (non-uniform budgets evaluated by masking; Stage 2, M14; `paper/review/S1_citation_check.md`), and
  Afterglow (abstract only) gives a span-by-head account of the query-aware needle failures;
  fork B is optional and deferred.
- The gates were rewritten as a flagged draft, `configs/gates.yaml` version 2.4.1 (draft, flagged;
  supersedes version 2.3, commit a29693c, version 2.2, commit 67d4c25, version 2.1, commit
  18829d3, and version 2, commit 3019959), and four data pools (E estimation, G gates and design,
  D dev, P report) are drafted in `configs/data_pools.yaml` (version 1.4.1). Both carry the config
  parts of the lead's four sets of resolutions (`paper/review/S5_CHANGE_SPEC.md` §10, §10.1, §10.2,
  §10.3; §10.3, R51–R61, is the last Stage 5 round). The owner has not signed off on any of this
  (§6). No experiment has been run.

---

## 2. What the field looks like

**Goodfire** (`GOODFIRE_ANALYSIS.md`)
- Neuron communities are small sets of MLP neurons, found by attribution co-occurrence and
  CPM-Leiden, shown necessary and sufficient for next-token predictions — at the predicting
  position only, on Llama-3.1-8B base, covering 10.3% of held-out prompts (arXiv v1,
  `paper/review/S1_LITERATURE_REPORT.md` §4; the same value is in the released `index.json`, verified
  by the council judge, `paper/review/S4_COUNCIL_REPORT.md` App. D). The OpenReview abstract's 13.9% is
  a pre-correction figure: one Stage 1 checker quotes a signed author response attributing it to
  "a bug in our data processing pipeline", another found the forum blocked, and the lead has not
  re-read it (agent-read; `paper/review/S5_CHANGE_SPEC.md` §10 R17).
- They need a gradient to find. Activation alone did not find them.
- 1,941 communities with neuron IDs are public, and the code includes a cached-prefix replay
  harness. Reused as is, its single-row tail would read question and template K/V from the full
  cache and carry evicted content to the answer (Stage 2, M01). The oracle therefore replays
  question, template and answer as one causal block under the mask and must pass G1b.
- The released dictionary is mostly local: 34 of 1,941 communities are "retrieval and
  computation", and two are named copy units (180900 and 224555; verified by the Stage 4 council
  judge and re-checked by the lead from `index.json`). About 95% of the released example prompts
  are cut to their last ≈ 44 tokens (Stage 3). Communities are therefore a secondary arm, used
  only if the G2 coverage screen passes (§3).
- Nothing in the work connects communities to past positions, attention heads, or caches.
  Outside that paper, Goodfire's *Neural Networks Are Already Clean* essay shows heads reading
  neurons at source tokens and writing onto a destination neuron, on hand-picked examples, and
  Tigges et al. (*Neurons as an Interpretable Basis*) name attention mediation as next work (both
  read in full by Stage 1 agents, `paper/review/S1_LITERATURE_REPORT.md` §3; not re-read by the lead,
  §7). Stage 1 judges this a live race: the Goodfire team has named it as its next step.

**KV-cache eviction** (`KV_CACHE_SOTA.md`)
- Two regimes. Question hidden: reconstruction scoring (KVzip family) leads; cheap estimators
  collapse above 75% removed, and head-level budgets largely repair Expected Attention (Expected
  Attention 45.13, LU-KV + Expected Attention 91.83, KVzip 92.80, KVzip+ 93.35 at 87.5% removed;
  full cache 95.69; RULER-4k, Llama-3.1-8B-Instruct). LU-KV's 0.875 row removes 0.880; the KVzip+
  cell is a cross-run comparison with KVzip. Question visible: output-aware scoring leads;
  Behavior-Preserving KV is the bar.
- Method families fail on different sub-tasks — reconstruction on aggregation, attention
  estimators on needle retrieval. Both failures now have published training-free repairs: LU-KV's
  offline head budgets lift Expected Attention's `niah_single_3` from 11.4 to 100.0 at 75% removed
  and from 0.0 to 92.6 at 87.5%; Afterglow gives a span-by-head account of query-aware needle
  failures (abstract only); KVzip+'s output normalisation lifts `cwe` from 84.34 (KVzip) to 93.94
  at 87.5% removed (cross-run).
- Best-documented weakness: not knowing future queries. Asserted but not found measured in the
  sources searched: redundancy among kept entries, cross-layer dependency. Not found within reach
  (moderate confidence): a restoration-based decomposition of eviction damage over neuron units vs
  heads vs same-space subspaces; four close OpenReview papers (t8K5QVa4lU, IhsolEaSIb,
  eAMLpW74rV, mzHYHjcJev) and Afterglow's full text are unread (`paper/review/S5_CHANGE_SPEC.md` §1).
  Two of them report probing and readout-path analyses of eviction damage, read at abstract level
  only (*Binding Breaks First*, IhsolEaSIb; *How Active Readout Paths Shape KV-Cache Sensitivity*,
  t8K5QVa4lU).
- Evaluation is fragile: question visibility, masking versus real eviction, and incomparable
  anchors each move results by tens of points.
- Sources of the cells above: every one is lead-recomputed (2026-11-21, Space commit e81fc403a5;
  `paper/review/checks/recompute_leaderboard_cells.py`) from the leaderboard's raw `metrics.json`
  (`paper/review/S5_CHANGE_SPEC.md` §10.1 R36). The script's `--assert` check covers the means (exit 0;
  a planted wrong value is caught); the sub-task cells (`niah_single_3`, `cwe`) are read from the
  same run's printed output (`paper/review/checks/recompute_leaderboard_cells.out.txt`), which the
  assertion does not cover. KVzip+ and the `cwe` cells were also verified by the Stage 4 council
  judge. The KVzip+ cells use the model-id string `Meta-Llama-3.1-8B-Instruct` (cross-run). Every
  leaderboard cell ran with `flash_attention_2` and dtype auto, not on a V100 in fp16.

**Head-level evidence that now frames the work**
(Stages 1 and 4; each an in-project AI reading, not peer review)
- *LU-KV* (arXiv:2602.08585) removes the needle failure that motivated fork A: offline head
  budgets around Expected Attention give 95.06 at 75% removed and 91.83 at 87.5%, 3.86 points
  below full cache at 87.5% (cells lead-recomputed (2026-11-21, Space commit e81fc403a5;
  `paper/review/checks/recompute_leaderboard_cells.py`)). The `niah_single_3` lift (11.4 →
  100.0) mixes allocation with scorer settings, because the leaderboard's Expected Attention row
  is an AdaKV variant with different settings (Stage 4); the Phase 0 pilot therefore runs Expected
  Attention at uniform budgets as LU-KV's inner scorer. Which model (base or Instruct) and which
  data built the shipped LU-KV curves is open; any "rivals suffice" verdict is worded
  conditionally until the authors answer (§6).
- *Afterglow* (OpenReview w2RJU9nP89, ACL ARR Oct 2026; abstract only) gives a span-by-head
  account of query-aware needle failures; by propagating importance forward to answer spans it
  lifts needles from 49–74 to 98–100 at 87.5% removed, per its abstract. Its full text could not
  be opened.
- *Lost in a Few Heads* (arXiv:2611.21917; full text read by a Stage 1 agent): in sparse-attention
  models, multi-key retrieval loss traces to a few "blind" KV heads, and full attention in those
  heads alone recovers most of it (54.1 → 97.5; checked by the council judge via the arXiv API).
- *Beyond Attention Entropy* (Zenodo, doi:10.5281/zenodo.23687858; a preprint, not peer reviewed;
  full text): a forward-only per-head score predicts single-head approximation damage with AUROC
  0.93–0.96 over ≈ 1.5M interventions on Qwen2.5-1.5B, SmolLM2-1.7B and Mistral-7B-v0.3 (not
  Llama-3.1-8B).
- *Wu et al.* (Retrieval Head, arXiv:2404.15574) argue in their full text (Introduction, read by
  the lead) that some compression methods fail because they remove retrieval heads —
  supported by head masking, not by eviction experiments. The Stage 4 judge's "contradicted"
  verdict on this sentence rested on the abstract only and is overruled
  (`paper/review/S5_CHANGE_SPEC.md` §9).
- DuoAttention's released gates for Llama-3.1-8B-Instruct tie (57 KV groups exactly 1.0; 234 of
  256 ≥ 0.5; verified by the council judge), so a small "retrieval head" set cannot be taken from
  them; LU-KV's curve serves as the head-level rival. DuoAttention is reported and compared by the
  fraction of entries removed, with its nominal head fraction stated alongside, and both the
  released gates and the on-the-fly-gates variant run (`paper/review/S5_CHANGE_SPEC.md` §2.4a, §10 R1).
  Leaderboard cells at DuoAttention's nominal ratios (S4 App. D notes that its
  `head_compression_ratio` is a head fraction): on-the-fly gates at 0.75, mean 93.71 (also in
  `paper/review/S1_citation_check.md`); released gates at 0.75, mean 73.20, and at 0.88, mean 26.50
  (also verified by the council judge, S4 App. D), a different configuration. All three are
  lead-recomputed (2026-11-21, Space commit e81fc403a5;
  `paper/review/checks/recompute_leaderboard_cells.py`) (S5 §10.1 R36).

**Prior stated by the Stage 4 council** (from verified public cells, which did not run on V100
fp16; suggestive only)
- Needle failures are allocation artefacts in the question-hidden regime (LU-KV) and span
  artefacts in the query-aware regime (Afterglow); aggregation is largely a scoring artefact
  (KVzip+); the 4k QA shortfall is specific to question-hidden scoring (at 87.5% removed, `qa_1`
  76.8–79.8 for the best question-hidden subset presses vs 87.8 for the full cache, and 87.2 for
  query-aware AdaKV-DropKV; verified by the council judge).
- The most likely 4k answer is therefore "rival accounts suffice"; a neuron result, if any, likely
  needs 0.9375 removal or 16k / LongBench.

**Novelty** (`NOVELTY_AUDIT.md`; `paper/review/S1_LITERATURE_REPORT.md` §3, §5 —
an in-project AI reading, not peer review)
- The existing SubKV idea has concurrent near-neighbours (CommunityKV, PRKV, ChunkKV).
- "Downstream-aware payload", "mixture of future queries", "knockout oracle", "functional head
  budgets" and "learned predictor" are each already published in some form.
- Linking communities to cache entries across positions (C1a) is cited, not claimed (§3;
  `paper/review/S5_CHANGE_SPEC.md` §1). Stage 1 judged it a minor-to-moderate extension: the linking
  itself is shown qualitatively outside KV work (Goodfire's essay; Neo et al., arXiv:2402.15055).
  The narrowed claim wording Stage 1 offered (`paper/review/S1_LITERATURE_REPORT.md` §5) is therefore
  not used (S5 §7 still points to it; open, lead decision).
- Exact query- and value-side attributions at neuron level (C1b_i) are already done (Arora et al.,
  arXiv:2601.22594; *Every Component Is a Lookup*, arXiv:2605.23393): cited, not claimed.
- The entry-granular benchmark (C2) is a minor variation in protocol (ERASER, arXiv:1911.03429;
  *Learning What Matters: Causal Evidence Sets*, arXiv:2607.21692). Conditioning a future-query
  estimate on functional units (fork A) is crowded; the MLP-neuron path in output-aware scoring
  (fork B) is a minor variation of Behavior-Preserving KV.
- Searches of arXiv, OpenReview (search API), ACL Anthology, Semantic Scholar/OpenAlex and
  transformer-circuits found no earlier decomposition of KV-eviction damage over causally
  validated neuron groups (C1b_ii; moderate confidence); four close OpenReview submissions could
  not be opened (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev), nor could Afterglow's full text.
- The attribution machinery is established in interpretability (neuron circuits across
  positions; attribution graphs). Stage 1 searched that literature too; what it could not open is
  listed in §7. Novelty is 4/10 (the Stage 4 council judge's judgement, not data).

---

## 3. The proposal

**Thesis** (Stage 4 council decision, adopted as the default; owner sign-off pending, §6; the
council is an in-project AI reading, not peer review). *A two-axis audit of question-hidden
KV-eviction damage on Llama-3.1-8B-Instruct.*
- **Axis 1 — why selection fails.** After the strongest training-free repairs (token-level span
  propagation; head-level offline budgets, LU-KV; KVzip+ scoring normalisation), is the remaining
  damage (a) not recovered by an answer-aware subset keep-set search at that budget,
  (b) recoverable only by a selection that knows the question, or (c) recoverable and missed for
  other reasons? A search gives a lower bound on recoverability: it can show that damage is
  recoverable, never that no subset recovers it (the lead's correction to the council wording
  "not recoverable by any subset").
- **Axis 2 — where the recoverable remainder is mediated.** By head-output directions; by MLP
  neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
  (diffuse).
- A pre-registered two-sided test with planted organisms and nulls decides; every outcome is
  reportable. The word "community" appears only if the coverage screen (G2) passes.
- Stated prior (from verified public cells, not V100 fp16): the most likely 4k answer is "rival
  accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench (§2).

**Contributions**

| | Contribution | Status |
|---|---|---|
| **C1** (lead) | The two-axis audit above: rival-repair residual (Axis 1) and the two-sided, dimension-matched mediation test (Axis 2) | analysis; publishable on every branch |
| **C2** (instrument) | Segment-aware oracle certified equal to the physical-pruning harness (G1b), and entry-granular causal labels with set-level tests | instrument; no "largest" |
| **Rival-repair table** | Strongest training-free repairs of question-hidden eviction on one model family, with per-sub-task residuals | result; candidate for an early workshop paper |
| C3 (fork A) | **Withdrawn as specified** (M14). A successor only if it beats LU-KV + EA under both budget modes | withdrawn |
| C4 (fork B) | Neuron-mediated path in output-aware scoring | optional, deprioritised |

Issue ids such as M14 refer to `paper/review/S2_REFEREE_REPORT.md`. EA = Expected Attention.

**Novelty.** C1a (context-reading communities linked across positions to heads and cache
entries) and C1b_i (exact query- and value-side attributions at neuron level) are cited, not
claimed (§2). The one distinctive element is a restoration-based decomposition of KV-eviction
damage over neuron units vs heads vs same-space subspaces — "not found within reach (moderate
confidence); four close OpenReview papers and Afterglow's full text unread". Novelty 4/10 (the
Stage 4 council judge's judgement, not data; the seats gave 4, 5 and 4). No "first".

**The bridge.** Two exact linear decompositions connect a community at the predicting position to
a cached entry at a past position: which keys the community's neurons request (query side), and
which values they consume (value side). See `RECOMMENDED_DIRECTION.md` §2 for the diagram and
equations, and for what is exact versus approximate. These decompositions are established
machinery (C1b_i): a tool here, cited, not claimed.

**What decides the reading.** Phase 0 (five weeks, §4) runs the draft gates of
`configs/gates.yaml` version 2.4.1 on pool G, except G0, which reproduces public cells on pool P
under a carve-out (published baselines only, per-item outputs sealed, read only for the harness
verdict). Global rules (`paper/review/S5_CHANGE_SPEC.md` §3.1, §10.1, §10.2, §10.3): one endpoint per
gate; n from a power calculation on pool G, with contexts as the resampling unit; decisions on 95%
CI bounds (lower bound for "≥", upper for "≤") with Holm correction within a gate; a named null
that must fail, or a planted fault where a gate has no natural null, with its result recorded; a
gate whose named null passes, or whose planted fault is not caught, cannot pass: it is void, and
the re-run rule below applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (R55; `global_rules.void_rule`); pass / fail / inconclusive zones,
where inconclusive → add data up to n_max, then fail (gates on pool G only), with at most two
looks, at the initial n and at n_max, and Bonferroni over looks (α/2 each) (lead proposal; R57;
`global_rules.look_schedule`), while the venue-trigger items get one look, at the signed n (R57);
for `G3_mediation` "fail" means no claim in either direction, with the results reported
descriptively, as declared in advance; pool P is analysed once, at the pre-declared n, with no
interim looks, and on P inconclusive → no claim, reported descriptively (R22); a gate with an
unset value cannot be evaluated; an open choice that has no event of its own is unset (set by the
owner in a flagged commit before the run it governs, and before pool P opens if it affects pool
P) (R48; `global_rules.default_event`). (G0 compares full-set scores with published ones, so its
CI rule does not apply.) Every gate decision, in any phase, uses pool G only, never P. The
exceptions are G0's carve-out and two Phase 1 runs on pool P after its freeze commit: the decisive
held-out G3 test (`G3_mediation.phase1_decisive`) and the rival-repair residual table
(`G4_residual.best_rival`; its confirmatory 4k cells use reserved-seed RULER-4k items in pool P
that G0 did not run, R59). G3-heads uses held-out contexts of pool G (`configs/gates.yaml`
version 2.4.1, `global_rules.pool`; R27, R47). Re-run rule: a repair after a failed control (the
Step 0 positive control, a void G2 screen, a void G3 pilot, G1b) is a new flagged commit that
records the failed run; the deciding reading is then taken on pool-G items not used in any earlier
run of that control, from two reserved slices of half B (`configs/data_pools.yaml` version 1.4.1,
`G_gates_and_design.halves.B_reserve_1` and `B_reserve_2`; `global_rules.rerun_rule`; R49, R54).
At most two repairs per control (lead proposal, fixed at the pool freeze); when the reserved
slices are used up, the last failure stands (R54).

| Result | Consequence |
|---|---|
| G0 fails | fix the harness; nothing else proceeds |
| G1 fails | use sampled exact knockouts only |
| G1b fails | the replay oracle (B3) may not label anything; fix the oracle, under the re-run rule above (R49, R54) |
| G2-precision fails | fp16 is unsafe for attribution and tests: use fp32 for the target-position tail |
| G2 coverage screen fails, with the positive control (community 180900) passing and the nulls failing | drop community, keep neurons: the unclustered attribution-selected neuron arm stays primary, "community" leaves the title and abstract, and the failed screen is a reportable finding |
| G2 coverage screen: the positive control fails or a null passes | the screen is void, neither a finding nor a pass, whatever the coverage: fix the instrument (S5 R25, R55), under the re-run rule above (R49, R54). G2 passes only if coverage clears the floor AND the positive control passes AND both nulls fail (`G2_coverage.pass_requires`; S5 R55) |
| G3b relay split | validation: the hand-wired 2-layer CPU circuits (relay, direct, redundant, synergistic) must be classified correctly, else G3b is void and no claims about read paths at the answer are made until it is fixed; otherwise such claims only where the lower 95% bound of φ_dir / D_both ≥ 0.5, and where φ_rel / D_both ≥ 0.2 the analysis also runs at Q positions (question in the hidden regime, template suffix, answer prefix; `paper/review/S5_CHANGE_SPEC.md` §2.1) |
| G4-residual pilot and Step 0 | fix the best rival (b*) per sub-task × budget on half A of pool G, and the residual cells; the selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule) is unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3) (S5 R23); the trigger residual and any "rivals suffice" interval at the decision meeting are read on half B, outside the reserved slices, and the confirmatory residual is the pool-P table (step 1.2) (S5 R56); feed the venue trigger (below), including item (ii) from Step 0. If no 4k residual exceeds the measured fp16 floor: the pre-declared move to 0.9375 removal or to 16k (fresh-seed RULER at 16k and LooGLE, on pool G; LongBench only as pool-P reporting; S5 R46), in the order declared with the trigger rules (below); at 4k this triggers the move, not a "rivals suffice" verdict (S5 R18, R20) |
| Step 0 positive control fails (on the same pool-G items the search recovers less than LU-KV + EA's keep-set at the same budget) | search broken: fix it before Axis 2, under the re-run rule above (R49, R54) |
| G3 pilot: an organism or planted case misclassified | Axis 2 void: report Axis 1 only, or fix and re-run the pilot under the re-run rule above (R49, R54). The organisms are classified with δ, the recovery floor, the r*-selection rule and the band-placement rule fixed before the pilot runs (R41; §6, item 17) |
| G3 pilot: n_max unreachable | Axis 2 descriptive only; venue-trigger item (iii) fails |
| G3 pilot: instrument valid (O1–O3 and the planted rank-1 / rank-16 / neuron-sparse cases classified correctly; the rank-1 rotated-direction injection recovered by PLS; the zeroed in-context-copy community recovered by the neuron arms; wrong-context restoration ≤ 0.05) and n_max reachable | decisive held-out test in Phase 1 on pool P |
| Phase 1 decisive test (G3, two-sided mediation test) | one of four mutually exclusive verdicts (S5 R53; `G3_mediation.phase1_decisive.decision`; Rec = the share of an item's teacher-forced answer-token ΔNLL removed by restoring an arm, at r*; arms (a) heads, (b) neurons, (d) PLS / PCA, step 1.4): neurons beyond heads and beyond PLS (the Holm-adjusted 95% CI lower bounds of Rec(b) − Rec(a) and Rec(b) − Rec(d) both > 0, AND the point estimate of Rec(b) − Rec(a) ≥ δ, AND the 95% CI lower bound of Rec(b) ≥ the recovery floor; R53); heads suffice (the 95% CI upper bound of Rec(b) − Rec(a) below δ, and the 95% CI lower bound of Rec(a) ≥ the recovery floor; erratum E3); diffuse (every arm's 95% CI upper bound below the recovery floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3); R53); inconclusive (anything else: no claim in either direction, reported descriptively; pool P is analysed once, at the pre-declared n, so no data are added; S5 R22, R39; `configs/gates.yaml` version 2.4.1, `global_rules.pool_P_single_look` and `G3_mediation.phase1_decisive.decision.inconclusive`). The headline verdict is read in a primary band, unset (set by the owner in a flagged commit before the G3 pilot runs, week 4, declared with the band-placement rule); the other bands are secondary (S5 R53; `decision.primary_band`). Every branch is reportable |
| G3-concentration (secondary) fails | no community-level claim |
| G3-heads (secondary, descriptive) fails | reported only; never decisive |

Each gate's failure controls are listed below (`configs/gates.yaml` version 2.4.1; a null or planted
fault must fail, a positive control or validation must pass, and each result is recorded with the
gate result). A gate whose named null passes, or whose planted fault is not caught, cannot pass:
it is void, and the re-run rule above applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (S5 R55; `global_rules.void_rule`); G2 passes only
if coverage clears the floor AND the positive control passes AND both nulls fail (R55).

| Gate | Null or planted fault (must fail) | Positive control or validation (must pass) |
|---|---|---|
| G0 | one cell run with the question left visible must be flagged out of tolerance (S2 M22) | — |
| G1 | a sign-flipped first-order map | — |
| G1b | planted faults F1–F6 (on every tier-1 item; on ≥ 90% of needle-lost tier-2 items); the common-mode faults F7, F8, which the anchor must catch | the anchor: B1-TF fed B1's own greedy tokens reproduces B1's generation-time logits row by row, within a tolerance that is unset (set by the owner in a flagged commit before the smoke test; for example a per-row KL bound plus argmax agreement; `G1b_oracle_equals_harness.anchor.tolerance`, S5 R45) |
| G2-precision | Goodfire's shuffled dictionary, on the necessity test in both precisions | — |
| G2 coverage screen | Goodfire's shuffled dictionary; matched random neurons | community 180900 on planted title-term copies, chat format, increasing distance |
| G3b relay split | — | the four hand-wired 2-layer CPU circuits above, each classified correctly |
| G4-residual | — | Step 0: on the same pool-G items the search recovers at least as much as LU-KV + EA's keep-set at the same budget. Afterglow wrapper (Phase 1, two planted faults): at γ = 1e-3 its keep-sets are near-identical to the unwrapped press within the overlap tolerance; at the configured γ they differ from the unwrapped press beyond the overlap tolerance on at least one needle sub-task, or the wrapper is treated as broken (a no-op wrapper would pass the first check alone; S5 R26). Tolerances: unset (set by the owner in a flagged commit before the Afterglow wrapper runs, in Phase 1) |
| G3 pilot | wrong-context restoration must stay ≤ 0.05 | organisms O1–O3; the planted rank-1 / rank-16 / neuron-sparse cases; the rank-1 rotated-direction injection (PLS must recover it); the zeroed in-context-copy community (the neuron arms must recover it) |
| G3 decisive test | random neurons at matched depth; random rotated directions; Goodfire's shuffled dictionary | — |
| G3-concentration | Goodfire's shuffled dictionary; size-, layer- and frequency-matched random neurons; the head-anchored readout dictionary; wrong-context controls | the in-context-copy community (L23–L27, ≈ 7 neurons) must be flagged; what a failure of this control means: unset (set by the owner in a flagged commit before G3-concentration runs, Phase 0 week 4; S5 R48) |
| G3-heads | the head-anchored readout dictionary; Goodfire's shuffled dictionary | — |
| G6 (fork B, if run) | R3 drawn with a different random seed per rung must not pass R5's criterion in any of 20 draws (S2 M27) | — |
| G7 | named null: unset (set by the owner in a flagged commit before G7 runs) | — |
| G8 | time-shuffled activity (the ratio criterion) | — |

**Venue rule** (replaces the unconditional NeurIPS choice; owner confirmation pending, §6).
NeurIPS 2027 main track only if the Phase 0 trigger holds: on fresh-seed pool G under V100 fp16,
(i) the best-rival residual exceeds the measured noise floor in ≥ 2 task families with reachable
n (b* selected on half A of pool G, the residual read on half B, outside the reserved slices;
R56), (ii) Step 0 shows the residual is recoverable by a subset keep-set, (iii) a testable neuron
arm remains (communities are not required). A trigger that cannot be evaluated has not held (R60;
`G4_residual.venue_trigger.evaluability`). Otherwise TMLR (best fit), ICLR 2028 (late September
2027, estimated) with 16k / LongBench and a second model family, and an ICML 2027 workshop paper
from the rival-repair table plus the coverage measurement. Novelty 4/10; main-track odds ≈ 10–20%
overall (judgement, not data; the base acceptance rate was not verified).

The trigger **rules** are fixed before the pilots whose results they judge
(`paper/review/S5_CHANGE_SPEC.md` §10.1 R19, §10.2 R40, R42, R44, §10.3 R51, R52; `configs/gates.yaml`
version 2.4.1, `G4_residual.venue_trigger`). Three come first, before the floor they refer to is
measured: the residual's endpoint and unit (per-sub-task task-score points or per-item
answer-token ΔNLL), the noise floor's definition and measurement procedure, and the form of the
per-item margin relative to the floor (`residual_endpoint_and_floor`): each unset (set by the owner
in a flagged commit before the floor is measured in week 2, that is, in the week-1 gates commit)
(R51, which supersedes R44's week-3 event for these three). The others are: the margin above the
noise floor; how "reachable n" is computed from the power pilot, including the power rule (target
power, α, effect size; `G3_mediation.phase0_pilot.power_rule`), the per-item ΔNLL margin over the
fp16 floor that decides which items count toward n
(`G3_mediation.phase1_decisive.item_margin_over_fp16_floor`; council proposal, unsigned, not a
value: 3 × the floor at the m-row tail shape) (R40, which supersedes R21's week-4 event for the
power rule), the Axis-2 item set (`axis2_item_set`: which items count toward n) and the rule for
cells whose best rival B3 cannot label (`unlabellable_best_rival_cells`) (R52; the options for both
are listed in §6, item 19; reachable n is computed under them); what counts as a "testable neuron
arm"; what counts as a task family (lead proposal: RULER's own task categories — from memory, to
be checked against the RULER paper); how cells are aggregated for item (ii); and whether a residual
that appears only after the pre-declared move counts for item (i) (`post_move_residual_counts`,
R42). Each of these is unset (set by the owner in a flagged commit before the G4-residual pilot
runs, week 3). The pilots (weeks 3–4) then supply the values, and the decision meeting (week 5)
only applies the rules. "Reachable n" and n_max are the same quantity (R21): the value computed
under these rules from the pilots, unset (set by the owner in a flagged commit before the decision
meeting, week 5); pool P's n_max is that signed value (R40), and the venue-trigger items are read
once, at that signed n (R57). For item (ii), the share of an item's damage the Step 0 search must
recover is unset (set by the owner in a flagged commit before Phase 0 week 3, with the search
procedure) (R24). "Rivals suffice" is declared only after the pre-declared move, and only if at
least one task family has reachable n: in every such family the 95% CI upper bound of the
best-rival residual, read on half B of pool G outside the reserved slices (R56), must be ≤ the
floor + the trigger margin, at 4k and after the move. Families without reachable n are reported
as inconclusive; if no family has reachable n, the verdict is
"inconclusive", never "rivals suffice" (R18, amended by R43). At 4k alone, "no residual above the
floor" triggers the move, not the verdict (R18). The order of the move is declared with the trigger
rules: unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3); lead
proposal, not a value: 0.9375 removal first (no new data; public cells in §4, Phase 1), then 16k /
LongBench only if still empty (R20). The 16k branch reads pool-G items (fresh-seed RULER at 16k and
LooGLE); LongBench stays in pool P, for reporting only (R46; `configs/data_pools.yaml` version 1.4.1,
`G_gates_and_design.contents`).

**What the interpretability does.** It is the subject of Axis 2: whether the damage left after the
best rival is mediated by MLP neurons beyond heads and beyond a same-space subspace. The head arm,
the PLS / PCA arm and the nulls are the controls that could remove it from the claim. It is no
longer a selection mechanism: fork A is withdrawn, and a neuron term would enter a score in fork B
alone (optional, deferred; not in Phase 0).

---

## 4. Roadmap

Start: 23 Nov 2026. Phase 0 is scheduled by week and card; later phases list each step and its
deliverable.

### Phase 0 — Smoke test, harness, oracle, gates (weeks 1–5)

All four pools (E; G with halves A and B and two reserved slices of half B, `B_reserve_1` and
`B_reserve_2`, for the deciding readings after a first and a second repair of a control; D; P) are
frozen by content hash before Phase 0 (`paper/review/S5_CHANGE_SPEC.md` §2.6, §10.2 R46, R49, §10.3
R54, R59; `configs/data_pools.yaml` version 1.4.1); a pool with a null hash cannot be used. Pool G
holds fresh-seed RULER at 4k, 8k and 16k (8k for the oracle's 8k subset; 16k used only if the
pre-declared move goes to 16k) and LooGLE, and no LongBench (R46). Pool P also holds reserved-seed
RULER-4k, for the confirmatory 4k residual cells, items G0 never runs (R59).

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
(organisms, instrument validation, power), with three outcomes (`paper/review/S5_CHANGE_SPEC.md` §3.2;
listed in §3); the decisive test runs on pool P in Phase 1.

Out of Phase 0 (council): the full rival factorial, KeyDiff × Afterglow, LU-KV curve regeneration,
construction (b) of the old G2, P3 GPU work; G6 (fork B) deferred; G7, G8 out.

Week 1's KVPress environment is pinned to one kvpress commit, with the model-id keys patched so
that one model load serves LU-KV and DuoAttention (they key on different id strings), and
`results/` logging is set up (`paper/review/S5_CHANGE_SPEC.md` §2.3b; the earlier step 0.2).

Flagged commits due inside Phase 0 that follow from `paper/review/S5_CHANGE_SPEC.md` §10.1, §10.2 and
§10.3, in week order (a partial list: every unset value, with its event, is in §6, items 17 and
19):
- before the smoke test: the G1b anchor tolerance (R45) and the smoke test's top-5 agreement rate
  (R50);
- before the fp16 noise floor is measured (week 2), in the week-1 gates commit: the residual's
  endpoint and unit, the floor's definition and measurement procedure, and the form of the
  per-item margin relative to the floor (R51, which supersedes R44's week-3 event for these);
- before any G2 result: the G2 coverage floor with its primary statistic (R25), signed with the
  branches drafted in `configs/gates.yaml` (R50), and the G2 null-failure criterion (when a null counts as failing; `G2_coverage.null_failure_criterion`; erratum E4);
- before Phase 0 week 3: the Step 0 search procedure with the share of damage it must recover
  (R24);
- before the G4-residual pilot runs (week 3): the venue-trigger rules (R19), among them the power
  rule and the per-item ΔNLL margin (R40), the Axis-2 item set and the rule for cells whose best
  rival B3 cannot label (R52), and whether a residual seen only after the move counts for item (i)
  (R42); the order of the pre-declared move (R20); the best-rival selection rule (R23);
- before the G3 pilot runs (week 4): δ, the recovery floor, the r*-selection rule and the
  band-placement rule (R41), with the primary band in which the headline Axis-2 verdict is read
  (R53);
- before G3-concentration runs (week 4): what a failed positive control means, and whether
  G3-concentration runs after a G2 fail (R48);
- before the decision meeting (week 5): reachable n (= n_max), computed under the trigger rules
  from the pilots (R40).

A repair after a failed control is a further flagged commit (the re-run rule in §3: at most two
repairs per control, a lead proposal; when the reserved slices are used up, the last failure
stands; R49, R54).

Rename note (`configs/gates.yaml` v2): G2a → G2-precision; G2b (transfer) → retired, replaced by the G2 coverage screen; G4 routing ceiling → retired with fork A, replaced by G4-residual; G5 → retired with fork A.

### Phase 1 — Rival-repair residual and the decisive test (weeks 5–10)

Apart from G0's sealed carve-out (§3), pool P is read only after its freeze commit (step 1.1;
`configs/data_pools.yaml` records it in its own field, `P_report.freeze_commit`). The Axis-2
values that have no earlier event (strata, the source of n) and the Axis-1 (b)/(c) margin are
signed by the owner in a flagged `configs/gates.yaml` commit before pool P opens. The values with
earlier events are signed by then: the form of the item margin relative to the floor in the week-1
gates commit, before the floor is measured (week 2; R51); the power rule, the item margin over the
fp16 floor, the Axis-2 item set and the rule for cells whose best rival B3 cannot label before the
G4-residual pilot runs (week 3; R40, R52); δ, the recovery floor, the r*-selection rule and the
band-placement rule, with the primary band, before the G3 pilot runs (week 4), any later change
being treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (R41, R53); n_max (= reachable n) before the
decision meeting (week 5; R40). Until every value is signed, the harness refuses to evaluate the test
(`G3_mediation.unset_values_signed_before`).

| # | Step | Deliverable |
|---|---|---|
| 1.1 | Freeze commit for pool P. In this commit the owner signs strata, the source of n and the Axis-1 (b)/(c) margin (§6, item 17). Already signed by then: the form of the item margin relative to the floor (in the week-1 gates commit, before the floor is measured, week 2; S5 R51); the power rule, the item margin over the fp16 floor, the Axis-2 item set and the rule for cells whose best rival B3 cannot label (trigger rules, before the G4-residual pilot runs, week 3; S5 R40, R52); δ, the recovery floor, the r*-selection rule and the band-placement rule, with the primary band (before the G3 pilot runs, week 4; a value changed since then is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5); S5 R41, R53; r* and the bands follow from these rules on pool G); n_max, signed before the decision meeting (week 5) and computed from the pilots under the trigger rules (the same quantity as the venue trigger's "reachable n"; S5 R21, R40) | frozen report pool; signed Axis-1 and Axis-2 values |
| 1.2 | **Rival-repair residual table** (`paper/review/S5_CHANGE_SPEC.md` §2.3b): the best rival (b*) per sub-task × budget is fixed on half A of pool G, by a selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule) that is unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; S5 R23); the trigger residual and any "rivals suffice" interval at the decision meeting were read on half B, outside the reserved slices (S5 R56); this table is the confirmatory residual, measured once on pool P, at the pre-declared n, with no interim looks (S5 R22) (≈ 25–35 cells, est. 8–15 V100-h). Its confirmatory 4k cells come from reserved-seed RULER-4k items in pool P that G0 did not run, and this is disclosed with the table (S5 R59; `configs/data_pools.yaml` version 1.4.1, `P_report`). The public leaderboard aggregates on the pool-P RULER-4k set are already known to us; this is stated with every P result on those cells (S5 §2.6). Comparability: all arms at the same retained fraction (LU-KV's 0.875 row removes 0.880); DuoAttention by the fraction of entries removed, its nominal head fraction stated alongside; Holm across the hypothesis hierarchy. Afterglow runs only in the query-aware regime, as a rival-repair wrapper configured as KVPress's registry entry `critical_adakv_snapkv_afterglow`; the leaderboard snapshot has no Afterglow cell, so there is no leaderboard anchor (S4 App. D). Its planted faults: at γ = 1e-3 its keep-sets must be near-identical to the unwrapped press within an overlap tolerance; at the configured γ they must differ from the unwrapped press beyond that tolerance on at least one needle sub-task, or the wrapper is treated as broken (S5 R26); tolerances unset (set by the owner in a flagged commit before the Afterglow wrapper runs, in Phase 1). A 2×2 on the QA cells: question used for scoring (yes / no) × question K/V computed before or after compression. Branch (b) "needs the question" vs (c) "missed for other reasons" is read from the 2×2's contrasts with a pre-declared margin, unset (set by the owner in a flagged commit before pool P opens). The (b)/(c) split is for QA cells only; non-QA cells report "recovered by the search" vs "not recovered by the search" (S5 R33). With Step 0 (1.3), this gives the Axis-1 reading (a) / (b) / (c) on QA cells | rival-repair table (candidate early workshop paper); Axis 1 |
| 1.3 | **Step 0** (`paper/review/S5_CHANGE_SPEC.md` §2.3b; before Axis 2, so before 1.4): on the residual cells of 1.2, an answer-aware subset keep-set search at the same budget splits the damage into "recovered by the search" (recoverable) and "not recovered by the search" (a lower bound, possibly budget-limited; never "unrecoverable"). Search settings are fixed on pool G; the search procedure is unset (set by the owner in a flagged commit before Phase 0 week 3); the share of an item's damage the search must recover for the item to count as "recovered by the search" is also unset (set by the owner in a flagged commit before Phase 0 week 3, with the search procedure; S5 R24); its positive control (§3) is a G4-residual check on pool G; if it fails, the repaired search is a new flagged commit that records the failed run, and the deciding reading uses pool-G items not used in any earlier run of that control (re-run rule, §3: at most two repairs, a lead proposal; when the reserved slices are used up, the last failure stands; S5 R49, R54). The pool on which the reported split is measured is not stated in the spec: unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; S5 R48) | Axis-1 split: (a) vs (b) / (c) on QA cells; "recovered" vs "not recovered by the search" on non-QA cells (S5 R33) |
| 1.4 | **Decisive held-out two-sided test** (G3, `G3_mediation`; `paper/review/S5_CHANGE_SPEC.md` §2.4) on the residual cells fixed on pool G: arms at matched rank k ∈ {8, 16, 32, 64, 128} — (a) head-output directions, (b) unclustered attribution-selected MLP neurons (primary), (c) certified communities only if G2 passed, (d) same-space PLS / PCA directions; nulls and ceilings as in `configs/gates.yaml`; decision at r* with Holm over bands × strata; the headline verdict is read in the primary band, the other bands being secondary (S5 R53) | Axis-2 verdict (one of the four mutually exclusive branches in §3; S5 R53) |
| 1.5 | Head-level arm Rec_h (per KV group, and per query head in the top-16 groups chosen on pool G), which feeds arm (a); G3-heads (secondary, descriptive), a gate and so run on held-out contexts of pool G only, never P (`configs/gates.yaml` version 2.4.1, `global_rules.pool` and `G3_heads_secondary.test`; S5 R38, R47). G3-concentration (secondary) runs in Phase 0 week 4 on the released dictionary (fit on half A, evaluated on half B of pool G; whether it runs after a G2 fail: §6, item 17, S5 R48); it is re-run here, on the same halves, only if later phases load a different dictionary (1.9), because a community-level claim needs it on the dictionary later phases load, checked by hash (`paper/review/S5_CHANGE_SPEC.md` §2.5); that run is the one that counts | secondary tables |
| 1.6 | Read-path analysis and the head → community map B (carried over): claims about read paths at the answer only where G3b allows them; B is built only if G2 passes (community arm) or fork B runs, and the Axis-2 head arm does not need it (S5 R29) | C1 figures |
| 1.7 | C2: entry-granular causal labels with set-level tests; method keep-set labels from the harness's teacher-forced pass (B1-TF), counterfactual masks from the replay (B3) where G1b certifies it; B3 labels only presses that keep a subset of full-prefill entries at their original positions, prefill in one pass and never compress during decoding (`paper/review/S5_CHANGE_SPEC.md` §2.1). Causal-fidelity ranking of the scoring rules of the eight baselines of `paper/review/S5_CHANGE_SPEC.md` §4 plus the appendix entries (SubKV, GraphEviction, KeyDiff); this replaces "≥ 12 published scores" (lead decision; the owner may widen it; S5 §10 R13) | C2 tables |
| 1.8 | Secondary: retrieval-vs-readout taxonomy ("R-repairable / non-R-repairable", with a size-matched random-complement null and a size-only null). R is defined one way — by threshold on DuoAttention's gates (gate = 1.0: 57 KV groups), by the continuous LU-KV curve, or on half A — and the choice, a design decision, is made on pool G (`paper/review/S5_CHANGE_SPEC.md` §2.3b, §2.6); R's primary definition: unset (set by the owner in a flagged commit before the Phase 1 residual table runs; S5 R34). Dose-response only on units that pass G2: planted sources plus source-mask and source-swap; L ∈ {128, 1k, 4k} × d ∈ {16, 1k, 4k}, Instruct vs base; the old construction (b) is exploratory only (S5 §2.4b) | secondary results |
| 1.9 | Targeted discovery, if run, on context-necessary prompts from pool E (`configs/data_pools.yaml`, `E_estimation`), Llama-3.1-8B-Instruct (200k–500k prompts; certify flagged context readers only); flagging (F) and Δ are fixed on half A of pool G (`paper/review/S5_CHANGE_SPEC.md` §2.5, §10 R8) (carried over) | context-reading dictionary |
| 1.10 | Scale the oracle set from its 300 contexts (pool G; `configs/gates.yaml`, `oracle_contexts`) to ≈1,000 contexts (≤ 8k tokens) (carried over). The pool follows the use (S5 §2.6, §10.1 R30; `configs/data_pools.yaml` version 1.4.1, `P_report`): the scale-up uses pool G (halves A/B) for gates and design, and pool P only for Phase 1 reported results (among them the decisive test, 1.4), after its freeze commit. R30 assigns pools by use only; how many of the added contexts go to each pool: unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; S5 R48) | benchmark data |
| 1.11 | Missing measurements: kept-set redundancy and coverage; cross-layer propagation; pool: unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; S5 §2.6, R48) (carried over) | two short results |

Rows marked "carried over" are steps of the earlier plan that `paper/review/S5_CHANGE_SPEC.md` neither
keeps nor withdraws. The earlier step "damage decomposition for all baselines at two budgets" is
replaced by 1.4: plain Expected Attention / SnapKV failures now serve only to validate the
instrument (it must classify LU-KV-repairable needle damage as head-sparse).

Pre-declared move (`paper/review/S5_CHANGE_SPEC.md` §2.3b, §10.1 R18, R20, §10.2 R46): if no 4k
residual exceeds the measured fp16 floor, go to 0.9375 removal (KVzip 74.37, KVzip+ 74.16;
lead-recomputed (2026-11-21, Space commit e81fc403a5;
`paper/review/checks/recompute_leaderboard_cells.py`); both cells use the model-id string
`Meta-Llama-3.1-8B-Instruct`, cross-run) or to 16k (fresh-seed RULER at 16k and LooGLE, on pool G;
LongBench only as pool-P reporting; R46; `configs/gates.yaml` version 2.4.1,
`G4_residual.pre_declared_move`). At 4k alone, "no residual above the floor" triggers the move,
not a "rivals suffice" verdict (R18; the verdict rule, with R43's requirements, is in §3). The
order of the move is declared with the trigger rules: unset (set by the owner in a flagged commit
before the G4-residual pilot runs, week 3); lead proposal, not a value: 0.9375 removal first (no
new data), then 16k / LongBench only if still empty (R20), the 16k branch reading pool-G items
(R46). Separately, the source of n for the Axis-2 test (4k QA with fresh seeds, 0.9375 removal,
or 16k fresh-seed RULER / LooGLE on pool G, with LongBench as pool-P reporting only) is set from
per-item damage on pool G and declared by the owner before pool P opens (S5 §2.4, R46;
`G3_mediation.phase1_decisive.n_source`; §6, item 17). Oracle contexts are capped at 8k in Phase
0; a 16k oracle subset is built only if the move to 16k is taken, with its cost re-estimated after
the smoke test (S5 §6, §10 R10). The value-length arm (1 / 8 / 32 tokens) runs only if the pilot
leaves a needle residual above the floor.

### Phase 2 — Main results and method (weeks 8–14)

| # | Step (not tied to a fork) | Deliverable |
|---|---|---|
| 2.1 | Main results (carried over from the earlier step 2.3): the eight baselines of `paper/review/S5_CHANGE_SPEC.md` §4, with the full-cache and random references, on Llama-3.1-8B-Instruct, on pool P once after its freeze commit: 1,300-sample sweeps and full-size cells at two budgets. Any choice of methods for full-size cells is made on pool G, never from pool-P results (S5 §2.6) | main tables |

**Fork A (C3, H3).** Withdrawn (2026-11-21): LU-KV + Expected Attention removes its motivating
needle failure — `paper/review/S2_REFEREE_REPORT.md` M14; `paper/review/S5_CHANGE_SPEC.md` §1.
Idea: estimate future attention per context-reading function when the query is unseen.
Full text in git history before this commit.

**Fork B (C4, H4) — optional, deferred; not in Phase 0.** If run, it starts with G6 (reader
ladder R0–R7 against the oracle; thresholds in `configs/gates.yaml`, `G6_mlp_path`; its
seeded-R3 null is listed in §3). The Behavior-Preserving KV re-implementation must then reproduce
≥ 4 cells of the original table within ±1.0, including its full-cache anchor, or fork B's
end-task claim is dropped; the margin over it is the re-implementation error + 1.5 points
(`success_criteria.fork_B`).
Behavior-Preserving KV enters the main table only if fork B runs; otherwise it appears in the
question-visible appendix table (`paper/review/S5_CHANGE_SPEC.md` §4).

| # | Step (fork B, if run) | Deliverable |
|---|---|---|
| 2.2 | G6: reader ladder against the oracle | G6 verdict |
| 2.3 | Behavior-Preserving KV re-implementation check (above) | question-visible bar |
| 2.4 | Fork B as a KVPress press; hyperparameters fixed on the development split | frozen configs |
| 2.5 | Main matrix on Llama, question visible, at 0.75 and 0.90 removed; ladder controls at full scale | main and control tables |

### Phase 3 — Breadth and ablations (weeks 14–18)

Breadth follows the venue rule (§3): 16k / LongBench and a second model family are what the ICLR
2028 route requires if the Phase 0 trigger fails.

| # | Step | Deliverable |
|---|---|---|
| 3.1 | The audit at 16k / LongBench (pool P: reserved-seed RULER-16k; LongBench): a confirmatory test only if 16k was declared as the source of n before pool P opened (`paper/review/S5_CHANGE_SPEC.md` §2.4; the options in `configs/gates.yaml` version 2.4.1, `G3_mediation.phase1_decisive.n_source`, are 4k QA with fresh seeds, 0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G, with LongBench as pool-P reporting only; S5 R46); otherwise descriptive only. A 16k oracle subset only if the move to 16k is taken (§4, Phase 1; S5 §10 R10). The pool on which its best rival, residual cells and n are fixed: pool G (b* selected on half A; S5 R56), which holds fresh-seed RULER at 16k (used only if the pre-declared move goes to 16k, the branch that reads it) and LooGLE (S5 §10.2 R46; `configs/data_pools.yaml` version 1.4.1, `G_gates_and_design.contents`); if the move does not go to 16k, the pool on which the 16k RULER cells are fixed: unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; S5 R48). LongBench stays in pool P, for reporting only (R46) | 16k / LongBench evidence |
| 3.2 | Second model family (Qwen3-8B, or Qwen2.5-7B-Instruct if fp16 is unsafe): six methods, full-size cells, the six chosen on pool G (S5 §2.6); targeted discovery, if run (pool E); reduced replication of the audit (carried over from the earlier step 3.1) | cross-model evidence |
| 3.3 | Optional: Qwen2.5-14B-Instruct on two cards, three methods, RULER-4k (carried over) | scale check |
| 3.4 | Ablations (`EXPERIMENTAL_PLAN.md` §8.5) (carried over) | ablation tables |
| 3.5 | Efficiency: peak memory (comparable), and prefill / selection / decode latency relative to SnapKV and full cache (V100, no FlashAttention) (carried over) | efficiency table |
| 3.6 | SCBench, multi-query SQuAD, LongBench-v2, IFEval, NeedleBench (carried over). The reported runs of SCBench, multi-query SQuAD (KVzip protocol) and IFEval belong to pool P, after its freeze commit (S5 R30; `configs/data_pools.yaml` version 1.4.1); LongBench-v2 and NeedleBench are not named in `configs/data_pools.yaml` version 1.4.1 (pool P lists "all of LongBench"), so their pool: unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; S5 R48) | extra tables |
| 3.7 | G7 and G8 (moved out of Phase 0; thresholds unchanged); G7's named null: unset (set by the owner in a flagged commit before G7 runs); G8's named null: time-shuffled activity; a decode-time extension only if G8 passes | optional section |
| 3.8 | Appendix: SubKV and GraphEviction (v1 project code), ported to KVPress presses with real eviction and run once in the new harness, and KeyDiff (`paper/review/S5_CHANGE_SPEC.md` §4, §10 R7); Behavior-Preserving KV in the question-visible appendix table if fork B does not run, after the re-implementation is validated (carried over from the earlier step 0.5). The appendix check (S5 R28; `configs/gates.yaml` version 2.4.1, `success_criteria.behavior_preserving_appendix_check`) is the pre-edit `EXPERIMENTAL_PLAN.md` §5 rule: at least two cells of the original table within 2 points; a failure is reported, not hidden. If fork B runs, the S2 M32 rule applies instead (≥ 4 cells within ±1.0, including the full-cache anchor; Phase 2). Reporting rule (pre-edit `EXPERIMENTAL_PLAN.md` §5): a baseline that cannot be reproduced within 2 points is reported, not hidden; a re-implementation that fails validation is reported as such | appendix tables |

### Phase 4 — Writing (weeks 18–22)

| # | Step | Deliverable |
|---|---|---|
| 4.1 | Repeat the novelty searches (`paper/review/S1_LITERATURE_REPORT.md` §6); read the blocked full texts (Afterglow w2RJU9nP89; t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) before the novelty claims are finalised (§6); update related work | current audit |
| 4.2 | Draft; internal review (in-project, not peer review) against `NOVELTY_AUDIT.md` §5 objections | draft |
| 4.3 | Release plan: code, oracle data, dictionaries | artefacts |
| 4.4 | Submit under the venue rule (§3): NeurIPS 2027 main track (deadline estimated early May 2027, not announced) only if the Phase 0 trigger held; otherwise TMLR, or ICLR 2028 (late September 2027, estimated) with 16k / LongBench and a second model family | submission |

Optional earlier output (owner decision, §6): an ICML 2027 workshop paper from the rival-repair
table plus the coverage measurement (ICML 2027 workshops: not announced; in 2026 the suggested
date was 24 Apr, and the mech-interp workshop used 8 May and was non-archival; estimates,
`PUBLICATION_STRATEGY.md` §1–§2), given the Goodfire race.

---

## 5. Resources

- **Compute:** 3–4 × NVIDIA V100 32 GB (stated by the project owner). fp16 only, no
  FlashAttention; 8B models on one card, 14B on two, 70B not possible; contexts up to 16k
  (32k if the smoke test allows). Planned use (Stage 3, `paper/review/S3_FEASIBILITY_REPORT.md` §4,
  an in-project AI reading, not peer review; all estimates, made by Stage 3 before the Stage 4
  changes and not re-derived, `paper/review/S5_CHANGE_SPEC.md` §6, §10 R14; one Stage 4 proposer
  estimated ≈ 60–125 V100-hours for all five proposals together): Phase 0 ≈ 90–240 V100-hours
  (≈ 7–19% of the 1,260 V100-hours available in weeks 1–5 on 3 cards at 50% utilisation: 90–240
  of 1,260, lead arithmetic on S3's capacity, `paper/review/raw/S3_verification_final.md`;
  `paper/review/S5_CHANGE_SPEC.md` §10.2 R50); whole programme ≈ 1,750–4,070, or ≈ 1,535–3,640 with
  the RULER-16k cut (full-size RULER-16k only for the top ≈ 3 methods); optional 14B on two
  cards + 100–200. Available: ≈ 4,500 V100-hours on 3 dedicated cards at 50% utilisation over
  18 weeks, ≈ 2,300 if the cards are about half available. The
  programme fits dedicated cards; on shared cards it fits only near the low end, and the priority
  list in `EXPERIMENTAL_PLAN.md` §2 applies. In Phase 0 the calendar, not GPU-hours, binds. No
  training. Every V100 throughput, memory and V100-hour figure stays an estimate until the smoke
  test measures it (`EXPERIMENTAL_PLAN.md` §0, §9); the smoke test also checks that grouped-query
  prefill does not fall back silently to SDPA's math kernel (`paper/review/S3_FEASIBILITY_REPORT.md`
  §1). It also asserts the pre-declared prefill bounds (≤ 18 / 22 / 27 GB at 4k / 16k / 32k): a
  breach fails the smoke test, and measurements replace only the planning estimates in the compute
  plan, not these bounds (`paper/review/S5_CHANGE_SPEC.md` §6, §10.1 R32).
- **Census** (the co-attribution graph build for community discovery): CPU-only on a ≥ 128 GB
  Linux host, 0 V100-hours (the earlier "5–20 V100-h" was a category error). Estimates: ≈ 70–100 GB
  host RAM with 10 workers; ≈ 135–1,620 CPU core-hours over ≥ 3 runs; Linux `fork` required. The
  host is not yet confirmed (§6).
- **Storage:** < 200 GB including model weights.
- **Software:** KVPress (NVIDIA), Goodfire `neuron-communities` (MIT), `leidenalg`, Hugging Face
  Transformers.
- **Access needed:** gated Llama-3.1 weights on Hugging Face; SSH access to the GPU server
  (pending); the ≥ 128 GB Linux host; a person with a browser for the OpenReview papers that block
  automated access (§6).
- **People:** at least one author who qualifies as a reviewer at the target venue (reciprocal
  reviewing rules; `PUBLICATION_STRATEGY.md` §3).

---

## 6. Decisions needed from the project owner

Items 1–6 date from 2026-11-20. Items 7–18 come from the Stage 1–5 review
(`paper/review/S5_CHANGE_SPEC.md` §8; an in-project AI reading, not peer review). Item 19 lists choices
that the Stage 5 editors flagged in the other plan documents; they were not in the spec or the
configs when flagged (parts were resolved later, item 19). Items not marked superseded stay open
until the owner's answer is recorded here.

1. **Model order.** Start on Llama-3.1-8B-Instruct rather than Qwen2.5-7B
   (`RECOMMENDED_DIRECTION.md` §5). This departs from the original brief.
   *Status (2026-11-21): open; the reframed claim (item 10) also assumes Llama-3.1-8B-Instruct.*
2. **Old manuscript.** Withdraw its empirical claims now (mark the old results as a retention
   proxy in `README.md` and the results file, and do not circulate the old PDF), or keep it
   private until the new harness reproduces or replaces them.
3. **Venue.** NeurIPS 2027 as primary, with the analysis-paper fallback accepted in advance.
   *Status (2026-11-21): superseded by the conditional venue rule (§3), pending owner
   confirmation (item 10).*
4. **Gate thresholds.** Confirm or change the proposed thresholds before any gated result is seen.
   *Status (2026-11-21): superseded by `configs/gates.yaml` version 2.4.1 (draft, flagged), pending
   owner confirmation (items 7 and 17).*
5. **Are the 3–4 V100s dedicated to this project?** The old scripts pin `cuda:4` and `cuda:5`,
   which suggests a shared machine. At half availability the plan fits only at the low end of its
   estimates, and the priority list in `EXPERIMENTAL_PLAN.md` §2 starts cutting.
   *Status (2026-11-20): open. The owner will provide SSH access to the GPU server later; card
   availability will be checked there (`nvidia-smi`) as part of the week-1 smoke test (§4).*
6. **Venue given the hardware.** Two 7–8B model families and contexts ≤ 16k fall below the usual
   main-track depth for a *method* claim (3–5 models, often 70B, 32k–128k). Options: (a) keep
   NeurIPS 2027, lead with the analysis, accept the scale objection; (b) target ICLR 2028 (late
   September 2027, estimated) and seek larger-GPU time for the scale experiments only; (c) aim the
   analysis at TMLR or the EMNLP interpretability track. My recommendation is (a), deciding
   between (a) and (b) at the Phase 0 decision meeting once real costs are known.
   *Status (2026-11-20): **accepted** by the owner — NeurIPS 2027, analysis-led; revisit (b) at the
   Phase 0 decision meeting.*
   *Status (2026-11-21): superseded by the conditional venue rule (§3), pending owner
   confirmation (item 10).*
7. **Sign off the flagged gate changes** (`configs/gates.yaml` version 2.4.1, which supersedes
   versions 2.3, 2.2, 2.1 and 2; `paper/review/S5_CHANGE_SPEC.md` §3.2, §10.1, §10.2, §10.3) before any
   gated run.
   *Status: open.*
8. **Confirm a ≥ 128 GB Linux host for the census** (CPU-only; §5). *Status: open.*
9. **Fetch the four blocked OpenReview papers.** A person with a browser fetches t8K5QVa4lU,
   IhsolEaSIb, eAMLpW74rV and mzHYHjcJev before the novelty claims are finalised. *Status: open.*
10. **Confirm the council's reframed central claim and the conditional venue rule** (§3).
    *Status: open.*
11. **Confirm KVzip+ replacing KeyDiff in the eight baselines** (`paper/review/S5_CHANGE_SPEC.md` §4;
    flagged). The council recommends it (KVzip+ `cwe` 93.94 vs KVzip 84.34 at 0.875, cross-run;
    lead-recomputed (2026-11-21, Space commit e81fc403a5;
    `paper/review/checks/recompute_leaderboard_cells.py`), read from the run's printed sub-task output,
    and also verified by the council judge; §2); KeyDiff moves to the appendix. *Status: open.*
12. **Approve the Phase 0 displacement list** (§4, Phase 0: the schedule and what moved out of
    it). *Status: open.*
13. **Fetch Afterglow's full text** (OpenReview w2RJU9nP89). *Status: open.*
14. **Ask the LU-KV authors** which model (base or Instruct) and which data built the shipped
    curves. Any "rivals suffice" verdict is worded conditionally until then. *Status: open.*
15. **Publish the rival-repair table early as a workshop paper?** The Goodfire team has named
    attention mediation as its next step (§2), so this is a race. *Status: open.*
16. **GPU access** (SSH pending) for the smoke test, the per-item fp16 noise floor and V100
    reproduction of the anchor cells (see item 5). *Status: open.*
17. **Fix the unset quantities** (`paper/review/S5_CHANGE_SPEC.md` §3.2, §10.1, §10.2, §10.3;
    `configs/gates.yaml` version 2.4.1). *Status: open.* As they stand:
    - G1b anchor tolerance (`G1b_oracle_equals_harness.anchor.tolerance`; for example a per-row KL
      bound plus argmax agreement): unset (set by the owner in a flagged commit before the smoke
      test) (R45).
    - G2 coverage floor and the primary coverage statistic (overall, by Goodfire class, or as a
      share of damaged items; named with the floor, S5 R25): each unset (set by the owner in a
      flagged commit before any G2 result). Also the G2 null-failure criterion (when a null counts as failing; `G2_coverage.null_failure_criterion`; erratum E4): unset (set by the owner in a flagged commit before any G2 result). The branches (pass → certified communities enter as a
      secondary arm; fail → drop community, keep neurons) are drafted in `configs/gates.yaml` and
      are signed in the same commit (R50). The void rule is already in `configs/gates.yaml`
      version 2.4.1 (added in v2.2; a failed screen is a finding only if the positive control,
      community 180900, passes and the nulls fail; otherwise the screen is void, R25). G2 passes
      only if coverage clears the floor AND the positive control passes AND both nulls fail
      (`G2_coverage.pass_requires`, added in v2.4; R55).
    - Axis-2 power rule (target power, α, effect size; `G3_mediation.phase0_pilot.power_rule`) and
      item margin over the fp16 floor (the per-item ΔNLL margin that decides which items count
      toward n; `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`): trigger rules, each
      unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3) (R40,
      which supersedes R21's "before the G3 pilot runs" for the power rule). Unsigned council
      proposal, not a value: item margin = 3 × the floor at the m-row tail shape. The form of the
      item margin relative to the floor is fixed earlier, with the floor's definition (below; R51).
    - Axis-2 δ, the recovery floor, the r*-selection rule and the band-placement rule, and the
      primary band in which the headline verdict is read, declared with the band-placement rule
      (`G3_mediation.phase1_decisive.decision.primary_band`; the other bands are secondary; R53):
      each unset (set by the owner in a flagged commit before the G3 pilot runs, week 4; explicit
      pilot values allowed; a value changed later is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5)) (R41, R53). r* and the bands follow from these rules on pool G. Unsigned council
      proposal, not a value: r* = 32.
    - n_max: the value computed under the trigger rules (the power rule and the item margin above;
      the Axis-2 item set and the rule for cells whose best rival B3 cannot label, below, R52)
      from the pilots; the same quantity as the venue trigger's "reachable n" (R21): unset (set by
      the owner in a flagged commit before the decision meeting, week 5); pool P's n_max is that
      signed value (R40).
    - The decisive test's null-failure criterion (`G3_mediation.phase1_decisive.decision.null_failure_criterion`; erratum E4): unset (set by the owner in a flagged commit before pool P opens).
    - Axis-2 strata and the source of n (4k QA with fresh seeds, 0.9375 removal, or 16k fresh-seed
      RULER / LooGLE on pool G, with LongBench as pool-P reporting only; R46): each unset (set by
      the owner in a flagged commit before pool P opens).
    - Axis-1 (b)/(c) margin (the QA 2×2's contrasts, step 1.2; QA cells only, R33): unset (set by
      the owner in a flagged commit before pool P opens).
    - Residual endpoint and noise floor (`G4_residual.venue_trigger.residual_endpoint_and_floor`):
      the residual's endpoint and unit (per-sub-task task-score points or per-item answer-token
      ΔNLL), the noise floor's definition and measurement procedure, and the form of the per-item
      margin relative to the floor: each unset (set by the owner in a flagged commit before the
      floor is measured in week 2, that is, in the week-1 gates commit) (R51, which supersedes
      R44's week-3 event for these).
    - Venue-trigger rules (R19): the margin above the noise floor; how "reachable n" is computed
      from the power pilot (under the power rule and the item margin above, R40); the Axis-2 item
      set (`axis2_item_set`: which items count toward n) and the rule for cells whose best rival B3
      cannot label (`unlabellable_best_rival_cells`), the options for both in item 19 (R52;
      reachable n is computed under them); whether a residual seen only after the pre-declared
      move counts for item (i) (`post_move_residual_counts`, R42); what counts as
      a "testable neuron arm"; what counts as a task family (lead proposal: RULER's own task
      categories — from memory, to be checked against the RULER paper); how cells are aggregated
      for item (ii); and, declared with them, the order of the pre-declared move (lead proposal,
      not a value: 0.9375 removal first, then 16k / LongBench only if still empty, the 16k branch
      reading pool-G items; R20, R46): each unset (set by the owner in a flagged commit before the
      G4-residual pilot runs, week 3). The pilots supply the values, and reachable n (= n_max) is
      signed before the decision meeting (above; R40); the decision meeting (week 5) only applies
      the rules. R19 moved this event forward from the decision meeting, which fell after the
      pilots whose results the trigger reads. The "rivals suffice" criterion is stated in §3 (R18,
      amended by R43).
    - Best-rival selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie
      rule): unset (set by the owner in a flagged commit before the G4-residual pilot runs,
      week 3) (R23). It selects b* on half A of pool G; the trigger residual and any "rivals
      suffice" interval are read on half B, outside the reserved slices, and the confirmatory
      residual is the pool-P table (R56).
    - Step 0 search procedure and the share of an item's damage the search must recover: each
      unset (set by the owner in a flagged commit before Phase 0 week 3) (R24).
    - G1 margin by which the first-order map must beat attention × ‖W_O v‖ in the top 1% of
      entries by exact damage: unset (set by the owner in a flagged commit before G1 runs).
    - G3-concentration (secondary): what a failed positive control (the in-context-copy
      community) means, and whether G3-concentration runs after a G2 fail: each unset (set by the
      owner in a flagged commit before G3-concentration runs, Phase 0 week 4) (R48).
    - Afterglow overlap tolerances (the γ = 1e-3 planted fault and the no-op fault at the
      configured γ, step 1.2; R26): unset (set by the owner in a flagged commit before the
      Afterglow wrapper runs, in Phase 1).
    - Primary definition of the retrieval-head set R (secondary taxonomy, step 1.8): unset (set by
      the owner in a flagged commit before the Phase 1 residual table runs) (R34).
    - G7 named null (`G7_writer_side.named_null`; R37): unset (set by the owner in a flagged
      commit before G7 runs).
    - Open choices in this plan that have no event of their own take the default event
      (`global_rules.default_event`, R48): the pool on which Step 0's reported split is measured
      (step 1.3); how many of the oracle set's added contexts go to each pool (step 1.10); the
      pool of the missing measurements (step 1.11); the pool on which the 16k / LongBench audit's
      16k RULER cells are fixed if the pre-declared move does not go to 16k (step 3.1); the pool
      of LongBench-v2 and NeedleBench (step 3.6): each unset (set by the owner
      in a flagged commit before the run it governs, and before pool P opens if it affects pool
      P). Item 19 lists the editors' open choices that take the same default.
18. **Confirm the lead resolutions of `paper/review/S5_CHANGE_SPEC.md` §10, §10.1, §10.2 and §10.3**
    (R1–R17: DuoAttention variants and reporting unit, GraphEviction in the appendix, the C2 score
    set, F on pool G; R18–R38: the "rivals suffice" criterion, trigger rules fixed before the pilots,
    the order of the move, the power rule, pool P analysed once, the best-rival selection rule,
    the Step 0 recoverable share, the G2 void rule, the Afterglow no-op fault, the pool rule's
    exceptions, the Behavior-Preserving appendix check, the condition for map B, the pools for
    multi-query SQuAD / IFEval and the oracle scale-up, the discovery compute, the prefill bounds,
    the QA-only (b)/(c) split, the definition of R, the blocked-source list, the anchor-cell
    provenance; R39–R50: no data added on pool P when the decisive test is inconclusive, the power
    rule and the per-item ΔNLL margin as trigger rules with reachable n signed before the decision
    meeting, δ, the recovery floor and the r* and band rules fixed before the G3 pilot, the
    post-move residual rule, reachable n and the 95% CI upper bound in the "rivals suffice"
    criterion, the residual's endpoint and noise floor, the G1b anchor tolerance, pool G's context
    lengths, the pool rule for every phase, the default event for open choices, the re-run rule on
    a reserved slice of half B, and the nits; R51–R61, the last round: the floor's definition and
    measurement procedure, the residual's endpoint and unit and the form of the item margin fixed
    in the week-1 gates commit, before the floor is measured; the Axis-2 item set and the rule for
    cells whose best rival B3 cannot label as trigger rules; mutually exclusive Axis-2 verdicts,
    the headline verdict read in a primary band; the re-run rule on items not used in any earlier
    run of that control, with two reserved slices and at most two repairs per control (lead
    proposal); the void rule and G2's pass requirement; b* selected on half A, the trigger
    residual read on half B; at most two looks on pool G, Bonferroni over looks (lead proposal),
    and one look for the venue-trigger items; confirmatory 4k residual cells on reserved-seed
    RULER-4k items G0 did not run; a trigger that cannot be evaluated has not held; and the
    citation, checker and config-comment fixes, R58 and R61). *Status: open.*
19. **Choices flagged by the Stage 5 editors in the other plan documents** (not in
    `paper/review/S5_CHANGE_SPEC.md` or the configs when they were flagged; each an in-project AI
    reading, not peer review; for the lead first, then the owner). Each is given with the event
    its source states or, where none is stated, the default event of `paper/review/S5_CHANGE_SPEC.md`
    §10.2 R48. Parts marked *resolved* were settled by the lead in `paper/review/S5_CHANGE_SPEC.md`
    §10.1, §10.2 or §10.3 (owner sign-off pending, item 18). *Status: open.*
    - Smoke test: the rate of top-5 agreement of fp16 attribution gradients with fp32: unset (set
      by the owner in a flagged commit before the smoke test) (`EXPERIMENTAL_PLAN.md` §0,
      assertion 5; the same event in S5 R50). Prefill bounds: *resolved* (R32): the smoke test
      asserts the pre-declared bounds, a breach fails it, and measurements replace only the
      planning estimates (§5).
    - Pools for multi-query SQuAD and IFEval: *resolved* (R30): their reported runs belong to
      pool P, which `configs/data_pools.yaml` version 1.4.1 names (added in v1.2; step 3.6).
    - G2 coverage screen: which half of pool G holds the Instruct recalibration slice and the
      donor-rule fitting, and which holds the coverage items; what counts as a pass of the
      positive control (community 180900): each unset (set by the owner in a flagged commit
      before any G2 result) (`GOODFIRE_ANALYSIS.md` §4.5; the positive-control question also in
      `RESEARCH_HYPOTHESES.md` H1). *Resolved* (R25): the primary coverage statistic is named
      with the floor (item 17), and if the positive control fails or a null passes, the screen is
      void (§3). Whether G3-concentration (secondary) still runs after a G2 fail
      (`GOODFIRE_ANALYSIS.md` §4.5): *resolved* (R48): unset (set by the owner in a flagged commit
      before G3-concentration runs, Phase 0 week 4; item 17).
    - Step 0: the search may not be seeded with, or select among, the LU-KV + EA keep-set, so that
      its positive control can fail; fixed in the same flagged commit as the search procedure,
      before Phase 0 week 3 (`ARCHITECTURE.md` B2).
    - Venue trigger: whether a residual found only after the pre-declared move can satisfy item
      (i) (`PUBLICATION_STRATEGY.md` §1; `RESEARCH_HYPOTHESES.md` H0 and "What would falsify the
      programme"): *resolved* (R42): a trigger rule (`post_move_residual_counts`), unset (set by
      the owner in a flagged commit before the G4-residual pilot runs, week 3; item 17).
      `PUBLICATION_STRATEGY.md` §1 also reads a trigger that cannot be evaluated at the meeting as
      not held: *resolved* (R60): recorded now, a trigger that cannot be evaluated has not held
      (`G4_residual.venue_trigger.evaluability`; §3). *Resolved* (R18–R20, R24): what counts as a
      task family and how item (ii) aggregates over cells are trigger
      rules, and the order of the move is declared with them, all before the G4-residual pilot
      runs (week 3); how much recovery counts as "recoverable" in item (ii) is set with the Step 0
      search procedure, before Phase 0 week 3 (item 17). The criterion for a "rivals suffice"
      verdict (`NOVELTY_AUDIT.md` §7) is stated in §3 (R18, amended by R43).
    - G3 pilot: whether the in-context-copy planted case zeroes only the community's in-band
      neurons or is exempt from the band limit (layers ≤ 25; the community spans L23–L27): unset
      (set by the owner in a flagged commit before the G3 pilot runs) (`ARCHITECTURE.md` B5).
    - Phase 1 decisive test: whether a cell whose best rival B3 may not label is reported as not
      analysable by Axis 2 or analysed with the best B3-labellable rival; whether the decision
      uses every residual item above the ΔNLL margin or only the items the Step 0 search recovers
      (`ARCHITECTURE.md` B5; the item set also in `RESEARCH_HYPOTHESES.md` H1): *resolved* (R52):
      both decide reachable n, so both are trigger rules (`unlabellable_best_rival_cells`,
      `axis2_item_set`), each unset (set by the owner in a flagged commit before the G4-residual
      pilot runs, week 3; item 17), and reachable n is computed under them.
    - G3-concentration (secondary): what a failed positive control (the in-context-copy
      community) means (`RESEARCH_HYPOTHESES.md` H1): *resolved* (R48): unset (set by the owner in
      a flagged commit before G3-concentration runs, Phase 0 week 4; item 17; §3).
    - Head → community map B: *resolved* (R29): B is built only if G2 passes (community arm) or
      fork B runs; the Axis-2 head arm does not need it (step 1.6).
    - Behavior-Preserving appendix table: *resolved* (R28): at least two cells of the original
      table within 2 points, a failure reported, not hidden (the pre-edit `EXPERIMENTAL_PLAN.md`
      §5 rule; `configs/gates.yaml` version 2.4.1,
      `success_criteria.behavior_preserving_appendix_check`); if fork B runs, the S2 M32 rule
      (step 3.8).
    - Baselines: a comparison with CommunityKV (dropped from the main tables, not on the appendix
      list) needs an owner decision (`RESEARCH_HYPOTHESES.md` H10); AvoKV-E and the method of
      arXiv:2611.07605 are not assigned by the spec, a lead decision (`KV_CACHE_SOTA.md` §8): each
      unset (set by the owner in a flagged commit before the run it governs, and before pool P
      opens if it affects pool P; R48).

---

## 7. What is incomplete or unverified in this investigation

**Not verified by me (agent-reported only)**
- The Neuron Atlas / "Neurons as an Interpretable Basis" content (Qwen3.6-35B-A3B), and
  Goodfire's *Neural Networks Are Already Clean* essay (both read in full by Stage 1 agents;
  `paper/review/S1_citation_check.md` lists the passages the lead read directly).
- Most numeric tables in `KV_CACHE_SOTA.md` beyond the cells marked as recomputed or verified.
- Most venue details other than the ICML 2027 and ACL 2027 dates. The NeurIPS 2027 dates and
  acceptance rate are not verified; the main-track odds in §3 are judgement, not data.
- Method details of roughly 60 papers read by agents in full text.
- Whether PyTorch ≥ 2.14 wheels still support sm_70 (V100). An agent reports that 2.14 lifts the
  memory-efficient kernel's restriction on unequal head counts; the PyTorch build script returned
  404, so sm_70 support is unverified (`paper/review/S3_FEASIBILITY_REPORT.md` §1).

**Abstract-only evidence used in arguments**
- SWIFT; "How Active Readout Paths Shape KV-Cache Sensitivity"; "Binding Breaks First";
  KVDiagnosis; "The risk of KV cache compression" (theorem statements were read by an agent, not
  by me); Random Attention's controlled experiments; KVgrad's paper text (code read instead).
- Afterglow (OpenReview w2RJU9nP89): the span-by-head account of query-aware needle failures in §2.

**Could not be accessed**
- Blocked sources (one list for every plan document, `paper/review/S5_CHANGE_SPEC.md` §10.1 R35):
  OpenReview note endpoints (403) for t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev and
  Afterglow w2RJU9nP89 (full texts unread); Google Scholar (403); DBLP (bot check); Semantic
  Scholar (429 on most calls); one arXiv export-API batch (`paper/review/S1_LITERATURE_REPORT.md` §6,
  which records these as not evidence of absence; `paper/review/S4_COUNCIL_REPORT.md` App. D;
  `NOVELTY_AUDIT.md` §8). A person with a browser must fetch the five full texts before the
  novelty claims are finalised (§6, items 9 and 13).
- ICLR 2027 submissions were searched by API title and abstract only. One Stage 1 checker reports
  reading the anchor paper's forum (eU753ZhN5y), including a signed author response; another
  found it blocked; the lead has not re-read it (`paper/review/raw/S1_gapfill_full.json`;
  `paper/review/S5_CHANGE_SPEC.md` §10 R17).
- In the first investigation (2026-11-20), Semantic Scholar forward citations were also
  unavailable for part of the search.

**Open after the Stage 1–5 review** (2026-11-21; an in-project AI reading, not peer review)
- *LU-KV curve provenance.* Which model (base or Instruct) and which data built the shipped
  curves is open. The repository's default calibration file is one Chinese novel (5,257
  characters, 30 questions). Any "rivals suffice" verdict is worded conditionally until the
  authors answer (§6, item 14).
- *Step 0 search procedure.* Unspecified:
  unset (set by the owner in a flagged commit before Phase 0 week 3). The share of an item's
  damage the search must recover is also unset (set by the owner in a flagged commit before
  Phase 0 week 3, with the search procedure; `paper/review/S5_CHANGE_SPEC.md` §10.1 R24). Its positive
  control is fixed: on the same pool-G items the search must recover at
  least as much as LU-KV + EA's keep-set at the same budget.
- Whether any anchor cell reproduces on V100 in fp16 with SDPA, and the per-item fp16 noise floor.
- Coverage of the released communities at gold-answer positions on the Instruct model (the G2
  coverage screen measures it).
- Whether Afterglow's full text already contains a value-length or question-hidden analysis.
- The best rival and the residual at 0.9375 removal (the LU-KV curve has the rows; the
  leaderboard has no LU-KV cell there).

**Not covered**
- About half of the 2025–26 eviction papers on arXiv.
- Architecture-venue work on KV-cache hardware.
- Figure-only results (most of KVzip's curves, Fast KVzip, the L2-norm paper).
- LongBench truncation lengths, which most papers do not state.
- Whether a full community dictionary (beyond 1,941) can be downloaded.
- How hub neurons are computed for a new model in the released code.

**Claims corrected late that still rest on thin evidence**
- *Novelty of C1.* Stage 1 searched the interpretability literature as well as KV-cache work
  (an in-project AI reading, not peer review; `paper/review/S1_LITERATURE_REPORT.md` §1, §6). Linking
  neurons across positions through specific heads is shown qualitatively outside KV work
  (Goodfire's essay; Neo et al., arXiv:2402.15055), so C1a (a minor-to-moderate extension, per
  Stage 1) and C1b_i are cited, not claimed (`paper/review/S5_CHANGE_SPEC.md` §1). Searches of arXiv,
  OpenReview (search API), ACL Anthology, Semantic Scholar/OpenAlex and transformer-circuits
  found no earlier decomposition of KV-eviction damage over causally validated neuron groups;
  four close OpenReview submissions could not be opened (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV,
  mzHYHjcJev); Afterglow's full text (w2RJU9nP89) could not be opened either. Confidence is
  moderate; those four closest papers and Afterglow are abstract-only. Separately, three sweeps
  (attribution machinery, binding / retrieval, alternative indexes) stopped early, and
  interpretability-side ICLR 2027 submissions that never mention caches were not listed
  systematically.
- *Motivation for fork A.* Resolved by withdrawal (2026-11-21). LU-KV's offline head budgets
  remove the needle failure that motivated fork A (`niah_single_3` 11.4 → 100.0 at 75% removed,
  0.0 → 92.6 at 87.5%; lead-recomputed (2026-11-21, Space commit e81fc403a5;
  `paper/review/checks/recompute_leaderboard_cells.py`), sub-task values read from the run's printed
  output), and Afterglow (abstract only) gives a span-by-head account of the query-aware needle
  failures. The decode-step-read explanation is untested; the gate written for it was retired
  with fork A (rename note in §4).
- *Regime of Behavior-Preserving KV.* Question-visible is inferred from its use of prompt-end
  scoring positions, not stated. Its budget accounting differs from the leaderboard's and its
  KVzip numbers are far lower, so its table is not comparable with other sources.
- *Discovery compute.* The source paper reports no cost. On V100s only a targeted variant is
  planned, and only if it is run (step 1.9): ≈ 35–150 V100-hours per model if screening is
  batched and the harvest is prefix-shared (Stage 3 re-estimate,
  `paper/review/raw/S3_verification_final.md` §5.3), else ≈ 45–180 (the sum of the GPU rows of
  `EXPERIMENTAL_PLAN.md` §9.4 — finding context-necessary positions, attribution harvest, causal
  tests — unchanged from the pre-edit plan), plus the CPU-only graph build (§5)
  (`paper/review/S5_CHANGE_SPEC.md` §10.1 R31). All are costed from the code layout, not measured. The
  earlier ≈ 50–200 is retired: it priced the CPU-only graph build in V100-hours (R31; §5).
- *Hardware.* Every compute, memory and context-length figure assumes V100 behaviour that has not
  been measured; the week-1 smoke test (§4) replaces these planning estimates with measurements,
  while the pre-declared prefill bounds stay fixed and are asserted (`paper/review/S5_CHANGE_SPEC.md`
  §10.1 R32; §5). Whether fp16 is safe for the chosen models, and whether the leaderboard can be
  reproduced in fp16, is unknown.
- *Repository audit coverage.* The demo app, most planning notes, the tests' source and several
  scripts were not read (`REPOSITORY_AUDIT.md` §12).

**Unresolved conflicts between sources**
- SnapKV on Llama-3.1-8B RULER-4k: Expected Attention's Table 1 versus the leaderboard files.
- KVzip on Qwen3-8B LongBench at 75% removed: 49.8 versus 38.00 in two papers.
- Behavior-Preserving KV's RULER-16K full-cache score (79.5) versus ≈93 elsewhere.

**Estimates, not measurements**
- Every compute, storage and overhead figure. In particular, every V100 throughput, memory and
  V100-hour figure, including the Stage 3 estimates and the Stage 4 seats' cost estimates, is
  unmeasured: no GPU was available to the reviewers.
- Every unannounced deadline.
- Novelty confidence percentages; the novelty score 4/10 and the main-track odds ≈ 10–20% are
  judgements of the Stage 4 council judge, not data.

**Not done because the plan forbids it at this stage**
- No code for the proposed method was written.
- No experiment was run. No claim in these documents that interpretability improves eviction is
  supported by our own data.

---

## 8. One-paragraph summary

The repository holds a prototype and a manuscript whose results are a retention proxy, not model
accuracy; its structural idea now has concurrent neighbours. A five-stage adversarial review
(2026-11-21; an in-project AI reading, not peer review) found the head-level account of eviction
failures strong: LU-KV's offline head budgets remove the needle failure that motivated fork A, so
fork A is withdrawn; Afterglow (abstract only) gives a span-by-head account of query-aware needle
failures; and *Lost in a Few Heads* and *Beyond Attention Entropy* localise or predict damage at
head level. The project is now a two-axis audit of question-hidden KV-eviction damage on
Llama-3.1-8B-Instruct. Axis 1 asks whether the damage left after the strongest training-free
repairs is not recovered by an answer-aware subset search (a lower bound on recoverability),
recoverable only by a selection that knows the question, or recoverable and missed for other
reasons. Axis 2 asks whether the recoverable remainder is mediated by head-output directions, by
MLP neurons beyond heads and beyond a same-space subspace at matched rank, or by none. A
pre-registered two-sided test with planted organisms and nulls decides, every branch is
reportable, and the stated prior is that rival accounts suffice at 4k. NeurIPS 2027 is the target
only if the Phase 0 trigger holds — its rules (the noise-floor margin, how "reachable n" is
computed, including the power rule, the per-item ΔNLL margin, the Axis-2 item set and the rule for
cells whose best rival B3 cannot label, whether a residual seen only after the pre-declared move
counts, what counts as a "testable neuron arm" and as a task family, and how item (ii) aggregates
cells; §3) are each unset (set by the owner in a flagged commit before the G4-residual pilot runs,
week 3), and the residual's endpoint and unit, the floor's definition and measurement procedure
and the form of the item margin are each unset (set by the owner in a flagged commit before the
floor is measured, week 2: the week-1 gates commit); the pilots supply the values, reachable n is
unset (set by the owner in a flagged commit before the decision meeting, week 5), and the meeting
only applies the rules — otherwise TMLR, ICLR 2028 with 16k / LongBench and a second model family,
and an ICML 2027 workshop paper from the rival-repair table plus the coverage measurement. Novelty
is 4/10 and the main-track odds ≈ 10–20% (judgements, not data).
