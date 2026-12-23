**This is an in-project AI reading of a research PLAN, written in the role of a hostile referee. It is not peer review, no experiment has been run, and nothing here was checked against the web.**

# S2 — Referee A (ML methods / evaluation / systems)

Date: 2026-11-20. Scope read in full: `MASTER_RESEARCH_PLAN.md`, `RECOMMENDED_DIRECTION.md`,
`EXPERIMENTAL_PLAN.md`, `ARCHITECTURE.md`, `RESEARCH_HYPOTHESES.md`, `NOVELTY_AUDIT.md`,
`KV_CACHE_SOTA.md` §2–§9. Read in part: `GOODFIRE_ANALYSIS.md` §1, §2, §4.3. Not read:
`REPOSITORY_AUDIT.md`, `PUBLICATION_STRATEGY.md`, most of `NOTES.md`.

Evidence labels used below: **[doc]** = stated in the cited file; **[calc]** = my arithmetic on
numbers in the cited file; **[inference]** = my reasoning from the documents; **[memory,
unverified]** = recalled, not checked. Every leaderboard number I use is the project's own
transcription; the LU-KV row carries no ✓ in `KV_CACHE_SOTA.md` §3, so it is agent-reported and
unverified by the project owner's own standard (`MASTER_RESEARCH_PLAN.md` §7).

Abbreviations: MRP = `MASTER_RESEARCH_PLAN.md`; RD = `RECOMMENDED_DIRECTION.md`; EP =
`EXPERIMENTAL_PLAN.md`; ARCH = `ARCHITECTURE.md`; RH = `RESEARCH_HYPOTHESES.md`; NA =
`NOVELTY_AUDIT.md`; SOTA = `KV_CACHE_SOTA.md`; GA = `GOODFIRE_ANALYSIS.md`.

---

## 1. How it reads

The plan is unusually candid about what is not known and it pre-commits to controls, but the
gates that are supposed to protect it are mostly point thresholds with no sample size, no
interval rule, no null and several escape hatches, and they are evaluated on subsets of the same
benchmarks the paper will report. The lead contribution (C1) measures a single direct read at the
predicting position with units that are only defined at the predicting position, while the
evaluation regime it wants to explain (question hidden, question appended after pruning) routes
damage through tokens that those units cannot describe. The method fork most likely to be
attempted (fork A) is aimed at a failure that the project's own leaderboard table says is almost
entirely removed by reallocating head budgets under the *same* one-Gaussian score, and fork A's
combination rule is built so that it cannot reallocate.

---

## 2. Claims against evidence

| # | Claim | Where | Evidence offered | Verdict | Fix |
|---|---|---|---|---|---|
| 1 | Context-reading computations are "a small number of identifiable functions — neuron communities that read distant context through specific heads" | RD §1 thesis; MRP §3 | None. Goodfire dictionary covers ≈10% of held-out prompts on web text, 34 of 1,941 communities are "retrieval and computation" (GA §2.2). G3 is the test | Unsupported (stated as thesis; acceptable only as hypothesis) | Write it as H, not thesis, until G3 passes with a null (issue K3) |
| 2 | The two decompositions are "exact" and connect a community to a cache entry | RD §2; RH H1 (1.1), (1.2) | Algebra. (1.1) is called "first-order" in RH and "exact" in RD/MRP | Partly. Exact only for the logit and pre-activation with frozen attention and frozen norm scale; (1.1) carries κ and is first-order; multi-hop and relay paths are excluded by construction | Say "exact for one hop at one position"; gate on share of oracle damage explained (issue K1) |
| 3 | C1 is "publishable alone" / "depends on nothing" | RD §1 table; MRP §3 | None | Overstated. C1 depends on G1, G2, G3, on the direct path carrying a non-trivial share of damage, and on communities beating a head-level decomposition, none of which is gated | Add gates G3b (share explained) and G3c (head baseline) |
| 4 | Expected Attention fails needles because the reads happen at decode steps and a marginal query model cannot predict them | RH H3 "confound"; SOTA §3 "Readings"; RD §4.3 | Three leaderboard rows (EA Q-hidden, SnapKV Q-visible, KVzip) | Unsupported, and contradicted by a fourth row in the same table: LU-KV budgets on EA = 91.83 at 0.875 removed vs EA 45.13 (SOTA §3) | Run the allocation-only control before G4 (issue K2) |
| 5 | G4 "tests" the decode-step hypothesis | RD §4.3, §6; NA §5 obj. 17 | Gate definition | Overstated. Arm (b) uses realised answer-time attention, an oracle that sees question and answer; it will pass. Allocation is not held fixed | Fix allocation across arms; add allocation-only arm |
| 6 | Fork A is "training-free, single-pass" | NA §7; EP §9.6 | Complexity table RD §4.6 | Partly. Online cost is single-pass; offline it needs 50–200 V100-h of discovery plus calibration per model (EP §9.4). Comparable class is KVzap / LU-KV / HeadKV / EA-offline-stats, not SnapKV | State "offline-calibrated per model"; compare within that class |
| 7 | "max over functions / max with the host" is justified by KVzip and DefensiveKV using max over queries | RD §4.3 | Analogy | Unsupported. Max over queries of commensurable attention values is not max over rank-normalised heterogeneous scores | Issue W1 |
| 8 | "All fixed on a held-out split disjoint from every reported benchmark" | RD §4.3; EP §1.7, §4.3 | Dev split = RULER regenerated, LooGLE, discovery slice | Partly. Covers λ and (μ, Σ, π, c_n). Does not cover F, B, |F|, m, the fork choice, or the ablation-driven design choices (issue K4) | Issue K4 |
| 9 | "Each claim has a named control that could defeat it" | EP §1.8, §8.6 | Table §8.6 | Partly. True for fork A proxies and the reader ladder. False for G3 (no null), for Rec_f (no random-restoration control), for the max rule (no random-union control), for C1 vs heads | Issues K3, W1, W2 |
| 10 | Fork B succeeds at "≥ 1.5 points on RULER 8k" over a re-implemented Behavior-Preserving KV | EP §10 | — | Unsupported as a test. Re-implementation tolerance is 2 points (EP §5), larger than the effect | Issue W5 |
| 11 | "Within 2 points of KVzip at single-pass cost" would be "a stronger outcome" | EP §10 | — | Overstated as a goal. By the project's own table an existing press is already within 0.97 at 0.875 and 0.18 at 0.75 [calc] | Replace the anchor by LU-KV + EA |
| 12 | The plan fits in 22 weeks on 3–4 V100s | MRP §4, §5; EP §9 | Bracketed estimates, no measurement; SSH access not yet granted (MRP §6.5) | Unsupported | Issue W9 |
| 13 | "No paper found that asks which model functions lose their inputs under eviction" | SOTA §5; NA §4 C1 | Searches aimed at KV-cache papers; four nearest analyses read as abstracts | Partly; the documents say so themselves | Do the interpretability-side search before Phase 1, not Phase 4 |

---

## 3. Issues ranked by severity

"KILLS THE PAPER" is used only for defects that survive any experimental outcome if left as
written: the result would be uninterpretable or pre-empted whichever way the numbers fall.

### KILLS THE PAPER

#### K1. The oracle and the harness are not the same experiment, and the plan does not say where the question tokens are (owner's risk 2; drives risk 1)

**Points to.** ARCH B1 diagram: "question hidden (default) → compress context, then append
question"; ARCH §5 sequence: "append question, generate (greedy)". RD §4.1 steps 1–2: "Prefill the
full context once; keep K/V. Replay target tokens under mask M with frozen context K/V". ARCH B3
interface: `CacheReplay(model, context_ids, target_ids, split_layer: int = 0)`. EP §4.2: oracle
set has "16 target tokens each". RD §6 G1: "Mask-aware replay vs. naive recomputation".

**What the documents establish.**
- B1, question hidden [doc]: question tokens are processed *after* pruning. Their K/V at every
  layer are computed under the pruned cache, and so are the answer tokens'.
- B3 [doc]: nowhere stated. The interface has two arguments, context and target. The question is
  one or the other.

**Both readings are defective as written [inference].**
- *Question inside `context_ids`.* Its K/V are frozen from the full-cache prefill. The question
  tokens have already attended to the needle and carry it in their residuals. Masking context
  entries afterwards leaves that relay intact, so D_T(M) under-states the damage B1 will show for
  the same M, and the bias is largest exactly where a question token does the retrieval. This is
  also, in effect, a question-visible oracle being used to label a question-hidden regime.
- *Question inside `target_ids`.* Then it is recomputed under M and matches B1, but D_T in (0.2)
  is a mean KL over T, so it averages over teacher-forced question tokens (which are not
  context-necessary) and "16 target tokens" is mostly question. The context-necessity filter
  D_T(∅) ≥ 0.7 then rejects most items for the wrong reason.
- *Either way,* `split_layer` exists in the interface. Any value above 0 freezes the target
  positions' lower-layer residuals from the full run, which is the same leak one level down. GA
  §4.3 row 1 describes the released tail as "one mask for all tail layers, single next-token
  step".
- G1 compares the replay with a recomputation that uses the same masking semantics. It tests the
  implementation. It cannot detect a difference between B3 and B1.

**Further non-equivalences not addressed anywhere.**
- B3 is teacher-forced on the full-cache continuation; B1 is free-running greedy. One early wrong
  token in B1 changes every later read. RH H2 "failure modes" mentions this and says "validate
  that oracle-optimal keep-sets also score well end-to-end" but no gate, n or threshold exists.
- B3 uses a mean over 16 tokens with thresholds 0.2 / 0.7 imported from Goodfire's single-token
  tests (GA §2.1). One catastrophic token (KL ≈ 8) in 16 gives a mean of 0.5 and is classed "not
  necessary" [calc].
- Generated answer tokens also enter the cache in B1 and can relay context; B3 treats them as
  targets only.

**Why it matters.** C2 is the ground truth for every gate from G3 to G8 and for all of C1. If the
oracle labels a different intervention from the one the benchmark applies, C1's "which functions
each method starves" tables describe the oracle, not the methods.

**Fix.**
1. Specify three token segments explicitly: context (evictable, K/V frozen from full prefill),
   question plus chat-template suffix (never evicted, **recomputed under M** in the hidden regime,
   excluded from T), answer (recomputed under M, the only members of T). `split_layer = 0` for all
   oracle labels.
2. Replace mean KL by per-token KL with max and first-divergence position logged; re-derive the
   0.2 / 0.7 thresholds on this statistic.
3. New gate **G1b (equivalence)**: for the same keep-set M, B3's per-answer-token logits must equal
   B1's teacher-forced logits after physical pruning, max KL < 1e-3 (fp32 tail), on ≥ 200
   context-necessary items across ≥ 6 keep-sets.
4. New gate **G1c (validity)**: across ≥ 12 methods × 2 budgets, Spearman between mean D_T(M) and
   the B1 task score on the same items, with a bootstrap lower bound ≥ 0.8.

**Checks that can fail.** Planted fault for G1b: build the replay with question K/V frozen from
the full-cache run; G1b must fail on context-necessary items. If it passes, the test has no power.
Second planted fault: `split_layer = 8`; must fail. For G1c: shuffle keep-sets across items; the
correlation must collapse.

#### K2. Fork A targets a failure that head-budget reallocation already removes, and fork A cannot reallocate (owner's risk 5; undermines risk 4)

**Points to.** SOTA §3, Llama table, question hidden: "LU-KV budgets on Expected Attention (NU)
| 95.62 | 95.45 | 95.06 | 91.83" against "Expected Attention (AdaKV wrapper; NU) | 95.25 | 92.18
| 75.94 | 45.13" and "KVzip (NU) … 95.24 | 92.80". RD §4.3: "tildes denoting per-layer rank
normalisation". RD §3 and ARCH `RunConfig`: `budget_mode = "uniform_physical"` default. EP §5
baseline table. RD §6 G4.

**Arithmetic [calc], on the project's own unverified row.**
- LU-KV + EA closes (91.83 − 45.13) / (92.80 − 45.13) = **98%** of the EA → KVzip gap at 0.875,
  and (95.06 − 75.94) / (95.24 − 75.94) = **99%** at 0.75.
- The score is the mean of 13 sub-tasks. LU-KV + EA's total shortfall from the full cache at
  0.875 is 13 × (95.69 − 91.83) ≈ **50 sub-task points**. Plain EA loses ≈ 100 + 99.6 ≈ 200 on
  `niah_single_3` and `niah_multikey_3` alone at 0.875 (0.0 and 0.2, SOTA §3 "What fails first").
  So budgets alone must restore at least ≈ 150 of those ≈ 200 points. The needle failure that
  motivates fork A is, on this evidence, mostly an allocation failure of the same one-Gaussian
  score, not a query-model failure.

**Consequences.**
1. *The premise is unsupported.* RH H3 and SOTA §3 build the "decode-step reads" story from three
   rows and ignore the fourth. If entries were unpredictable from a marginal query model, giving
   the same model more budget in the right heads would not recover them.
2. *G4 does not discriminate.* It asks that realised decode-step attention "closes ≥ 50% of the
   gap to KVzip". An allocation-only change with no new routing information closes 98%. G4 does
   not say which allocation each arm uses; EA's leaderboard row is under an AdaKV wrapper. A pass
   can be produced by allocation differences between arms.
3. *Fork A is structurally unable to capture this headroom.* Per-layer rank normalisation discards
   cross-layer scale. Under the default uniform physical budget every (layer, group) keeps the
   same count, so `π_f · B` can only change *which positions* a group keeps, never *how many*.
   Under the global budget, per-layer rank normalisation followed by one top-k still yields equal
   per-layer counts. Head budgets are the only lever the table shows to be worth ≈ 47 points, and
   fork A normalises it away. H7 lists global allocation as "ablation only".
4. *The right host leaves almost nothing.* On host = LU-KV + EA, headroom to KVzip is 0.97 points
   and to the full cache 3.86 (0.875); 0.18 and 0.63 (0.75). EP §7 puts the standard error of a
   6,500-sample RULER-4k average at 0.3–0.6. The "≥ 3 points on the sub-tasks the host fails"
   criterion is then only reachable against a deliberately weak host.
5. *LU-KV is not a baseline.* EP §5 lists 14 question-hidden methods; LU-KV is absent although
   `NOTES.md` line 218 records it as present in KVPress. RestoreKV+ (94.85 at 0.875, trained) and
   Fast KVzip are absent too.
6. *What the interpretability adds.* If offline head budgets do the work, the community → head map
   B is an expensive way to obtain a head importance vector. The plan's own G5 fail branch says
   "head-selection only → collapses to head-role methods, drop", and proxy (iv) "head weights
   only" exists, but (iv) uses B from communities. No arm uses head importance obtained *without*
   communities (LU-KV's profile; a retrieval-head score; the oracle's first-order map summed per
   head; DuoAttention gates).

**Why it matters.** A reviewer who knows the leaderboard will reject fork A on the motivation
paragraph. And if G4/G5 are passed against plain EA, the project spends Phases 2–3 on a result
that an existing press pre-empts.

**Fix.**
1. Add to G0: reproduce the LU-KV + EA cells at 0.75 and 0.875 with sub-task scores. This is a
   half-day run and decides whether fork A has a premise. If it reproduces, fork A as specified is
   dropped or re-aimed before any other gate.
2. Make LU-KV + EA a mandatory baseline *and* a mandatory host. Every fork-A claim is stated as a
   delta over it, under both budget modes.
3. Rewrite G4 with allocation held identical across arms (two versions: uniform physical; LU-KV
   budgets) and add arm (c) "EA score, oracle-optimal per-head budgets, no new routing".
4. Add a head-level arm to G5 and to §8.5: head budgets from a non-community source, size-matched.
5. Decide now what the paper is if (1) reproduces: C1 would then have to *explain* why budgets fix
   the needle failure (which heads, feeding which functions). That is a legitimate analysis
   question and probably the better paper.

**Checks that can fail.** G4 arm (c) is the control: if it closes ≥ 80% of the gap, the routing
hypothesis is rejected and fork A does not proceed. Planted fault for the head arm: permute B
across heads within a layer; if fork A's gain is unchanged, the function conditioning carries
nothing. Planted fault for the host: if fork A's gain over LU-KV + EA has a paired-bootstrap 95%
interval that includes 0 at both budgets, no method claim.

#### K3. C1 measures the direct read at the predicting position with units that exist only there; relayed damage is invisible, and the "context-reading" test and Rec_f have no null (owner's risk 1; gate G3)

**Points to.** RD §2: "Ignored: paths through later attention layers, and chains of more than one
MLP hop"; "the share of true damage explained by these paths is itself reported, by layer". RD
§4.2 steps 2–4 and 6. RH H1: "Context dependence … the share of its members' input attribution
that arrives through (1.1) from positions more than Δ tokens back"; "a community is
*context-reading* if masking distant context makes it fail its own necessity test and collapses
its activation"; Rec_C definition. RD §6 G3. GA §1 item 1 and §2.3: communities are tested "only
at the final token position".

**Problems [inference unless marked].**
1. *Relay through question tokens.* In B1 (hidden regime) the answer position t reads (i) context
   entries directly and (ii) question / template / earlier-answer tokens, which were themselves
   computed under the pruned cache. Damage arriving by (ii) has intact attention weight on an
   un-evicted, nearby entry whose *value* changed. (1.1) with (0.1) sees only the removal of an
   evicted entry at t. Under the Δ rule this damage is counted as local, so a community fed by a
   relay is classed as not context-reading.
2. *The units cannot describe the relay.* A community is defined by necessity/sufficiency for the
   next-token prediction at its own position (GA §2.1). At a question token the next-token
   prediction is the next question token, which is irrelevant to the relay computation happening
   there. "Active = passes necessity at t" (RD §4.2 step 2) is therefore undefined in a useful
   sense at the positions where multi-hop damage is created. Extending (1.1) to question positions
   does not rescue it.
3. *No threshold on share explained.* It is "reported". If direct-path-at-t explains 15% of oracle
   damage, C1 is a careful description of a minor path and still "passes".
4. *The causal check is close to vacuous.* Mask distant context on a context-necessary step and
   the prediction changes by construction (KL ≥ 0.7). Any community that was necessary for the old
   prediction, including a purely local output-formatting or token-suppression community
   downstream of the read, will tend to "fail necessity and collapse". The test separates "active
   on this prediction" from "not", not "reads context" from "is downstream of something that
   does". The first conjunct (direct long-range attribution share) is doing all the work, and it
   is the one affected by (1).
5. *Rec_f measures mediation, not starvation.* Restoring any bottleneck downstream of the damage
   recovers KL. A late-layer community restored to full-cache activations will recover a large
   share whatever read was broken. Rec_f values are not additive across f and can sum past 1. The
   headline C1 table ("which functions each method starves") can therefore be produced by
   communities that never touch the cache.
6. *G3 has no null and a free denominator.* "Share of long-range input attribution carried by the
   top 10% of communities ≥ 50%": any heavy-tailed quantity over 1,941 small sets (median 4
   neurons, GA §2.1) meets this, including random neuron sets. The denominator is attribution
   *among communities*; the share of all long-range attribution into MLP neurons that communities
   carry at all is not asked. "≥ 30% recovered on average … on a baseline's failures": which
   baseline, which failures, chosen when? No n, no interval, no random-restoration comparison.
   This is the gate labelled "programme falsified" on failure, so its weakness matters most.
7. *Coverage at the positions that matter is ungated.* G2 re-tests communities on Goodfire's own
   example prompts. NA §5 objection 5 lists "coverage on RULER/LongBench answer positions" as
   evidence still needed, and no gate asks for it. With 34 retrieval communities and ≈10% coverage
   on web text, the fraction of context-necessary answer tokens with any active certified
   community may be small.

**Why it matters.** C1 is the lead contribution and the fallback paper. As specified it can "pass"
while explaining a small, unquantified part of the damage with units whose attribution to cache
reads is not separated from downstream mediation.

**Fix.**
1. **G3a (coverage):** fraction of context-necessary answer tokens in the gate set with ≥ 1 active
   certified community; pre-declare a minimum (I would not go below 50%) with a bootstrap lower
   bound.
2. **G3b (path share):** exact path-patching decomposition of D_T(M) for each method's keep-set
   into three parts: direct read at answer positions; relay via question/template tokens (restore
   their residuals at all layers to full-cache values, measure recovered KL); relay via earlier
   answer tokens. Pre-declare the minimum direct share for C1 to be described as "how cached
   context is consumed" (e.g. ≥ 50% on single-hop sub-tasks) and report `vt` separately.
3. **G3 with nulls:** concentration reported as a ratio to (a) size- and layer-matched random
   neuron sets and (b) Goodfire's shuffled dictionary; Rec_f reported minus Rec for matched random
   sets and for attribution-top unclustered neurons at the same layers; restoration confined to
   layers ≤ a stated cut or reported by layer band so that late bottlenecks are visible. Fix the
   baseline (Expected Attention), the budget (0.75) and the failure definition (items where
   D_T(M) ≥ 0.7) in `gates.yaml`.
4. Replace the causal check by one that can separate reading from being downstream: knock out only
   the entries that (1.1) attributes to f and compare the drop in f's activation with a knockout
   of equally attended entries not attributed to f.

**Checks that can fail.** Planted fault for G3b: on RULER `vt` (multi-hop tracing, SOTA §3) the
relay share must be clearly non-zero; if the decomposition reports ≈ 0 relay there, the instrument
is broken. Negative control for the context-reader test: run it on communities of the
"token suppression" class in the last layers (GA §2.2: 786 of them); if their pass rate is close
to that of "retrieval and computation" communities, the test is vacuous and F cannot be defined
with it. Null for Rec_f: random matched sets must recover significantly less (paired interval
excluding 0); otherwise no function-level statement is made.

#### K4. Selection and testing on the same data: the fork choice, F, B, |F|, m and the ablation-driven design are all fixed on subsets of the reported benchmarks (owner's risk 3; part of risk 6)

**Points to.** RD §6: gates run on "≈300 contexts (RULER-4k/16k subsets stratified by sub-task,
LongBench subset, plain documents)". EP §4.2: oracle set "RULER sub-tasks, LongBench tasks, plain
documents"; calibration corpus "(μ_f, Σ_f), π_f, c_n … disjoint from all benchmarks". ARCH §1:
"B3 —knockout labels→ B5 → FunctionSet (F, B, mu, Sigma, pi)". ARCH §9: "Exact number of functions
|F| and heads per function m — set from B5 results". EP §8.5: "All ablations run on the
1,300-sample RULER-4k subset and a 500-sample LongBench subset". EP §1.7: "No hyperparameter is
chosen on any reported benchmark". RD §4.3: statistics "estimated from queries at *generation*
positions of context-dependent continuations".

**What the disjointness promise covers and what it does not [doc + inference].**

| Object | Estimated on | Covered by the promise? |
|---|---|---|
| λ | dev split | yes |
| μ, Σ, π, c_n | calibration corpus | yes in letter; see below |
| Function set F | B5 on oracle-set contexts (RULER / LongBench subsets) | **no** |
| Head map B, top heads | same | **no** |
| \|F\|, m | "B5 results" | **no** |
| Which fork, which host | gates on RULER / LongBench subsets | **no** |
| max vs sum, payload, prior, resolution γ, document adaptation | §8.5 ablations on RULER-4k and LongBench | **no** if the winner becomes the method |
| Context-necessary filter for discovery | B3 on the discovery corpus | yes |

**Distributional leakage, even where samples are disjoint.** RULER is template-generated. The dev
split is "RULER regenerated with different seeds and templates". "Generation positions of
context-dependent continuations" cannot come from plain web text; they need task-shaped prompts
with answers. If those are RULER-like, μ_f and Σ_f encode the format of RULER needles. Expected
Attention and KVzip get no such prior. A gain over them is then partly a task-format prior, not a
function model.

**Why it matters.** With a garden of forking paths this wide (2 forks × 3 hosts × payloads ×
aggregations × |F| × m × γ), a 3-point gain on selected sub-tasks is expected under the null.

**Fix.**
1. Three disjoint pools, frozen by hash before Phase 0 and logged: **gate/analysis pool** (oracle
   set; defines F, B, |F|, m, fork, host, every design choice), **dev pool** (λ), **report pool**.
   RULER can be regenerated, so the report pool costs nothing; for LongBench split by document.
2. Ablations in §8.5 that pick a design run on the gate or dev pool. On the report pool they are
   run once, after freezing, and labelled as such.
3. Task-family holdout: build the FunctionSet with every RULER-family and LongBench-family prompt
   excluded from calibration and from F/B selection; report that number as the headline and the
   in-family number as a secondary row.
4. Three independent FunctionSets (different calibration halves, Leiden seeds); report the spread
   on the report pool. A paired bootstrap over test samples does not capture this variance.

**Checks that can fail.** Planted leak: build one FunctionSet with the report-pool contexts
deliberately included in calibration and selection. The inflation over the clean FunctionSet is
the measured size of the leak; if the claimed gain over the host is not clearly larger than that
inflation, it is not reported as a gain. Holdout check: if the family-excluded FunctionSet loses
more than half the gain, the method is a task prior. Stability check: Jaccard of F across the
three FunctionSets below a pre-declared floor (e.g. 0.5) means "identifiable functions" is not
supported.

---

### WEAKENS IT

#### W1. `max(host, λ · function)` after per-layer rank normalisation is a budget split, and it gives noise an equal claim (owner's risk 4)

**Points to.** RD §4.3: "s(e) = max(s̃_host(e), λ s̃_A(e)) with tildes denoting per-layer rank
normalisation"; "max with the host — the function terms are meant to add reads the host misses".

**Why it matters [inference].**
- The top-k of a max of two rank lists is, to first order, the union of the top ≈ k/2 of each
  (less overlap). λ < 1 caps the function list's ranks, so λ is a budget-share knob, not a
  confidence weight. At 0.875 removed this hands roughly half of a 12.5% budget to s_A and evicts
  the host's lower half. With host = KVzip "not losing more than 0.5 elsewhere" is then unlikely.
- Rank normalisation is scale-free. In a layer where no function has a head (B ≈ 0 everywhere),
  s̃_A is still uniform on [0, 1] and competes on equal terms. Its ordering there is noise.
- Union of two diverse scorers is a known way to gain at high compression. Any gain from the max
  rule must be separated from that ensemble effect. No control does this. The "max vs sum" row in
  EP §8.5 does not.
- The magnitudes of π_f, B, α̂ and ρ only matter through within-layer order. Most of the
  "expected-damage factorisation" in RD §2 is thrown away by the combination rule.

**Fix.** Express both scores in one unit before combining: regress each score onto oracle
single-entry damage on the gate pool (isotonic, per layer band) and add or max the calibrated
values; or make the split explicit (fraction φ of each group's budget to s_A, φ a function of
Σ_f B at that layer, zero where no function reads).

**Checks that can fail.** Random-union control: `max(host, λ · shuffled s_A)` with s_A permuted
within layer; and second-scorer control: `max(host, λ · KeyDiff)` and `max(EA, λ · EA-offline)`.
Fork A must beat all three with an interval excluding 0. If the shuffled version matches, the gain
is displacement, and the rule is withdrawn.

#### W2. No head-level counterpart for C1 (owner's risk 5, analysis side)

**Points to.** EP §8.3 item 2: "Head → community map; overlap with published retrieval-head
lists". NA §3 row 1. EP §8.6 row 2: "Functions, not just heads".

**Why it matters.** The cheapest functional account of eviction damage is per head: restore a
head's output (or its attention row) under the evicted cache and measure recovered KL. No
discovery, no dictionary, no fp16 gradient risk. If that table separates the reconstruction family
from the attention family on `cwe` versus `niah_*_3` as well as Rec_f does, communities add
labels, not explanatory power. The plan only compares head *lists*, not explanatory power.

**Fix.** Add Rec_h (per head, and per LU-KV-style head group) to §8.3 item 4, same items, same
budgets. State in advance what communities must add: e.g. within a single head, two functions with
different damage under the same method; or a function spanning several heads whose joint
restoration recovers more than the sum.

**Check that can fail.** Pre-declare a statistic for "distinguishes two method families" (W4). If
head-level decomposition reaches the same value within its interval, C1 is retitled as a head-level
analysis and "neuron communities" leaves the title.

#### W3. Gates G0–G8, checked one by one (owner's risk 6)

Global defects first [doc]: RD §6 says "Thresholds are proposals to be fixed before any gated
result is seen", so none is fixed yet. No gate states n, the unit of resampling, or whether the
point estimate or an interval bound must clear the threshold. With ≈300 contexts over 13 RULER
sub-tasks plus LongBench plus plain documents, a per-sub-task cell has roughly 10–15 contexts
[calc]. All gates run on the pool that later supplies reported results (K4). Phase 0 has nine
gates plus two re-implementations in five weeks with server access not yet granted (W9); the
pressure will be to relax, not to stop.

| Gate | Falsifiable as written? | Loophole | Fix, with a check that can fail |
|---|---|---|---|
| **G0** harness | Partly | Tolerance is "±1.0, or the fp16-vs-fp32 difference plus 1.0 if larger", and that difference is measured on **50 samples**. A 50-sample accuracy difference has a standard error of several points, so the tolerance can inflate to anything. Averages only; the two needle sub-tasks that motivate the project are not checked. LU-KV + EA cell absent | Fix tolerance now: ±1.0 on the 13-task mean and ±3 per sub-task, fp16-vs-fp32 measured on a full 6,500-sample cell. Add `niah_single_3`, `niah_multikey_3`, `cwe` and the LU-KV + EA cells. Planted fault: run one cell with the question left visible; the harness check must flag it as out of tolerance |
| **G1** oracle | Partly | Tests implementation, not equivalence to B1 (K1). First-order map is ∂NLL/∂β (signed, no renormalisation at β = 1) compared by Spearman with KL (non-negative, with renormalisation in (0.1)). Spearman ≥ 0.7 over entries dominated by near-zero damage has no reference: attention × value norm may already reach it. Fail action "use sampled exact knockouts only" silently removes the dense map that G3–G6 rely on | Add G1b/G1c (K1). Report Spearman on the top-damage decile and precision@k; require the first-order map to beat attention × ‖W_O v‖ by a stated margin. Planted fault: sign-flip the map; the check must fail (a magnitude-only comparison would not) |
| **G2a** precision | Yes | Re-tests on the communities' own example prompts; says nothing about long-context task prompts. Fail action is a workaround, not a stop | Keep; add the shuffled-dictionary pass rate in fp16 as the null (source: ≈3%, GA §2.2). Planted fault: shuffled dictionary must fail at the same threshold |
| **G2b** transfer | No | Pass ≥ 60%, fail action defined only for < 30%. **30–60% is undefined.** "≥ half their prompts" has no n per community. Not on task prompts. Not blocking in the outcome map | Define all three zones. Add G3a coverage on answer positions (K3). Same shuffled null |
| **G3** concentration | No | No null; denominator among communities only; "a baseline's failures" unspecified; "on average" over what; conjunction or disjunction of the two numbers not stated (K3). This is the gate that "falsifies the programme" | K3 fix: ratio to matched random sets and shuffled dictionary; fixed baseline, budget, failure definition; interval lower bound. Planted fault: random matched "communities" must fail |
| **G4** routing ceiling | No | Arm (b) is an oracle that sees the answer; passing is near-certain and uninformative. "On the subset" undefined. Allocation not fixed across arms; allocation alone closes 98% (K2). Per-sub-task reporting at n ≈ 10–15. If (a) and (b) both pass, the stated branch says the premise is wrong, but the outcome map still reads "pass" | K2 fix: allocation held identical; add arm (c) allocation-only; define the subset in `gates.yaml` (`niah_single_3`, `niah_multikey_3` and all items with host D_T ≥ 0.7); pass requires (b) − (a) and (b) − (c) intervals to exclude 0. Control that must fail: arm (c) |
| **G5** function conditioning | Partly | Three thresholds, not stated as all-of. Evaluated "on context-reading heads", a subset chosen by the method under test. k unspecified. +0.03 Spearman over "each proxy" with no interval and pseudo-replicated units (heads × contexts). "Precision@k on needle keys" is a RULER-specific target (K4). No non-community head arm; no random-union arm | All-of; evaluate on all heads and on a head set chosen by a non-community criterion; resample by context; k fixed to the kept count at 0.75 and 0.875; margins as interval lower bounds; add head-only arm from LU-KV / oracle and the W1 controls. Planted fault: permute function labels across calibration positions (keeps |F| and sample sizes); the permuted FunctionSet must lose the margin |
| **G6** MLP path | No | Explicit "or": "≥ 0.05 Spearman overall **or** ≥ 0.10 in layers 0–15", two shots, with the band chosen in advance but not the reason. "R5 ≥ R4 − 0.01" lets communities be *worse* than unclustered attribution-selected neurons and still carry the word "community", while EP §10 says community neurons must "beat" the unclustered control. The two documents disagree. R5 is not compared with R2 (all neurons): if R2 ≥ R5, communities are at best a sparse approximation. Size matching of R4 to R5 not stated. The bar R1 is the project's own re-implementation (W5) | One primary endpoint (overall), the band as secondary with a multiplicity note. "Community" requires R5 − R4 and R5 − R3 lower bounds > 0, as §10 says. Report R5 against R2 and state the claim as efficiency if R2 wins. Planted fault: R3 with a different random seed per rung must not pass R5's criterion in any of 20 draws (empirical null for the 0.03 margin) |
| **G7** writer side | Partly | "≥ 0.02 AUROC" with no interval; with n ≈ 300 contexts the noise in an AUROC difference is of that order | Lower bound > 0 by context-level bootstrap; shuffled-signature null |
| **G8** decode state | Yes, mostly | "≥ 2× shuffled" is a null, good. Persistence at lag 64 only, although RH H8 says 16–256. Which communities, which traces, n not stated | Fix the lag set and the trace set; report the minimum over lags |

**Success criteria (EP §10).**

| Criterion | Loophole | Fix / check that can fail |
|---|---|---|
| Analysis: "context dependence is concentrated (G3) … main features replicate on the second model" | Inherits G3's defects; "main features" undefined | Name the features (rank correlation of head → function map; same family split) and their thresholds |
| Analysis: "distinguishes at least two method families by the functions they starve, with causal restoration confirming it" | No statistic, no test (W4) | W4 |
| Fork A: "improves its host by ≥ 3 RULER points on the sub-tasks the host fails" | **Any of three hosts** (EA, EchoPress, KVzip): three shots. "Sub-tasks the host fails" defined after seeing results. From a floor near 0 (EA at 0.875: 0.0 and 0.2), +3 is trivially small against a 100-point deficit and is reachable by a random union (W1). The right host leaves < 1 point (K2) | Pre-declare one primary host (LU-KV + EA) and one primary endpoint (13-task mean at 0.875, uniform physical). Define "fails" on the dev pool as host < full − 10. Require ≥ a stated fraction of the deficit closed, not an absolute +3. Control that must fail: the W1 random-union arm |
| Fork A: "without losing more than 0.5 elsewhere" | Mean over the other sub-tasks or each? At which n? 0.5 is inside the stated standard error of the 1,300-sample runs | Per sub-task non-inferiority margin with interval, full-size runs |
| Fork A: "beats every proxy control on Llama" | By how much; Llama only | Interval lower bound > 0 against each; second model too, or say the claim is single-model |
| Fork A: "within 2 points of KVzip at single-pass cost" | Already met by an existing press on the project's own table (K2) | Remove or re-anchor |
| Fork B: "≥ 1.5 points on RULER 8k" over the re-implementation | W5 | W5 |
| Fork B: "not worse on LongBench" | No margin | State margin and interval |
| "Community" in the claim | Stricter here than in G6; the weaker one will be used | Make G6 match |
| Budgets | Fork A judged at 0.75 / 0.875, fork B at 0.75 / 0.90; sweeps cover five | Fine if fixed in `gates.yaml`; say so |

#### W4. "Distinguishes two method families" has no statistic, and Rec_f tables invite reading patterns into noise

**Points to.** EP §10 analysis criterion; EP §8.3 item 4.

**Why it matters.** ≥ 10 methods × 2 budgets × 13 sub-tasks × |F| functions, with Rec_f
non-additive and unbounded above in sum (K3). Some contrast will always look like a signature.

**Fix.** Pre-declare one test: a method-family × function interaction on Rec_f (mixed model with
context as random effect, or a permutation test that permutes family labels across methods within
sub-task), on the report pool, with the functions fixed on the gate pool.

**Check that can fail.** Split one method's items at random into two pseudo-"families"; the test
must not reject at the declared level in more than 5% of 200 random splits.

#### W5. Fork B's margin is smaller than the uncertainty of its own baseline

**Points to.** EP §10: "improves on the re-implemented Behavior-Preserving KV by ≥ 1.5 points on
RULER 8k". EP §5: re-implementations validated on two cells; "cannot be reproduced within 2
points" is reported. RH H4: "no official code found". MRP §7: that paper's full-cache RULER-16K
score is 79.5 against ≈ 93 elsewhere; "its table is not comparable with other sources"; its regime
is "inferred … not stated".

**Why it matters.** A 1.5-point win over one's own re-implementation, which is allowed to be 2
points off the original on a table that is itself anomalous, is not evidence. Reviewers will say
the baseline was under-tuned. RH H5 also notes mask refinement is worth ≈ +1.9: whether the
re-implementation includes it changes the comparison by more than the margin.

**Fix.** Obtain the authors' code or per-sample outputs before Phase 2, or make the claim
oracle-agreement only (G6) with no end-task claim. If end-task is kept: margin ≥ re-implementation
error + 1.5, measured on the leaderboard-anchored RULER-4k setting, with and without refinement on
both sides.

**Check that can fail.** Reproduce at least four cells of the original table within ±1.0 including
its full-cache anchor; if the anchor cannot be reproduced, fork B's end-task claim is dropped.

#### W6. The obvious cheap fix for the needle failure is not among the proxy controls

**Points to.** RD §6 proxy list (i)–(iv). SOTA §3: "ChunkKV (SnapKV scorer) | 95.50 | 94.76 |
90.69 | 72.39" against "SnapKV | 94.52 | 88.90 | 78.76 | 67.96" (question visible). SOTA §3
reading: the two failing sub-tasks "need many tokens of the needle while the answer is being
generated".

**Why it matters [inference].** If the failure is that only the first tokens of a multi-token
needle are scored highly and the rest are read one by one during copying, then span-level
protection (chunk-atomic selection, a wider pooling kernel, neighbour dilation of the host's top
entries) is the direct remedy, costs nothing offline, and the +12 points for ChunkKV over SnapKV
at 0.75 is at least consistent with it. Separately, RH H3 failure mode 1 is likely to bite here:
a copy read asks for "the token after the one just emitted", which is content-specific, so a
per-function mean and covariance cannot rank keys within a head; it can only favour key
directions that mark "inside a copyable span", which is what dilation does. (That the two failing
RULER sub-tasks use long multi-token values is from memory, unverified.)

**Fix.** Add proxies (v) host + neighbour dilation, (vi) host with chunk-atomic selection, to G5
and §8.5, size-matched.

**Check that can fail.** If (v) or (vi) recovers ≥ 80% of fork A's gain on the two needle
sub-tasks, the method is span protection and the function terms are not credited.

#### W7. Statistics: the bootstrap covers the wrong source of variance, and there is no multiplicity plan

**Points to.** EP §7: "paired bootstrap 95% intervals over samples for every reported difference".
ARCH §8: "three seeds for anything stochastic (random baselines, Leiden, sampling of knockout
candidates)". EP §8.5 (14 ablation rows × options × 2 budgets).

**Why it matters.** Decoding is greedy, so test-sample resampling is the only variance captured.
The FunctionSet is one draw of (discovery subset, Leiden seed, γ pooling, calibration sample). GA
§2.3 quotes the source: discovery is "sensitive to the data used to construct the graph, as well
as to the resolution threshold". RULER samples within a sub-task share a template, so they are not
independent draws of "tasks". Thirteen sub-tasks × budgets × hosts × models with no correction.

**Fix.** Report method variance over ≥ 3 independent FunctionSets (K4); cluster the bootstrap by
sub-task for the 13-task mean, or state the claim per sub-task with Holm correction; one
pre-declared primary endpoint per fork.

**Check that can fail.** A/A test: split the full-cache or host run's samples in two and run the
whole analysis pipeline as if they were two methods; any "significant" difference in more than 5%
of resplits means the interval procedure is wrong.

#### W8. Budget accounting makes the main table incomparable with the leaderboard it is anchored to

**Points to.** ARCH `RunConfig`: `budget_mode = "uniform_physical"` default,
`protected = {"sink": 4, "recent": 0}`. SOTA §3: the top question-hidden rows are all "(NU)",
evaluated by masking. SOTA §5: enforcing equal physical per-head budgets "costs 14.1–62.2 points"
(arXiv:2608.25230, as reported there). EP §1.4, §1.5.

**Why it matters.** G0 reproduces NU cells; the paper's default is uniform physical, where every
strong baseline drops by an amount nobody has measured in this harness. Method ranks may change.
Fork A's success clause "holds under the uniform physical budget" is a single-direction check.

**Fix.** Report every method under both modes in the same table, with the full-cache anchor, and
state which mode each claim is made in. Add to G0 one uniform-physical cell with a predicted
direction.

**Check that can fail.** Physical-prune versus mask equivalence test for a uniform budget: same
keep-set, logits must match to fp16 noise. If they do not, the masked numbers are not memory
results.

#### W9. Schedule and compute are not credible for the gate set

**Points to.** MRP §4 Phase 0 (14 steps, weeks 1–5); MRP §6.5 "The owner will provide SSH access
to the GPU server later"; EP §9 "All compute figures are estimates"; RH H2 "Largest single
engineering item"; EP §2 (Phases 1 and 2 overlap in weeks 8–10).

**Why it matters.** Five weeks hold: harness, six full-size reproductions, a re-implementation
with no reference code, a per-(layer, group) multi-token replay, the oracle set, community
re-tests on two models, read-path attribution, and nine gates. Nothing has been measured on the
cards. When this slips, the first things cut are nulls and controls, which is how weak results
pass.

**Fix.** Split Phase 0. **0a (2–3 weeks, blocking):** smoke test, G0 including the LU-KV + EA
cells, G1 + G1b. **0b:** G2, G3a/b, G3. Forks only after 0b. Drop G7 and G8 from Phase 0; they
gate optional work. Decide the venue at the end of 0b, not at week 5 of a plan that has not
started.

**Check that can fail.** A dated kill rule: if G0 and G1b are not both passed by a fixed date
(e.g. 8 January 2027), the NeurIPS 2027 method claim is abandoned and the target is the analysis
paper or ICLR 2028.

#### W10. Class of comparison and missing baselines

**Points to.** EP §5; SOTA §3 rows RestoreKV+, Fast KVzip, LU-KV; SOTA §8 "should have":
DefensiveKV, GVote. NA §7 "training-free, single-pass".

**Why it matters.** Fork A needs a per-model offline pipeline of 50–200 V100-hours plus
calibration (EP §9.4). Its peers are methods with per-model offline cost: LU-KV, HeadKV,
DuoAttention, KVzap, Expected Attention with offline statistics, and (trained) RestoreKV+ at 94.85
at 0.875. Three of these are not in the baseline list.

**Fix.** Add LU-KV (mandatory), RestoreKV+ and Fast KVzip (if runnable in fp16), GVote. Report an
offline-cost column in the main table.

**Check that can fail.** Cost-matched comparison: if a method with ≤ the same offline V100-hours
is within its interval of fork A, the "interpretable at no extra cost" framing is withdrawn.

---

### COSMETIC

- **C1.** "Exact" is used in MRP §3 and RD §2 for decompositions that RH (1.1) calls first-order.
  Use one wording. The normalisation scale r_t is also frozen from the full run and changes under
  eviction; say so next to (0.1).
- **C2.** RD §4.3 and ARCH B6 write the fork-A formula slightly differently (ARCH drops the RoPE
  average and document adaptation). Give one canonical definition and reference it.
- **C3.** NA §5 objection numbering runs 16, 18, 17.
- **C4.** MRP §4 Phase 1 skips step 1.6.
- **C5.** "Activity = passes necessity at t" (RD §4.2) makes the activity definition a causal test
  with a threshold imported from another setting; RH H8 separately wants a forward-only detector.
  State that these are different objects.
- **C6.** RD §6 G1 says "KL in fp32" with an fp16 model and a 1e-3 tolerance; state which tensors
  are fp32, since fp16 logit noise may be of that order.
- **C7.** EP §7 standard-error figures (0.3–0.6; 0.7–1.3) are for the 13-task mean assuming
  independent samples; label them so.
- **C8.** The LU-KV row in SOTA §3 has no ✓ and is not listed under "Unverified" in SOTA §9 beyond
  its venue. Given how much rests on it (K2), recompute it from the leaderboard files before
  anything else.

---

## 4. Five questions a real reviewer will ask

1. Your own leaderboard table shows offline head budgets take Expected Attention from 45.13 to
   91.83 at 87.5% removed. What does a function-conditioned query model add on top of that, and
   why is that baseline not in your tables?
2. In the oracle, are the question tokens' keys and values computed under the full cache or under
   the mask? Show that the oracle reproduces the logits of the physically pruned run for the same
   keep-set.
3. What fraction of true eviction damage does the direct read at the answer position explain, and
   how much is relayed through question and earlier answer tokens, where your communities are not
   defined?
4. Restoring any downstream bottleneck recovers KL. How do you know Rec_f identifies functions that
   *lost their inputs*, and how does it compare with restoring matched random neurons or a single
   head's output?
5. On what data were the function set, the head map, the number of functions, the host and the
   fork chosen, and is any of it from the benchmark families you report? What happens to the gain
   when those families are excluded from calibration?

---

## 5. What is strong (protect these)

- **Harness-first, real eviction, per-sample logging, pinned commits** (EP §1; ARCH B1). The old
  retention-proxy results are withdrawn, not rescued (MRP §1).
- **Question hidden by default, the two regimes never mixed, both budget types reported** (RD §3).
- **The proxy controls and the reader ladder** (RD §6; RH H4). Size-matched random, unclustered
  attribution-selected and shuffled-dictionary controls are the right family; they need to be
  extended (W1, W2, W6), not replaced.
- **The self-reported confound** on question-visible SnapKV (RH H3) and the explicit "claims we
  must not make" list (NA §6). Keep that habit; apply it to the LU-KV row.
- **An outcome map with a null branch** ("programme falsified → C2 only") and negative results
  promised in the paper (RD §6; EP §10).
- **Thresholds committed in `configs/gates.yaml` before gated runs** (ARCH B7). This is the
  mechanism that makes the fixes above enforceable; commit the n, interval rule, subsets and nulls
  in the same file.
- **Evidence labelling and the list of unverified items** (MRP §7; NA labels).

---

## 6. If you change three things

1. **Make the oracle the same experiment as the harness, and measure the path share before
   building on it.** Specify the question-token segment (recomputed under the mask, excluded from
   targets), add the equivalence gate G1b with the frozen-question planted fault, and add G3b: the
   split of damage into direct read, relay through question tokens, relay through answer tokens.
   C1 proceeds only if the direct share clears a pre-declared floor.
2. **Run the allocation control first and re-anchor fork A on it.** Reproduce LU-KV budgets on
   Expected Attention in G0 with sub-task scores, make it a mandatory baseline and host, hold
   allocation fixed in G4, and add a head-level decomposition (Rec_h) and a non-community head arm.
   If the row reproduces, drop fork A as specified and turn C1 toward explaining why budgets fix
   the needle failure.
3. **Rewrite every gate and success criterion as: one endpoint, fixed n, fixed subset, interval
   lower bound, a named null that must fail, on a pool disjoint from reported data.** Remove the
   "or" in G6, the any-of-three-hosts and post-hoc "sub-tasks the host fails" in §10, the
   undefined 30–60% zone in G2b, the 50-sample tolerance in G0; give G3 and Rec_f random-set nulls;
   freeze gate / dev / report pools by hash and derive F, B, |F|, m, fork and host on the gate pool
   only.
