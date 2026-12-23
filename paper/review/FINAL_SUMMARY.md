# Summary of the adversarial review of the STARK v2 plan (Stages 1–5) — full labelled version

Date: 2026-11-21. **An in-project reading by AI sessions, not peer review.** Who did what:
- A lead AI session orchestrated the review, read code, recomputed cells and wrote resolutions
  R1–R61.
- Sub-agents did the literature search, refereeing, verification, editing and checking. The
  council seats ran on Opus, Fable and Sonnet; the other agents on Opus.
- An advisor tool (model not recorded) reviewed the change spec.

No experiment has been run. Each number is labelled with its source: published files, code,
arithmetic, an estimate, or AI judgement.

**Bottom line.**
- **The six risks you named:** Stage 2 confirmed five. The sixth (do communities beat heads?) was
  untested, and the evidence favours heads.
- **Kill-level as written:** the oracle (M01), relayed damage (M02), G3 could not fail (M04), no
  head-level baseline (M13), and LU-KV removing fork A's motivating failure (M14).
- **Reframed claim:** the council's reframing is adopted as the default, pending your sign-off. The
  plan becomes a **two-axis audit** of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct:
  - *Axis 1:* whether, and why, selection fails after the strongest training-free repairs the
    council identified;
  - *Axis 2:* whether the recoverable remainder is carried by heads, by MLP neurons beyond heads
    and beyond a same-space subspace, or by nothing sparse.
- **Status:** in the AI reviewers' judgement this answers the kill-level issues on paper. None of
  the fixes has run.

## Top 5 risks

1. **The 4k residual may not exceed the fp16 floor.** This is a prior (AI council judgement,
   suggestive only), based on lead-recomputed leaderboard cells that are not V100 fp16 runs.
   - **Mean gaps are small.** LU-KV + EA scores 95.06 at 0.75 and 91.83 at 0.875, against 95.69 for
     the full cache (gaps 0.63 and 3.86). LU-KV's 0.875 row actually removes 0.880.
   - **Sub-task gaps are larger at 0.875** (arithmetic): LU-KV + EA trails by 16.4 on cwe, 9.0 on
     qa_1 and 7.4 on niah_single_3. KVzip+ (93.35; a cross-run cell) trails by 8.6 on qa_1.
   - **Rule:** a null result at 4k triggers the pre-declared move to 0.9375 removal or 16k.
     "Rivals suffice" can be declared only after the move, and only where a task family reaches
     the required n; otherwise the verdict is "inconclusive".
   - Any verdict stays conditional on which model and data built LU-KV's curves (unknown).
2. **Oracle ≠ harness, and relayed damage (were kills M01, M02).**
   - No replay label counts until G1b passes: planted faults F1–F8 must fail, and the anchor
     tolerance is still unset.
   - G3b measures damage relayed through question rows. Answer-row claims need a direct share of at
     least 0.5; a relayed share of 0.2 or more forces the analysis onto question rows too.
3. **The community units may be untestable.**
   - Only 34 of Goodfire's 1,941 communities are "retrieval and computation", and only 2 are
     labelled copy units (`index.json`, checked by the council judge and the lead).
   - About 95% of example prompts are cut (1,842 of 1,941).
   - The communities were found on the base model.
   - A failed G2 screen counts only if the positive control (community 180900) passes and the nulls
     fail. "Community" then leaves the title, and the unclustered-neuron arm continues.
4. **V100 feasibility.**
   - **Silent attention-kernel fallback.** With grouped-query attention, SDPA falls back to its
     math kernel. The lead read this in the source (HF transformers 5.9.0, PyTorch 2.8.0); the
     PyTorch 2.13 case is agent-reported, and nothing was run on a V100. It applies to maskless,
     unchunked prefill and runs out of memory above about 6–7.5k tokens (estimate).
   - The patch and smoke-test assertions are written into the plan, not implemented.
   - The fp16 noise floor is unmeasured, and it is open whether the leaderboard cells (run with
     flash-attention, dtype auto) reproduce on V100 in fp16. G0 must match them within 1 point
     (capped at 2) and meet the LU-KV + EA sub-task floors, or nothing proceeds.
   - Calendar time, not GPU-hours, is expected to bind Phase 0. This is S3's judgement on the
     pre-Stage-4 schedule: GPU use ≈ 7–19% of capacity, an estimate not re-derived.
5. **Novelty is thin and the field is moving.**
   - **Prior work.** C1b_i is prior work (Arora et al.; *Every Component Is a Lookup*). C1a is at
     most a minor-to-moderate extension of Goodfire's essay, Tigges et al. and Neo et al.
   - **Head-level accounts are strong.**
     - LU-KV's budgets remove the question-hidden needle failure in public 4k runs (masked,
       non-uniform budgets).
     - Afterglow gives a span-by-head account of query-aware needle failures (abstract only).
     - *Lost in a Few Heads* (sparse attention) and *Beyond Attention Entropy* (a preprint, on other
       models) localise or predict per-head damage.
   - **What remains distinctive:** a restoration-based decomposition of eviction damage over
     neurons vs heads vs same-space subspaces (C1b_ii, moderate confidence).
   - **Score:** novelty 4/10, the AI council judge's judgement (seats 4–5). It holds only within
     the searches that loaded; the five closest full texts are unread.
   - **Race:** Tigges et al. name attention mediation as their next work (agent-read). In S1's
     judgement a race on this question is likely.

## Top 5 fixes

These are specified in `paper/review/S5_CHANGE_SPEC.md` and in the unsigned draft configs
(`gates.yaml` v2.4.1, `data_pools.yaml` v1.4.1), and written into the nine plan documents. None has
run; your sign-off is pending. After each round, read-only AI checkers re-read all nine documents
against the spec and configs. The last check's five contradictions were corrected as errata
E1–E5 after it ran, so no checker has re-read them. Eleven smaller findings are listed for you in
spec §10.4. Scripted checks pass: 16 document checks plus 7 planted controls, and a threshold
script showing all 30 numeric thresholds of gates v1 are unchanged (20) or kept in `retired:` (10).
No v1 threshold changed. One rule introduced in v2 did: "heads suffice" went from a 90% two-sided
equivalence test to a one-sided 95% bound (erratum E3, flagged).

1. **A test that can come out either way.**
   - Heads, MLP neurons and same-space PLS/PCA directions are compared at matched rank, at one rank
     r*, with Holm correction.
   - "Heads suffice" is one-sided (erratum E3), so heads beating neurons is a valid verdict, and the
     verdicts are mutually exclusive.
   - Planted test cases O1–O3 must be classified correctly, or the test is void. Nulls must fail.
   - Every branch can be reported.
   - Fork A is withdrawn.
2. **Rivals and a head-level baseline first.**
   - LU-KV + EA is a mandatory rival. DuoAttention runs with released and on-the-fly gates and is
     reported by the fraction of entries removed. KVzip and KVzip+ are rivals.
   - A Step 0 subset search will give a lower bound on recoverability. Its procedure and its
     "recoverable" share are unset; both are due before week 3.
   - The best rival is fixed on pool G (selection rule unset) and measured once on pool P.
3. **The oracle is to be certified against the harness.**
   - G1b is specified, not run; it is scheduled for Phase 0 week 3.
   - Token segments P/C/Q/A, with Q and A recomputed under the mask.
   - Method keep-set labels come from the harness's teacher-forced pass. Replay labels count only
     after G1b passes.
   - G3b splits direct from relayed damage.
4. **Gates and data hygiene, in draft.** `gates.yaml` records 60 changes (counted), each with a
   source; thresholds change only as listed in the spec.
   - Decisions use CI bounds (except G0, which compares full-set scores), power-based n, Holm
     correction within a gate, and a named null or planted fault per gate. G7's null is still unset.
   - An unset value may not be evaluated. The harness that will enforce this is not written yet.
   - The trigger rules are to be fixed before the week-3 pilot; all are unset now.
   - Pool P gets a single look, and pool-G gates get at most two looks with a Bonferroni correction
     (a lead proposal).
   - A gate whose null passes, or whose planted fault is not caught, is void. A repaired control
     is re-read on unused reserved items, with at most two repairs (a lead proposal).
   - The Axis-2 verdicts are mutually exclusive and are read in a pre-declared primary band.
   - The best rival is chosen on one half of pool G and read on the other.
   - Pools E/G/D/P are defined and must be frozen by content hash before Phase 0; every hash is
     null now. Each fitted object and design choice maps to one pool, with the G0 carve-out.
5. **Phase 0 reordered, sprawl cut.**
   - Weeks 1–2: G0, G1, G2 coverage. Week 3: G1b, G3b, the G4-residual pilot and Step 0. Week 4: the
     G3 pilot. Week 5: decision meeting.
   - The decisive G3 test runs in Phase 1.
   - Baselines are cut to 8.
   - Nulls and controls are never the cut.

## Updated venue recommendation

- **NeurIPS 2027 main track** (deadline about early May 2027, estimated). Only under a Phase 0
  trigger drafted in `gates.yaml` v2.4.1; it is unsigned, and its quantities stay unset until before
  week 3 (the floor's definition until week 1). The three conditions:
  - (i) on pool G, the best-rival residual exceeds the measured fp16 floor by a pre-set margin in at
    least 2 task families with reachable n;
  - (ii) Step 0 shows the residual is recoverable;
  - (iii) a testable neuron arm remains (communities not required).
- **Odds** (AI council judge's judgement, not data; base acceptance rate not verified):
  - about 10–20% overall;
  - about 25–35% if a neuron effect survives the head and PLS arms and replicates;
  - under 10% for "rivals suffice" with communities untestable.
- **Otherwise:**
  - **TMLR** (best fit, council judgement);
  - **ICLR 2028** (late September 2027, estimated), with 16k / LongBench and a second model family;
  - an **ICML 2027 workshop** (date not announced) on the rival-repair table plus the coverage
    measurement. Publishing early is your call.

## Your decisions, in order

1. Confirm the reframed central claim (an audit, not a method claim) and the conditional venue
   rule.
2. Sign `gates.yaml` v2.4.1, then set each unset value by its deadline:
   - week 1: the noise floor's definition, the residual endpoint and the margin's form (before the
     floor is measured); the G1b anchor tolerance (before the smoke test); the G2 floor, primary
     statistic and null-failure criterion (before any G2 result);
   - before week 3: the other trigger rules, the power rule and item margin, the Axis-2 item set,
     the best-rival rule, and the Step 0 procedure (not yet designed);
   - before week 4: δ, the recovery floor, the r* rule, the band rule and the primary band;
   - before pool P opens: the decisive test's null-failure criterion, the strata and the source of n.
3. Freeze the data pools by hash before Phase 0.
4. Confirm KVzip+ replacing KeyDiff, the Phase 0 displacement list, R1–R61 and errata E1–E5, and
   decide the eleven items listed in spec §10.4.
5. Provide SSH access to the V100s. A Linux host with at least 128 GB of RAM is needed only if
   targeted discovery becomes necessary (S3 estimate: ≈ 70–100 GB with 10 workers).
6. Fetch the blocked full texts, and ask the LU-KV authors which model and data built their curves.
7. Decide whether to push the review branch (a process point from the lead, not from S1–S5).

## Sources that did not load, and work stopped early

- **OpenReview (403):**
  - note endpoints for t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev and Afterglow (w2RJU9nP89);
  - full texts of SWIFT, *How Active Readout Paths…*, *Binding Breaks First*, *What Survives
    Eviction?*, BridgeBench, *Evicted Blind*, *Functional Attention Heads*, QueryLens, OCP and KVgrad;
  - the anchor paper's forum (eU753ZhN5y), read by one checker and blocked for another.
- **Other search services:** Google Scholar (403); DBLP (bot check); Semantic Scholar (429 on most
  calls); one arXiv export-API batch.
- **PyTorch build script (404):** sm_70 support in PyTorch ≥ 2.14 is unverified.
- **Research Desk checkers:** in Stage 1 the local one failed to start and the hosted one was rate
  limited. In this session the reference-lookup server failed to connect (session notice, recorded
  in NOTES.md).
- **Stopped early:**
  - three Stage 1 sweeps (time-box);
  - the Stage 3 verification, at your request, after 106 checker runs; one agent then finished the
    remaining 17 claims.
