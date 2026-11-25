# Phase 0/1 Decision Meeting — the two-axis KV-eviction audit result

**Status:** Phase 0 and the Phase-1 decisive test are complete. This document converts the empirical gate
verdicts into a go / no-go and a venue framing. It is a synthesis, not new analysis; every number traces to a
committed artifact. **Claim labels:** `[fact]` = published/external; `[measured]` = produced and committed in
this project; `[ours]` = our interpretation of measured results; `[open]` = conjecture / not yet tested.

Sources for every `[measured]` claim: `research/NOTES.md`, `configs/gates.yaml` (v2.5.2), `results/g3_phase1/
g3_phase1_verdict.json`, `results/g3_pilot/`, `results/g4/`, `results/{g0,g1b,g2,g3b}/`.

---

## 1. The question we set out to answer

The audit asked, on Llama-3.1-8B-Instruct under question-hidden KV-cache eviction, two things (S5 §1):
- **Axis 1:** does a real answer-token residual survive the *strongest training-free* repairs (rival presses)?
- **Axis 2 (the decisive one):** is that residual *mediated by MLP neurons beyond attention heads*, and beyond
  a same-space (PLS/PCA) subspace? This is the interpretability-to-eviction bridge the project is built on.

A verdict only counts if the measurement chain is trustworthy: the harness reproduces the leaderboard, the
certified oracle equals the harness, and the mediation instrument recovers known ground truth.

## 2. What the gate chain established (all `[measured]`)

| Gate | Verdict | One-line meaning |
|---|---|---|
| G0 harness | PASS | our harness reproduces the public leaderboard numbers |
| G1 first-order map | FAIL → repaired | fp16 numerics, not logic (fp64 agreement 1e-14); switched to exact knockouts |
| G1b oracle = harness | PASS | the certified replay oracle equals the harness (rests on 3 flagged post-hoc tolerance refinements — disclosed) |
| G2 community screen | option-b | community arm dropped as a primary; heads/neurons/PLS kept |
| G3b relay split | VALID | QA/multikey damage relays through question rows — so those are scored at Q positions too |
| G4-residual (Axis 1) | residual exists | a real residual survives the best rivals in **aggregation (cwe 0.162, fwe 0.022) and QA (qa_1 0.115)**; most single-key **needles are rival-solved** (≈floor) |
| G3 pilot (instrument) | VALID | 6/6 hand-built organisms classified on 5/5 seeds; broken-instrument control fails 5/5; restoration hooks proved bitwise-transparent |

**Axis 1 answer `[ours]`:** yes — a modest training-free residual survives, and it lives in **late-layer
aggregation and QA**, not in single-key needles. This is the "modest but not empty" outcome the plan predicted.

## 3. The decisive Phase-1 test (Axis 2) — held-out pool P, 180 items

Signed design *before* the run (gates v2.5.2, flagged): pooled dNLL-weighted Rec; item floor 0.05; winsorise
[-0.5,1.5]; decision at **r\*=32**; k-scan {16,32,64,128} in the primary band; strata aggregation + qa
(needles dropped); primary cell = aggregation @ layers 18–21; recovery_floor 0.10; δ 0.05.

### 3a. Pre-registered headline verdict: **INCONCLUSIVE** `[measured]`
In the primary cell at r\*=32, **no arm's 95% CI lower bound clears the 0.10 recovery floor**:

| arm | pooled Rec @ r\*=32 | 95% CI |
|---|---|---|
| heads | 0.128 | [0.089, 0.168] — lower bound **just** misses 0.10 |
| neurons | 0.122 | [0.097, 0.145] |
| pls | 0.109 | — |

neurons−heads lower bound = −0.045 (neurons do not beat heads at k=32). Nulls are dead clean
(random_neurons 0.0004, random_rotated 0.0001). All six cells are inconclusive at r\*=32. The pilot's
"heads suffice" (heads 0.24 on pool-G half A) **did not replicate** on held-out P (heads 0.128) — the pilot
was optimistic at small n. Per the pre-registered rule, inconclusive = **no claim in either direction**.

### 3b. Pre-registered secondary (k-scan): a real rank-dependent effect `[measured]`
Primary cell, aggregation @ 18–21, varying matched rank k:

| k | heads | neurons | neurons−heads (95% lo) | p |
|---|---|---|---|---|
| 16 | 0.123 | 0.096 | −0.063 | — |
| 32 | 0.128 | 0.122 | −0.045 | — |
| 64 | 0.143 | 0.176 | −0.021 | 0.11 |
| **128** | 0.153 | **0.236 [0.198, 0.266]** | **+0.026** | **0.002** |

Heads plateau ~0.15; neurons grow with rank and at **k=128 significantly exceed heads** (p=0.002) and clear
the floor. All-neuron ceiling = 0.32 (heads cap ~0.15). `[ours]` The recoverable residual is **rank-dependent**:
attention heads carry it rank-efficiently; **MLP neurons carry residual beyond heads, but only at high rank
(k≥64–128)** — they are less rank-efficient, not absent.

### 3c. Why the headline is "inconclusive", not "neurons beyond heads"
`r*=32` was signed and disclosed *before* the run; the pilot-predicted outcome ("heads suffice") was recorded
in `gates.yaml` beforehand. At r\*=32 the data are inconclusive. The *same data* read at r\*=128 would say
"neurons beyond heads". Reporting the k=128 result as the headline would be choosing the rank after seeing the
data. Pre-registration is exactly why the headline is the inconclusive r\*=32 verdict, and the k=128 neuron
effect is a **disclosed, pre-registered secondary observation** — strong enough to report, not strong enough to
be the claim.

## 4. What we can and cannot defend

**Defensible `[measured]`/`[ours]`:**
1. A real, modest answer-token residual survives the strongest training-free KV-eviction repairs, concentrated
   in late-layer aggregation and QA, not single-key needles.
2. At a matched low rank (k=32) no sparse arm (heads, neurons, PLS) recovers that residual past a 0.10 floor on
   held-out data — the residual is **not cleanly low-rank-recoverable** at the pre-registered budget.
3. The recovery is **rank-dependent**: heads are rank-efficient and plateau (~0.15); MLP neurons overtake heads
   and significantly exceed them at k=128 (p=0.002), with an all-neuron ceiling of ~0.32.
4. The whole chain is certified: harness = leaderboard, oracle = harness, instrument recovers known organisms,
   nulls are clean.

**Not defensible / must not claim:**
- A clean "MLP neurons mediate the residual beyond heads" at the pre-registered decision point (it is
  inconclusive there). `[measured]`
- Anything about needles (rival-solved, residual ≈ floor, Rec unstable). `[measured]`
- Generalisation beyond this model / these RULER tasks / this eviction regime. `[open]`
- A community/Goodfire-neuron bridge (G2 dropped the community arm as primary). `[measured]`

## 5. Venue framing — options

| Framing | Thesis | Risk | Fit |
|---|---|---|---|
| **A. Rank-efficiency of mediation (recommended)** | *The training-free KV-eviction residual is modest, late-layer, and rank-efficiently carried by heads; MLP neurons mediate it only at high rank.* Lead with the certified methodology + the rank-dependent k-scan. | honest "inconclusive-at-r\*" headline needs careful framing as a **finding**, not a null result | interpretability / efficient-ML workshop or short paper; a rigorous negative-with-structure |
| **B. Methods-first** | *A certified oracle + organism-validated mediation instrument for auditing KV-eviction damage*, with this audit as the worked example. | undersells the empirical result | MLSys / methods track |
| **C. Hold for a stronger result** | run the follow-ups (§6) first, aim for a clean primary verdict | more compute, may still be inconclusive | top venue, higher bar |

`[ours]` **Recommendation: A**, with the methodology of B as the backbone. The result is a genuine,
rigorously-obtained, nuanced finding; its credibility *is* the pre-registration and the clean nulls. A
negative-at-r\* with a disclosed significant rank effect is more publishable, and more honest, than a strained
positive.

## 6. Follow-ups that would strengthen a submission (`[open]`, each cheap–moderate)

1. **Resolve the rank question properly:** re-pre-register with r\* as a *curve* claim (is neurons−heads > 0
   monotone in k, significant by k=128, across bands/strata?) rather than a single-k decision. The current data
   already suggest yes in aggregation@18-21; confirm on a fresh pool-P slice so it is pre-registered, not
   post-hoc.
2. **A second model** (e.g. another 8B instruct) to test generality of the rank-dependence.
3. **The G3 secondary gates** (G3_heads_secondary incremental-R², G3_concentration) for convergent evidence.
4. **Mechanism:** which late-layer neurons, and do they correspond to anything interpretable (the original
   Goodfire-community motivation) — currently unanswered (G2 dropped the community arm as primary).

## 6b. UPDATE 2026-11-25 — follow-up §6.1 done: the curve claim CONFIRMED `[measured]`

Follow-up #1 was executed: the high-rank neuron effect was **pre-registered as a primary claim** (gates v2.5.3,
committed `cb0adc2` *before* any new data) and tested on **40 fresh pool-P aggregation items disjoint from the
phase-1 run** (all 60 phase-1 indices excluded; `results/g3_phase2`, `stark.paths.curve_decide`).

**VERDICT: CONFIRMED + monotone** (n=20 above floor):
- H1: neurons−heads @ k=128 = **0.098 [0.062, 0.133]**, p=0.0; neurons @ k=128 = **0.270 [0.242, 0.295]** (clears
  the 0.10 floor); nulls clean (0.003 / 0.002). 
- H2: gap(k128)−gap(k16) = **0.170 [0.147, …]** > 0 (gap grows with rank).
- Stronger than the phase-1 secondary (b−a lower 0.062 vs 0.026). 

So Axis 2 is no longer "inconclusive with a disclosed secondary" — it is a **primary, pre-registered, held-out
positive**: *MLP neurons mediate the KV-eviction residual beyond attention heads at high rank, monotone in
rank.* The r\*=32 matched-rank decision remains inconclusive (the low-rank story coexists). Scope still
within-pool-P-family / one model (cross-model = follow-up #2).

## 6c. UPDATE 2026-11-25 — follow-up #2 (generality across models): MODEL-DEPENDENT `[measured]`

The confirmed Llama effect was tested on a second model. Results:
- **Mistral-7B-v0.3** (oracle re-validated, anchor 4.5e-6; same pre-registered H1/H2, gates v2.5.4): **NOT
  CONFIRMED** — 2-task aggregation (cwe+fwe, n=31): neurons−heads @ k=128 = +0.023 [−0.058, 0.103], **p=0.31**
  (not significant); neurons and heads are comparable, *not* Llama's significant neuron-dominance. `results/mistral`
- **Qwen2.5-7B**: aborted — fp16 overflow on V100 (its HF forward NaNs; a Qwen-bf16-vs-fp16 issue, not our
  bug). Not viable on this hardware without bf16/fp32 + re-validation. `results/qwen/oracle_check.json`

**So the high-rank neuron mediation does NOT generalize: it is present in Llama-3.1-8B and absent in
Mistral-7B-v0.3 — the mechanism of the training-free KV-eviction residual is MODEL-DEPENDENT.** The methodology
(certified oracle, organism-validated instrument) ported and re-validated across models cleanly where the
hardware allowed.

## 7. The decision (final)

- **Axis 1:** CONFIRMED (modest residual, late-layer aggregation + QA). `[measured]`
- **Axis 2:** **MODEL-DEPENDENT.** CONFIRMED on Llama-3.1-8B (pre-registered, held-out, p=0.002, monotone in
  rank); NOT CONFIRMED on Mistral-7B-v0.3. On Llama the matched-rank r\*=32 decision is itself inconclusive;
  the positive is the rank-dependent neuron mediation. `[measured]`
- **Go/no-go:** GO to write-up, but reframe from "neurons mediate the residual" to **"whether heads or neurons
  carry the training-free KV-eviction residual is model-dependent"** — a nuanced, honest finding backed by a
  certified cross-model methodology. Honest venue read: **workshop / short paper** scale as-is (model-dependence
  on n=2 + the methods contribution). For a stronger venue you'd want (a) a mechanism for *why* the models
  differ, and (b) ≥1 more fp16-stable model to characterize the pattern. Do NOT claim general neuron mediation.
- **Integrity ledger:** disclose in limitations — G1b's 3 tolerance refinements; the per-item→pooled estimand
  change; Mistral fwe used a substitute press (kvzip_plus; lukv has no Mistral budget curve); Mistral band 18-21
  carried over from Llama (no Mistral band-scan); Qwen could not be run (fp16).
- **Integrity ledger carried forward:** G1b's 3 tolerance refinements and the G3 estimand change (per-item →
  pooled) are flagged repairs within the cap; disclose both in any write-up's limitations.

*Prepared from the committed Phase-0/1 artifacts; no new computation. See `research/PUBLICATION_STRATEGY.md`
and `research/EXPERIMENTAL_PLAN.md` for the pre-audit plan this result updates.*
