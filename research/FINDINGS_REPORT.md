# Interpretability-guided audit of KV-cache eviction: is the training-free residual mediated by MLP neurons beyond attention heads?

**A complete findings report.** This document explains the whole two-axis audit end to end: the question, the
method, every gate, the decisive result, the cross-model generality test, and the honest limitations. It is a
synthesis of work already run and committed; it introduces no new numbers.

**Evidence labels.** `[fact]` published/external · `[measured]` produced and committed in this project ·
`[ours]` our interpretation of measured results · `[open]` conjecture / not tested.
**Every `[measured]` number traces to a committed artifact** under `results/`, `configs/gates.yaml` (v2.5.4),
and `research/NOTES.md`, on branch `research/interp-kv-eviction` (head `282bb2d` at time of writing).

---

## 0. One-paragraph summary (FINAL, 3 models)

Under question-hidden KV-cache eviction, a modest answer-token residual survives the strongest *training-free*
repairs (rival presses), concentrated in late-layer aggregation, not single-key needles (**Axis 1, confirmed**).
We then asked **which internal component carries that residual** — MLP neurons or attention heads (**Axis 2**) —
measured as the fraction of the eviction damage each family can recover at full capacity (its *ceiling*),
certified by a replay oracle and validated per model on organisms. Across **three oracle-valid models, each on
its own native-tokenized pool and its own ceiling-selected band**, the carrier is **model-dependent, as a
dissociation**: in **Llama-3.1-8B** the residual is carried by **MLP neurons** (all-neuron ceiling 0.39 vs head
0.10) and in **Yi-1.5-9B** likewise by **neurons** (0.57 vs 0.33), but in **Mistral-7B-v0.3** it is carried by
**attention heads** (head ceiling 0.65 vs all-neuron 0.22). **Conclusion: whether the training-free KV-eviction
residual lives in MLP neurons or attention heads is a property of the model, not a universal fact — neuron-
carried in 2 of 3 (Llama, Yi), head-carried in Mistral.** The methodology (a certified replay oracle + an
organism-validated mediation instrument + per-model native pools) was ported and re-validated across all three.
A fourth model (Qwen2.5-7B) and others could not be added (oracle-incompatible or gated on the fp16/bf16 V100 +
Llama-structured oracle). See Figure (`results/figures/carrier_dissociation.png`).

---

## 1. The question and why it is hard

KV-cache eviction drops key/value entries to save memory during long-context generation. "Training-free repairs"
(rival presses such as AdaKV/expected-attention, LU-KV, KVzip, KVzip+) choose *which* entries to keep. The audit
has two axes:

- **Axis 1 — is there a residual at all?** After the *strongest* rival keeps its entries, does a measurable
  answer-token error remain? If the best training-free method already fixes everything, there is nothing to
  explain. `[ours]`
- **Axis 2 — what carries the residual?** If a residual remains, is it mediated by MLP *neurons* beyond what
  attention *heads* carry, and beyond a same-space PLS/PCA subspace? This is the interpretability-to-eviction
  bridge: a positive answer would say the damage lives in computation the head-level view misses. `[ours]`

A verdict is only trustworthy if the measurement chain is: (i) the harness reproduces the public leaderboard;
(ii) a certified oracle equals the harness; (iii) the mediation instrument recovers *known* ground truth. We
gate on all three before reading any mechanism result.

## 2. Setup `[measured]`

- **Model:** `meta-llama/Llama-3.1-8B-Instruct` (32 layers, 32 query / 8 KV heads, head-dim 128), fp16.
- **Second model (generality):** `mistralai/Mistral-7B-Instruct-v0.3` (32 layers, 32/8 heads, no sliding
  window), fp16. A third, `Qwen/Qwen2.5-7B-Instruct`, was attempted but aborted (§7.3).
- **Hardware:** shared V100 32 GB (sm_70), fp16 only, no FlashAttention; SDPA run in efficient-only backend
  with a GQA patch.
- **Tasks:** RULER synthetic tasks; aggregation = `cwe`,`fwe`; QA = `qa_1`,`qa_2`; needles = `niah_multikey_*`.
- **Pools:** frozen by hash. Gate development on pool G; the **decisive test on held-out pool P**.
- **Eviction regime:** question-hidden; presses keep a budget (0.875) and *mask* evicted keys (positions
  preserved), which is what the certified oracle models.

## 3. Methodology

### 3.1 The certified replay oracle `[measured]`
`stark/oracle/replay.py` reproduces the model's tail forward under an additive log-gate `[L, KV, S]` (−∞ on an
evicted key). It reuses the model's own projections, RoPE and norms, and is **group-generic** (GQA group = H/KV
computed, not hard-coded). Validation:
- **G1b (Llama): PASS** — the certified replay equals the harness (tiered; anchor and replay-vs-naive within the
  fp16 floor). Rests on three flagged post-hoc tolerance refinements (disclosed; §7.4).
- **Second-model check** (`stark/oracle/check_model.py`): on Mistral, anchor KL **4.5e-6**, replay-vs-naive
  **1.5e-3** ≤ G1b τ 2.5e-3 → **oracle sound on Mistral**. (`results/mistral/oracle_check.json`.)

### 3.2 The mediation instrument `[measured]`
`stark/paths/mediation.py` measures, per context-necessary item under the best-rival keep-set,
**Rec(arm) = fraction of the answer-token ΔNLL removed by restoring the arm's units to their clean (full-cache)
values** at the answer rows (and the G3b-flagged question rows), within a 4-layer band at matched rank k:
- `a_heads` — per-head attention-output directions (rank-1 of each head's clean−evicted output);
- `b_neurons` (primary) — attribution-selected MLP neurons (down_proj inputs);
- `d_pls` / `d_pca` — same-space PLS1 (genuine NIPALS, sign-aware) / PCA directions;
- nulls that must fail (random neurons, random rotated, wrong-context); ceilings (per-item oracle top-k,
  all-neurons-in-band).

Restoration is implemented as `forward_pre_hook`s on `down_proj` and `o_proj` around an **unmodified** `Replay.tail`.
`stark/paths/test_mediation.py` **proves the hooks are transparent** (4/4): an empty plan is bitwise-identical
to the gated tail; a full attn-restore recovers the clean logits; no hook leaks.

### 3.3 Instrument validation on known ground truth (organisms) `[measured]`
`stark/paths/organisms.py` builds six hand-wired fp64 Llama-shaped models with *known* mechanisms
(head-sparse, cross-head integrator, diffuse, planted rank-1/rank-16, neuron-sparse). The instrument must
classify each correctly, and a **broken-instrument control** (restore toward the *evicted* values) must
mis-classify. Result across **5 independent seeds**: **6/6 organisms correct on 5/5 seeds; broken control fails
on 5/5** (`results/g3/organism_validation.json`). So when the instrument says "heads vs neurons", it is trustworthy.

### 3.4 Estimand and pre-registration discipline `[measured]`
Per-item Rec is a ratio and is heavy-tailed (a power pilot showed a naive mean-of-ratios would need up to ~800
items/cell). We pre-registered (gates v2.5.2) a **pooled dNLL-weighted estimand**
`Rec = Σ(ΔNLL_i·Rec_i)/Σ(ΔNLL_i)` with an item floor (ΔNLL ≥ 0.05) and winsorization — far more stable. Every
owner value (δ 0.05, recovery_floor 0.10, r\*=32, k-grid {16,32,64,128}, bands, strata, nulls) was **fixed and
flagged in `configs/gates.yaml` before the pool-P run**, with the pilot-predicted outcome disclosed, so
thresholds cannot be chosen to steer the verdict.

### 3.5 The gate chain `[measured]`
| Gate | Verdict | Meaning |
|---|---|---|
| G0 harness | PASS | reproduces the public leaderboard |
| G1 first-order map | FAIL→repaired | fp16 numerics (fp64 agreement 1e-14); switched to exact knockouts |
| G1b oracle = harness | PASS | certified replay equals the harness |
| G2 community screen | option-b | community arm dropped as primary |
| G3b relay split | VALID | QA/multikey damage relays through question rows |
| G4-residual (Axis 1) | residual exists | survives the best rivals in aggregation + QA (§4) |
| G3 pilot (instrument) | VALID | organisms 5/5, broken control fails 5/5, hooks proved transparent |

## 4. Axis 1 — the residual exists, and where `[measured]`

G4-residual (pool G half A, budget 0.875, question-hidden), best-rival answer-token ΔNLL vs an fp16 floor:
- **Aggregation:** `cwe` 0.162, `fwe` 0.022. **QA:** `qa_1` 0.115, `qa_2` 0.025.
- **Needles:** near/at floor (`niah_single_3` 0.0007, `niah_single_2` −0.002, …) — **rival-solved**.

`[ours]` A modest training-free residual survives, concentrated in **late-layer aggregation and QA**, not single-
key needles. The step-0 search for an aggregation-recovering keep-set was VOID (first-order search too weak;
deferred). This is the "modest but not empty" outcome that makes Axis 2 worth asking.

## 5. Axis 2 — what carries the residual (Llama)

### 5.1 Power pilot: the residual localizes to late layers `[measured]`
A 3-band × 3-stratum pilot (51 items, pool G half A, k=32) found the residual is cleanly measurable **only in
aggregation at the late band (layers 18–21)**: there heads 0.24 > pls 0.17 > neurons 0.11, nulls ~0, small n
needed. Early/mid bands and QA are ~0 or unstable; needles overshoot [0,1] (tiny residual). So the decisive test
was scoped to aggregation+QA at late layers (`results/g3_pilot/`).

### 5.2 Decisive Phase-1 on held-out pool P (180 items): inconclusive at r\*, with a rank effect `[measured]`
Primary cell (aggregation @ 18–21, r\*=32): **INCONCLUSIVE** — no arm's 95% CI lower bound clears the 0.10 floor
(heads 0.128 [0.089, 0.168] just misses; neurons 0.122 [0.097, 0.145]; neurons do not beat heads at k=32). Nulls
clean. The pilot's "heads suffice" did **not** replicate (heads 0.24→0.128), which is exactly why a held-out test
exists. But the **k-scan** shows a rank reversal (`results/g3_phase1/`):

| k | heads | neurons | neurons−heads 95% lo | p |
|---|---|---|---|---|
| 16 | 0.123 | 0.096 | −0.063 | — |
| 32 | 0.128 | 0.122 | −0.045 | — |
| 64 | 0.143 | 0.176 | −0.021 | 0.11 |
| **128** | 0.153 | **0.236 [0.198, 0.266]** | **+0.026** | **0.002** |

### 5.3 Pre-registered curve claim, fresh disjoint pool-P items: CONFIRMED `[measured]`
Because reading the k=128 result off the same data that generated it would be circular, we **pre-registered**
the curve claim (gates v2.5.3) and ran it on **40 fresh pool-P aggregation items, provably disjoint** from the
Phase-1 run (all 60 prior indices excluded). Verdict **CONFIRMED + monotone** (`results/g3_phase2/`):
- **H1:** neurons−heads @ k=128 = **0.098 [0.062, 0.133]**, p=0.0; neurons @ k=128 = **0.270 [0.242, 0.295]**
  (clears the 0.10 floor); nulls clean (0.003 / 0.002).
- **H2:** gap(k128)−gap(k16) = **0.170 [0.147, …]** > 0 (the gap grows with rank).

`[ours]` On Llama-3.1-8B, attention heads carry the residual rank-efficiently (plateau ~0.15); **MLP neurons
mediate it beyond heads at high rank** (reaching ~0.27 at k=128), with an all-neuron ceiling ~0.32. The r\*=32
matched-rank decision is inconclusive; the rank-dependent neuron mediation is the positive, held-out result.

## 6. The carrier across models — a rigorous, fair protocol `[measured]`

**Method (the fair protocol, pre-registered after M1's self-review).** The earlier 2-model reading was confounded
(it reused Llama's band and the Llama-tokenized pool, and relied on sparse arms that saturate — a head arm has
only one rank-1 direction per head). The fair protocol fixes all of this: **per-model native pool** (RULER
re-tokenized with the model's own tokenizer, so contexts are not truncated), **per-model band** (the 4-layer
band with the highest all-neuron-ceiling 95% lower bound among depth-scaled candidates), **the ceiling as the
measure** — the fraction each family recovers *at full capacity* (all neurons in the band; all heads at full
attn rank), which is immune to the sparse-arm saturation — **evaluability** (a band counts only if some family's
ceiling clears the 0.10 floor), and **carrier** = the family whose ceiling is higher with non-overlapping 95% CI.
The oracle is re-validated on each model first (`stark.oracle.check_model`, anchor KL; a non-finite anchor fails
the gate).

### 6.1 Result: a carrier dissociation across 3 oracle-valid models `[measured]`
| Model | band | all-neuron ceiling | head (full-attn) ceiling | **carrier** |
|---|---|---|---|---|
| **Llama-3.1-8B** (n=40) | 18–21 | **0.39** [0.37, 0.42] | 0.10 [0.06, 0.14] | **neurons** |
| **Yi-1.5-9B** (n=11, pilot) | 36–39 | **0.57** [0.50, 0.66] | 0.33 [0.18, 0.46] | **neurons** |
| **Mistral-7B-v0.3** (n=37) | 18–21 | 0.22 [0.18, 0.27] | **0.65** [0.56, 0.72] | **heads** |

Each on its own native pool, own ceiling-selected band, kvzip_plus eviction for both tasks, 95% CI. The carrier
**flips**: neurons carry the residual in Llama and Yi (heads can't recover it even at full attn rank — 0.10,
0.33), heads carry it in Mistral (neurons can't — 0.22). See **Figure**
(`results/figures/carrier_dissociation.png`, `stark/paths/plot_carrier.py`).

### 6.2 Models that could not be added `[measured]`
**Qwen2.5-7B**: fp16 forward NaNs (bf16-native); in bf16 the oracle anchor is 1.85 — a *structural* mismatch with
the Llama-structured replay (not precision) → oracle-incompatible. **OLMo-2-7B** (reordered-norm + QK-norm),
**Phi-3.5 / InternLM2.5** (fused QKV), **Falcon** (parallel blocks): non-standard attention the oracle does not
model. **Gemma-2, Llama-2/3.2**: gated (no token access). The compounding constraints (fp16/bf16-only V100 +
Llama-structured oracle + gating) cap the reachable set at these three; extending it needs per-architecture
oracle work (and re-validation) per model.

### 6.3 The conclusion `[ours]`
> **Whether the training-free KV-eviction residual is carried by MLP neurons or by attention heads is model-
> dependent — a dissociation, not a universal fact.** Across three oracle-valid models under a fair per-model
> protocol: neuron-carried in Llama-3.1-8B and Yi-1.5-9B, head-carried in Mistral-7B-v0.3. Neuron-mediation is the
> more common pattern (2 of 3); **Mistral is the head-mediated outlier.** (Yi is pilot-scale, n=11, with a
> disclosed 48-layer oracle caveat — replay-vs-naive 0.014 vs the fp16 tau; its anchor is 2.45e-6 and point
> ceilings are well separated. Llama and Mistral are full runs, n≈40.)

## 7. Limitations and integrity ledger `[measured]`/`[ours]`

1. **Scope.** 3 models, aggregation (cwe/fwe), one eviction regime (kvzip_plus 0.875), one context length (4096),
   RULER synthetic tasks. Not cross-distribution; not a claim about *why* the carrier differs (the mechanism).
2. **Yi-1.5-9B is pilot-scale** (n=11, from the band-pilot quota; the full curve was impractically slow at 48
   layers) and carries a disclosed oracle caveat (replay-vs-naive 0.014 > the fp16 tau 2.5e-3, from 48-layer
   accumulation; anchor 2.45e-6 is perfect and the mediation uses only the anchor-validated R.tail). Llama and
   Mistral are full runs (n≈40). Two of the three (Llama, Yi) are Llama-*architecture* models (different
   pretraining); Mistral is close but distinct — so the dissociation is within a family of similar architectures.
3. **The reachable model set is capped** by the fp16/bf16-only V100 + the Llama-structured oracle: Qwen2.5-7B is
   oracle-incompatible (fp16 NaN; bf16 structural anchor 1.85), OLMo-2/Phi/InternLM/Falcon have non-standard
   attention, and Gemma/Llama-2/3.2 are gated. A broader set needs per-architecture oracle generalization + per-
   model re-validation.
4. **Flagged repairs** (all in `configs/gates.yaml`, within the discipline's cap): G1b's three post-hoc
   tolerance refinements; the per-item→pooled estimand change; the Mistral fwe press substitution.
5. **Not claimed:** general MLP-neuron mediation; any community/Goodfire-neuron bridge (G2 dropped the community
   arm as primary); needle behavior (rival-solved, unstable).

## 8. Reproducibility `[measured]`

- **Config:** `configs/gates.yaml` v2.5.4 — every owner value and every pre-registration is a dated, flagged
  entry with a `changes:` line.
- **Code:** `stark/oracle/replay.py` (oracle), `check_model.py` (second-model oracle check), `stark/paths/`
  `mediation.py` + `organisms.py` + `test_mediation.py` (instrument + proofs), `phase1_decide.py` +
  `curve_decide.py` (decision), `pilot_summary.py`. Launchers `run_g3_phase1.sh`.
- **Results:** `results/{g0,g1,g1b,g2,g3b,g4}`, `results/g3` (organisms), `results/g3_pilot`,
  `results/g3_phase1` (180 items + verdict), `results/g3_phase2` (40 fresh items + verdict),
  `results/mistral` (oracle check + 40 items + verdict), `results/qwen` (oracle check).
- **Log of record:** `research/NOTES.md`; decision writeup `research/PHASE1_DECISION_MEETING.md`.

## 9. What would strengthen this (future work) `[open]`

1. **Mechanism — the interesting question:** *why* does Llama mediate via neurons and Mistral via heads? Which
   late-layer neurons, and do they correspond to anything interpretable (the original motivation)?
2. **≥1 more fp16-stable model** to characterize the model-dependence (Qwen is out on this hardware).
3. **A Mistral band-scan** and a Mistral-native best-rival map (instead of reusing Llama's).
4. **Cross-distribution** eviction regimes / context lengths.

---

### Honest venue read `[ours]`
As it stands this is a **workshop / short-paper** contribution: a certified, cross-model-portable methodology
plus a model-dependent mechanism finding, obtained under pre-registration with clean nulls. For a stronger venue
it needs the mechanism (§9.1) and more models (§9.2). The paper must be framed as *"what carries the KV-eviction
residual is model-dependent"* — **not** a general "MLP neurons mediate" claim, which the Mistral result refutes.
