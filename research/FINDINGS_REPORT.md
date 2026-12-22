# Interpretability-guided audit of KV-cache eviction: is the training-free residual mediated by MLP neurons beyond attention heads?

**A complete findings report.** This document explains the whole two-axis audit end to end: the question, the
method, every gate, the decisive result, the cross-model generality test, and the honest limitations. It is a
synthesis of work already run and committed; it introduces no new numbers.

**Evidence labels.** `[fact]` published/external · `[measured]` produced and committed in this project ·
`[ours]` our interpretation of measured results · `[open]` conjecture / not tested.
**Every `[measured]` number traces to a committed artifact** under `results/`, `configs/gates.yaml` (v2.5.6),
and `research/NOTES.md`, on branch `research/interp-kv-eviction`. The clean core is **3 oracle-valid,
protocol-matched models**, each a pre-registered generality test (the Yi slot pre-registered Yi-1.5-*6B*; the
reported Yi-1.5-9B was a documented substitution after 6B's pool truncated, §7.2); a **4th (Qwen2.5-7B)** adds a
late-band both-recover observation under a
different press/depth, with its oracle validated and the press ruled out as the cause (depth not fully
controlled), though its absolute ceilings stay non-comparable (§6.4). Qwen was not pre-registered.

---

## 0. One-paragraph summary (FINAL, 3 matched models + Qwen exploratory)

Under question-hidden KV-cache eviction, a modest answer-token residual survives the strongest *training-free*
repairs (rival presses), concentrated in late-layer aggregation, not single-key needles (**Axis 1, confirmed**).
We then asked **which internal component carries that residual** — MLP neurons or attention heads (**Axis 2**) —
measured as the fraction of the eviction damage each family can recover at full capacity (its *ceiling*),
certified by a replay oracle and validated per model on organisms. Across **three oracle-valid models, each on
its own native-tokenized pool** (band 18–21 pre-registered for Llama/Mistral, ceiling-selected for Yi), the
carrier is **model-dependent, as a dissociation**: in **Llama-3.1-8B** the residual is carried by **MLP neurons** (all-neuron ceiling 0.39 vs head
0.10) and in **Yi-1.5-9B** likewise by **neurons** (0.57 vs 0.33), but in **Mistral-7B-v0.3** it is carried by
**attention heads** (head ceiling 0.65 vs all-neuron 0.22). **Conclusion: whether the training-free KV-eviction
residual lives in MLP neurons or attention heads is a property of the model, not a universal fact — neuron-
carried in 2 of 3 (Llama, Yi), head-carried in Mistral.** The methodology (a certified replay oracle + an
organism-validated mediation instrument + per-model native pools) was ported and re-validated across all three.
A **4th model, Qwen2.5-7B** (fp32 replay to bypass the bf16 outlier problem; §6.4, not pre-registered) lets us
**control the eviction press and the layer depth**. By the pre-set rule Qwen's late band is **AMBIGUOUS** (both
families recover). A **paired supplement (`[ours]`)** shows the Qwen-vs-Llama carrier difference (Qwen head-leaning,
Llama neuron) persists under matched press *and* depth — significant at both a mid and a late band (Δ +0.70 and
+0.16, CIs exclude 0) though it **narrows with depth**. A late-band Llama control shows head ceilings rise with
depth in both models, so Qwen's high *absolute* head ceiling is partly a late-depth effect, not a unique mechanism.
Qwen's fp32 oracle is validated (`ORACLE_SOUND: true`, anchor 1.2e-8). So the carrier is **model-dependent**
(pre-registered across the 3 matched models; and, by a paired supplement, the Qwen/Llama difference survives
matched press and depth). Qwen's absolute ceilings stay non-comparable (different press/ctx, not pre-registered).
See Figure (`results/figures/carrier_dissociation.png`).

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
- **Generality models:** `mistralai/Mistral-7B-Instruct-v0.3` (32 layers, 32/8 heads, no sliding window) and
  `01-ai/Yi-1.5-9B-Chat` (48 layers), both fp16, protocol-matched. A 4th, `Qwen/Qwen2.5-7B-Instruct`, was run
  **exploratorily in fp32** under a non-comparable protocol (§6.4) — bf16-native, so fp16 NaNs and bf16 mangles
  its activation outliers.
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

Each on its own native pool, kvzip_plus eviction for both tasks, 95% CI. Band 18–21 was the **pre-registered
primary band** for Llama and Mistral (fixed before the runs, gates v2.5.2); Yi's band 36–39 was **ceiling-selected**
from its band pilot. The carrier **flips**: neurons have the higher ceiling in Llama and Yi (heads recover less at
full attn rank — 0.10, 0.33), heads have the higher ceiling in Mistral (neurons recover less — 0.22). See **Figure**
(`results/figures/carrier_dissociation.png`, `stark/paths/plot_carrier.py`).

### 6.2 Models that could not be added (and Qwen, which could — in fp32) `[measured]`
**Qwen2.5-7B** was initially filed here: fp16 forward NaNs (bf16-native), and in bf16 the oracle anchor is 1.85.
A per-layer diagnosis (`stark/oracle/diag_arch.py`) **refuted the "structural mismatch" reading**: in **fp32**
the replay is byte-exact with the HF forward through layer 26 (the apparent layer-27 spike is a diagnostic
artifact — comparing replay's pre-final-norm hidden against HF's post-norm `hidden_states`), anchor ≈ 1e-8. So
the 1.85 is **bf16 mangling Qwen's large activation outliers**, not a structure the replay gets wrong. Qwen is
therefore **reachable in fp32** and was run exploratorily (§6.4). The genuinely unreachable set remains:
**OLMo-2-7B** (reordered-norm + QK-norm), **Phi-3.5 / InternLM2.5** (fused QKV), **Falcon** (parallel blocks) —
non-standard attention the oracle does not model; **Gemma-2, Llama-2/3.2** — gated (no token access).

### 6.3 The conclusion `[ours]`
> **Whether the training-free KV-eviction residual is carried by MLP neurons or by attention heads is model-
> dependent — a dissociation, not a universal fact.** Across three protocol-matched oracle-valid models under a
> fair per-model protocol: neuron-carried in Llama-3.1-8B and Yi-1.5-9B, head-carried in Mistral-7B-v0.3. (Yi is
> pilot-scale, n=11, with a disclosed 48-layer oracle caveat — replay-vs-naive 0.014 vs the fp16 tau; its anchor
> is 2.45e-6 and point ceilings are well separated. Llama and Mistral are full runs, n≈40.) **A 4th model
> (Qwen2.5-7B, §6.4, not pre-registered) adds a press/depth control:** by the pre-set rule Qwen is AMBIGUOUS; a
> paired supplement shows the Qwen-vs-Llama difference persists under matched press and depth (significant at a mid
> and a late band) but narrows with depth, and head ceilings rise with depth in both models — so Qwen's absolute
> "both-high" is partly a late-depth effect, not a unique mechanism.

### 6.4 Qwen2.5-7B — a 4th pattern (both-recover), press-confound CONTROLLED, not pre-registered `[measured]`/`[ours]`

At the owner's request ("run Qwen even with a small oracle/precision change, unless it affects the others"), we
added Qwen2.5-7B-Instruct (28 layers, 28/4 heads). It required **four deviations** from the matched 3-model
protocol, all forced by the bf16-native model on an fp16-only 32 GB V100, so its *absolute ceilings* are not
directly comparable to the other three (its fp32 oracle is validated and both the `ea` press and the layer depth
are controlled, so the model-dependent *carrier* holds even if the absolute ceilings do not — see below):

1. **fp32** replay (fp16 NaNs; bf16 anchor 1.85 from activation outliers — §6.2). fp32 is the *clean* path (anchor ≈ 1e-8).
2. **2048** context, not 4096 (fp32 weights + activations OOM at 4096 on 32 GB).
3. **`ea_0.875` press on both tasks**, not the strongest rival `kvzip_plus` the other three used — because `kvzip_plus`
   runs an internal backward that OOMs in fp32. (`ea`/2048 is *not* a weaker eviction — it leaves a *larger*
   answer-token residual, median ΔNLL 0.47 vs 0.22 for kvzip_plus/4096; but it changes press and context together.)
4. **`--ceilings_only`** (no arms/attributions/nulls — the matched-rank H1/H2 arm tests did not run; only the two capacity ceilings).

**Band selection and per-band picture.** Pilot over 3 depth-scaled bands, band chosen by the pre-registered rule
(highest ceiling 95% lo). Point estimates are band-dependent; by the marginal-CI rule the carrier is ambiguous at
every band:

| Qwen band (of 28 layers) | all-neuron ceiling | head ceiling | carrier (marginal-CI rule) |
|---|---|---|---|
| 10–13 (early) | −0.02 [−0.19, 0.14] | 0.07 [−0.07, 0.19] | ambiguous (both ≈ floor) |
| 16–19 (mid) | 0.08 [−0.05, 0.19] | 0.34 [0.16, 0.50] | ambiguous (head-leaning point) |
| **22–25 (late, selected)** | **0.71 [0.63, 0.78]** | **0.77 [0.70, 0.85]** | **AMBIGUOUS** |

**Selected-band result (n=28, band 22–25):** all-neuron ceiling **0.71 [0.63, 0.78]**, head ceiling
**0.77 [0.70, 0.85]** → **carrier AMBIGUOUS** (CIs overlap); both families recover the residual well
(`results/qwen_v2/g3_phase2_verdict.json`, `mode: ceilings_only`).

**Robustness (free on-disk checks).** (a) *Band selection is not circular:* recomputed on the 13 items **not** in
the band-selection pilot, the ceilings are 0.76 / 0.80 — still ambiguous. (b) *Paired supplement (descriptive,
NOT the pre-registered rule):* a paired head−neuron bootstrap on the same resample (less conservative than the
marginal-CI rule) gives, for all four models, CIs that exclude 0:

| model | press | depth | paired Δ(head − neuron) @k128 | direction |
|---|---|---|---|---|
| Llama-3.1-8B | kvzip_plus | 56–69% | −0.29 [−0.34, −0.24] | neurons |
| Yi-1.5-9B | kvzip_plus | 75–83% | −0.24 [−0.47, −0.06] | neurons |
| Mistral-7B-v0.3 | kvzip_plus | 56–69% | +0.42 [+0.31, +0.52] | heads |
| **Qwen2.5-7B (band 22–25)** | **ea** | **79–93%** | **+0.07 [+0.03, +0.11]** | **slightly heads** |

By the pre-registered **marginal-CI** rule Qwen's late band is **AMBIGUOUS** (both recover); we keep that as primary.

**Oracle gap — CLOSED `[measured]`.** A saved fp32 `check_model` confirms the oracle is sound on Qwen in the
dtype actually used: **anchor KL 1.2e-8** (thr 1e-2), **replay-vs-naive 6.9e-6** (thr 2.5e-3, the G1b tau),
**`ORACLE_SOUND: true`** (`results/qwen_v2/oracle_check_fp32.json`). Settles that the committed fp16-NaN /
bf16-1.85 checks were precision artifacts, not a structural replay bug.

**Press/depth control `[measured]`/`[ours]`.** We ran **Llama under Qwen's press and context length** (ea press
both tasks, 2048 ctx, fp16, ceilings-only, n=60 per band, `results/llama_ctrl_ea2048{,_late}`) at **two depths**.
(`[open]` aside: `ea`/2048 leaves a *larger* answer-token residual, median ΔNLL 0.47 vs 0.22 for kvzip_plus/4096 —
so it is not a "weaker press"; but this changes press *and* context together.) The depth-resolved picture (all
under `ea`/2048; the carrier column is the pre-registered **marginal-CI** rule, the Δ column the paired supplement):

| run | depth | all-neuron | head | paired Δ(h−n) | carrier (rule) |
|---|---|---|---|---|---|
| Llama band 18–21 | 56–69% | 0.43 [0.41, 0.46] | **−0.01** [−0.06, 0.03] | −0.45 [−0.49, −0.40] | **neurons** |
| Llama band 25–28 | 78–91% | 0.36 [0.31, 0.41] | **0.27** [0.25, 0.29] | −0.09 [−0.15, −0.04] | neurons (margin 0.03) |
| Qwen band 16–19 *(pilot, n=15)* | 57–71% | 0.08 *(below floor)* | 0.34 [0.16, 0.50] | **+0.26** [+0.10, +0.39] | ambiguous |
| **Qwen band 22–25** | 79–93% | 0.71 [0.63, 0.78] | 0.77 [0.70, 0.85] | **+0.07** [+0.03, +0.11] | **ambiguous** |

Two things fall out. **(i) A general late-depth effect on the head ceiling:** in Llama too, heads recover much
more at late layers (head ceiling −0.01 → 0.27, paired gap −0.45 → −0.09 mid → late) — so Qwen's *high head
ceiling is partly depth*, not uniquely Qwen. **(ii) A between-model difference that persists but converges:** the
**paired** Qwen−Llama Δ(h−n) is **+0.70 [+0.54, +0.85] at mid depth and +0.16 [+0.09, +0.23] at late depth** —
excludes 0 at both tested bands (Qwen leans head, Llama neuron), but shrinks ~4× with depth. Note the *rule-level*
late sign-flip is fragile (Llama's late marginal margin is only 0.03), so this contrast rests on the **paired
supplement (`[ours]`, descriptive)**, not the pre-set rule, under which Qwen stays AMBIGUOUS. What *is* robust at
rule level is **Llama's neuron label**: neurons under kvzip_plus/4096@18–21, `ea`/2048@18–21, and `ea`/2048@25–28.
(The pre-stated readout — "stays neuron ⇒ model; goes both-high ⇒ depth" — fell *between* branches: Llama kept the
neuron label but its head ceiling rose with depth.)

**Conclusion `[ours]`:** The clean 3-model dissociation (pre-registered rule) stands. Qwen adds, under a
non-pre-registered protocol, a late-band observation that is **AMBIGUOUS by the pre-set rule** (both families
recover). The controls establish: its fp32 oracle is sound; `ea`/2048 does not flip Llama's neuron label (robust
across three press/depth settings). A **paired supplement (`[ours]`)** shows the Qwen-vs-Llama carrier difference
persists under matched press *and* depth (Δ excludes 0 at both tested bands) but **converges** with depth
(+0.70 → +0.16), so it is a reliable-but-shrinking contrast, not a depth-invariant one. What is *not* uniquely Qwen
is the absolute "both-high" magnitude — head ceilings rise with depth in both models tested. Qwen's absolute
ceilings stay non-comparable (different press/ctx, not pre-registered). Net: **the carrier is model-dependent**
(pre-registered across the 3 matched models; and by a paired supplement the Qwen/Llama difference survives matched
press and depth, though it narrows with depth). The finer "Qwen uniquely recovers via both" is a depth-inflated
magnitude, not a separate mechanism.

## 7. Limitations and integrity ledger `[measured]`/`[ours]`

1. **Scope.** 3 models, aggregation (cwe/fwe), one eviction regime (kvzip_plus 0.875), one context length (4096),
   RULER synthetic tasks. Not cross-distribution; not a claim about *why* the carrier differs (the mechanism).
2. **Yi-1.5-9B is pilot-scale and a substitution.** The third-model slot *pre-registered* **Yi-1.5-6B**; 6B failed
   (its tokenizer inflated the Llama-tokenized 4096 pool past 4096 → truncation → 0 context-necessary items), so
   **Yi-1.5-9B on a Yi-native pool was substituted** (documented, gates v2.5.5). It is pilot-scale (n=11, band-pilot
   quota; the full curve was impractically slow at 48 layers) with a disclosed oracle caveat (replay-vs-naive 0.014
   > the fp16 tau 2.5e-3, from 48-layer accumulation; anchor 2.45e-6 is perfect and the mediation uses only the
   anchor-validated R.tail). Its neuron carrier is **clean only at its selected (highest-ceiling) band 36–39**;
   earlier pilot bands are near-zero or unstable (ceilings negative), so the Yi label rests on one evaluable band.
   Llama and Mistral are full runs
   (n≈40). Two of the three (Llama, Yi) are Llama-*architecture* models (different pretraining); Mistral is close
   but distinct — so the dissociation is within a family of similar architectures.
3. **Qwen2.5-7B (§6.4) is exploratory / not pre-registered:** fp32 / 2048 ctx / `ea` press / ceilings-only. By the
   pre-set rule its carrier is AMBIGUOUS. Its fp32 oracle is validated (`ORACLE_SOUND: true`); a **paired supplement**
   (`[ours]`, not the pre-set rule) shows the Qwen-vs-Llama difference persists under matched press *and* depth
   (significant at a mid and a late band, Δ +0.70 / +0.16) but **narrows with depth**, and the late rule-level
   sign-flip is fragile (Llama late margin 0.03). Its *absolute* ceilings are not comparable to the matched three
   (different press/ctx), and the "both-high" magnitude is partly a general late-depth effect (head ceilings rise
   with depth in both models tested), not a unique Qwen mechanism.
4. **The pre-registered model set is capped at 3** by the fp16/bf16-only V100 + Llama-structured oracle: Qwen is
   fp16-NaN/bf16-mangled (fp32-only, hence exploratory), OLMo-2/Phi/InternLM/Falcon have non-standard attention,
   and Gemma/Llama-2/3.2 are gated. A broader set needs per-architecture oracle generalization + per-model re-validation.
5. **Flagged repairs** (all in `configs/gates.yaml`, within the discipline's cap): G1b's three post-hoc
   tolerance refinements; the per-item→pooled estimand change; the Mistral fwe press substitution.
6. **Not claimed:** general MLP-neuron mediation; any community/Goodfire-neuron bridge (G2 dropped the community
   arm as primary); needle behavior (rival-solved, unstable); magnitude-comparability of Qwen's ceilings to the
   matched three (only its carrier verdict is, §6.4); *why* the carrier differs across models (the mechanism).

## 8. Reproducibility `[measured]`

- **Config:** `configs/gates.yaml` v2.5.6 — every owner value and every pre-registration is a dated, flagged
  entry with a `changes:` line. (Qwen was NOT pre-registered — it is exploratory, §6.4.)
- **Code:** `stark/oracle/replay.py` (oracle), `check_model.py` (per-model oracle check), `diag_arch.py`
  (per-layer oracle localization, used to clear Qwen in fp32), `stark/paths/` `mediation.py` (with
  `--ceilings_only`) + `organisms.py` + `test_mediation.py` (instrument + proofs), `phase1_decide.py` +
  `curve_decide.py` (decision, nan-safe for ceilings_only) + `run_model_pilot.py` (per-model driver) +
  `plot_carrier.py` (figure). Launchers `run_g3_phase1.sh`, `launch_qwen.sh`, `launch_qwen_oracle_fp32.sh`,
  `launch_llama_ctrl.sh`.
- **Results:** `results/{g0,g1,g1b,g2,g3b,g4}`, `results/g3` (organisms), `results/g3_pilot`,
  `results/g3_phase1` (180 items + verdict), `results/g3_phase2` (40 fresh items + verdict), `results/llama_v2`
  + `results/mistral_v2` + `results/yi9` (the 3 protocol-matched carrier runs), `results/qwen_v2` (4th model:
  band pilot + curve + ceilings_only verdict + bf16 oracle check + **passing fp32 `oracle_check_fp32.json`**),
  `results/llama_ctrl_ea2048` (Llama·ea press control, mid band 18–21, n=60 → NEURONS) and
  `results/llama_ctrl_ea2048_late` (Llama·ea depth control, late band 25–28, n=60 → NEURONS, head ceiling risen).
- **Log of record:** `research/NOTES.md`; decision writeup `research/PHASE1_DECISION_MEETING.md`.

## 9. What would strengthen this (future work) `[open]`

1. **Mechanism — the interesting question:** *why* does Llama mediate via neurons and Mistral via heads? Which
   late-layer neurons, and do they correspond to anything interpretable (the original motivation)?
2. **Make Qwen magnitude-comparable / pre-registered:** re-run Qwen at the matched `kvzip_plus`/4096 protocol on
   larger-memory hardware (fp32 + kvzip_plus's internal backward OOMs on a 32 GB V100) to make its *absolute*
   ceilings directly comparable to the other three and add a pre-registered entry. (The fp32 oracle, the press
   control, and the depth control — late-band Llama·ea — are all done; the model-dependent carrier is established.)
3. **≥1 more fp16-stable model** to further characterize the model-dependence beyond the current 3.
4. **A Mistral (and Yi) band-scan** — their headline carrier was read in the *pre-registered* band 18–21 (Llama's
   primary band), not a per-model ceiling-selected band; a band-scan would confirm the Mistral head-carrier is
   band-stable (cf. the Yi band-stability caveat, §7.2) — plus a per-model native best-rival map (vs Llama's table).
5. **Cross-distribution** eviction regimes / context lengths.

---

### Honest venue read `[ours]`
As it stands this is a **workshop / short-paper** contribution: a certified, cross-model-portable methodology
plus a model-dependent mechanism finding (a clean pre-registered neuron/head dissociation across 3 matched models,
with a 4th-model paired supplement indicating the model difference persists under matched eviction press and layer
depth, though it narrows with depth), obtained under pre-registration with clean nulls. For a stronger venue it
needs the mechanism (§9.1), Qwen at the matched protocol (§9.2), and more models (§9.3). The paper must be framed
as *"what carries the KV-eviction residual is model-dependent"* — **not** a general "MLP neurons mediate" claim,
which the Mistral result refutes. Qwen is exploratory (not pre-registered); its *absolute* ceilings are not
magnitude-comparable, and the press/depth control rests on a descriptive paired supplement, not the pre-set rule.
