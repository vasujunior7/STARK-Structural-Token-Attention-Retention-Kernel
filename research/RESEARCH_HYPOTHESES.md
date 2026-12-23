# Research Hypotheses

Date: 2026-11-20 (revised after three novelty searches; see `NOVELTY_AUDIT.md`). Revised
2026-11-21 (Stage 5) from `paper/review/S5_CHANGE_SPEC.md` (S5), including its §10, §10.1, §10.2 and
§10.3 lead resolutions R1–R61 (owner sign-off pending). S1–S4 below are the Stage 1–4 review files in
`review/`; each is an in-project AI reading, not peer review.

Eleven entries, H0–H10; H3 is withdrawn and H4 is optional and deferred. **None has been tested
by us; every statement of expected benefit is a hypothesis.** "Closest work" and "novelty risk"
reflect the searches recorded in `NOTES.md` and `paper/review/S1_LITERATURE_REPORT.md`.

**Thesis** (S5 §1; S4 council decision adopted as default, owner sign-off pending): *a two-axis audit
of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct.* H0 is Axis 1 (why selection
fails), H1 is Axis 2 (where the recoverable remainder is mediated); together they are contribution
C1. H2 is the instrument (C2). A pre-registered two-sided test with planted organisms and nulls
decides; every outcome is reportable. The word "community" appears only if the coverage screen
(G2) passes.

Verdicts: **Pursue** · **Test cheaply first** (one experiment decides) · **Control / baseline** ·
**Do not lead with** · **Optional, deferred** · **Withdrawn** (stub kept; full text in git history).

| # | Hypothesis | Brief | Verdict |
|---|---|---|---|
| H0 | Rival accounts (Axis 1): after the strongest training-free repairs, is the remaining question-hidden damage not recovered by an answer-aware subset search, recoverable only with the question, or recoverable and missed for other reasons? | new | **Pursue — lead contribution C1, Axis 1** (analysis), with the rival-repair table; the stated prior favours "rival accounts suffice" at 4k (judgement) |
| H1 | Axis 2: the recoverable residual is mediated by MLP neurons beyond heads and beyond a same-space subspace at matched rank (two-sided test) | D, E | **Pursue — lead contribution C1, Axis 2** (analysis); every branch reportable |
| H2 | Causal knockout oracle with set-level tests, certified equal to the harness (G1b) | E | **Pursue — instrument (C2)** for everything else |
| H3 | Function-conditioned demand (method fork A) | C, G | **Withdrawn** (2026-11-21; C3) |
| H4 | Neuron-mediated path term added to output-aware scoring | C, G | **Optional, deferred; not in Phase 0** — method fork B (question visible), C4 |
| H5 | Functional redundancy and coverage | B | Test cheaply first, out of Phase 0; the selection rule (5.1) only if the FunctionSet is revived |
| H6 | Writer-side community signatures of tokens | A | Test cheaply first, out of Phase 0; low prior |
| H7 | One functional currency for global layer/head budgets | F | Consequence of H4 (H3 withdrawn); ablation only; out of Phase 0 |
| H8 | Demand state during decoding | new | Out of Phase 0; strong headwinds |
| H9 | Oracle-distilled learned predictor | E | Control (ceiling) |
| H10 | Attention-chunk communities (existing SubKV) | existing | Appendix only, with GraphEviction (S5 §4, §10 R7); do not lead with |

Gate names and keys follow `configs/gates.yaml` version 2.4.1; pool names follow `configs/data_pools.yaml` version 1.4. Rename note (2026-11-21): G2a → G2-precision; G2b → G2 coverage screen; G4 routing ceiling → retired with fork A, replaced by G4-residual; G5 → retired with fork A.

Every gate follows the global rules of `configs/gates.yaml` (S5 §3.1) unless the gate says
otherwise: one primary endpoint; n from a power calculation on pool G, with contexts as the
resampling unit; decisions on the 95% CI bound (lower bound for "≥" criteria, upper bound for
"≤"); Holm correction within a gate; a named null that must fail, with its result recorded (a gate
without a natural null gets a planted fault instead; planted faults are recorded with the gate
result; S5 §3.1; gates.yaml, added in v2.1); void rule: a gate whose named null passes, or whose
planted fault is not caught, cannot pass — it is void and the re-run rule below applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (S5 §10.3
R55; gates.yaml global_rules.void_rule); every gate decision, in any phase, uses pool G only,
never P, with these exceptions: the G0 carve-out (S5 §2.6), and the Phase 1 decisive test
(G3_mediation.phase1_decisive) and residual table (G4_residual.best_rival; its confirmatory 4k
cells use reserved-seed RULER-4k items that G0 did not run, S5 §10.3 R59), which run on pool P
after the freeze commit; G3-heads uses held-out contexts of pool G (S5 §10.1 R27, §10.2 R47;
gates.yaml global_rules.pool); zones pass / fail / inconclusive, where inconclusive → add
data up to n_max, then fail — on pool G only, with at most two looks (the initial n and n_max)
and a Bonferroni correction over looks (α/2 each; lead proposal; S5 §10.3 R57; gates.yaml
global_rules.look_schedule); venue-trigger items are read in one look, at the signed n (S5 §10.3
R57); pool P is analysed once, at the pre-declared n, with
no interim looks, and on P inconclusive → no claim, reported descriptively (S5 §10.1 R22;
gates.yaml global_rules.pool_P_single_look) (for G3_mediation, "fail" means no claim in either
direction and the results are reported descriptively, as declared in advance, and its Phase 1
decisive test adds no data on pool P; S5 §10 R3, §10.2 R39); a gate
with an unset value cannot be evaluated. An open choice that has no event of its own is
unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P)
(S5 §10.2 R48; gates.yaml global_rules.default_event). Re-run rule: a repair after a failed
control (Step 0, G2 void, G3-pilot void, G1b) is a new flagged commit that records the failed run;
the deciding reading is then taken on pool-G items not used in any earlier run of that control,
from two hashed reserved slices of half B (`configs/data_pools.yaml`
G_gates_and_design.halves.B_reserve_1, B_reserve_2); at most two repairs per control (lead
proposal, fixed at the pool freeze); when the slices are used up, the last failure stands (S5 §10.2
R49, §10.3 R54; gates.yaml global_rules.rerun_rule).

---

## 0. Notation

- Llama-3.1-8B (base and Instruct): $L{=}32$ layers, width $d{=}4096$, MLP width $m{=}14336$,
  32 query heads, **8 key/value groups**, head dim $d_h{=}128$. Qwen3-8B: $L{=}36$, $d{=}4096$,
  $m{=}12288$, 32 query heads, 8 groups. Qwen2.5-7B-Instruct: $L{=}28$, $d{=}3584$, $m{=}18944$,
  28 query heads, **4 groups**. (Read from the Hugging Face `config.json` files; Llama via a public
  mirror of the gated repo.)
- A cache entry is $e=(i,\ell,g)$: position, layer, key/value group. Group $g$ serves query heads
  $h\in\mathcal H(g)$ (4 per group in Llama-3.1-8B, 7 in Qwen2.5-7B).
- Normalised residual $\tilde x=\gamma\odot x/r$, $r=\mathrm{rms}(x)$. With RoPE rotation $R$:
  $q^{\ell h}_t=R_tW_Q^{\ell h}\tilde x_t$, $k^{\ell g}_i=R_iW_K^{\ell g}\tilde x_i$,
  $v^{\ell g}_i=W_V^{\ell g}\tilde x_i$; attention $\alpha^{\ell h}_{ti}=\mathrm{softmax}_i(q_t\!\cdot\!k_i/\sqrt{d_h})$;
  head mean $\bar v^{\ell h}_t=\sum_j\alpha_{tj}v_j$; layer output $o^\ell_t=\sum_hW_O^{\ell h}\bar v^{\ell h}_t$.
- **Exact effect of evicting one entry** (attention renormalises over what remains):
  $$\Delta o^\ell_t(e)=\sum_{h\in\mathcal H(g)}\frac{\alpha^{\ell h}_{ti}}{1-\alpha^{\ell h}_{ti}}\,W_O^{\ell h}\big(\bar v^{\ell h}_t-v^{\ell g}_i\big).\tag{0.1}$$
- MLP neuron $n=(\ell',j)$: read vectors $w^g_n,w^u_n$ (rows of `gate_proj`, `up_proj`), write
  vector $w^{out}_n$ (column of `down_proj`); $a_n=\mathrm{SiLU}(z^g_n)\,z^u_n$ with
  $z^{g/u}_n=w^{g/u}_n\!\cdot\!\tilde x$. Local sensitivities $\kappa^g_n=\mathrm{SiLU}'(z^g_n)z^u_n$,
  $\kappa^u_n=\mathrm{SiLU}(z^g_n)$.
- Community dictionary $\mathscr C$ (sets of neurons); hubs $\mathcal N_{hub}$.
- Pool-estimated objects (S5 §2.5, §2.6, §10 R8; `configs/data_pools.yaml`; glosses restored from
  the pre-Stage-5 H1 and H3, full text in git history). $\Delta$: the distance beyond which input
  attribution through (1.1) counts as long-range (from positions more than $\Delta$ tokens back).
  *Context-reading*: masking distant context makes a community fail its own necessity test and
  collapses its activation (after Goodfire); *flagging* applies this test, and the flagged
  context-reading functions form the FunctionSet $F$. $F$ and $\Delta$ (or a pre-declared value)
  are fixed on half A of pool G. $B_{(\ell h),C}$: the head → community map, the mean absolute
  attribution through each head; pool E; built only if G2 passes (community arm) or fork B runs —
  the Axis-2 head arm does not need it (S5 §10.1 R29; `configs/data_pools.yaml` E_estimation
  note). $\pi_f$: a prior per function; $\mu_f,\Sigma_f$: per-head mean and covariance of
  pre-RoPE queries at positions where $f$ is active (from the withdrawn fork A, H3); all three on
  pool E, used only if fork B or a fork-A successor revives the FunctionSet.
  $c_n$: the neuron moments in (4.2); pool E.
- Keep-mask $M$; budget stated as fraction **removed** $R$ (kept = $1-R$).
- **Causal damage** on target positions $T$, with context K/V computed under the full context and
  then masked, and the question/template/answer rows recomputed under the mask (segments P/C/Q/A
  in H2):
  $$D_T(M)=\frac1{|T|}\sum_{t\in T}\mathrm{KL}\big(p(\cdot\mid x_{<t};\text{full})\,\|\,p(\cdot\mid x_{<t};M)\big).\tag{0.2}$$

---

## H0 — Rival accounts (Axis 1)

**Core question.** After the strongest training-free repairs of question-hidden eviction —
token-level span propagation; head-level offline budgets (LU-KV); KVzip+ scoring normalisation —
is the remaining damage on Llama-3.1-8B-Instruct (a) not recovered by an answer-aware subset
keep-set search at that budget, (b) recoverable only by a selection that knows the question, or
(c) recoverable and missed for other reasons? A search gives a lower bound on recoverability: it
can show that damage is recoverable, never that no subset recovers it (the lead's correction to
the council wording "not recoverable by any subset"; S5 §1).

**Motivation.** The motivating failures have token- and head-level explanations, and these are
tested before any neuron account; neurons (H1) get only the residual. In the question-hidden
regime the needle failure is largely a head-budget effect on the public leaderboard cells: with
LU-KV's offline head budgets, Expected Attention scores 92.6 on `niah_single_3` at nominal 0.875
removed (LU-KV's row removes 0.880; leaderboard set, pool P; not reproduced on V100 fp16). The
public cell is
lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py).
Afterglow (abstract only) gives a span-by-head account of query-aware needle failures. KVzip+
adds output normalisation to reconstruction scoring (the rival repair for aggregation; S5 §4).
Stated prior (S5 §1; from verified public cells, not V100 fp16; a judgement, not data): the most
likely 4k answer is "rival accounts suffice"; any neuron result likely needs 0.9375 removal or
16k / LongBench. Which model and data built LU-KV's shipped curves is unknown, so any "rivals
suffice" verdict is worded conditionally on that.

**Method.** Three steps (S5 §2.3b).
1. *Pilot* (Phase 0; pool G; question hidden; 0.75 and 0.875 removed; per-item outputs; B1-TF
   labels from H2): arms Expected Attention with uniform budgets as LU-KV's inner scorer (ε 0.02,
   sink 4, window 1), LU-KV + EA, KVzip, KVzip+. The leaderboard AdaKV-EA row is an anchor only
   (different scorer settings and allocation).
2. *Residual table* (Phase 1, ≈ 25–35 cells): the best rival per sub-task × budget is fixed on pool
   G — selected on half A; the trigger residual and any "rivals suffice" interval at the decision
   meeting are read on half B, outside the reserved slices — and the confirmatory residual is
   measured once on pool P, in this table (S5 §10.3 R56; gates.yaml G4_residual.best_rival_halves).
   The selection endpoint for the best rival
   (teacher-forced answer-token ΔNLL or task score) and its tie rule are
   unset (set by the owner in a flagged commit before the G4-residual pilot runs)
   (S5 §10.1 R23; gates.yaml G4_residual.best_rival_selection_rule). The confirmatory 4k residual
   cells come from reserved-seed RULER-4k items in pool P that G0 did not run (G0 runs the rival
   arms on the leaderboard RULER-4k set); this is disclosed with the table (S5 §10.3 R59;
   `configs/data_pools.yaml` P_report). The public leaderboard
   aggregates on the RULER-4k set (pool P) are already known to us; this is stated with every
   pool-P result on those cells (S5 §2.6; `configs/data_pools.yaml` P_report). Afterglow runs
   only in the query-aware regime, as a rival-repair wrapper, not a standalone baseline,
   configured as KVPress's registry entry `critical_adakv_snapkv_afterglow`; the leaderboard
   snapshot has no Afterglow cell, so no leaderboard anchor exists (S5 §4, §10 R9; S4 App. D). A
   2×2 on the QA cells: question used for scoring (yes / no) × question K/V computed before or
   after compression. Branch (b) vs (c) is read from this 2×2's contrasts with a pre-declared
   margin,
   unset (set by the owner in a flagged commit before pool P opens)
   (S5 §2.3b, §10 R11; gates.yaml G4_residual.axis1_b_vs_c_margin). The (b)/(c) split is for the
   QA cells only; non-QA cells report "recovered by the search" vs "not recovered by the search"
   (S5 §10.1 R33; gates.yaml G4_residual.step0.split_b_vs_c).
3. *Step 0* (before Axis 2): an answer-aware subset keep-set search at the same budget splits the
   damage into "recovered by the search" (recoverable) and "not recovered by the search" (a lower
   bound; possibly budget-limited). The share of an item's damage the search must recover for the
   item to count as recovered is
   unset (set by the owner in a flagged commit before Phase 0 week 3, with the search procedure)
   (S5 §10.1 R24; gates.yaml G4_residual.step0.recoverable_share). Positive control (must pass):
   on the same pool-G items, the search recovers at least as much as LU-KV + EA's keep-set at the
   same budget; a search that loses to a fixed published keep-set is broken. A repaired search
   follows the re-run rule above: a new flagged commit that records the failed run, with the
   deciding reading then taken on pool-G items not used in any earlier run of Step 0, from the
   reserved slices B_reserve_1 / B_reserve_2 of half B; at most two repairs (lead proposal), and
   when the slices are used up the last failure stands (S5 §10.2 R49, §10.3 R54; gates.yaml
   global_rules.rerun_rule). LU-KV's public 92.6 on `niah_single_3` at
   nominal 0.875 (leaderboard set, pool P) only motivates this control; it is not its target.

Secondary only: the retrieval-vs-readout taxonomy. The primary definition of the retrieval-head
set R is
unset (set by the owner in a flagged commit before the Phase 1 residual table runs)
(S5 §10.1 R34); the candidates in S5 §2.3b are a threshold (gate = 1.0: 57 groups), the
continuous LU-KV curve, or a definition on half A. Classes named "R-repairable /
non-R-repairable"; a size-matched random-complement null and a size-only null.

**Mathematical formulation** (this file's formalisation of S5 §2.3b; judgement). For sub-task $s$
and fraction removed $R$, all arms at the same retained fraction, the best rival $b^*$ and the
reported residual $\mathrm{res}_P$ are
$$b^*(s,R)=\arg\max_{b}\ u_G(b;s,R),\qquad
\mathrm{res}_P(s,R)=v_P(\text{full cache};s)-v_P\big(b^*(s,R);s,R\big),$$
with $b^*$ chosen on half A of pool G ($u_G$ is read on half A) and $\mathrm{res}_P$ measured once
on pool P (Phase 1; the confirmatory residual table, whose 4k cells use reserved-seed RULER-4k
items that G0 did not run; S5 §10.3 R56, R59). Here $u$ is
the best-rival selection endpoint, oriented so that larger is better (the task score, or minus
the teacher-forced answer-token ΔNLL); $u$ and the tie rule for the arg max are
unset (set by the owner in a flagged commit before the G4-residual pilot runs)
(S5 §10.1 R23; gates.yaml G4_residual.best_rival_selection_rule). $v$ is the residual endpoint,
oriented the same way and set by a separate gates.yaml key: its endpoint and unit (task-score
points per sub-task, or the teacher-forced answer-token ΔNLL per item, in which case
$v=-\mathrm{NLL}$ is read per item $x$ of sub-task $s$ and the item's residual is its ΔNLL under
$b^*(s,R)$), the definition and measurement procedure of the noise floor it is compared with, and
the form of the per-item margin relative to that floor (H1 Endpoint), are
unset (set by the owner in a flagged commit before the floor is measured, Phase 0 week 2)
(the week-1 gates commit; S5 §10.2 R44, §10.3 R51, which supersedes R44's week-3 event for
these; gates.yaml G4_residual.venue_trigger.residual_endpoint_and_floor). The Phase 0
pilot residual $\mathrm{res}_G(s,R)$ is the same difference on fresh-seed pool G, read on half B
outside the reserved slices for the $b^*$ selected on half A; it is the "best-rival residual"
that the venue trigger, and any "rivals suffice" interval, read at the decision meeting, before
pool P opens (S5 §1, §10.3 R56; gates.yaml G4_residual.best_rival_halves). ($b^*$ is not the
Axis-2 rank $r^*$ of H1.) Per-item damage comes from B1-TF. Step 0 has
no formula yet: its search procedure and the share of an item's damage it must recover are
unset (set by the owner in a flagged commit before Phase 0 week 3)
(S5 §2.3b, §10.1 R24).

**Required signals.** Per-item outputs and teacher-forced labels from the harness's physically
pruned pass (B1-TF, H2); each arm's keep-set; the gold answer (Step 0's search is answer-aware);
LU-KV's shipped curves (external calibration data: recorded, not controlled; the owner asks the
authors which model and data built them).

**Implementation.** KVPress presses at a pinned kvpress commit, with the model-id keys patched so
one model load serves LU-KV and DuoAttention (they key on different id strings). Known engineering
limits (verified by the council judge on kvpress main fetched 2026-11-21, not at the project's
pinned commit; S4 App. D): `LUKVPress` keys curves by press type, so
`LUKVPress(AfterglowPress(...))` raises `KeyError`; `AfterglowPress` asserts 0 < γ < 1 and fails on
negative scores (KeyDiff scores are negative). Planted fault for the Afterglow wrapper: at
γ = 1e-3 the keep-sets must be near-identical to the unwrapped press within a pre-declared overlap
tolerance,
unset (set by the owner in a flagged commit before the Afterglow wrapper runs, Phase 1)
(γ = 0 cannot run; S5 §3.2, §10 R5; gates.yaml G4_residual.afterglow_wrapper.overlap_tolerance).
Second planted fault, against a no-op wrapper: at the configured γ, the keep-sets must differ from
the unwrapped press beyond the overlap tolerance on at least one needle sub-task, or the wrapper is
treated as broken (S5 §10.1 R26; gates.yaml G4_residual.afterglow_wrapper.noop_fault). Both
faults use the overlap tolerance (gates.yaml G4_residual.afterglow_wrapper.overlap_tolerance;
"tolerances" in S5 §10.1 R26), which is
unset (set by the owner in a flagged commit before the Afterglow wrapper runs, Phase 1).
Comparability: all arms at the same retained fraction (LU-KV's row for 0.875 actually removes
0.880); DuoAttention, run with the released gates and with the on-the-fly-gates variant, is
reported by the fraction of entries removed, not of heads, with its nominal head fraction stated
alongside (KVPress's `head_compression_ratio` is a head fraction, S4 App. D; S5 §2.3b, §4,
§10 R1); Holm across the hypothesis hierarchy.

**Expected advantage.** The rival-repair table: the strongest training-free repairs of
question-hidden eviction on one model family, with per-sub-task residuals — a result, and a
candidate for an early workshop paper (owner decision pending). It fixes the residual cells that
H1's primary test uses and feeds the venue trigger. Every branch of the core question is
reportable.

**Compute (estimates).** Pilot est. 3–8 V100-h; residual table ≈ 25–35 cells, est. 8–15 V100-h.
Step 0 is not costed: its search procedure is
unset (set by the owner in a flagged commit before Phase 0 week 3).

**Closest work.** The arms are the rivals: LU-KV (arXiv:2602.08585; offline head budgets, the
mandatory head-level rival); Afterglow (OpenReview w2RJU9nP89, abstract only; span propagation,
query-aware regime); KVzip and KVzip+ (reconstruction scoring, the latter with output
normalisation); Expected Attention (analytic future query); DuoAttention, with the released gates
and the on-the-fly-gates variant (S5 §4, §10 R1; on-the-fly gates at the leaderboard's nominal
ratio 0.75: mean 93.71,
lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py),
not V100 fp16; the released-gates cells are a different configuration, S5 §7).

**Novelty risk.** No novelty claim: every arm is published, and S5 claims none for Axis 1. What H0
adds is a measurement — the residual after the strongest rivals (best rival selected on half A of
fresh-seed pool G, confirmatory residual measured once on pool P; S5 §10.3 R56), with
harness-labelled outputs, and its split by Step 0
(judgement).

**Failure modes.** No 4k residual exceeds the measured fp16 floor (the stated prior; at 4k this
triggers the pre-declared move, not a "rivals suffice" verdict, S5 §10.1 R18); the Step 0
search loses to LU-KV + EA's keep-set (the search is broken and is fixed before Axis 2, gates.yaml
G4_residual.on_fail, under the re-run rule, S5 §10.2 R49, §10.3 R54; until then branches
(a)–(c), which rest on its split, are not read: this file's reading); the residual exists in
fewer than two task
families or without reachable n (venue-trigger item (i) fails; if no task family has reachable n,
the Axis-1 verdict is "inconclusive", never "rivals suffice", S5 §10.2 R43); the provenance of
LU-KV's shipped curves stays unknown (curve regeneration is deferred; any "rivals suffice" verdict
is worded conditionally).

**Experiments.** Phase 0, week 3: the G4-residual pilot (8 cells) and the Step 0 pilot; decided in
week 4 (gate G4_residual). Pre-declared move: if no 4k residual exceeds the measured fp16 floor, go
to 0.9375 removal (public cells: KVzip 74.37, KVzip+ 74.16;
lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py),
also verified by the council judge, S4 App. D; cross-run: both cells are filed under the model-id
string `Meta-Llama-3.1-8B-Instruct`) or to 16k fresh-seed RULER / LooGLE on pool G (LongBench as
pool-P reporting only) (S5 §10.2 R46; gates.yaml G4_residual.pre_declared_move). The order of the
two is
unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3)
(declared with the trigger rules; S5 §10.1 R20; gates.yaml G4_residual.move_order); lead
proposal: start with 0.9375 removal (no new data), then the 16k branch only if still empty. Pool G
holds fresh-seed RULER at 4k, 8k and 16k (8k for the oracle's 8k subset; 16k used only if the move
goes to 16k) and LooGLE, so the 16k branch reads pool-G 16k items; any gate reading after the move
stays on pool G, and LongBench enters only as pool-P reporting after the freeze commit (S5 §10.2
R46; gates.yaml global_rules.pool; `configs/data_pools.yaml` G_gates_and_design.contents). For
the decisive test (H1), which branch is taken is part of the source of n (4k QA with fresh seeds,
0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G; LongBench: pool-P reporting only):
unset (set by the owner in a flagged commit before pool P opens)
(S5 §2.4, §10.2 R46; gates.yaml G3_mediation.phase1_decisive.n_source). The value-length arm (1 / 8 / 32
tokens) runs only if the pilot leaves a needle residual above the floor. Phase 1: the residual
table on pool P (its confirmatory 4k cells on reserved-seed RULER-4k items that G0 did not run;
Method step 2; S5 §10.3 R59), with the QA 2×2. Venue trigger (S5 §1), read at the Phase 0
decision meeting: NeurIPS 2027 main track only if, on fresh-seed pool G under V100 fp16,
(i) the best-rival residual (the pilot residual $\mathrm{res}_G$, read on half B outside the
reserved slices for the $b^*$ selected on half A; S5 §10.3 R56) exceeds the measured noise floor
in ≥ 2 task families with reachable n,
(ii) Step 0 shows the residual is recoverable by a subset keep-set (per item, by the recoverable
share of Method step 3, S5 §10.1 R24), (iii) a testable neuron arm remains. Each venue-trigger
item is read in one look, at the signed n (S5 §10.3 R57; gates.yaml global_rules.look_schedule),
and a trigger that cannot be evaluated has not held (S5 §10.3 R60; gates.yaml
G4_residual.venue_trigger.evaluability). Otherwise TMLR (best
fit), ICLR 2028 (late Sept 2027, estimated) with 16k / LongBench and a second model family, and an
ICML 2027 workshop paper from the rival-repair table plus the coverage measurement. Novelty 4/10;
main-track odds ≈ 10–20% overall (judgement, not data). The trigger rules are
unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3):
the margin above the noise floor; how "reachable n" is computed from the power pilot, including
the power rule (target power, α, effect size) and the per-item ΔNLL margin above the fp16 floor
that decides which items count toward n (the margin itself; its form relative to the floor is set
earlier, see below) (S5 §10.2 R40, which supersedes R21's week-4 event;
gates.yaml G3_mediation.phase0_pilot.power_rule, G3_mediation.phase1_decisive.item_margin_over_fp16_floor);
the Axis-2 item set (which items count toward n; H1 Method) and the rule for cells whose best
rival B3 cannot label (B3 may label only some presses; H2 Method), under both of which reachable n
is computed (S5 §10.3 R52; gates.yaml G4_residual.venue_trigger.axis2_item_set,
G4_residual.venue_trigger.unlabellable_best_rival_cells);
what counts as a "testable neuron arm"; what counts as a task family (proposal: RULER's own task
categories — from memory, to be checked against the RULER paper); how cells are aggregated for
item (ii); and whether a residual that appears only after the move counts for item (i) (S5 §10.2 R42;
gates.yaml G4_residual.venue_trigger.post_move_residual_counts). The residual's endpoint and unit,
the noise floor's definition and measurement procedure, and the form of the per-item margin
relative to the floor have an earlier event:
unset (set by the owner in a flagged commit before the floor is measured, Phase 0 week 2)
(the week-1 gates commit; Mathematical formulation above; S5 §10.2 R44, §10.3 R51, which
supersedes R44's week-3 event for these). The pilots then supply the values, and the
decision meeting only applies the rules (S5 §10.1 R19; gates.yaml G4_residual.venue_trigger).
"Reachable n" and n_max are the same quantity: the value computed under these rules from the
pilots (the G3 power pilot, week 4, among them), which is
unset (set by the owner in a flagged commit before the decision meeting, Phase 0 week 5);
pool P's n_max is that signed value (S5 §10.2 R40; gates.yaml G4_residual.venue_trigger.reachable_n,
G3_mediation.phase1_decisive.n_max). "Rivals suffice" is declared only after the move, and only
if at least one task family has reachable n: in every such family the 95% CI upper bound of the
best-rival residual is ≤ the floor + the trigger margin, at 4k and after the move, read on half B
outside the reserved slices for the $b^*$ selected on half A (S5 §10.3 R56). Families
without reachable n are reported as inconclusive; if no family has reachable n, the verdict is
"inconclusive", never "rivals suffice". At 4k alone, "no residual above the floor" triggers the
move, not the verdict (S5 §10.1 R18, amended by §10.2 R43; gates.yaml
G4_residual.rivals_suffice_rule).

---

## H1 — Where the recoverable residual is mediated (Axis 2; lead contribution)

**Core question.** Is the eviction damage that remains after the best rival (H0), and that Step 0
shows to be recoverable (S5 §1; which items enter the decisive test is a trigger rule, see
Method), mediated by head-output directions; by MLP neurons beyond heads and beyond a learned
same-space subspace at matched rank; or by none (diffuse)?

**Motivation.** The searches of S1 §6 found no eviction paper that asks which model functions lose
their inputs (`KV_CACHE_SOTA.md` §5; S1 §2; moderate confidence); the sources that did not load are
listed there and under Novelty risk below. The nearest work assigns roles to heads and spans
(retrieval heads, DuoAttention, HeadKV, LU-KV, Afterglow). The published record shows
method-specific failure signatures: reconstruction scorers lose aggregation; cheap attention
estimators lose needle retrieval, which in the question-hidden regime is largely a head-budget
effect on the public RULER-4k leaderboard cells (LU-KV's head budgets lift Expected Attention's
`niah_single_3` from 11.4 to 100.0 at 0.75 removed and from 0.0 to 92.6 at nominal 0.875, a row
that removes 0.880;
lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py),
reported in S1 §4; not reproduced on V100 fp16, and not shown under a uniform physical per-head
budget or at longer contexts), while Afterglow (abstract only) gives a span-by-head account of
query-aware needle failures (`KV_CACHE_SOTA.md` §3; H0); binding is
reported to degrade before item access; some instructions get ignored. Per-head damage is highly
predictable (*Beyond Attention Entropy*) and localised (*Lost in a Few Heads*). A neuron account
must therefore beat heads, and beat a non-neuron subspace of the same space, on the damage the
rivals leave (S1 §2, §4; S2 M13). Goodfire's neuron communities give causally validated functional
units, but only at the predicting position and on the base model; its authors name the
cross-position case as missing. Stated prior (S5 §1; judgement): the most likely 4k answer is
"rival accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench.

**Method.** A two-sided, dimension-matched restoration test (S5 §2.4; gate G3_mediation) on the
residual after the best rival (H0), selected on half A of pool G (S5 §10.3 R56). Plain EA /
SnapKV failures are used only to validate the instrument: it must classify LU-KV-repairable
needle damage as head-sparse. S5 §2.4
names the residual after the best rival as the primary cells, while S5 §1 calls Axis 2's object the
remainder that Step 0 shows to be recoverable; whether the decisive test uses all residual items or
only those the Step 0 search recovers is settled by the Axis-2 item set (which items count toward
n), a trigger rule, like the rule for cells whose best rival B3 cannot label (B3 may label only
some presses; H2 Method). Both are
unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3),
and reachable n is computed under them (S5 §10.3 R52, which replaces the earlier pool-P default
event; gates.yaml G4_residual.venue_trigger.axis2_item_set,
G4_residual.venue_trigger.unlabellable_best_rival_cells).
- *Rows and space.* Restoration at the answer rows (and Q rows where G3b requires), in three bands
  of four layers each, placed within layers ≤ 25 on pool G.
- *Endpoint.* Teacher-forced answer-token ΔNLL. Rec(arm) (1.3) is the share of an item's ΔNLL
  removed by restoring the arm's units to their full-cache values. An item counts only if its ΔNLL
  exceeds a margin above the measured fp16 floor (council proposal: 3 × the floor at the m-row tail
  shape). The margin's form relative to the floor is fixed with the floor's definition and
  measurement procedure,
  unset (set by the owner in a flagged commit before the floor is measured, Phase 0 week 2)
  (the week-1 gates commit; S5 §10.3 R51; gates.yaml
  G4_residual.venue_trigger.residual_endpoint_and_floor); the margin itself is a trigger rule (H0
  Experiments),
  unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3)
  (S5 §10.2 R40; gates.yaml G3_mediation.phase1_decisive.item_margin_over_fp16_floor).
- *Arms at matched rank k ∈ {8, 16, 32, 64, 128}.* (a) Head-output directions: rank-1 principal
  directions of each head's clean-minus-evicted output, fitted on pool G, counted one rank each; a
  whole KV group is 4 × 128 = 512 directions per row, so the arm states its rank and is also run at
  matched rank. (b) **Primary unit arm: unclustered attribution-selected MLP neurons, fixed on pool
  G** — k scalars of the MLP hidden activation (the `down_proj` input) at the chosen rows, split
  equally over the band's layers. (c) Certified communities — secondary, only if the G2 coverage
  screen passes. (d) **Same-space PLS / PCA directions** (non-neuron competitor; controls for
  fan-in), fitted per layer in that same space on pool G (components and ridge by cross-validation,
  whitening declared). Nulls: random neurons at matched depth, random rotated directions, Goodfire's
  shuffled dictionary. Ceilings: per-item oracle top-k, all neurons in the band; per-item oracle
  head sets are an upper bound. Hubs are excluded from every arm, and no maximum is taken over unit
  families. A residual-stream-direction arm is optional if the smoke test shows it is cheap; whether
  it is added is
  unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P)
  (S5 §10.2 R48 default event).
- *Primary endpoint.* Recovery at one rank r* fixed on pool G from the band-ceiling curves (council
  default 32); AUC secondary; full curves reported. Equivalence zone ±δ and a recovery floor. δ, the
  recovery floor, the rule that selects r* from the pool-G band-ceiling curves and the
  band-placement rule are
  unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4);
  explicit pilot values are allowed, and any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (S5 §10.2 R41; gates.yaml G3_mediation.phase0_pilot.decision_values_signed_before).
  The headline verdict is read in one primary band, declared with the band-placement rule; the
  other bands are secondary. The primary band is
  unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4)
  (S5 §10.3 R53; gates.yaml G3_mediation.phase1_decisive.decision.primary_band).
  The strata and the source of n are
  unset (set by the owner in a flagged commit before pool P opens);
  n_max is signed before the decision meeting (Strata and n, below; S5 §10.2 R40). While any of
  these is unset, the harness refuses to evaluate the gate.
- *Organisms (must be classified correctly before any real reading).* O1 head-sparse damage →
  "heads suffice"; O2 cross-head integrator (neuron-aligned) → "neurons beyond heads"; O3 diffuse
  damage → "not sparse". Plus: a rank-1 rotated-direction injection that PLS must recover; the
  in-context-copy community zeroed, which neuron arms must recover; wrong-context restoration
  ≤ 0.05. The pilot classifies the organisms with δ, the recovery floor, the r*-selection rule and
  the band-placement rule fixed before it runs (Primary endpoint, above; S5 §10.2 R41), so the
  void rule can fail in week 4.
  **Void rule:** if O1–O3 or the planted rank-1 / rank-16 / neuron-sparse cases are
  misclassified, the test is void and no Axis-2 reading is reported. A fixed pilot is re-run under
  the re-run rule above: a new flagged commit that records the failed run, with the deciding
  reading taken on pool-G items not used in any earlier run of the pilot, from the reserved slices
  B_reserve_1 / B_reserve_2 of half B; at most two repairs (lead proposal), and when the slices are
  used up the last failure stands (S5 §10.2 R49, §10.3 R54; gates.yaml global_rules.rerun_rule).
- *Strata and n.* QA vs aggregation (cwe / fwe); needles only if non-empty after the best rival;
  the moderator is exploratory unless powered. n is set from per-item damage measured on pool G
  (oversampling damaged sub-tasks; powered on ΔNLL above the floor). The source of n — 4k QA with
  fresh seeds, 0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G (LongBench: pool-P
  reporting only; S5 §10.2 R46; gates.yaml G3_mediation.phase1_decisive.n_source) — is
  unset (set by the owner in a flagged commit before pool P opens);
  if n_max cannot be reached the residual results are descriptive, as declared in advance. The
  power rule (target power, α, effect size) is a trigger rule, like the per-item ΔNLL margin
  (Endpoint, above):
  unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3)
  (S5 §10.2 R40, which supersedes R21's week-4 event; gates.yaml
  G3_mediation.phase0_pilot.power_rule). n_max is the same quantity as the venue trigger's
  "reachable n" (H0): the value computed under the trigger rules (among them the Axis-2 item set
  and the rule for cells whose best rival B3 cannot label; S5 §10.3 R52) from the pilots (the G3
  power pilot, week 4, among them), which is
  unset (set by the owner in a flagged commit before the decision meeting, Phase 0 week 5);
  pool P's n_max is that signed value (S5 §10.2 R40; gates.yaml G3_mediation.phase1_decisive.n_max).
  Pool P is analysed once, at this pre-declared n, with no interim looks and no data added
  (S5 §10.1 R22, §10.2 R39; gates.yaml global_rules.pool_P_single_look).
- *Head-level detail (secondary; feeds arm (a)).* Rec_h per KV group (256 groups) and per query
  head in the top-16 groups chosen on pool G: (i) *unmask* — the group gets the full cache under
  $M$; (ii) *out-patch* — clean outputs of the group's heads patched at every tail position.
  External head sets: LU-KV's KVPress curve, DuoAttention gates. The released DuoAttention gates
  are external calibration data outside our pools (BookSum plus passkeys, 1k–128k context;
  recorded, not controlled; S5 §2.6; `configs/data_pools.yaml` external_calibration_data; S4
  App. D). They tie (57 KV groups exactly 1.0; 234 of 256 ≥ 0.5; verified by the council judge),
  so a small "retrieval head" set cannot be taken from them; DuoAttention is run with the released
  gates and with the on-the-fly-gates variant and reported by the fraction of entries removed, its
  nominal head fraction stated alongside (S5 §2.4a, §10 R1); LU-KV's curve is the head-level
  rival. **G3-heads** (G3_heads_secondary; descriptive, margin 0.02, flagged): nested,
  cross-validated incremental R² of the neuron profile given the head profile, on held-out
  contexts of pool G, never P (S5 §10.1 R38, §10.2 R47); the head-anchored
  readout dictionary and Goodfire's shuffled dictionary must fail it; on fail it is reported only,
  never decisive (gates.yaml G3_heads_secondary; S5 §10 R4).
- *Relay caveat (G3b).* Damage reaches the answer three ways: the direct read at the answer
  position, the answer token's own later layers, and a relay through question / template /
  earlier-answer tokens whose later-layer K/V change under the mask; neuron communities are defined
  only at the predicting position (S2 M02, M03). Before F, B, Δ or μ_f/Σ_f exist, G3b (G3b_relay)
  masks, on held-out half B of pool G, answer positions only (D_ans), Q positions only (D_q) and
  both (D_both), and reports the two-player Shapley split φ_dir = ½(D_ans + D_both − D_q),
  φ_rel = ½(D_q + D_both − D_ans) and the interaction, per sub-task × regime, with ≥ 50
  context-necessary items per family. It is validated on hand-wired 2-layer CPU circuits (relay,
  direct, redundant, synergistic), each of which must be classified correctly; if any validation
  circuit is misclassified, G3b is void and no claims about read paths at the answer are made until
  it is fixed (gates.yaml G3b_relay.on_fail; S5 §10 R4). Otherwise, rule: claims about "read paths
  at the answer" are allowed only where the lower 95% bound of φ_dir/D_both ≥ 0.5; where
  φ_rel/D_both ≥ 0.2, the analysis must also run at Q positions.
- *Communities: the coverage screen G2 (G2_coverage).* A unit covers an item only if it passes
  necessity AND sufficiency AND layer necessity at the context-necessary first content token of
  the gold answer (located by teacher-forcing the clean answer and skipping any preamble), on the
  Instruct model, with KL thresholds recalibrated on an Instruct slice of pool G, a fixed
  resample-ablation donor rule, and the hub list asserted for the Instruct model id. Coverage is
  split by Goodfire class and reported as a share of damaged items; nulls: shuffled dictionary,
  matched random neurons. Positive control (must pass): community 180900 ("copy the title term
  from earlier in the document") on planted title-term copies, in chat format, at increasing
  distance. G2 passes only if coverage clears the floor AND the positive control passes AND both
  nulls fail (S5 §10.3 R55; gates.yaml G2_coverage.pass_requires). A failed screen is a reportable
  finding only if the positive control passes and the nulls fail; otherwise — and likewise when
  coverage clears the floor but the positive control fails or a null passes — the screen is void
  and the instrument is fixed (S5 §10.1 R25, §10.3 R55; gates.yaml G2_coverage.void_rule), under
  the re-run rule above: a new flagged commit that records the failed run, with the deciding
  reading taken on pool-G items not used in any earlier run of the screen, from the reserved
  slices B_reserve_1 / B_reserve_2 of half B; at most two repairs (lead proposal), and when the
  slices are used up the last failure stands (S5 §10.2 R49, §10.3 R54). Branches, drafted in
  gates.yaml (G2_coverage.branches) and signed with
  the floor in a flagged commit before any G2 result (S5 §10.2 R50): pass →
  communities are arm (c); fail → "drop community, keep neurons" (arm (b) stays primary; the word
  "community" leaves the title and abstract). The coverage floor, and the primary coverage
  statistic named with it (overall, by Goodfire class, or as a share of damaged items), are
  unset (set by the owner in a flagged commit before any G2 result)
  (S5 §10.1 R25; gates.yaml G2_coverage.pass).
  Context (verified by the council judge from Goodfire's `index.json`, S4 App. D; the copy units'
  layers and sizes re-checked by the lead from release 2026-11-12-4c7e9dd on 2026-11-21, S5 §2.4b):
  34 of 1,941 released communities are "retrieval and computation"; only two are named copy units
  (180900 and 224555).
  A community-level claim additionally requires arm (c) to meet the "beyond heads and beyond PLS"
  rule, and G3-read AND G3-matter (G3_concentration_secondary) to pass with every null failing, on
  the dictionary later phases load (checked by hash).

**Mathematical formulation.** Two linear decompositions connect a neuron to the cache, for one hop
at one position, given the attention pattern and normalisation scales of the full-cache run
(established machinery, cited, not claimed). Under these conditions (1.2) is exact; (1.1) is exact
for the direct-path contribution to the pre-activations $z^g_n,z^u_n$ and first-order (through
$\kappa$) for the activation $a_n$ (S2 M45). They select arm (b) and give the G3-read share.

*Value side — what a neuron consumes.* For $\ell'(n)\ge\ell$,
$$c_{e\to n}(t)=\sum_{h\in\mathcal H(g)}\alpha^{\ell h}_{ti}\,\big(\kappa^g_n\tilde w^{g}_n+\kappa^u_n\tilde w^{u}_n\big)^{\!\top}W_O^{\ell h}v^{\ell g}_i\tag{1.1}$$
is the first-order contribution of entry $e$ to neuron $n$'s activation at $t$
($\tilde w=\gamma^{\ell'}\!\odot w/r_t$).

*Query side — what a neuron asks for.* For $\ell'(n)<\ell$,
$$b_{n\to(\ell h,i)}(t)=a_n(t)\,\big(R_tW_Q^{\ell h}(\gamma^{\ell}\!\odot w^{out}_n)/r_t\big)^{\!\top}k^{\ell g(h)}_i/\sqrt{d_h}\tag{1.2}$$
is neuron $n$'s contribution to the attention logit on key $i$.

*Restoration.* With $\Delta\mathrm{NLL}(M;x)$ the teacher-forced answer-token NLL of item $x$ under
keep-mask $M$ minus that under the full cache,
$$\mathrm{Rec}(a;M,x)=\frac{\Delta\mathrm{NLL}(M;x)-\Delta\mathrm{NLL}(M,\ a\text{ restored};x)}{\Delta\mathrm{NLL}(M;x)}.\tag{1.3}$$

*Decision* (at r* only; Holm over bands × strata; the k-curves are secondary; the headline verdict
is read in the primary band, declared with the band-placement rule before the G3 pilot, and the
other bands are secondary; S5 §10.3 R53; gates.yaml
G3_mediation.phase1_decisive.decision.primary_band):
- *neurons beyond heads and beyond PLS*: the Holm-adjusted 95% CI lower bounds of both
  Rec(neuron arm) − Rec(head arm) and Rec(neuron arm) − Rec(PLS arm) are > 0, **and** the point
  estimate of Rec(neuron arm) − Rec(head arm) is ≥ δ, **and** the 95% CI lower bound of
  Rec(neuron arm) is ≥ the floor (S5 §10.3 R53);
- *heads suffice*: the 95% CI upper bound of Rec(neuron arm) − Rec(head arm) is below δ (neurons do not exceed heads by δ; this covers heads beating neurons) **and** the head arm's 95% CI lower bound is ≥ the floor (erratum E3, S5 §10.4);
- *diffuse*: every arm's 95% CI upper bound is below the floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3) (S5 §10.3 R53);
- anything else is *inconclusive*: no claim in either direction, with the results reported
  descriptively, as declared in advance (S5 §3.1, §10 R3; gates.yaml
  global_rules.inconclusive_in_G3_mediation). The decisive test runs on pool P, which is analysed
  once, at the pre-declared n (n_max); no data are added (S5 §10.2 R39; gates.yaml
  G3_mediation.phase1_decisive.decision.inconclusive). "Add data up to
  n_max" (S5 §2.4) applies only to gates on pool G (S5 §10.1 R22; gates.yaml
  global_rules.pool_P_single_look), with at most two looks (the initial n and n_max) and a
  Bonferroni correction over looks (α/2 each; lead proposal; S5 §10.3 R57; gates.yaml
  global_rules.look_schedule).

The verdicts are mutually exclusive by construction: "neurons beyond heads and beyond PLS" needs
a point estimate ≥ δ, which a 95% CI upper bound below δ ("heads suffice") does not allow (intervals contain their point estimates; erratum E3), and diffuse needs every
arm's upper bound below the floor (S5 §10.3 R53; gates.yaml
G3_mediation.phase1_decisive.decision.exclusivity).

*Secondary concentration checks* (G3_concentration_secondary; S5 §2.5). Halves A and B of the
oracle set are frozen by hash, stratified by sub-task × length. Δ (or a pre-declared value), sink
exclusion (positions 0–3), flagging (→ F; §0), top-k ranking, every null set with seeds, the head
comparator and a power calculation for n are fixed on half A only; evaluation is on half B only,
with resampled contexts and a paired bootstrap 95% CI. **G3-read** passes if the 95% CI lower
bound of the top-10% community share of centred, sink-excluded long-range direct-path input
attribution (1.1) into all MLP neurons in layers 0–29 is ≥ 0.50 and exceeds the 95th percentile of
each null. **G3-matter** passes if the 95% CI lower bound of the mean KL recovered by restoring
context-reading communities on baseline failures is ≥ 0.30 and above each null. Nulls (must
fail): Goodfire's shuffled dictionary; size-, layer- and frequency-matched random neuron sets; the
head-anchored readout dictionary; wrong-context controls. Positive control (must pass flagging):
the in-context-copy community (L23–L27, ≈ 7 neurons). What a failed positive control means for
these checks (the void rule of S5 §10.1 R25 covers G2 only), and whether they run after a G2
fail, are
unset (set by the owner in a flagged commit before G3-concentration runs, Phase 0 week 4)
(S5 §10.2 R48). Community tests as in `GOODFIRE_ANALYSIS.md` §2.1.

**Required signals.** Attention weights and values at the restored rows; head outputs; MLP hidden
activations (the `down_proj` input) and weights; logits of the full-cache and the evicted run of
the same item. Gradients offline only (attribution-based neuron selection, first-order checks).

**Implementation.** The segment-aware replay of H2 (certified by G1b) with restoration hooks at
head outputs, MLP hidden activations and same-space directions; linear-algebra attribution on
cached tensors for neuron selection; Goodfire's open-source pipeline for the G2 tests, loaded in
fp16 instead of bf16, with its full-sequence crosscheck capped or removed and the 49k-token
sub-batch lowered (S5 §6; S3 §2). Targeted discovery on pool E — Goodfire's pipeline on
context-necessary predictions only (removing distant context changes the next-token distribution
by KL ≥ 0.7), on the Instruct model — runs only if it becomes necessary; the released dictionary
covers 10.3% of held-out prompts (arXiv v1; S5 §10 R17; S4 App. D), on the base model.

**Expected advantage.** A pre-registered answer to "beyond heads?" on the damage that the
strongest training-free repairs leave: heads suffice; neurons beyond heads and beyond PLS;
diffuse; or inconclusive (no claim in either direction; results reported descriptively, as
declared in advance; S5 §10 R3) — mutually exclusive verdicts, the headline one read in the
primary band (S5 §10.3 R53). Every branch is reportable; with H0 this is contribution C1.

**Compute (estimates).** Restoration runs reuse the oracle replay of H2 and are not costed
separately. Attribution: one replay per (context, target) keeping only the replayed rows'
attention — memory $O(H\!\cdot\!N)$ per layer, not $O(N^2)$; the backward pass fits only after the
loader changes above (≈ 17.2 GB at 4k; ≈ 29–30.5 GB at the default 49k-token sub-batch; S3 §2),
checked in the smoke test together with an fp16 gradient-underflow test: < 1% vs fp32, with top-5
agreement at a rate that is
unset (set by the owner in a flagged commit before the smoke test)
(S5 §10.2 R50). Coverage screen G2: est. 3–13 V100-h (seat estimates, unmeasured). Targeted
discovery, only if run: 200k–500k prompts with causal tests only on units flagged as
context-reading, ≈ 35–150 V100-h per model, conditional on batched screening and a prefix-shared
harvest (S3 re-estimate, `paper/review/raw/S3_verification_final.md` §5.3), else ≈ 45–180 V100-h (the
sum of the GPU rows of `EXPERIMENTAL_PLAN.md` §9.4) (S5 §10.1 R31); its graph build is CPU-only on
a ≥ 128 GB Linux host (0 V100-h; S3 §2). The old ≈ 50–200 is retired: it priced the CPU-only
graph build in V100-h, which S3 calls a category error (S5 §10.1 R31). A full replication of the
source pipeline is out of reach on this hardware; the causal-test stage dominates and was not
costed by the source paper (`EXPERIMENTAL_PLAN.md` §9.4).

**Closest work.**
- *The attribution technique is established (C1b_i: cited, not claimed).* Arora et al., *Language
  Model Circuits Are Sparse in the Neuron Basis* (arXiv:2601.22594, verified): neuron circuits on
  Llama-3.1-8B-Instruct in which "the same unit at different token positions" are distinct nodes
  and the attention pattern is treated "as a constant elementwise multiplier … on the value
  activations" — i.e. cross-position neuron-to-neuron attribution through frozen attention.
  Anthropic's attribution graphs do the same for transcoder features, and *Tracing Attention
  Computation Through Feature Interactions* adds QK attribution. Neither mentions caches. Also:
  *Every Component Is a Lookup: One Linear Graph for Interaction, Composition and Attribution*
  (arXiv:2605.23393, full text); *Few Neurons, Many Roles: Sparse MLP Neurons That Control
  Attention Sinks* (OpenReview lsAebgJ9sd, abstract only), a restore-and-measure precedent.
- *Neuron–head links across positions have been shown (C1a: cited, not claimed).* Cammarata,
  *Neural Networks Are Already Clean* (Goodfire essay, Oct 2026, full text): in Qwen3-32B,
  specific heads read neurons at source tokens and write onto a destination neuron, with
  head-ablation and attention-blocking tests, on hand-picked examples. Tigges et al., *Neurons as
  an Interpretable Basis* (Goodfire, Nov 2026, full text): exact same-position input decomposition
  of neurons plus community grouping, naming attention mediation as next work. Neo, Cohen, Barez,
  *Interpreting Context Look-ups in Transformers* (arXiv:2402.15055, EMNLP 2024, full text):
  neurons → responsible upstream heads. Goodfire Neuron Communities (arXiv:2611.23112) are
  final-position only.
- *The head-level account (the rival in H0, and arm (a)).* Retrieval heads are argued to explain
  why some compression methods fail (Wu et al., arXiv:2404.15574, full text, Introduction) —
  supported by head masking, not by eviction experiments. DuoAttention and HeadKV study head roles
  without functional units. LU-KV (arXiv:2602.08585) sets offline head budgets; Afterglow
  (OpenReview w2RJU9nP89, abstract only) gives a span-by-head account of query-aware needle
  failures. *Beyond Attention Entropy* (Zenodo preprint, not peer reviewed; Qwen2.5-1.5B,
  SmolLM2-1.7B and Mistral-7B-v0.3, not Llama-3.1-8B): a forward-only per-head score predicts
  single-head approximation damage with AUROC 0.93–0.96. *Lost in a Few Heads* (arXiv:2611.21917,
  full text per S1 §4): multi-key retrieval loss in sparse-attention models traced to 3–4 "blind"
  KV heads (S1 §4; the council judge reads three, S4 App. D).
- *Eviction-failure analyses without a functional decomposition.* "Binding Breaks First",
  "Pitfalls", KVDiagnosis, "How Active Readout Paths Shape KV-Cache Sensitivity" (all four:
  abstracts only).
- *Damage traced by restoration, outside eviction.* *Pinpoint Quantization* (OpenReview
  mcts2oO1Og, abstract only): quantization damage traced to heads and MLP neurons, with precision
  restored there.
- *Causal evaluation protocol (shared with H2).* ERASER (arXiv:1911.03429, full text):
  comprehensiveness and sufficiency. *Learning What Matters: Causal Evidence Sets*
  (arXiv:2607.21692, full text): block-level necessity and sufficiency by attention masking.

**Novelty risk.** Medium. C1a (context-reading neurons linked across positions to heads and cache
entries) and C1b_i (exact value- and query-side attributions) are cited, not claimed. The one
distinctive element is a restoration-based decomposition of KV-eviction damage over neuron units
vs heads vs same-space subspaces — not found within reach (moderate confidence). Searches of
arXiv, OpenReview (search API), ACL Anthology, Semantic Scholar/OpenAlex and transformer-circuits
found no earlier decomposition of KV-eviction damage over causally validated neuron groups.
Blocked sources (one list for every file, S5 §10.1 R35): OpenReview note endpoints (403) for the
four close submissions t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV and mzHYHjcJev and for Afterglow
w2RJU9nP89 (full texts unread); Google Scholar (403); DBLP (bot check); Semantic Scholar (429 on
most calls); one arXiv export-API batch (429; its queries did not run). Separately, the
attribution-machinery, binding/retrieval and alternative-index sweeps were stopped early by
time-box, and interpretability-side ICLR 2027 submissions that never mention caches were not
listed systematically (S1 §6). Programme novelty 4/10 (S4 council judge; judgement, not
data). Live race: the Goodfire team has named the cross-position case as its next step.

**Failure modes.** Heads suffice on the residual; neurons beat heads but not the PLS arm (possibly
a fan-in effect; inconclusive under the decision rule: no claim in either direction, reported
descriptively, as declared in advance; S5 §10 R3); every arm's 95% CI upper bound is below the
floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3) (diffuse; S5 §10.3 R53);
direct-path attribution (1.1) misses most of the effect (it selects arm (b) and gives the G3-read
share); the residual after the best rival is too thin to reach n_max (descriptive only); relay
dominates, so the analysis must run at Q positions, where communities are not defined; the
released communities fail the coverage screen on Instruct ("drop community, keep neurons"; a
reportable finding only if the positive control passes and the nulls fail, otherwise the screen
is void, S5 §10.1 R25); an organism or planted case is misclassified (the test is void). Each
outcome is reportable (see "What would falsify the programme").

**Experiments.** Phase 0, on pool G unless stated: the G2 coverage screen in weeks 1–2, with
G2-precision (G2_precision) in week 1 — the paired fp16 vs fp32 check on Goodfire's released,
truncated community prompts of ≤ 121 tokens on the base model (not pool G), which stays a
precision test only: threshold 0.80, unchanged; null: Goodfire's shuffled dictionary must fail the
necessity test in both precisions (gates.yaml G2_precision; S5 §3.2, §10 R4); the G3b
relay split pilot in week 3; the G3 organisms O1–O3 and power pilot (its power rule is a trigger
rule, fixed before the G4-residual pilot runs in week 3, S5 §10.2 R40; δ, the recovery floor, the
r*-selection rule and the band-placement rule, with the primary band, are fixed before the G3
pilot runs, S5 §10.2 R41, §10.3 R53),
and the G3 secondary concentration checks with nulls on half B, in week
4. The Phase 0 G3 pilot has three outcomes:
instrument valid (O1–O3 and the planted cases classified correctly; wrong-context restoration
≤ 0.05) and n_max reachable → the decisive test in Phase 1; any organism or planted case
misclassified → Axis 2 void (report Axis 1 only, or fix and re-run the pilot under the re-run
rule, S5 §10.2 R49, §10.3 R54); n_max unreachable →
Axis 2 descriptive only, and venue-trigger item (iii) fails. Phase 1, on pool P after the freeze
commit: the decisive held-out test at r* on the residual cells fixed by H0, reported with full
k-curves, AUC and Rec_h tables; it depends on G1b (oracle ≡ harness), G3b (row set) and
G4-residual (residual cells). G3-heads (G3_heads_secondary) is a gate, so it runs on held-out
contexts of pool G only (S5 §10.2 R47; gates.yaml global_rules.pool, G3_heads_secondary.test;
`MASTER_RESEARCH_PLAN.md` step 1.5). Secondary, descriptive analyses (no pass criterion;
`EXPERIMENTAL_PLAN.md` §8.3): the distribution of context dependence by class and depth, with
causal checks by distant-context masking (on pool G: flagging fixed on half A, read-outs on half B,
under the nulls and positive control of the secondary concentration checks above; S5 §2.5), and
the head → community map $B$ (pool E, S5 §2.6; built only if G2 passes or fork B runs, S5 §10.1
R29) against published retrieval-head lists. The earlier per-method $\mathrm{Rec}_C$ tables are
replaced by the two-sided test and the cut to 8 baselines (S5 §2.4, §4; full text in git
history).

---

## H2 — Causal knockout oracle with set-level tests (instrument)

**Core question.** Which eviction scores track true causal damage, at what granularity, and where
do they diverge?

**Motivation.** Scores are validated by end-task metrics. Small knockout oracles exist (AvoKV-E:
892 and 5,440 token-level candidates, one model; Behavior-Preserving: mask-level KL for
validation), neither at per-(layer, group, position) granularity across many published scores.
The set-level protocol itself has ancestors (ERASER; Causal Evidence Sets), so, within the
searches of S1 §6, only entry granularity and scale remain distinctive (S1 §2 item 4, §3); C2 was
not compared with the full context-attribution evaluation literature (S1 §6). Every other
hypothesis needs this ground truth.

**Method.** *Segments* (per regime; S5 §2.1, S2 M01). The token sequence is split into:
- **P** — BOS and sink tokens; never masked.
- **C** — maskable context; K/V from one full prefill at the harness's position ids. In the
  question-visible regime C also contains the question.
- **Q** — everything the harness feeds after compression and before generation (question in the
  hidden regime, chat-template suffix, answer prefix). Never masked, **recomputed under the
  mask**, never scored.
- **A** — the full-cache greedy answer, teacher-forced and recomputed under the mask. Targets
  $T=A$.

Q and A are replayed as one causal block at every layer with the harness's position ids. The
replay starts at the lowest layer that has a removed entry (or from the embeddings if layer 0 is
masked); `split_layer` is replaced by this asserted invariant. (A single-row replay in the style of
Goodfire's `CachedTail` would freeze Q from the full-cache run and carry evicted content to the
answer; G1b's planted faults F1 and F2 test exactly this.)

*Two label sources.* Method keep-set labels (C2 sufficiency, G4-residual, Rec baselines) come from
the harness's own physically pruned, teacher-forced pass (**B1-TF**). The segment-aware replay
(**B3**) is used for counterfactual masks at scale — single entries (sampled, stratified by each
baseline's score quantile), whole positions, random sets, first-order maps, restoration — where
G1b certifies it. B3 may label only presses that keep a subset of full-prefill entries at their
original positions, prefill in one pass, and never compress during decoding.

A dense first-order map for all entries from one backward pass: gate $\beta_e\in[0,1]$ on each
entry's attention probability, take $\partial\,\mathrm{NLL}/\partial\beta_e$ at $\beta{=}1$,
validated against the sampled exact knockouts (gate G1_oracle; S5 §3.2 adds precision@k and
Spearman within the top 1% of entries by exact damage, where the map must beat
attention × ‖W_O v‖ by a margin, unset (set by the owner in a flagged commit before G1 runs), and a
sign-flipped map that must fail).

Set-level tests adapted from Goodfire: **sufficiency** $D_T(S)\le0.2$; **necessity**
$D_T(\bar S)\ge0.7$; **context necessity** $D_T(\varnothing)\ge0.7$ — steps that do not need the
context are excluded, so answers recoverable from recency do not inflate scores.

*Certification: gate G1b, oracle ≡ harness* (G1b_oracle_equals_harness; S5 §2.2, S2 M01). Tier 1:
a small Llama-architecture model (≥ 10 layers, GQA) in fp64 through the real KVPress path; clean
build max per-row KL(B3 ‖ B1-TF) ≤ 1e-10. Tier 2: Llama-3.1-8B-Instruct fp16 both sides, KL in
fp32; τ = max(1e-3, 10 × q99.9 of the per-row KL between two B1-TF computations of the same
thing); ≥ 200 context-necessary items, both regimes, both budget modes, keep-sets {sinks-only,
EA@0.75, EA@0.875, LU-KV+EA@0.875, KVzip@0.875, one uniform-physical press}; pass =
99th-percentile answer-token KL ≤ τ. Planted faults that must FAIL (every item in tier 1; ≥ 90% of
needle-lost items in tier 2): F1 question/template/answer-prefix rows read full-prefill K/V; F2
single-row replays with earlier tail rows frozen; F3 tail starts at layer 1; F4 split_layer = 8 on
a keep-set evicting only in layers 0–7; F5 position ids re-indexed in one pipeline only; F6 mask
applied to the wrong query heads (h % 8 instead of h // 4). Anchor: B1-TF fed B1's own greedy
tokens reproduces B1's generation-time logits row by row, within a tolerance that is
unset (set by the owner in a flagged commit before the smoke test)
(for example a per-row KL bound plus argmax agreement; S5 §10.2 R45; gates.yaml
G1b_oracle_equals_harness.anchor.tolerance); the anchor must FAIL the common-mode
faults F7 (a helper shared by B3 and B1-TF puts the answer prefix into the compressed segment) and
F8 (scored rows shifted by one). Power: the smallest F1 KL on needle-lost items must exceed τ by
≥ 10×, otherwise tier 2 is redone in fp32. Strata are chosen with the harness, never with the
replay under test. On fail, B3 may not label anything until the oracle is fixed; the fix follows
the re-run rule above: a new flagged commit that records the failed run, with the deciding
reading taken on pool-G items not used in any earlier run of G1b, from the reserved slices
B_reserve_1 / B_reserve_2 of half B; at most two repairs (lead proposal), and when the slices are
used up the last failure stands (S5 §10.2 R49, §10.3 R54; gates.yaml global_rules.rerun_rule).
Phase 0, week 3.

**Required signals.** Logits, cache masks, the harness's B1-TF passes; gradients offline.

**Implementation.** Segment-aware replay (B3) on Hugging Face caches, tested against naive
recomputation (G1) and against the harness's B1-TF pass (G1b). The biggest engineering item.

**Expected advantage.** An entry-granular causal benchmark of eviction scores with set-level
tests, certified against the physical-pruning harness (C2); the labels for H0, H1 and H4–H9.

**Compute (estimates).** One 8k-token context: prefill once; each variant then replays the Q and A
rows ($m$ rows) as one causal block. At $m=64$ in fp16: ≈ 44–57 variants/s unbatched, ≈ 63–94/s
batched, ≈ 8–19/s with an fp32 tail (S3 §2); 1M single-entry knockouts ≈ 3–6 V100-hours in fp16;
the fp16 noise floor must be measured at this shape (in Phase 0 week 2). Its definition and
measurement procedure, a trigger rule, are
unset (set by the owner in a flagged commit before the floor is measured, Phase 0 week 2)
(the week-1 gates commit; H0 Mathematical formulation; S5 §10.2 R44, §10.3 R51). In Phase 0
the oracle contexts come from pool G (gates.yaml oracle_contexts) and are capped at 8k, pool G's
fresh-seed RULER at 8k serving the oracle's 8k subset;
a 16k oracle subset is built only if the pre-declared move to 16k is taken, and for gates and
design it reads pool G's fresh-seed 16k items (S5 §10.1 R30, §10.2 R46; `configs/data_pools.yaml`
G_gates_and_design.contents), with its cost
re-estimated after the smoke test (S5 §6, §10 R10). Dense first-order maps at fp16 ≈ 4 MB per
context (8k × 32 × 8); 2,000 contexts ≈ 8 GB. G1b: est. 5–10 V100-h.

**Closest work.** AvoKV-E; Behavior-Preserving KV (validation appendix); SWIFT (ICLR 2027
submission, abstract only: 1,792 interventions); AT2 / ContextCite (source-level ablation
attribution); ForesightKV "Golden Eviction"; ERASER (arXiv:1911.03429, full text:
comprehensiveness / sufficiency); *Learning What Matters: Causal Evidence Sets* (arXiv:2607.21692,
full text: block-level necessity / sufficiency by attention masking); *Beyond Attention Entropy*
(Zenodo, not peer reviewed: ≈ 1.5M single-head interventions).

**Novelty risk.** Medium-high as an idea; the additions, within reach (S1 §3, §6), are scale,
entry (position, layer, KV-group) granularity and the oracle's certification against the
physical-pruning harness (G1b). The set-level protocol has a 2019 ancestor (ERASER), and ≈ 1.5M
head-level interventions already exist, so no size claim is made. Position as an instrument.

**Failure modes.** Single-entry damage ≈ 0 almost everywhere (redundancy) → use position- and
set-level tests; teacher-forced answer-token KL may not reflect free-running generation (S2 M07) →
the G1b anchor checks B1-TF against B1's own generation-time logits (the check that can fail,
judged against the anchor tolerance in the Method; S5 §2.2, §10.2 R45);
oracle-optimal keep-sets are also scored end-to-end and reported, descriptively (S5 sets
no criterion for this; S2 M07); G1b fails → B3 labels nothing until the oracle is fixed, and
method keep-sets keep their B1-TF labels.

**Experiments.** Rank correlation and precision@k of C2's score set — the scoring rules of the
eight main baselines plus the appendix entries (SubKV, GraphEviction, KeyDiff) — against the
oracle, by layer, group, task type and budget. This set replaces "≥ 12 published scores" (lead
decision; the owner may widen it, under the default event for open choices above, S5 §10.2 R48;
S5 §4, §10 R13). G1 in Phase 0 week 2, G1b in week 3. (The
fork-A comparison of realised and predicted future attention is withdrawn with H3.)

---

## H3 — Function-conditioned demand (method fork A): withdrawn

Withdrawn (2026-11-21): LU-KV's offline head budgets on Expected Attention largely remove the
needle failure that motivated fork A, so fork A is withdrawn as specified — S2 M14; S5 §1 (C3).
Idea: estimate future attention separately for each context-reading function, not as one average.
A successor is considered only if it beats LU-KV + Expected Attention under both budget modes.
Full text in git history before this commit.

---

## H4 — Neuron-mediated path term (method fork B): optional, deferred; not in Phase 0

**Status.** Optional, deferred; not in Phase 0 (S5 §1: C4 optional, deprioritised; S5 §3.2: G6
deferred with fork B). Everything below applies only if fork B runs. If it does not,
Behavior-Preserving KV appears only in the question-visible appendix table (S5 §4), checked by the
pre-edit `EXPERIMENTAL_PLAN.md` §5 rule: at least two cells of the original table within 2
points; a failure is reported, not hidden (S5 §10.1 R28; gates.yaml
success_criteria.behavior_preserving_appendix_check).

**Core question.** Does adding the path through downstream MLP neurons to an output-aware score
improve agreement with causal damage, especially for early and middle layers?

**Motivation.** The strongest question-visible score (Behavior-Preserving KV) propagates the
removed term along the direct residual path to the unembedding and states that it "treats the
responses of later attention, MLP, and normalization layers as approximation error". Its singleton
score alone is ≈9 RULER points above the isotropic version of the same term, so the metric
matters. For early layers the direct path to the output is weak; their effect is mediated.

**Method.** *Query-time form.* With $J_t$ the final-norm Jacobian and $W$ the unembedding,
Behavior-Preserving uses $\Delta z\approx WJ_t\sum_\ell\Delta u_\ell$. Add a single hop through a
sparse neuron set $\mathcal N_t$ (community neurons active at $t$, or top-attributed neurons):
$$\widehat{\Delta x}^L_t=\sum_{\ell}\Big[\Delta u_\ell+\!\!\sum_{n\in\mathcal N_t,\ \ell'(n)\ge\ell}\!\!w^{out}_n\big(\kappa^g_n\tilde w^{g}_n+\kappa^u_n\tilde w^{u}_n\big)^{\!\top}\Delta u_\ell\Big].\tag{4.1}$$
*Write-time form.* A precomputed positive semi-definite matrix per query head,
$$Q^{\ell h}_{\mathcal N}=W_O^{\ell h\top}\Big[\sum_{n\in\mathcal N,\ \ell'(n)\ge\ell}\pi_n\big(c^g_n\tilde w^g_n\tilde w^{g\top}_n+c^u_n\tilde w^u_n\tilde w^{u\top}_n\big)\Big]W_O^{\ell h},\tag{4.2}$$
with $c^{g}_n=\mathbb E[(\kappa^g_n)^2]$, $c^u_n=\mathbb E[(\kappa^u_n)^2]$ estimated on pool E
(S5 §2.6; `configs/data_pools.yaml` E_estimation), giving the payload
$\lVert v_i-\mu\rVert^2_{Q}$ for use inside any attention-based host.

**Reader ladder** (the experiment is the comparison between rungs):

| Rung | Readers | Tests |
|---|---|---|
| R0 | none: $\lVert W_Ov\rVert$, $\lVert\bar v-v\rVert$ | isotropic payloads (as in CAOTE, DropKV, Expected Attention) |
| R1 | unembedding rows, direct path | Behavior-Preserving KV — the published bar |
| R2 | R1 + all MLP neurons (full local Jacobian) | does the MLP path add anything? |
| R3 | R1 + size-matched random neurons | is neuron selection doing work? |
| R4 | R1 + attribution-selected neurons, not clustered | is causal selection the ingredient? |
| R5 | R1 + community neurons | does community structure add to R4? |
| R6 | empirical Fisher on the residual stream | gradient-based reference |
| R7 | metric fitted per head to the oracle | ceiling for static quadratic forms |

**Required signals.** Weights; values; attention rows at scoring positions (query-time form);
neuron activations at $t$ for $\kappa$. No backward pass at inference.

**Implementation.** Re-implement Behavior-Preserving KV (no official code found) as a KVPress
press; (4.1) as an extension; (4.2) as a `ScorerPress` payload. $Q$ storage for Llama-3.1-8B:
32 matrices of 128 × 128 per layer (one per query head), ≈ 2 MB per layer at fp32, over 32 layers:
≈ 64 MB in total (lead arithmetic: 1,024 matrices × 128 × 128 × 4 bytes; S5 §10.2 R50).

**Expected advantage.** Better causal fidelity for early/middle layers; possibly equal quality at
lower cost than mask refinement. Per-community terms make each decision attributable.

**Compute.** (4.1): $|\mathcal N_t|$ dot products per candidate on top of Behavior-Preserving
(itself ≈7× SnapKV's scoring time). (4.2): one 128-dim quadratic form per entry per query head —
of order 0.1% of a forward pass (estimate).

**Closest work.** Behavior-Preserving KV (unembedding readers, direct path); KVgrad (gradient
norm, scalar); SWIFT (second-order, abstract only); CALFA-KV (diagonal Fisher, for quantisation);
CAOTE appendix (writes the MLP path, does not use it); OBCache, LaProx, ReST-KV, DropKV
(isotropic).

**Novelty risk.** High for "downstream-aware payload" in general (done). Medium for the
MLP-neuron reader term: not found in the Stage 1 searches, which rate it a minor variation of
Behavior-Preserving KV (S1 §3, C4). Honest positioning: an extension of Behavior-Preserving KV
along the path it omits, with an interpretable basis.

**Failure modes.** The MLP hop explains little beyond the direct path; R5 does not beat R3/R4;
R6/R7 dominate (then the method is the gradient metric and communities only interpret it); the
static form loses what the query-time form gains; adverse reports that the payload metric barely
changes retention sets (LORE-KV ablation; arXiv:2609.03515).

**Experiments.** Oracle agreement by rung and by layer band; share of single-entry damage
explained by direct path, + MLP hop; end-task at 75 / 90% removed with the question visible against
Behavior-Preserving KV (re-implemented; in the main table only if fork B runs) and the
question-visible main baselines StreamingLLM, SnapKV and DuoAttention (S5 §4; DuoAttention with
the released gates and the on-the-fly-gates variant, reported by the fraction of entries removed
with its nominal head fraction stated alongside, §10 R1; DropKV and Ada-KV are dropped from the
main tables). Gate G6 (G6_mlp_path; S5 §3.2, §10 R2, S2 M27): the single primary endpoint is
overall R2 − R1 Spearman ≥ 0.05 on its 95% CI lower bound (layers 0–15, ≥ 0.10, is secondary and
reported only); a community claim needs the CI lower bounds of R5 − R3 ≥ 0.03 and of R5 − R4 > 0
(the latter was a point estimate ≥ −0.01); null (must fail): R3 drawn with a different random seed
per rung must not pass R5's criterion in any of 20 draws (gates.yaml G6_mlp_path; S2 M27; S5 §10
R4); on fail, drop fork B or keep the term without the word "community". End-task claim (fork-B
use; S5 §3.2, §10.1 R28, S2 M32): the Behavior-Preserving re-implementation must reproduce ≥ 4
cells of the original table within ±1.0, including its full-cache anchor, or fork B's end-task
claim is dropped; the margin over it becomes the re-implementation error + 1.5 (was a flat 1.5),
measured on RULER-8k, with LongBench not worse, on Llama and a second model (gates.yaml
success_criteria.fork_B).

---

## H5 — Functional redundancy and coverage

**Core question.** Are entries that differ in key space redundant in what they feed downstream,
and does selecting for functional coverage beat independent top-k?

**Motivation.** Redundancy is widely asserted; no measurement of it was found in the sources read
(`KV_CACHE_SOTA.md` §5; not specifically searched, S1 §5). Existing redundancy terms use key
cosine similarity. Equation (0.1) says an entry is redundant when the remaining attended values
produce the same output: the effect depends on $\bar v_t-v_i$.

**Method.** The functions $f$ form the FunctionSet $F$ (§0), which is fixed on half A of pool G
together with $\Delta$ (S5 §2.5, §2.6, §10 R8; `configs/data_pools.yaml` G_gates_and_design). Their
priors $\pi_f$ are estimated on pool E and are used only if fork B or a fork-A successor revives the
FunctionSet (S5 §2.6; `configs/data_pools.yaml` E_estimation note). Signature
$\phi_f(e)=\sum_h\hat\alpha^{\ell h}_i\,R^{\ell h}_f(v_i-\mu)$, with $\hat\alpha$ an estimated
future attention weight (e.g. Expected Attention's) and $Q_f=R_f^\top R_f$ from (4.2). Greedy
maximisation of the monotone submodular objective
$$F(S)=\sum_f\pi_f\,\psi\Big(\sum_{e\in S}\lVert\phi_f(e)\rVert\Big),\quad\psi\text{ concave increasing},\tag{5.1}$$
under the budget (greedy has the usual $1-1/e$ guarantee).

**Required signals / implementation.** As H4 plus a low-rank factor per function; lazy greedy per
layer.

**Expected advantage.** Tight budgets on aggregation and multi-document tasks.

**Compute.** $O(N\cdot|F|\cdot\text{rank})$ per layer; overhead must be measured.

**Closest work.** R-KV, KeyDiff, GraphKV, MixKV, "Beyond Mean Attention" (key-space); CapKV
(leverage scores); FidKV (per-query coverage, abstract only); SCTS (greedy SAE-concept coverage for
visual tokens, ACL 2026); mask refinement in Behavior-Preserving KV (≈+1.9 points over singleton).

**Novelty risk.** High in form; only the space in which redundancy is measured differs (function
space rather than key space), and no search targeted it (S1 §5).

**Failure modes.** Key-space and function-space redundancy coincide; greedy overhead outweighs
gains; set effects are small (the +1.9 above suggests a modest ceiling).

**Experiments — measure first.** (i) Near-duplicate rate and functional coverage of top-k kept
sets for five methods (not found in the sources searched; unverified, as no search targeted it —
S1 §5). (ii) Pairs where the two notions disagree: knock out one of each pair; which notion
predicts damage? Only if (ii) favours function space: (iii) top-k vs (5.1) at fixed budget.

**Phase.** Out of Phase 0 (not in the S5 §5 schedule). Step (i) is listed among the secondary
descriptive analyses (`EXPERIMENTAL_PLAN.md` §8.3). Step (iii) uses (5.1), whose priors $\pi_f$ are
used only if fork B or a fork-A successor revives the FunctionSet; it then runs with the
format-prior holdout check: FunctionSet from E vs E + G, each evaluated once on P on
pre-registered target sub-tasks; the claimed gain must exceed the measured inflation (S5 §2.6;
`configs/data_pools.yaml` checks).

---

## H6 — Writer-side community signatures

**Core question.** Does the pattern of communities whose neurons fire *at* a context token predict
how much later positions will need it?

**Motivation.** The most literal reading of "neuron-community-aware eviction", and the cheapest
signal.

**Method.** $\sigma_C(i)=\frac1{|C|}\sum_{n\in C}\mathbb 1[|a_n(i)|>\theta_n]$; regress oracle
position-level damage on $\sigma(i)$; coverage selection over $\sigma$.

**Required signals.** MLP activations at context positions. **Implementation:** small.
**Compute:** negligible. **Expected advantage:** none claimed.

**Closest work.** SCTS; S3-Attention (context tokens as SAE feature IDs); NeuFS.

**Novelty risk.** Medium (template published in vision).

**Failure modes.** A community firing at $i$ explains the prediction at $i$, not whether $i$ is
read later. The source paper found activation-only scores no better than a shuffled control for
finding important neurons at the same position — a neighbouring negative result, not a test of
this hypothesis.

**Experiment — one decisive test.** Predict oracle position-level damage from $\sigma(i)$, from
attention × value norm, and from both. Gate G7 (G7_writer_side): $\sigma$ passes only if the 95% CI
lower bound of its added AUROC is ≥ 0.02 (global rules above; S2 M36); otherwise stop. Reported
either way. Null:
unset (set by the owner in a flagged commit before G7 runs)
(gates.yaml G7_writer_side.named_null; S5 §10 R4, §10.1 R37).

**Phase.** Out of Phase 0: G7 (G7_writer_side) moved out, thresholds unchanged (S5 §3.2; S3 §3).

---

## H7 — One functional currency for global budgets

**Core question.** If damage is expressed as change in the same downstream units for every layer
and head, can one global top-k replace hand-designed layer/head budgets?

**Motivation.** Budgets are hand-shaped (PyramidKV), heuristic (CAKE, Ada-KV), profiled (HeadKV,
LU-KV) or learned. H4's scores are in common units (fork A's, H3, are withdrawn).

**Method.** Global top-k on an entry score $s(e)$ in those common units, with a per-layer floor;
compare the induced profile with published allocation rules. Report under both a non-uniform
budget and a physically enforced uniform per-head budget.

**Required signals / implementation / compute.** As H4 plus a global sort.

**Expected advantage.** Removes a tuned component; gives an interpretable budget profile.

**Closest work.** LaProx (model-wide comparable scores); LU-KV; Ada-KV; HeadKV; DuoAttention;
"Make Each Token Count"; DefensiveKV (joint across layers).

**Novelty risk.** High as a standalone claim. **Failure modes:** scale mismatch across depth;
starving early layers; gains vanish under physical uniform budgets (reported to cost 14–62 points,
arXiv:2608.25230).

**Experiments.** Allocation ablation at fixed total memory. Not a headline.

**Phase.** Out of Phase 0: it needs fork scores; fork A is withdrawn and fork B is optional and
deferred.

---

## H8 — Demand state during decoding

**Core question.** Do currently active functions predict which entries the next steps will need?

**Motivation.** Long generations alternate between reading context and local continuation.
Existing state variables are attention-sparsity regime (ThinKV), parsed phase (AgentKV), query
clusters (BeaconKV). A functional state would be more specific.

**Method.** Demand $d_f(t)=\mathrm{EMA}_\tau[\mathrm{act}_f(t)]$ from a forward-only detector,
for each function $f$ of the FunctionSet (see H5); $\pi_f\leftarrow d_f(t)$ in a
function-weighted eviction score (fork A's, now withdrawn; see H3); evict periodically.

**Required signals.** MLP activations at the current position. **Compute:** negligible.

**Prerequisites** (gate G8, G8_decode_state; thresholds unchanged, S5 §3.2; each criterion judged
on its 95% CI lower bound, global rules above). (1) Forward detectability of certified community
activity, AUROC ≥ 0.8 (listed as unexplored by the source paper). (2) Persistence: lag-64
autocorrelation of $d_f$ ≥ 0.3 and ≥ 2.0 × that of time-shuffled activity, the named null
(gates.yaml G8_decode_state; S5 §10 R4); the autocorrelation over 16–256 steps is reported as a
descriptive curve.

**Expected advantage.** Long reasoning traces at tight budgets — if anything.

**Closest work.** ThinKV, AgentKV, BeaconKV, WakeKV, EpiKV, R-KV, AvoKV-E.

**Novelty risk.** Low for the state variable. **Scientific risk: high.** Reported headwinds: with
the prompt protected, uniform random eviction matches the strongest baseline on reasoning
(arXiv:2609.03430, abstract); adaptive triggers failed in arXiv:2609.03515.

**Failure modes.** Either prerequisite fails; the regime rewards no scorer.

**Verdict.** Out of Phase 0: G8 (G8_decode_state) moved out, thresholds unchanged (S5 §3.2;
S3 §3). Build only if both prerequisites pass and a fork-A successor beats LU-KV + Expected
Attention under both budget modes (fork A as specified is withdrawn; S5 §1).

---

## H9 — Oracle-distilled learned predictor (control)

**Core question.** How well can a small model predict oracle damage from write-time features, and
do interpretable features carry as much as raw hidden states?

**Motivation.** Gives the ceiling for any score computable when an entry is written, and tests
whether the interpretable features of H4 (H3 is withdrawn) are sufficient statistics for it.

**Method.** Per-layer MLP on (a) the hidden state at the entry's position, (b) per-function
features from H4 (H3 is withdrawn), (c) both.

**Mathematical formulation.** $\hat y_e=g_\theta(\phi(e))$, minimising
$\sum_e(\hat y_e-\log(D_T(e)+\epsilon))^2$ over oracle-labelled entries, with contexts split into
train and test; report rank correlation and keep-set sufficiency on held-out contexts.

**Required signals.** Hidden states and values at write time; oracle labels from H2.

**Implementation.** Small supervised probes; no change to the model.

**Expected advantage.** None as a method. Diagnostic value only.

**Compute.** A few GPU-hours on H2's labels (estimate).

**Closest work.** KVzap, Fast KVzip, KVgrad's distilled predictor, TRIM-KV, "Make Each Token
Count", ForesightKV, LookaheadKV, Locret; *The Gating Mechanism of KV Cache Eviction*
(arXiv:2611.07605, cited by title per S5 §7, S1 §8 and `paper/review/S1_citation_check.md`; "IndexMem++"
is its repository's method name) argues against regressing per-key labels.

**Novelty risk.** Very high.

**Failure modes.** Labels dominated by near-zero damage; probes overfit to task type; the
hidden-state probe far exceeds the feature probe, meaning the interpretable features miss most of
the learnable signal — itself a result to report.

**Experiments.** (a) vs (b) vs (c) on held-out contexts and held-out task types.

**Verdict.** Not a contribution. (a) is the ceiling; (b) versus (a) measures how much learnable
signal the interpretable features hold.

---

## H10 — Attention-chunk communities (existing SubKV)

**Core question.** Does keeping or dropping whole attention-graph communities beat token-level
selection under real eviction and generation?

**Status.** Implemented; never validated (`REPOSITORY_AUDIT.md`).

**Motivation (original).** Tokens that attend to each other form "reasoning episodes"; keeping an
episode whole avoids misleading partial context.

**Method.** Chunk the sequence, average one layer's head-mean attention between chunks, threshold,
run Louvain, keep whole communities by summed attention until the budget is exhausted.

**Mathematical formulation.** `REPOSITORY_AUDIT.md` §4.

**Required signals.** A full $N\times N$ attention matrix from one layer.

**Implementation.** Exists (`subkv/`); must be ported to act on real caches per layer.

**Expected advantage.** Claimed for multi-hop QA; unsupported by any generation-based result.

**Compute.** $O(HN^2)$ memory for the attention matrix — more than the cache it compresses — plus
Louvain on $N/c$ nodes.

**Closest work.** CommunityKV (Leiden on a token attention graph, 30 Sep 2026); PRKV (PageRank on
attention graphs, 16 Nov 2026); ChunkKV (chunk-atomic eviction, NeurIPS 2025); EpiCache; ClusterKV;
SentenceKV; PagedEviction.

**Novelty risk.** Very high; each ingredient is published. A program-evolution study attributes
+67.2 RULER points to the scorer and ≈0.1 to chunk structure (arXiv:2608.14555, one cell, authors'
own baseline); fixed chunking shows phase sensitivity (arXiv:2609.36322, abstract).

**Failure modes.** Causal attention makes the chunk graph mostly local, so communities may be
contiguous position bands; score is a sum, biased to large communities; unstable under Louvain
seed; single layer, head-averaged.

**Experiments.** One run in the new harness: atomic versus token-level top-k with the *same*
scorer, question hidden and visible, $R$ = 0.5 / 0.75. CommunityKV is dropped from the main tables
and is not on the appendix list (S5 §4, §10 R7), so whether it is compared is
unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P)
(S5 §10.2 R48 default event).

**Verdict.** Appendix only (S5 §4, §10 R7): SubKV v1 and GraphEviction (v1 project code;
GraphEviction differs from SubKV only in chunk scoring, `REPOSITORY_AUDIT.md` §4), ported and run
once in the new harness; not main-table baselines. The run contrasts "structure from attention"
with "structure from neuron function". Report the result honestly, whichever way it goes.

---

## Coverage of the brief's directions

| Brief | Where | Outcome |
|---|---|---|
| A. Community-aware eviction | H6 (writer side); H1 (reader side); H3 withdrawn | Writer side: test once, expect rejection; out of Phase 0. Reader side: the two-sided test of H1, with neurons as the primary unit arm; communities enter only as a secondary arm, if the coverage screen G2 passes. |
| B. Functional redundancy | H5 | Measure first; build only if function space predicts damage better than key space. |
| C. Interpretability-guided importance | H4 (H3 withdrawn) | Fork A withdrawn as specified; fork B optional, deferred; not in Phase 0. |
| D. Cross-layer functional dependency | H1, H4, H7 | Analysis: where the recoverable residual is mediated — head-output directions, MLP neurons, a same-space subspace, or none (H1); early-layer mediation (H4, deferred); H7 out of Phase 0. |
| E. Causal attribution | H2, H1, H9 | Oracle certified against the harness (G1b) and restoration-based decomposition: pursue. Learned predictor: control. |
| F. Adaptive allocation | H0, H7 | Head-level offline budgets (LU-KV) are a rival repair tested in H0. H7: consequence, not a claim; out of Phase 0. |
| G. Hybrid SOTA | H0 (LU-KV + EA, KVzip+; Afterglow as a query-aware wrapper); H4 on Behavior-Preserving KV | H0 measures what the strongest training-free repairs leave (the rival-repair table). Fork A's hosts went with H3; fork B is optional and deferred. |

## What would falsify the programme

Every branch below is reportable (S5 §1, §2.4); none ends the paper, but each changes what it
claims. Fork A is withdrawn and fork B is optional, so the paper is the audit (H0, H1) with its
instrument (H2); a method claim arises only if fork B runs and passes.

**Axis 1 — why selection fails (H0; G4_residual and Step 0).**
- **Rival accounts suffice.** No 4k residual after the best rival exceeds the measured fp16 floor
  → the pre-declared move to 0.9375 removal or to 16k fresh-seed RULER / LooGLE on pool G
  (LongBench as pool-P reporting only), in the order declared with the
  trigger rules (gate readings stay on pool G; see H0 Experiments; S5 §10.1 R20, §10.2 R46); at
  4k alone this triggers the move, not the verdict. "Rivals suffice" is declared only after the
  move, and only if at least one task family has reachable n: in every such family the 95% CI
  upper bound of the best-rival residual is ≤ the floor + the trigger margin, at 4k and after the
  move, read on half B of pool G outside the reserved slices for the best rival selected on half A
  (S5 §10.3 R56). Families without reachable n are reported as inconclusive; if no family has
  reachable n, the verdict is "inconclusive", never "rivals suffice" (S5 §10.1 R18, amended by
  §10.2 R43; gates.yaml G4_residual.rivals_suffice_rule). Then the reportable result is the rival-repair table, with
  "rivals suffice" worded conditionally on which model and data built LU-KV's shipped curves; if
  n_max is unreachable, Axis 2 is descriptive only and venue-trigger item (iii) fails.
- **(a) Not recovered by the search.** Reported as "not recovered by the search": the search
  recovers less than the Step 0 recoverable share of the item's damage, which is
  unset (set by the owner in a flagged commit before Phase 0 week 3, with the search procedure)
  (S5 §10.1 R24; H0 Method step 3). This is a lower bound on recoverability, possibly
  budget-limited, never "unrecoverable". Those cells give Axis 2 no remainder shown to be
  recoverable by the search, and they do not count towards venue-trigger item (ii) (S5 §1;
  gates.yaml G4_residual.venue_trigger). How item (ii) aggregates over cells is a trigger rule,
  unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3)
  (S5 §10.1 R19; gates.yaml G4_residual.venue_trigger.cell_aggregation_for_item_ii).
- **(b) Recoverable only by a selection that knows the question.** Read from the QA 2×2 (question
  used for scoring × question K/V computed before or after compression); a selection result in its
  own right. Branch (b) vs (c) is read from this 2×2's contrasts with a pre-declared margin,
  unset (set by the owner in a flagged commit before pool P opens)
  (S5 §2.3b, §10 R11; gates.yaml G4_residual.axis1_b_vs_c_margin).
- **(c) Recoverable and missed for other reasons.** Damage on the QA cells that the strongest
  repairs leave, that the search recovers, and that the 2×2's contrasts (with the margin above) do
  not assign to (b). Non-QA cells are not split into (b) and (c): they report "recovered by the
  search" vs "not recovered by the search" (S5 §10.1 R33; gates.yaml
  G4_residual.step0.split_b_vs_c). The recoverable remainder that Axis 2 examines (S5 §1) is
  therefore (b) and (c) on the QA cells plus the damage recovered by the search on the non-QA
  cells (this file's reading); its primary cells, and the trigger rule that fixes which items enter
  the decisive test (the Axis-2 item set, S5 §10.3 R52), are in H1.
- **Step 0 broken.** The search recovers less than LU-KV + EA's keep-set at the same budget → the
  search is broken and is fixed before Axis 2 (gates.yaml G4_residual.on_fail; S5 §2.3b, §10 R4),
  under the re-run rule: a new flagged commit that records the failed run, with the deciding
  reading taken on pool-G items not used in any earlier run of Step 0, from the reserved slices
  B_reserve_1 / B_reserve_2 of half B; at most two repairs (lead proposal), and when the slices are
  used up the last failure stands (S5 §10.2 R49, §10.3 R54; gates.yaml global_rules.rerun_rule);
  until then branches (a)–(c), which rest on its split, are not read (this file's reading).

**Axis 2 — where the recoverable remainder is mediated (H1; G3_mediation at r*).** The verdicts
are mutually exclusive, and the headline verdict is read in the primary band, declared with the
band-placement rule before the G3 pilot (Phase 0 week 4); the other bands are secondary (S5 §10.3
R53; gates.yaml G3_mediation.phase1_decisive.decision).
- **Heads suffice.** The 95% CI upper bound of Rec(neuron arm) − Rec(head arm) is below δ (neurons
  do not exceed heads by δ; this covers heads beating neurons) and the head arm's 95% CI lower bound
  is ≥ the floor (erratum E3, S5 §10.4) → the residual is a head-level effect; no neuron claim.
- **Neurons beyond heads and beyond PLS.** The Holm-adjusted 95% CI lower bounds of both
  Rec(neuron arm) − Rec(head arm) and Rec(neuron arm) − Rec(PLS arm) are > 0, the point estimate
  of Rec(neuron arm) − Rec(head arm) is ≥ δ, and the 95% CI lower bound of Rec(neuron arm) is
  ≥ the floor (S5 §10.3 R53) → the neuron claim of
  C1. The word "community" additionally needs G2 to pass, arm (c) to meet the same rule, and
  G3_concentration_secondary to pass with every null failing.
- **Diffuse.** Every arm's 95% CI upper bound is below the floor (S5 §10.3 R53) → no sparse
  mediation at this budget.
- **Inconclusive.** Anything else (for example, neurons beat heads but not the PLS arm) → no claim
  in either direction, with the results reported descriptively, as declared in advance (S5 §3.1,
  §10 R3; gates.yaml global_rules.inconclusive_in_G3_mediation). The decisive test reads pool P
  once, at the pre-declared n, so no data are added (S5 §10.1 R22, §10.2 R39; gates.yaml
  global_rules.pool_P_single_look, G3_mediation.phase1_decisive.decision.inconclusive).
- **Void.** O1–O3 or the planted rank-1 / rank-16 / neuron-sparse cases are misclassified → no
  Axis-2 reading is reported; report Axis 1 only, or fix and re-run the pilot (a new flagged
  commit that records the failed run, with the deciding reading taken on pool-G items not used in
  any earlier run of the pilot, from the reserved slices B_reserve_1 / B_reserve_2 of half B; at
  most two repairs (lead proposal), and when the slices are used up the last failure stands;
  S5 §10.2 R49, §10.3 R54). If n_max is
  unreachable in the Phase 0 power pilot, Axis 2 is descriptive only and venue-trigger item (iii)
  fails.

**Units and the optional fork.**
- **Coverage screen fails (G2).** "Drop community, keep neurons": arm (b) stays primary and the
  word "community" leaves the title and abstract. G2 passes only if coverage clears the floor AND
  the positive control passes AND both nulls fail (S5 §10.3 R55; gates.yaml
  G2_coverage.pass_requires). The failed screen is a reportable finding only
  if the positive control (community 180900) passes and the nulls fail; otherwise the screen is
  void and the instrument is fixed under the re-run rule (S5 §10.1 R25, §10.2 R49, §10.3 R54, R55;
  gates.yaml G2_coverage.void_rule, global_rules.rerun_rule; H1).
- **No concentration (G3_concentration_secondary fails).** No community-level claim.
- **Relay dominates (G3b).** No claim about read paths at the answer where the lower 95% bound of
  φ_dir/D_both is below 0.5; where φ_rel/D_both ≥ 0.2 the analysis also runs at Q positions.
- **G3b void.** Any hand-wired validation circuit misclassified → G3b is void: no claims about
  read paths at the answer until it is fixed (gates.yaml G3b_relay.on_fail; S5 §10 R4).
- **Fork B (H4), only if run.** No MLP-path gain (the 95% CI lower bound of overall R2 − R1
  Spearman stays below 0.05) → drop fork B; R5 not beating R3 and R4 by the G6 rule, or the
  seeded-R3 null passing R5's criterion in any of its 20 draws → keep the term without the word
  "community"; the re-implementation fails its ≥ 4-cell check → no fork-B end-task claim.
