# Experimental Plan

Date: 2026-11-20. Implements `RECOMMENDED_DIRECTION.md`. Budgets are stated as fraction
**removed** $R$; the brief's 50% / 20% / 10% kept correspond to $R$ = 0.50 / 0.80 / 0.90.

**Revised 2026-11-21 (Stage 5)** from `paper/review/S5_CHANGE_SPEC.md` ("spec" below); the lead
resolutions of spec §10 (R1–R17), §10.1 (R18–R38), §10.2 (R39–R50) and §10.3 (R51–R61, the last
Stage 5 round) override earlier spec text.
Gate names and thresholds are those of `configs/gates.yaml` (version 2.4.1; draft, not yet confirmed
by the owner); data pools are those of `configs/data_pools.yaml` (version 1.4.1; draft, unfrozen). The Stage 1–4
reports in `review/` (S1–S4, including the Stage 4 council) are in-project AI readings, not peer
review.

All compute figures are **estimates** made without running anything. Each is to be replaced by a
measurement before the corresponding phase starts.

---

## 0. Hardware: 3–4 × NVIDIA V100 32 GB

Stated by the project owner on 2026-11-20. The plan below assumes **3 cards** and treats a fourth
as headroom. Whether the cards are dedicated is not yet known: the old scripts pin `cuda:4` and
`cuda:5`, which suggests a shared multi-GPU machine.

**What the V100 changes** (checked against primary sources where marked)

| Fact | Consequence |
|---|---|
| No FlashAttention-2: its README lists "Ampere, Ada, or Hopper GPUs" only [checked] | Use PyTorch `sdpa` attention. Latency and throughput numbers are labelled "V100, no FlashAttention" and are not comparable with papers run on newer GPUs. Peak memory remains comparable. |
| SDPA silently falls back to its *math* kernel for a grouped-query model on sm_70 (PyTorch 2.5–2.13, current HF `transformers`): HF passes `enable_gqa=True` on a maskless prefill, the memory-efficient kernel rejects unequal head counts, and the math kernel materialises the full attention matrix, so unchunked prefill runs out of memory above roughly 6–7.5k tokens [S3 §1: the lead re-checked the HF `transformers` 5.9.0 and PyTorch v2.8.0 source; the v2.13.0 restriction and the v2.14.0 acceptance are agent-reported; the token limit is an estimate] | **GQA fix:** load in fp16 and patch `transformers.integrations.sdpa_attention.use_gqa_in_sdpa` to return `False`, so HF expands K/V with `repeat_kv` (transient ≈ 2 × S × 4,096 × 2 bytes per layer, an estimate) and SDPA runs the memory-efficient kernel. The smoke test asserts it (below). Whether PyTorch ≥ 2.14 wheels, which accept unequal head counts, still support sm_70 is unverified. |
| No native bf16: `torch.cuda.is_bf16_supported()` returns true for compute capability ≥ 8 only, otherwise via emulation [checked in PyTorch source]; V100 is 7.0 | Run models in **fp16**; compute every KL, softmax-over-vocabulary and score accumulation in fp32. Models trained in bf16 can overflow fp16 activations; this is checked per model in the smoke test, not assumed. KVPress already guards one fp16 overflow case in its attention patch [checked]. |
| KVPress has no custom CUDA kernels; non-uniform budgets are applied by patching attention [checked in source] | Every KVPress baseline should run on a V100 with `sdpa` and the GQA fix. Only `ObservedAttentionPress` (H2O-style) needs `eager` attention, i.e. a full N×N matrix, and `KVComposePress` switches to `eager` temporarily — neither is used (§5): from code reading, not measurement, S3 judges that `ObservedAttentionPress` runs out of memory from ≈ 8k and that `KVComposePress` does so below 16k (S3 §2; the latter verdict "partly", with no access label). |
| The official KVzip repository installs `flash-attn` and adapts an AdaKV CUDA kernel [checked] | Use KVPress's KVzip press, not the official repo. |
| 32 GB per card | An 8B model in fp16 is 16 GB of weights, leaving ≈ 14 GB for cache and activations. A 14B model (28 GB) needs two cards. A 70B model does not fit even on four cards in fp16. |
| ≈ 2.5–3.5× slower than an A100 for this workload (our estimate: ≈ 2.3× lower memory bandwidth, ≈ 2.5× lower fp16 tensor throughput, no FlashAttention) | All compute in §9 is in **V100-hours**, bracketed, and replaced by the smoke-test measurements. |

**The old 2,000-token limit does not apply.** It came from `output_attentions=True`, which
materialises every layer's N×N attention matrix (`engine/model_wrapper.py:25,97`). With `sdpa`,
the GQA fix above and per-layer scoring, memory is dominated by weights, cache and MLP
activations; without the fix the math kernel brings back a quadratic score tensor.

**Expected context limits for an 8B model on one card** (with the GQA fix; to be confirmed by the
smoke test): 4k and 8k comfortable; 16k expected to fit; 32k possible with chunked prefill and
last-token-only logits; 128k not feasible. Without the fix even 8k fails (S3 §1). KVPress's KVzip
needs extra memory of about one 2,048-token chunk, not twice the cache (fits at 16k, ≈ 27 GB at
32k with the fix); KVgrad (no longer a main baseline, §5) runs forward and backward per 256-token
chunk and fits narrowly at 16k (≈ 29 GB), not at 32k (S3 §2; code reading and estimates).

**Step 0.0 — smoke test (half a day on the box, before anything else).** Measure, for
Llama-3.1-8B-Instruct and each candidate second model in fp16, with the GQA fix applied:
1. peak memory for prefill at 4k / 8k / 16k / 32k with `sdpa`, chunked and unchunked;
2. seconds per RULER-4k sample (full cache and SnapKV), and per LongBench sample;
3. fp16 against fp32 on 50 samples: logit KL and agreement of greedy answers (fp32 weights need
   two cards for an 8B model);
4. whether Goodfire's `CachedTail` replay and its attribution backward pass fit in 32 GB in fp16
   (the source used 80 GB GPUs and bf16), and whether gradients underflow;
5. throughput of single-entry knockouts at 8k.

**Smoke-test assertions** (S3 §1–§2; spec §6). Each must fail if its problem is present:
1. *Efficient-only backend:* the prefill runs inside an SDPA backend context that allows only the
   memory-efficient kernel, so a silent fallback to the math kernel raises. Planted: the unpatched
   model on torch < 2.14 must raise (`paper/review/raw/S3_verification_final.md` §4, S1a).
2. *Memory slope:* peak(8k) − peak(4k) < 2 GB (the math kernel's quadratic score tensor makes the
   difference several GB).
3. *SDPA spy:* a wrapper records `enable_gqa` and the chosen backend on every layer, and fails
   unless every call has equal K and Q head counts and fp16 queries; the head-count part is
   dropped only if torch ≥ 2.14 and assertion 2 passes (`paper/review/raw/S3_verification_final.md`
   §4, S1c).
4. *Finite fp16 activations:* every decoder-layer output, every `down_proj` input and output and
   the logits are finite, with max |activation| < 32,752; scorer outputs are finite. (In HF Llama,
   RMSNorm and eager softmax upcast to fp32; SiLU·up, `down_proj` and the residual stream stay in
   fp16 with no guard — S3 §2.) Planted: a forward hook that writes 40,000 into one element of
   layer 16's output must trip the assertion (`paper/review/raw/S3_verification_final.md` §4, S2a).
5. *fp16 attribution gradients:* underflow < 1% vs fp32, with top-5 agreement against fp32 at a
   rate that is unset (set by the owner in a flagged commit before the smoke test;
   `paper/review/raw/S3_verification_final.md` §4 proposes 0.95, a proposal, not a value). Planted:
   multiplying the loss by 2^-24 before backward must trip it (same source, its assertion S3).
6. *Prefill peak memory:* ≤ 18 / 22 / 27 GB at 4k / 16k / 32k with the fix. These bounds are
   pre-declared from S3's estimates (`paper/review/raw/S3_verification_final.md` §4, its assertion S4,
   writes them as `assert` thresholds). The smoke run asserts these bounds, and a breach fails the
   smoke test; the measurements of item 1 replace only the planning estimates of the compute plan
   (the context limits above, §9.2), not the bounds, so the assertion can fail (spec §10.1 R32, a
   lead resolution).
7. *G1b anchors:* the harness's teacher-forced pass (B1-TF), fed B1's own greedy tokens, reproduces
   B1's generation-time logits row by row (G1b, §8.1), within a tolerance that is unset (set by the
   owner in a flagged commit before the smoke test; a per-row KL bound plus argmax agreement is an
   example, not a value; spec §10.2 R45; `G1b_oracle_equals_harness.anchor.tolerance`); it must
   fail the planted common-mode faults F7 (a helper shared by B3 and B1-TF puts the answer prefix
   into the compressed segment) and F8 (scored rows shifted by one) (spec §2.2; `configs/gates.yaml`
   `G1b_oracle_equals_harness` anchor).

**Goodfire attribution on a V100** (S3 §2): switch Goodfire's loader from bf16 to fp16; cap or
remove its full-sequence crosscheck; lower the 49k-token default sub-batch. With these changes S3
estimates ≈ 17.2 GB at 4k and ≈ 29–30.5 GB at the default 49k-token sub-batch.

**Graph build (census) for targeted discovery** runs on CPU only: 0 V100-hours, on a Linux host
with ≥ 128 GB RAM (fork start method); ≈ 70–100 GB is used with 10 workers (S3 §2, §4). That host
is a new owner decision (`MASTER_RESEARCH_PLAN.md` §6).

Every V100 figure in this plan is a bracket until these measurements exist, except the
pre-declared bounds of the smoke assertions above, which the measurements test rather than replace.

---

## 1. Principles

1. **Harness before method.** No result is trusted until nine public leaderboard cells are
   reproduced (gate G0, §8.1).
2. **Real eviction, real generation.** Every score comes from generating with a physically pruned
   cache. The retention-proxy metric of the old repo is not used anywhere.
3. **Question hidden by default.** Question-visible results are reported in separate tables.
4. **Two budget types.** Uniform physical per-head budget (a dense tensor can store it) and global
   non-uniform budget (evaluated by masking). Both, for every method that supports them.
5. **Same harness for every number.** No baseline is imported from another paper. The full-cache
   score is printed in every table.
6. **Everything is logged.** Each run writes config, seed, git commit, library commits, and
   per-sample inputs, outputs and scores under `results/`. The previous runs kept none and cannot
   be recovered.
7. **Four data pools.** Every estimated object and every design decision maps to exactly one of
   the hash-frozen pools E / G / D / P (§4.2; `configs/data_pools.yaml`): estimation data (pool
   E), gates and design choices (pool G), λ and T (pool D; fork-A hyperparameters, used only if a
   fork-A successor is revived), reported results (pool P, read only after a freeze commit). Any
   ablation that picks a design runs on G or D. No hyperparameter is chosen on any reported
   benchmark.
8. **Controls are first-class.** Each claim has a named control that could defeat it (§8).
9. **Gate rules** (`configs/gates.yaml` `global_rules`; they apply to every gate unless the gate
   says otherwise). One primary endpoint; n from a power calculation on pool G; contexts as the
   resampling unit; decision on the 95% CI bound (lower bound for "≥", upper bound for "≤"); Holm
   correction within a gate; a named null that must fail, with its result recorded; planted
   faults recorded; a gate without a natural null gets a planted fault instead (spec §3.1); a gate
   whose named null passes, or whose planted fault is not caught, cannot pass: it is void and the
   re-run rule applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (spec §10.3 R55; `global_rules.void_rule`); every gate decision, in any
   phase, uses pool G only, never P (spec §10.2 R47); zones pass / fail / inconclusive
   (inconclusive → add data up to n_max, then fail; adding data applies only to gates on pool G,
   with at most two looks, the initial n and n_max, and a Bonferroni correction over looks, α/2
   each (lead proposal); venue-trigger items get one look, at the signed n; spec §10.3 R57;
   `global_rules.look_schedule`); pool P is analysed once, at the pre-declared n, with no interim
   looks, and on P an inconclusive result makes no claim and is reported descriptively (spec §10.1 R22;
   `global_rules.pool_P_single_look`); a gate with an unset threshold cannot be evaluated, and the
   harness refuses to evaluate it. An open choice that has no stated event in this plan or in
   `configs/gates.yaml` is unset (set by the owner in a flagged commit before the run it governs,
   and before pool P opens if it affects pool P) (spec §10.2 R48; `global_rules.default_event`).
   **Re-run rule** (spec §10.2 R49, §10.3 R54; `global_rules.rerun_rule`): a repair after a failed
   control (Step 0, a void G2 screen, a void G3 pilot, G1b) is a new flagged commit that records the
   failed run; the deciding reading is then taken on pool-G items not used in any earlier run of
   that control, from the two reserved hashed slices of half B (`configs/data_pools.yaml`
   `G_gates_and_design.halves.B_reserve_1`, `B_reserve_2`; §4.2); at most two repairs per control
   (lead proposal, fixed at the pool freeze); when the slices are used up, the last failure stands.
   Exceptions to the pool rule (spec §10.1 R27, spec §10.2 R47; `global_rules.pool`): G0 runs on
   pool P under the carve-out of §4.2 and compares full-set scores with published full-set scores,
   so the CI-bound rule does not apply to it; the Phase 1 decisive G3 test
   (`G3_mediation.phase1_decisive`) and the Phase 1 residual table (`G4_residual.best_rival`,
   §8.3; its confirmatory 4k cells use reserved-seed RULER-4k items that G0 did not run, spec
   §10.3 R59) run on pool P after the freeze commit. G3-heads uses held-out contexts of pool G (spec
   §10.2 R47). The decisive G3 test runs once and uses a one-sided 95% bound for its "heads suffice" branch (erratum E3); for
   `G3_mediation`, "fail" means no claim in either direction, with the results reported
   descriptively, as declared in advance; on pool P no data are added (spec §3.1, spec §10 R3,
   spec §10.2 R39; `configs/gates.yaml` `global_rules.inconclusive_in_G3_mediation`,
   `G3_mediation.phase1_decisive.decision.inconclusive`).

---

## 2. Phases

**What the phases deliver** (`paper/review/S5_CHANGE_SPEC.md` §1: the council's decision, adopted as
the default; owner sign-off pending). The central claim is *a two-axis audit of question-hidden
KV-eviction damage on Llama-3.1-8B-Instruct*.
- **C1** (lead; analysis, publishable on every branch). *Axis 1 — why selection fails:* after the
  strongest training-free repairs (token-level span propagation; head-level offline budgets,
  LU-KV; KVzip+ scoring normalisation), is the remaining damage (a) not recovered by an
  answer-aware subset keep-set search at that budget, (b) recoverable only by a selection that
  knows the question, or (c) recoverable and missed for other reasons? A search gives a lower
  bound on recoverability: it can show that damage is recoverable, never that no subset recovers
  it. *Axis 2 — where the recoverable remainder is mediated:* by head-output directions; by MLP
  neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
  (diffuse). A pre-registered two-sided test with planted organisms and nulls decides (§8.3);
  every outcome is reportable.
- **C2** (instrument): the segment-aware oracle certified equal to the physical-pruning harness
  (G1b), and entry-granular causal labels with set-level tests.
- **Rival-repair table** (result; candidate for an early workshop paper): the strongest
  training-free repairs of question-hidden eviction on one model family, with per-sub-task
  residuals.
- **C3 (fork A): withdrawn as specified** (S2 M14; stub in §10). **C4 (fork B):** optional,
  deferred; not in Phase 0.

Stated prior (from verified public cells, not V100 fp16): the most likely 4k answer is "rival
accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench (§11). This is
a prior, not a verdict: at 4k, "no residual above the floor" triggers the pre-declared move;
"rivals suffice" is declared only after the move and only by the rule of §10, which needs at least
one task family with reachable n; if no family has reachable n, the Axis-1 verdict is
"inconclusive", never "rivals suffice" (spec §10.1 R18, amended by spec §10.2 R43; §10).

| Phase | Weeks | Content | Exit |
|---|---|---|---|
| **0. Smoke test, harness, oracle, gates** | 1–5 | Schedule below: smoke test; segment-aware oracle; gates G0 to G4-residual and the G3 pilot on Llama-3.1-8B-Instruct (§8.1) | Decision meeting: the G3 pilot outcome (proceed / void / descriptive, §8.1) and the venue trigger (below) |
| **1. Audit (C1, C2)** | 5–10 | Residual table (≈ 25–35 cells; best rival per sub-task fixed on pool G, residual measured once on pool P); Step 0, then the decisive two-sided G3 test on pool P after the freeze commit, if the G3 pilot says proceed; head-level arm; C2 labels; targeted discovery only if needed | Axis 1 and Axis 2 tables complete on one model |
| **2. Baselines and fork B** | 8–14 | Main matrix of the 8 baselines (§5) on Llama; fork B only if run (optional, deferred); design choices on pool G (pool D's λ and T are fork-A hyperparameters, used only if a fork-A successor is revived) | Main results on one model |
| **3. Breadth and ablations** | 14–18 | Second model family per the venue rule below (results + reduced C1 replication); ablations; efficiency; extra benchmarks; 14B on two cards if capacity remains | All tables final |
| **4. Writing** | 18–22 | Draft; repeat the three novelty searches; internal review | Submission-ready |

**Venue** (spec §1; replaces the earlier NeurIPS-first wording). NeurIPS 2027 main track (deadline
estimated early May 2027, not yet announced) only if the Phase 0 trigger holds: on fresh-seed pool
G under V100 fp16, (i) the best-rival residual exceeds the measured noise floor in ≥ 2 task
families with reachable n, (ii) Step 0 shows the residual is recoverable by a subset keep-set,
(iii) a testable neuron arm remains. The trigger residual is read on half B of pool G, outside the
reserved slices, for the best rival b* selected on half A (spec §10.3 R56;
`G4_residual.best_rival_halves`). A trigger that cannot be evaluated has not held (spec §10.3 R60;
`venue_trigger.evaluability`). Otherwise TMLR (best fit), ICLR 2028 (late September 2027,
estimated) with 16k / LongBench and a second model family, and an ICML 2027 workshop paper
(workshop deadlines not announced; `PUBLICATION_STRATEGY.md`) from the rival-repair table plus
the coverage measurement. Three of the trigger's rules come first: the residual's endpoint and
unit (per-sub-task task-score points or per-item answer-token ΔNLL), the noise floor's definition
and measurement procedure, and the form of the per-item margin relative to the floor are unset
(set by the owner in a flagged commit before the floor is measured in week 2, namely the week-1
gates commit; spec §10.3 R51, which supersedes the event of spec §10.2 R44 for these;
`venue_trigger.residual_endpoint_and_floor`). The other rules are unset (set by the owner in a
flagged commit before the G4-residual pilot runs, Phase 0 week 3): the margin above the noise
floor (`venue_trigger.residual_margin_over_noise_floor`); how "reachable n" (= n_max from the
pool-G power pilot) is computed from the power pilot, namely the power rule (target power, α,
effect size), the per-item ΔNLL margin over the fp16 floor, in the form fixed in week 1 (spec
§10.2 R40, which supersedes the event "before the G3 pilot" of spec §10.1 R21;
`G3_mediation.phase0_pilot.power_rule`, `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`),
the Axis-2 item set, that is, which items count toward n (`venue_trigger.axis2_item_set`), and the
rule for cells whose best rival the replay (B3) cannot label
(`venue_trigger.unlabellable_best_rival_cells`) (spec §10.3 R52); whether a residual that appears
only after the pre-declared move counts for item (i) (spec §10.2 R42;
`venue_trigger.post_move_residual_counts`); what counts as a "testable neuron arm"; what counts as
a task family (a proposal, not a value: RULER's own task categories, from memory, to be checked
against the RULER paper); and how cells are aggregated for item (ii). The pilots (weeks 3–4)
supply the values. Reachable n (= n_max) is the value computed under these rules from the pilots;
it is signed in a flagged commit before the decision meeting (week 5), and pool P's n_max is that
signed value (spec §10.2 R40; `venue_trigger.reachable_n`). The decision meeting (week 5) only
applies the rules (spec §10.1 R19; `G4_residual.venue_trigger`). The order of the pre-declared
move is also unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3,
with these rules; §8.3; spec §10.1 R20; `G4_residual.move_order`). Novelty
4/10; main-track odds ≈ 10–20% overall (judgement, not data). Start 23 Nov 2026 → week 22 ends
mid-April 2027.

**Compute priority**, cut from the bottom if capacity runs out: (1) smoke test and Phase 0 gates;
(2) C1 and C2 on Llama; (3) the baseline main matrix on Llama, and fork B only if run; (4) second
model family, per the venue rule; (5) ablations and extra benchmarks; (6) 14B. Nulls and controls
are never what gets cut (S3 §5).

**Phase 0 schedule** (spec §5; it must agree with `MASTER_RESEARCH_PLAN.md` §4,
`ARCHITECTURE.md` §7 and `RECOMMENDED_DIRECTION.md` §6). G2/G3 come right after G0/G1.

| Week | Card A | Card B | Card C | Decided |
|---|---|---|---|---|
| 1 | Smoke test; segment-aware oracle build | G2 coverage screen part 1 (Instruct recalibration slice; G2-precision paired fp16/fp32) | KVPress env; harness B1; G0 cells | gates commit (flagged) lands first; G2-precision |
| 2 | G1 (replay vs naive) and fp16 noise floor | G2 coverage screen part 2 (nulls; branches) | G0: nine cells incl. LU-KV + EA 0.75/0.875, EA 0.875, KVzip, KVzip+ | **G0, G1, G2** |
| 3 | G1b with planted faults F1–F8 | G3b relay split pilot (pool G) | G4-residual pilot (8 cells) + Step 0 pilot | **G1b, G3b** |
| 4 | G3 organisms O1–O3 and power pilot (pool G) | G3 secondary concentration checks with nulls (half B of pool G) | spare / reruns | **G3 (pilot), G4-residual** |
| 5 | Buffer; decision meeting with the venue trigger | | | decision |

Why G1b and G3b sit between G2 and G3: the G3 pilot depends on both (G1b certifies the oracle that
G3's restoration uses; G3b fixes the row set). G4-residual (week 3) defines the residual cells
that G3's primary test uses. Nothing else (no method work, no G6–G8) sits between G0/G1 and
G2/G3. The rules that judge the week-3 and week-4 pilots are fixed in flagged commits before those
pilots run: the residual's endpoint and unit, the noise floor's definition and measurement
procedure and the form of the per-item margin in the week-1 gates commit, before the floor is
measured (week 2; spec §10.3 R51); the other trigger rules, including the power rule, the per-item
ΔNLL margin, the Axis-2 item set and the rule for cells whose best rival B3 cannot label (spec
§10.3 R52), before the G4-residual pilot (week 3); δ, the recovery floor, the r*-selection rule
and the band-placement rule, with the primary band (spec §10.3 R53), before the G3 pilot (week 4).
Reachable n (= n_max) is signed in a flagged commit before the
decision meeting, and the decision meeting in week 5 applies the rules (§2, §8.1, §8.3 Axis 2 item
10; spec §10.1 R19; spec §10.2 R40, which supersedes the event of R21, and R41).
**The decisive held-out G3 test is no longer in Phase 0**: Phase 0 runs only the G3 pilot
(organisms, instrument validation, power), with three outcomes (§8.1); the decisive test runs on
pool P in Phase 1.
Out of Phase 0 (council): the full rival factorial, KeyDiff × Afterglow, LU-KV curve
regeneration, construction (b) of the old G2, P3 GPU work; G6 (fork B) deferred; G7, G8 out.

---

## 3. Models

| Role | Model | Layers / KV groups / query heads | KV memory per token (fp16) | Fits on | Communities |
|---|---|---|---|---|---|
| Primary | meta-llama/Llama-3.1-8B-Instruct | 32 / 8 / 32 | 131 KB | 1 card | released for the base model (1,941); coverage screened on the Instruct model (G2, §8.3); targeted discovery on context-necessary prompts only if needed |
| Second (one of) | Qwen/Qwen3-8B | 36 / 8 / 32 | 147 KB | 1 card | targeted discovery |
| | Qwen/Qwen2.5-7B-Instruct | 28 / 4 / 28 | 57 KB | 1 card | targeted discovery |
| Optional scale check | Qwen/Qwen2.5-14B-Instruct | 48 / 8 / 40 | 197 KB | 2 cards | none; end-task only |
| Analysis only | meta-llama/Llama-3.1-8B (base) | 32 / 8 / 32 | 131 KB | 1 card | released |

KV memory per token = 2 × layers × KV groups × 128 × 2 bytes. At 16k tokens: 2.1 / 2.4 / 0.9 /
3.2 GB; at 32k: 4.2 / 4.7 / 1.8 / 6.3 GB. 128k contexts and 70B models are out of reach.

**Second model family: only per the venue rule (§2).** The ICLR 2028 route adds it together with
16k / LongBench; without it the audit is a single-family 8B study at 16k or less (S4 venue fit).
Its runs are not part of Phase 0; the smoke test (§0) only checks each candidate's fp16 safety and
memory.

**Choosing the second model.** Qwen3-8B is preferred because it is on the public leaderboard and in
the Expected Attention, KVzap and Behavior-Preserving tables. It is used only if the smoke test
shows fp16 is safe for it (step 0.0, item 3). Otherwise Qwen2.5-7B-Instruct, which the old repo
already ran in fp16 on these V100s (forward passes only, so output quality was never checked) and
whose 4 KV groups make it the cheapest cache to work with.

Rationale for Llama first, and the departure from the brief's Qwen2.5-first ordering:
`RECOMMENDED_DIRECTION.md` §5. The V100 budget strengthens it: Llama-3.1-8B (base) is the only
model in this plan with a released community dictionary (Goodfire release 2026-11-12-4c7e9dd;
`configs/data_pools.yaml`). The Instruct model is screened against that dictionary (G2, §8.3) and
needs a targeted discovery run only if one becomes necessary (§9.4).

---

## 4. Data

### 4.1 Evaluation benchmarks

| Benchmark | Use | Setting |
|---|---|---|
| **RULER** (13 sub-tasks) | main; separates methods above 75% removed | 4k (leaderboard-comparable) and 16k; 32k for the final top methods only if the smoke test allows. Sweeps use 100 samples per sub-task (1,300); reported cells use 500 per sub-task (6,500). Per-sub-task and category scores |
| **LongBench v1** (16 English tasks) | main | official prompts and metrics (F1 / ROUGE / accuracy / edit-sim); inputs truncated to 16k tokens (32k if feasible), stated in every table |
| **LongBench-v2** (503 multiple-choice) | long-context reasoning | only items that fit in 16–32k — a minority of the set, so treated as a small, noisy supplement |
| **SCBench** | multi-turn / multi-request reuse — the natural question-hidden setting | shared-context modes, subsets ≤ 32k |
| **Multi-query SQuAD** (KVzip protocol) | second-question accuracy after first-question compression | we found no table of second-question accuracy in the papers read (unverified: no systematic search was run; S1 §5); short contexts, cheap |
| **NeedleBench multi-needle** | multi-item retrieval | 16k |
| ~~InfiniteBench~~ | 100k+ contexts | **dropped**: does not fit on a 32 GB card |
| **LongEval** (line retrieval) | legacy comparability | optional |
| **IFEval, multi-instruction** | instruction retention under eviction (after "Pitfalls") | 4k–8k system prompts |
| **MATH500 / AIME** with a reasoning model | decode-time eviction | only if gate G8 passes |

The reported runs of these benchmarks belong to pool P (§4.2): they are read only after the freeze
commit, except for G0's carve-out. Every gate decision, in any phase, and all design choices use
the fresh-seed RULER (4k, 8k and 16k) and LooGLE of pool G, never these sets; the exceptions are
G0's carve-out and the Phase 1 decisive G3 test and residual table, which run on pool P after the
freeze commit (spec §10.1 R27; spec §10.2 R46, R47; principle 9). The residual table's
confirmatory 4k cells use reserved-seed RULER-4k items of pool P that G0 did not run, and this is
disclosed (spec §10.3 R59). LongBench is pool-P reporting
only, also in the 16k branch of the pre-declared move (§8.3; spec §10.2 R46).

### 4.2 Data pools

Four pools, frozen by content hash before Phase 0 and recorded in `configs/data_pools.yaml` (spec
§2.6; S2 M05, M06, M21). Every hash is null until the freeze commit; a pool with a null hash
cannot be used, and pool P cannot be read before its freeze commit.

| Pool | Contents | Used for |
|---|---|---|
| **E** estimation | discovery and calibration web text (FineWeb-Edu / Wikipedia / FineMath mix); no synthetic retrieval data; no item from any reported benchmark | communities (targeted discovery, if run), B, top_heads, μ_f, Σ_f, π_f, c_n |
| **G** gates & design | RULER regenerated with fresh seeds (same generator settings) at 4k, 8k and 16k (8k for the oracle's 8k subset; 16k used only if the pre-declared move goes to 16k), LooGLE; not LongBench (spec §10.2 R46) | all gates; F and Δ (fixed on half A; spec §2.5, spec §10 R8); \|F\|, m, γ pooling, payload, aggregation, prior, fork, host, target sub-tasks |
| **D** dev | fresh-seed RULER, separate split | λ, T |
| **P** report | the leaderboard RULER-4k set, reserved-seed RULER-4k (the confirmatory 4k residual cells, on items G0 did not run; spec §10.3 R59), reserved-seed RULER-16k, all LongBench, SCBench etc. | reported results only, after freezing |

Pool P's entry in `configs/data_pools.yaml` (version 1.4.1) also names the multi-query SQuAD (KVzip
protocol) and IFEval reported runs and the Phase 1 oracle-set items for reported results (spec
§10.1 R30), and reserved-seed RULER-4k for the confirmatory 4k residual cells, which G0 never runs;
this is disclosed wherever those cells are reported (spec §10.3 R59).

Pool G is split into halves A (fitting and design choices) and B (held-out checks inside Phase 0),
frozen by hash and stratified by sub-task × length. Two hashed slices of half B, `B_reserve_1` and
`B_reserve_2`, are frozen with the halves and held back for the deciding readings after a first and
a second repair of a control (re-run rule, principle 9: items not used in any earlier run of that
control; at most two repairs per control, a lead proposal fixed at the pool freeze; when the slices
are used up, the last failure stands; spec §10.2 R49, §10.3 R54; `configs/data_pools.yaml`
`G_gates_and_design.halves.B_reserve_1`, `B_reserve_2`).
Fixed on half A only (spec §2.5): Δ (or a
pre-declared value), sink exclusion (positions 0–3), flagging (→ F), top-k ranking, every null
set with seeds, the head comparator, and a power calculation for n; these are evaluated only on
half B, with contexts resampled. The FunctionSet statistics (μ_f, Σ_f, π_f) are used only if fork
B or a fork-A successor revives them. The head → community map B is built only if the G2 coverage
screen passes (community arm) or fork B runs; the Axis-2 head arm does not need it (spec §10.1
R29; `configs/data_pools.yaml` `E_estimation.note`). Pool D's λ and T are fork-A
hyperparameters (pre-edit `RECOMMENDED_DIRECTION.md` §4.3, in git history), used only if a fork-A
successor is revived.

**Objects estimated for the audit** (added after the council; all on pool G, halves A/B where a
Phase 0 held-out check needs them): the best rival b* per sub-task × budget (selected on half A;
its trigger residual and any "rivals suffice" interval are read on half B, outside the reserved
slices; spec §10.3 R56); Axis-2 arm membership
(attribution-selected neurons, PCA / PLS directions, head-output directions); band placement; r*;
proposals for δ and the floor; strata; n and n_max (power pilot); the G2 KL-threshold
recalibration (Instruct slice) and the resample-ablation donor rule; the Step 0 search settings.

**External calibration data outside our pools** (recorded, not controlled): DuoAttention gates
(BookSum plus passkeys, 1k–128k context; verified by the council judge); LU-KV curves (model, base
or Instruct, and data unknown; the LU-KV repository's default calibration file is one Chinese
novel of 5,257 characters with 30 questions; the owner asks the authors); Goodfire communities
(found on Llama-3.1-8B base, on web text; release 2026-11-12-4c7e9dd).

**G0 carve-out.** G0 reproduces public cells, so it runs on the leaderboard RULER-4k set (pool P).
It runs published baselines only; it is read only for the harness verdict; its per-item outputs
are sealed (hash recorded) and no design choice may read them; the best rival is chosen on pool G
only (half A; spec §10.3 R56). Because G0 runs the rival arms on the leaderboard RULER-4k items,
the confirmatory 4k residual cells on pool P use reserved-seed RULER-4k items that G0 did not run
(spec §10.3 R59). The public leaderboard aggregates are already known to us; this is stated wherever P results
on those cells are reported.

**Rules.** Every estimated object and every design decision maps to exactly one pool; report-pool
runs happen only after a freeze commit; any ablation that picks a design runs on G or D.
**Checks** (each must be able to fail): *pool overlap* — no item (by normalised-text hash) appears
in two pools, and the check must fail on a planted duplicate (a lead addition, not from the
referees); *format-prior holdout* — FunctionSet from E vs E + G, each evaluated once on P on
pre-registered target sub-tasks; the claimed gain must exceed the measured inflation (applies only
if fork B or a fork-A successor revives the FunctionSet).

### 4.3 Analysis and calibration sets

| Set | Pool | Use | Size |
|---|---|---|---|
| Oracle set | G (halves A/B) for gates and design, including the Phase 1 scale-up; P only for Phase 1 reported results, after the freeze commit (spec §10.1 R30); how many of the added contexts go to each pool is unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; default event, spec §10.2 R48) | knockouts, attribution, gates | ≈300 contexts in Phase 0 (`configs/gates.yaml`); in Phase 1, n from the pool-G power pilot (≈1,000 contexts budgeted in §9); contexts ≤ 8k tokens in Phase 0; a 16k oracle subset, drawn from pool G's 16k items (spec §10.2 R46), is built only if the pre-declared move to 16k is taken (§8.3), with its cost re-estimated after the smoke test (spec §6, spec §10 R10); targets = the full-cache greedy answer, teacher-forced (§7) |
| Discovery corpus | E | targeted community discovery, only if needed | FineWeb-Edu / Wikipedia / FineMath mix as in the source work, filtered to context-necessary positions; 200k–500k prompts per model, documents ≤ 4k tokens (the source's own cap) |
| Calibration corpus | E | function statistics $(\mu_f,\Sigma_f)$, $\pi_f$, $c_n$ — only if fork B or a fork-A successor revives them | ≈5M tokens, disjoint from all benchmarks |

No hyperparameter is chosen on any reported benchmark.

---

## 5. Baselines

All run in the same harness. "KVPress" = implementation available in the library. Cut to 8
(+ references) by `paper/review/S5_CHANGE_SPEC.md` §4.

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
(KVzip+ cwe 93.94 vs KVzip 84.34 at 0.875; lead-recomputed (2026-11-21, Space commit e81fc403a5;
`paper/review/checks/recompute_leaderboard_cells.py`), also verified by the council judge, S4 App. D;
cross-run: the two cells use different model-id strings and config schemas, S4 App. D); KeyDiff
moves to the appendix.

Appendix only: SubKV and GraphEviction (v1 project code, ported and run once in the new harness),
KeyDiff. Dropped from main tables: EchoPress, KVgrad, KVzap, Compactor, CriticalKV, DropKV,
PyramidKV, Ada-KV, HeadKV, CAKE, LaProx, TOVA, Knorm, ChunkKV, R-KV, BeaconKV, ThinKV, CommunityKV,
CAOTE, DefensiveKV, GVote, LookaheadKV / LAQ, AgentKV, TRIM-KV, and Expected Attention with offline
statistics (a fork-A proxy control, withdrawn with fork A). "Random with the prompt kept" is a
variant of the random reference. `ObservedAttentionPress` and `KVComposePress` are not used
(memory, S3).

Fork B and its reader-ladder rungs are optional, deferred and not in Phase 0 (§8.5).

Withdrawn (2026-11-21): fork A withdrawn as specified — S2 M14.
Idea: run fork A on each host (Expected Attention, EchoPress, KVzip), with hybrids and proxy controls.
Full text in git history before this commit.

DuoAttention runs in two configurations, labelled separately (spec §4, spec §7, spec §10 R1, R15):
released gates (leaderboard cells 0.75: mean 73.20; 0.88: mean 26.50; also verified by the
council judge, S4 App. D) and on-the-fly gates (leaderboard cell 0.75: niah_single_3 99.8 /
niah_multikey_3 99.6 / cwe 95.2 / mean 93.71; also recomputed earlier by the lead,
`paper/review/S1_citation_check.md`); all these cells are lead-recomputed (2026-11-21, Space commit
e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`). The 0.75 / 0.88 labels are the
leaderboard's; DuoAttention's
budget parameter `head_compression_ratio` is a head fraction (verified by the council judge on
KVPress main, S4 App. D). Both configurations are reported and compared by the fraction of
entries removed, with the nominal head fraction stated alongside (§6).

Re-implemented baselines are validated against at least two cells of their own paper before use.
Where a baseline cannot be reproduced within 2 points, that is reported, not hidden. For
Behavior-Preserving KV this rule is the check for its appendix use (fork B not run): at least two
cells of the original table within 2 points, a failure reported, not hidden
(`success_criteria.behavior_preserving_appendix_check`); if fork B runs, the stricter S2 M32 check
of §10 applies instead (≥ 4 cells within ±1.0, including its full-cache anchor) (spec §10.1 R28).

---

## 6. Budgets

- Main: $R\in\{0.50,\ 0.75,\ 0.80,\ 0.875,\ 0.90\}$ (kept 50 / 25 / 20 / 12.5 / 10%).
- Extreme: $R=0.9375$ on RULER only (where reconstruction scorers collapse). It is also one
  branch of the pre-declared move of §8.3 if no 4k residual exceeds the measured fp16 floor (the
  order of the branches is unset (set by the owner in a flagged commit before the G4-residual
  pilot runs, week 3; §8.3 item 7); the lead proposes this branch first, spec §10.1 R20).
  Leaderboard cells: KVzip 74.37, KVzip+ 74.16; lead-recomputed (2026-11-21, Space commit
  e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`), also verified by the council judge
  (S4 App. D); cross-run: both cells use the model-id string `Meta-Llama-3.1-8B-Instruct`.
- Fixed-token budgets {128, 512, 1024, 2048 per head} on LongBench, question visible, for
  comparability with CAKE / Ada-KV / LAVa style tables.
- Budget accounting: protected sink and recent tokens count inside the budget for every method.
- **Same retained fraction** (spec §2.3b; `configs/gates.yaml` `G4_residual`): all arms are
  compared at the same retained fraction (LU-KV's row for $R$ = 0.875 actually removes 0.880).
- **DuoAttention** (both configurations of §5: released gates and on-the-fly gates) is reported
  and compared by the fraction of **entries** removed, not of heads: its budget parameter is a
  head fraction (§5), which is stated alongside (spec §10 R1).
- The kvpress commit is pinned, and the model-id keys are patched so that one model load serves
  LU-KV and DuoAttention (they key on different id strings).

---

## 7. Metrics

| Group | Metric | How |
|---|---|---|
| Task quality | benchmark-native scores; per-sub-task; relative to full cache | official scorers |
| Long-context retrieval | RULER retrieval categories; multi-needle recall | — |
| Generation fidelity | KL and top-1 agreement to the full-cache distribution on answer tokens (teacher-forced) | harness |
| Damage (Axis-2 endpoint) | teacher-forced answer-token ΔNLL: the increase in NLL of the full-cache greedy answer (targets T = A, teacher-forced and recomputed under the mask; spec §2.1) under the evicted cache | method keep-sets labelled from the harness's pruned teacher-forced pass (B1-TF); counterfactual masks from the replay (B3) where G1b certifies it |
| Recovery | Rec(arm) = share of an item's ΔNLL removed by restoring the arm's units to their full-cache values; primary at one rank r*, AUC secondary, full curves reported (§8.3) | an item counts only if its ΔNLL exceeds a margin above the measured fp16 floor; the form of the margin relative to the floor is unset (set by the owner in a flagged commit before the floor is measured in week 2, namely the week-1 gates commit; spec §10.3 R51), and the margin itself is a trigger rule, unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec §10.2 R40); which items count toward n (the Axis-2 item set) and the rule for cells whose best rival B3 cannot label are trigger rules too, unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec §10.3 R52; `G4_residual.venue_trigger.axis2_item_set`, `unlabellable_best_rival_cells`); r* is chosen on pool G by a selection rule that is unset (set by the owner in a flagged commit before the G3 pilot runs, week 4; spec §10.2 R41); council proposals, not values: 3 × the floor at the m-row tail shape, r* = 32 |
| Perplexity | NLL of the reference continuation under the evicted cache — only where a reference exists | not the old repo's "perplexity", which never used the evicted cache |
| Generation quality | ROUGE / F1 on summarisation and QA; output-length ratio (eviction is reported to lengthen outputs) | — |
| Causal fidelity | Spearman and precision@k against the knockout oracle; keep-set sufficiency $D_T(S)$ | C2 |
| Functional coverage | share of context-reading functions with function-level damage below threshold; Rec per arm (above) | C1 |
| Interpretability consistency | stability of the context-reading set across data halves and seeds (Jaccard / ARI); agreement between first-order attribution and causal restoration; coverage of the released communities at answer positions on the Instruct model (G2 coverage screen); replication across model families (only per the venue rule, §3) | C1 |
| KV memory | retained entries; bytes; **peak allocated GPU memory during decode** with a physically pruned cache | `torch.cuda.max_memory_allocated` — comparable across hardware |
| Prefill latency | seconds per prompt, including any extra passes | V100 32 GB, `sdpa`, no FlashAttention, fp16; batch 1 and 4; 4k and 16k. Reported as relative cost against SnapKV and full cache; absolute times are not comparable with papers on newer GPUs |
| Selection overhead | scoring + selection + cache rebuild, seconds | same |
| Decode latency / throughput | ms per token; tokens per second | same |
| Offline cost | V100-hours for discovery and statistics, and CPU core-hours for the graph build, per model | logged |

Statistics: paired bootstrap 95% intervals over contexts (the resampling unit, §1) for every
reported difference, with Holm correction within a gate and across the hypothesis hierarchy;
per-sub-task tables alongside averages. With 6,500 samples the standard error on a RULER-4k average is about
0.3–0.6 points; with the 1,300-sample sweep subset, about 0.7–1.3 points — enough to rank methods
that differ by tens of points at high compression, not enough for 1-point claims, which are made
only on full-size runs.

---

## 8. Experiments

### 8.1 Phase 0 gates
Thresholds are those of `configs/gates.yaml` version 2.4.1 (a flagged change commit that supersedes
version 2.3 and changes no threshold value; draft, not yet confirmed by the owner). The gate rules
of §1 (principle 9), including the void rule, the look schedule and the re-run rule, apply to every
gate (spec §10.3 R54, R55, R57).

Rename note (v2, v2.1, v2.2): G2a → G2-precision; G2b (transfer) → retired, replaced by the G2 coverage screen; G4 routing ceiling → retired with fork A, replaced by G4-residual; G5 → retired with fork A; key `kvzip_0.88` → `kvzip_0.875` (v2.1; value unchanged); key `null` → `named_null` in G7 and G8 (v2.2; spec §10.1 R37); retired values are kept in `configs/gates.yaml` under `retired:`.

| Gate (key) | Test | Pass | If it fails | Week |
|---|---|---|---|---|
| **G0** (`G0_harness`) | fp16-vs-fp32 check on 50 samples; then nine KVPress leaderboard cells (RULER-4k, pool P under the carve-out of §4.2) on V100 in fp16 with SDPA, with sub-task scores. Reference cells: full cache 95.69; SnapKV 0.50 69.66 (question hidden) / 88.90 (visible); Expected Attention 0.75 75.94, 0.875 45.13; LU-KV + EA 0.75 95.06, 0.875 91.83; KVzip 0.875 92.80; KVzip+ 0.875 93.35 (lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`) from the leaderboard `metrics.json`, every cell except SnapKV 0.50 visible 88.90, which the lead recomputed in an earlier pass (`configs/gates.yaml`) and the 2026-11-21 run did not include; KVzip+ 0.875 was also verified by the council judge at the same commit and is cross-run vs KVzip (model-id string `Meta-Llama-3.1-8B-Instruct`); the leaderboard's path label for 0.875 is "0.88"; every leaderboard cell ran with flash_attention_2 and dtype auto) | each cell within ±1.0 point, or within the fp16-vs-fp32 difference plus 1.0 if that is larger, capped at 2.0 points; LU-KV + EA sub-task floors: niah_single_3 and niah_multikey_3 ≥ 95 at 0.75 and ≥ 87 at 0.875; planted fault: one cell run with the question left visible must be flagged out of tolerance (S2 M22; `G0_harness.planted_faults_must_fail`) | fix the harness; nothing else proceeds | 1–2 |
| **G1** (`G1_oracle`) | mask-aware replay vs naive recomputation; first-order map vs sampled exact knockouts; KL in fp32; precision@k and Spearman within the top 1% of entries by exact damage | KL difference ≤ 1e-3; Spearman ≥ 0.7; in the top-1% stratum the map beats attention × ‖W_O v‖ by a margin that is unset (set by the owner in a flagged commit before G1 runs); a sign-flipped map must fail | use sampled exact knockouts only | 2 |
| **G1b** (`G1b_oracle_equals_harness`) | segment-aware replay (B3) vs the harness's physically pruned, teacher-forced pass (B1-TF). Tier 1: small Llama-architecture model (≥ 10 layers, GQA) in fp64 through the real KVPress path. Tier 2: Llama-3.1-8B-Instruct in fp16, KL in fp32; ≥ 200 context-necessary items, both regimes, both budget modes, keep-sets {sinks-only, EA@0.75, EA@0.875, LU-KV+EA@0.875, KVzip@0.875, one uniform-physical press}; strata chosen with the harness, never with the replay under test | tier 1: max per-row KL ≤ 1e-10; tier 2: 99th-percentile answer-token KL ≤ τ = max(1e-3, 10 × q99.9 of the per-row KL between two B1-TF computations of the same thing); planted faults F1–F6 fail (every item in tier 1; ≥ 90% of needle-lost items in tier 2); the anchor (smoke test, §0) reproduces B1's logits within a tolerance that is unset (set by the owner in a flagged commit before the smoke test; spec §10.2 R45; `anchor.tolerance`) and fails the common-mode faults F7 and F8; the smallest F1 KL on needle-lost items exceeds τ by ≥ 10×, else tier 2 is redone in fp32 | the replay (B3) may not label anything; fix the oracle, under the re-run rule (principle 9; spec §10.2 R49, §10.3 R54) | 3 |
| **G2-precision** (`G2_precision`) | paired fp16 vs fp32 on the same released (truncated) community prompts, base model, prompts of ≤ 121 tokens | ≥ 0.80 reproduce the source's necessity result; null: Goodfire's shuffled dictionary must fail the necessity test in both precisions (lead addition; `G2_precision.nulls_must_fail`) | fp16 unsafe for attribution and tests: fp32 for the target-position tail | 1 |
| **G2** coverage screen (`G2_coverage`) | §8.3 | passes only if coverage clears the coverage floor AND the positive control (community 180900) passes AND both nulls (shuffled dictionary, matched random neurons) fail (`G2_coverage.pass_requires`; spec §10.3 R55); coverage floor and primary coverage statistic unset (set by the owner in a flagged commit before any G2 result; the statistic is named with the floor; spec §10.1 R25) | drop community, keep neurons — a reportable finding only if the positive control passes and the nulls fail; otherwise the screen is void: fix the instrument (`G2_coverage.void_rule`; spec §10.1 R25), under the re-run rule (principle 9; spec §10.2 R49, §10.3 R54) | 1–2 |
| **G3b** (`G3b_relay`) | on half B of pool G, before F, B, Δ or μ_f/Σ_f exist: masks on answer positions only (D_ans), on Q positions only (D_q), on both (D_both); two-player Shapley split φ_dir = ½(D_ans + D_both − D_q), φ_rel = ½(D_q + D_both − D_ans) and the interaction, per sub-task × regime, ≥ 50 context-necessary items per family; validated on hand-wired 2-layer CPU circuits (relay, direct, redundant, synergistic), each classified correctly | C1 claims about read paths at the answer are allowed only where the lower 95% bound of φ_dir/D_both ≥ 0.5; where φ_rel/D_both ≥ 0.2 the analysis also runs at Q positions | any validation circuit misclassified → G3b void: no answer-read-path claims until fixed; otherwise C1 read-path claims are limited by the rule (`G3b_relay.on_fail`) | 3 |
| **G4-residual** (`G4_residual`) | rival-repair pilot (8 cells) and Step 0 pilot on pool G (§8.3); the pilot fixes the best rival per sub-task × budget and the residual cells: the best rival b* is selected on half A of pool G, and the trigger residual and any "rivals suffice" interval at the decision meeting are read on half B, outside the reserved slices (spec §10.3 R56; `G4_residual.best_rival_halves`); the venue-trigger rules (§2; they include the power rule and the per-item ΔNLL margin behind reachable n, the Axis-2 item set and the rule for cells whose best rival B3 cannot label, and whether a post-move residual counts, spec §10.2 R40, R42, spec §10.3 R52) are fixed before the pilot runs, and the residual's endpoint and unit, the floor's definition and measurement procedure and the form of the per-item margin earlier, in the week-1 gates commit, before the floor is measured (spec §10.3 R51); the pilots supply the values, reachable n is signed before the decision meeting (spec §10.2 R40), and the decision meeting applies the rules (spec §10.1 R19) | Step 0's positive control passes: on the same pool-G items the search recovers at least as much as LU-KV + EA's keep-set at the same budget; the Step 0 search procedure and the share of an item's damage it must recover for "recoverable" are unset (set by the owner in a flagged commit before Phase 0 week 3; spec §10.1 R24); the best-rival selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule), the venue-trigger rules (§2) and the order of the pre-declared move (§8.3) are unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec §10.1 R19, R20, R23; spec §10.2 R40, R42; spec §10.3 R52), except the residual's endpoint and unit, the floor's definition and measurement procedure and the form of the per-item margin, which are unset (set by the owner in a flagged commit before the floor is measured in week 2, namely the week-1 gates commit; spec §10.3 R51, which supersedes the event of spec §10.2 R44 for these); the Axis-1 (b)/(c) margin, used in Phase 1 for QA cells only, is unset (set by the owner in a flagged commit before pool P opens; spec §10.1 R33) | Step 0 positive control fails → the search is broken: fix it before Axis 2, under the re-run rule (principle 9; spec §10.2 R49, §10.3 R54); venue trigger fails (a trigger that cannot be evaluated has not held; spec §10.3 R60; `venue_trigger.evaluability`) → TMLR, ICLR 2028 with 16k / LongBench and a second model family, ICML 2027 workshop (§2; these two from `G4_residual.on_fail`); no 4k residual above the measured fp16 floor → the pre-declared move (§8.3; `G4_residual.pre_declared_move`), not a "rivals suffice" verdict; when that verdict, or "inconclusive", is stated: §10 (`G4_residual.rivals_suffice_rule`; spec §10.1 R18, amended by spec §10.2 R43) | 3–4 |
| **G3** pilot (`G3_mediation`, Phase 0 part) | organisms O1–O3, planted cases and power pilot on pool G (§8.3, §8.6); the power rule (target power, α, effect size) and the per-item ΔNLL margin are trigger rules, unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; `phase0_pilot.power_rule`, `phase1_decisive.item_margin_over_fp16_floor`; spec §10.2 R40, which supersedes the event of spec §10.1 R21); the Axis-2 item set and the rule for cells whose best rival B3 cannot label are trigger rules too, unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec §10.3 R52; `G4_residual.venue_trigger.axis2_item_set`, `unlabellable_best_rival_cells`); the form of the per-item margin relative to the floor is unset (set by the owner in a flagged commit before the floor is measured in week 2, namely the week-1 gates commit; spec §10.3 R51); δ, the recovery floor, the r*-selection rule and the band-placement rule are unset (set by the owner in a flagged commit before the G3 pilot runs, week 4; explicit pilot values allowed; `phase0_pilot.decision_values_signed_before`; spec §10.2 R41), so the organism check can fail in week 4; the primary band, in which the headline verdict is read, is unset (set by the owner in a flagged commit before the G3 pilot runs, week 4, declared with the band-placement rule; spec §10.3 R53; `phase1_decisive.decision.primary_band`); the pilots supply n_max, the same quantity as the venue trigger's "reachable n" (§2), signed in a flagged commit before the decision meeting (week 5; spec §10.2 R40) | instrument valid (O1–O3 and planted cases classified correctly; wrong-context restoration ≤ 0.05) and n_max reachable → the decisive test runs in Phase 1 on pool P | any organism or planted case misclassified → Axis 2 void (report Axis 1 only, or fix and re-run the pilot under the re-run rule; each failed run and its misclassified case are recorded with the gate result, as planted faults are, principle 9; spec §10.2 R49, §10.3 R54); n_max unreachable → Axis 2 descriptive only, and venue-trigger item (iii) fails | 4 |
| **G3-concentration** (secondary; `G3_concentration_secondary`) | G3-read: share of centred, sink-excluded long-range direct-path input attribution into all MLP neurons in layers 0–29 carried by the top 10% of communities; G3-matter: KL recovered by restoring context-reading communities on a baseline's failures; fit on half A (the objects fixed there are listed in §4.2), evaluated on half B of pool G; paired bootstrap 95% CI | share ≥ 0.50 and mean KL recovered ≥ 0.30, each with the CI lower bound above the 95th percentile of each null (Goodfire's shuffled dictionary; size-, layer- and frequency-matched random neurons; the head-anchored readout dictionary; wrong-context controls); positive control: the in-context-copy community (L23–L27, 7 neurons) is flagged; a pass counts towards a community claim only if it was obtained on the dictionary later phases load (checked by hash; spec §2.5; `G3_concentration_secondary.role`) | no community-level claim; what a failed positive control means, and whether G3-concentration runs after a G2 fail, are unset (set by the owner in a flagged commit before G3-concentration runs, week 4; spec §10.2 R48) | 4 |
| **G3-heads** (secondary; `G3_heads_secondary`) | nested, cross-validated incremental R² of the neuron profile given the head profile, on held-out contexts of pool G, never P (spec §10.1 R38; spec §10.2 R47; `G3_heads_secondary.test`) | margin 0.02 (flagged); descriptive, not decisive; the head-anchored readout dictionary and Goodfire's shuffled dictionary must fail it | reported only; never decisive (`G3_heads_secondary.on_fail`) | not scheduled in Phase 0; reported with the head-level arm (§8.3) |

The G3 decision itself (`G3_mediation`, Phase 1 part) is the two-sided test of §8.3, run once on
pool P after the freeze commit, at the pre-declared n, with no interim looks and no data added
(spec §10.1 R22; spec §10.2 R39); its verdicts are mutually exclusive, and the headline verdict
is read in the primary band (§8.3, Axis 2 item 7; spec §10.3 R53). Its unset values (r*-selection
rule, δ, recovery floor, band-placement rule, primary band, strata, source of n, n_max and item
margin, whose form relative to the floor is fixed in the week-1 gates commit, spec §10.3 R51) are
listed with the event for each in §8.3, Axis 2 item 10: spec §10.2 R40 and R41 and spec §10.3 R53
give every one of them except strata and the source of n an event earlier than "before pool P
opens", and R40 supersedes the event of spec §10.1 R21. The Axis-2 item set and the rule for cells
whose best rival B3 cannot label, under which n is computed, are trigger rules under
`G4_residual.venue_trigger` (Axis 2 item 10; spec §10.3 R52). Until each is set, the harness
refuses to evaluate the gate.

Not in Phase 0: **G6** (`G6_mlp_path`; fork B, optional, deferred) — if run, overall R2 − R1 ≥ 0.05
Spearman is the only primary endpoint (layers 0–15, R2 − R1 ≥ 0.10, is secondary and reported
only), and a community claim needs R5 − R3 ≥ 0.03 and R5 − R4 > 0, both judged on the CI lower
bound; null: R3 drawn with a different random seed per rung must not pass R5's criterion in any of
20 draws (S2 M27); **G7** (`G7_writer_side`) and **G8** (`G8_decode_state`) are moved out of
Phase 0 with thresholds unchanged (added AUROC ≥ 0.02; detection AUROC ≥ 0.8, lag-64
autocorrelation ≥ 0.3 and ≥ 2× shuffled). G7's named null (`G7_writer_side.named_null`) is unset
(set by the owner in a flagged commit before G7 runs); G8's named null
(`G8_decode_state.named_null`) is the time-shuffled activity of its ratio criterion
(`configs/gates.yaml`; the key was renamed from a bare `null` in v2.2, spec §10.1 R37). If run,
G6, G7 and G8 decide on pool G only, never P (spec §10.2 R47; principle 9).

### 8.2 C2 — causal fidelity benchmark
For the C2 score set — the scoring rules of the 8 baselines of §5 plus the appendix entries
(SubKV, GraphEviction, KeyDiff); it replaces the earlier "≥ 12 published scores" (spec §4, spec
§10 R13; a lead decision; the owner may widen it): rank agreement with the oracle by layer band,
KV group, task type and budget; sufficiency of each method's keep-set. Sufficiency is labelled
from the harness's pruned, teacher-forced pass (B1-TF); the replay (B3) may label only presses that
keep a subset of full-prefill entries at their original positions, prefill in one pass and never
compress during decoding (spec §2.1).

Withdrawn (2026-11-21): retired with fork A, withdrawn as specified — S2 M12, M14.
Idea: compare keep-sets built from realised prompt-end and decode-step attention with Expected
Attention's.
Full text in git history before this commit.

### 8.3 C1 — the two-axis audit
Costs are estimates (spec §2.2–§2.4b): Axis 1 pilot 3–8 V100-h; residual table 8–15 V100-h; G2
coverage screen 3–13 V100-h (seat estimates, unmeasured); G1b 5–10 V100-h.

**Axis 1 — why selection fails** (spec §2.3b; `G4_residual`).
1. *Pilot* (Phase 0, pool G, question hidden, $R$ = 0.75 and 0.875, per-item outputs, B1-TF
   labels; est. 3–8 V100-h): Expected Attention with uniform budgets as LU-KV's inner scorer
   (ε 0.02, sink 4, window 1), LU-KV + EA, KVzip, KVzip+. The leaderboard AdaKV-EA row is an
   anchor only (different scorer settings and allocation).
2. *Residual table* (Phase 1, ≈ 25–35 cells, est. 8–15 V100-h): the best rival b* per sub-task ×
   budget is fixed on pool G and the residual is measured once on pool P: b* is selected on half A
   of pool G; the trigger residual and any "rivals suffice" interval at the decision meeting are
   read on half B, outside the reserved slices; the confirmatory residual is this pool-P table
   (spec §10.3 R56; `G4_residual.best_rival_halves`). Its 4k cells use reserved-seed RULER-4k items
   that G0 did not run (G0 runs the rival arms on the leaderboard RULER-4k items), and this is
   disclosed with the table (spec §10.3 R59). The residual's endpoint and unit, the definition and
   measurement procedure of the noise floor it is compared with, and the form of the per-item
   margin relative to the floor are trigger rules fixed before the others: unset (set by the owner
   in a flagged commit before the floor is measured in week 2, namely the week-1 gates commit; §2;
   spec §10.3 R51, which supersedes the event of spec §10.2 R44 for these;
   `G4_residual.venue_trigger.residual_endpoint_and_floor`).
   The best-rival selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule) is unset
   (set by the owner in a flagged commit before the G4-residual pilot runs; spec §10.1 R23;
   `G4_residual.best_rival_selection_rule`). Afterglow runs only in the query-aware regime, as a
   wrapper (§5). A 2×2 on the QA cells: question used for scoring
   (yes / no) × question K/V computed before or after compression. Branch (b) "needs the question"
   vs (c) "missed for other reasons" is read from this 2×2's contrasts with a pre-declared margin,
   which is unset (set by the owner in a flagged commit before pool P opens; spec §2.3b, spec §10
   R11; `G4_residual.axis1_b_vs_c_margin`). The (b)/(c) split is for QA cells only; non-QA cells
   report "recovered by the search" vs "not recovered by the search" (spec §10.1 R33;
   `G4_residual.step0.split_b_vs_c`).
3. *Step 0* (the keep-set search, before Axis 2; not the Step 0.0 smoke test): an answer-aware
   subset keep-set search at the same budget splits damage into "recovered by the search"
   (recoverable) and "not recovered by the search" (a lower bound; possibly budget-limited). The
   search procedure, and the share of an item's damage the search must recover for the item to
   count as recoverable, are unset (set by the owner in a flagged commit before Phase 0 week 3;
   spec §10.1 R24; `G4_residual.step0.search_procedure`, `recoverable_share`).
   Positive control (must pass): on the same pool-G items, the search recovers at least as much
   as LU-KV + EA's keep-set at the same budget; a search that loses to a fixed published keep-set
   is broken, and its repair falls under the re-run rule (principle 9; spec §10.2 R49, §10.3 R54). LU-KV's
   public 92.6 on niah_single_3 at 0.875 (leaderboard set, pool P) only motivates this control; it
   is not its target. The pool on which Step 0's reported split is measured is unset (set by the
   owner in a flagged commit before the run it governs, and before pool P opens if it affects pool
   P; default event, spec §10.2 R48).
4. *Prior accounts of the needle failures*, cited wherever they are explained: LU-KV's offline
   head budgets (question hidden) and, next to it, Afterglow's span-by-head account of query-aware
   needle failures (w2RJU9nP89, abstract only).
5. *Engineering limits* (verified by the council judge on KVPress main, not on the pinned
   commit): `LUKVPress` keys curves by press type, so `LUKVPress(AfterglowPress(...))` raises
   `KeyError`; `AfterglowPress` asserts 0 < γ < 1 and fails on negative scores (KeyDiff scores
   are negative). Planted faults for the Afterglow wrapper: (i) at γ = 1e-3 the keep-sets must be
   near-identical to the unwrapped press within a pre-declared overlap tolerance (γ = 0 cannot
   run); (ii) a no-op wrapper must fail: at the configured γ the keep-sets must differ from the
   unwrapped press beyond the tolerance on at least one needle sub-task, or the wrapper is treated
   as broken (spec §10.1 R26; `G4_residual.afterglow_wrapper.noop_fault`). The tolerances are unset
   (set by the owner in a flagged commit before the Afterglow wrapper runs, in Phase 1; spec §10
   R5, §10.1 R26).
6. *Comparability* (§6): the same retained fraction for every arm; DuoAttention by the fraction
   of entries removed; the kvpress commit pinned and the model-id keys patched; Holm across the
   hypothesis hierarchy.
7. *Pre-declared move:* if no 4k residual exceeds the measured fp16 floor (endpoint and floor as
   defined by the trigger rule of item 2), go to 0.9375 removal
   (KVzip 74.37, KVzip+ 74.16; lead-recomputed (2026-11-21, Space commit e81fc403a5;
   `paper/review/checks/recompute_leaderboard_cells.py`), also verified by the council judge, S4 App. D;
   cross-run: both cells use the model-id string `Meta-Llama-3.1-8B-Instruct`) or to 16k
   fresh-seed RULER / LooGLE on pool G; LongBench is pool-P reporting only (spec §10.2 R46;
   `G4_residual.pre_declared_move`). At 4k this triggers the move, not a "rivals suffice" verdict
   (§10; spec §10.1 R18, amended by spec §10.2 R43).
   The order of the two branches is unset (set by the owner in a flagged commit before the
   G4-residual pilot runs, week 3, with the trigger rules of §2; `G4_residual.move_order`); lead
   proposal, not a value: 0.9375 removal first (no new data), then the 16k branch only if still
   empty (spec §10.1 R20). Whether a residual that appears only after the move counts for
   venue-trigger item (i) is a trigger rule, unset (set by the owner in a flagged commit before the
   G4-residual pilot runs, week 3; §2; spec §10.2 R42;
   `G4_residual.venue_trigger.post_move_residual_counts`). The value-length arm
   (1 / 8 / 32 tokens) runs only if the pilot leaves a needle residual above the floor.
8. *Secondary only:* the retrieval-vs-readout taxonomy. The primary definition of the
   retrieval-head set R is unset (set by the owner in a flagged commit before the Phase 1 residual
   table runs; spec §10.1 R34); candidates: by threshold (gate = 1.0: 57 groups), by the continuous
   LU-KV curve, or on half A. Classes named "R-repairable / non-R-repairable"; a size-matched
   random-complement null and a size-only null.
9. LU-KV curve regeneration is deferred. The plan records which model and data built the shipped
   curves (unknown; the owner asks the authors) and words any "rivals suffice" verdict
   conditionally on that.

**Axis 2 — where the recoverable remainder is mediated** (spec §2.4; `G3_mediation`; it replaces
G3-heads as the primary test).
1. *Space and rows:* restoration at the answer rows (and at Q rows where G3b requires it), in
   three bands of four layers each, placed within layers ≤ 25 on pool G by a band-placement rule
   that is unset (set by the owner in a flagged commit before the G3 pilot runs, week 4; spec
   §10.2 R41; `G3_mediation.phase1_decisive.bands`). The neuron arm restores k
   scalars of the MLP hidden activation (the `down_proj` input) at the chosen rows, k split equally
   over the band's layers; PCA / PLS directions are fitted per layer in that same space on pool G
   (components and ridge by cross-validation, whitening declared); the head arm restores
   head-output directions (rank-1 principal directions of each head's clean-minus-evicted output,
   fitted on pool G), counted one rank each.
2. *Endpoint:* teacher-forced answer-token ΔNLL and Rec(arm) (§7).
3. *Arms at matched rank* k ∈ {8, 16, 32, 64, 128}: (a) head-output directions; (b) **primary unit
   arm: unclustered attribution-selected MLP neurons, fixed on pool G**; (c) certified
   communities — secondary, only if the G2 coverage screen passes; (d) **same-space PLS / PCA
   directions** (non-neuron competitor; controls for fan-in). Nulls: random neurons at matched
   depth, random rotated directions, Goodfire's shuffled dictionary. Ceilings: per-item oracle
   top-k, all neurons in the band. Hubs are excluded from every arm, and no maximum is taken over
   unit families. The head arm states its rank (a whole KV group is 4 × 128 = 512 directions per
   row) and is also run at matched rank; per-item oracle head sets are an upper bound. A
   residual-stream-direction arm is optional if the smoke test shows it is cheap.
4. *Primary endpoint:* recovery at one rank r*, chosen on pool G from the band-ceiling curves by an
   r*-selection rule that is unset (set by the owner in a flagged commit before the G3 pilot runs,
   week 4; council default 32, a proposal, not a value; spec §10.2 R41;
   `G3_mediation.phase1_decisive.r_star`); AUC secondary; full curves reported. The margin δ (erratum E3: a non-superiority margin for "heads suffice", a superiority margin for neurons) and the recovery floor are unset (set by the owner in a flagged commit before the G3
   pilot runs, week 4; explicit pilot values allowed; spec §10.2 R41; `phase1_decisive.delta`,
   `phase1_decisive.recovery_floor`), so the organism check of the G3 pilot can fail in week 4.
   Any later change to δ, the recovery floor, the r*-selection rule or the band-placement rule is
   treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (spec §10.2 R41).
5. *Primary cells:* the residual after the best rival (Axis 1), fixed on pool G (b* selected on
   half A; spec §10.3 R56). Plain EA / SnapKV
   failures are used only to validate the instrument: it must classify LU-KV-repairable needle
   damage as head-sparse.
6. *Organisms and planted cases* must be classified correctly before any real reading (§8.6).
7. *Decision* (at r* only; Holm over bands × strata; the k-curves are secondary):
   - *neurons beyond heads and beyond PLS:* the Holm-adjusted 95% CI lower bounds of both
     Rec(neuron arm) − Rec(head arm) and Rec(neuron arm) − Rec(PLS arm) are > 0, **and** the point
     estimate of Rec(neuron arm) − Rec(head arm) is ≥ δ, **and** the 95% CI lower bound of
     Rec(neuron arm) is ≥ the floor (spec §10.3 R53);
   - *heads suffice:* the 95% CI upper bound of Rec(neuron arm) − Rec(head arm) is below δ (neurons do not exceed heads by δ; this covers heads beating neurons) **and** the head arm's 95% CI lower bound is ≥ the floor (erratum E3, S5 §10.4);
   - *diffuse:* every arm's 95% CI upper bound is below the floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3) (spec §10.3 R53);
   - anything else is *inconclusive*: no claim in either direction, with the results reported
     descriptively, as declared in advance (spec §10 R3). Pool P is analysed once, at the
     pre-declared n, with no interim looks, so no data are added on P (spec §10.1 R22, spec §10.2
     R39; `global_rules.pool_P_single_look`, `G3_mediation.phase1_decisive.decision.inconclusive`).
   - the verdicts are mutually exclusive by construction: "neurons beyond heads and beyond PLS"
     needs a point estimate ≥ δ, which a 95% CI upper bound below δ does not allow (intervals contain their point estimates; erratum E3), so it cannot co-occur with
     "heads suffice"; "diffuse" needs every arm's upper bound below the floor (spec §10.3 R53;
     `G3_mediation.phase1_decisive.decision.exclusivity`). The headline verdict is read in a
     primary band, unset (set by the owner in a flagged commit before the G3 pilot runs, week 4,
     declared with the band-placement rule; spec §10.3 R53; `decision.primary_band`); the other
     bands are secondary.
8. *Strata and n:* QA vs aggregation (cwe / fwe); needles only if non-empty after the best rival;
   the moderator is exploratory unless powered. n is set from per-item damage measured on pool G
   (oversampling damaged sub-tasks; powered on ΔNLL above the floor). The power rule (target power,
   α, effect size) and the per-item ΔNLL margin over the fp16 floor are trigger rules (§2), unset
   (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec §10.2 R40,
   which supersedes the event "before the G3 pilot" of spec §10.1 R21;
   `G3_mediation.phase0_pilot.power_rule`, `phase1_decisive.item_margin_over_fp16_floor`); the
   form of that margin relative to the floor is fixed earlier: unset (set by the owner in a flagged
   commit before the floor is measured in week 2, namely the week-1 gates commit; spec §10.3 R51).
   The Axis-2 item set (which items count toward n) and the rule for cells whose best rival B3
   cannot label are trigger rules too, unset (set by the owner in a flagged commit before the
   G4-residual pilot runs, week 3; spec §10.3 R52; `G4_residual.venue_trigger.axis2_item_set`,
   `unlabellable_best_rival_cells`). n_max,
   the same quantity as the venue trigger's "reachable n" (§2), is the value computed under these
   rules from the pilots; it is signed in a flagged commit before the decision meeting (week 5),
   and pool P's n_max is that signed value (spec §10.2 R40; `phase1_decisive.n_max`). The source of
   n (4k QA with fresh seeds, 0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G, with
   LongBench as pool-P reporting only; spec §10.2 R46; `phase1_decisive.n_source`) is unset (set by
   the owner in a flagged commit before pool P opens); if n_max cannot be reached, the residual
   results are descriptive, as declared in advance.
9. *Dependencies:* G1b (oracle ≡ harness), G3b (row set) and G4-residual (residual cells)
   (`G3_mediation.depends_on`).
10. *Unset until signed* (the event for each value; `configs/gates.yaml` version 2.4.1,
    `G3_mediation`, and `G4_residual.venue_trigger` for the trigger rules that decide n). Until
    each value is set, the harness refuses to evaluate the gate.
    - the form of the per-item ΔNLL margin relative to the floor (with the residual's endpoint and
      unit and the floor's definition and measurement procedure): unset (set by the owner in a
      flagged commit before the floor is measured in week 2, namely the week-1 gates commit; spec
      §10.3 R51; `G4_residual.venue_trigger.residual_endpoint_and_floor`);
    - the power rule and the per-item ΔNLL margin over the fp16 floor (trigger rules, item 8):
      unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec
      §10.2 R40);
    - the Axis-2 item set and the rule for cells whose best rival B3 cannot label (trigger rules,
      item 8; `G4_residual.venue_trigger.axis2_item_set`, `unlabellable_best_rival_cells`): unset
      (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; spec §10.3
      R52);
    - δ, the recovery floor, the r*-selection rule and the band-placement rule: unset (set by the
      owner in a flagged commit before the G3 pilot runs, week 4; explicit pilot values allowed;
      any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5); spec §10.2 R41;
      `phase0_pilot.decision_values_signed_before`);
    - the primary band, in which the headline verdict is read (item 7): unset (set by the owner in
      a flagged commit before the G3 pilot runs, week 4, declared with the band-placement rule;
      spec §10.3 R53; `phase1_decisive.decision.primary_band`);
    - n_max (= reachable n): unset (set by the owner in a flagged commit before the decision
      meeting, week 5), as the value computed under the trigger rules from the pilots; pool P's
      n_max is that signed value (spec §10.2 R40);
    - strata and the source of n: unset (set by the owner in a flagged commit before pool P opens;
      `G3_mediation.unset_values_signed_before`).
11. *Phase placement:* organisms and power pilot in Phase 0 (pool G); the decisive held-out test in
    Phase 1 (pool P).

**Head-level arm** (spec §2.4a; feeds arm (a)).
- Rec_h per KV group (256 groups) and per query head in the top-16 groups chosen on pool G:
  (i) *unmask* — the group gets the full cache under M; (ii) *out-patch* — clean outputs of the
  group's heads patched at every tail position. Same items, methods, budgets and sub-tasks as the
  neuron arm. External head sets: LU-KV's KVPress curve, DuoAttention gates.
- G3-heads (secondary, descriptive; held-out contexts of pool G, never P; §8.1) is reported, not
  decisive; the two-sided test decides.
- DuoAttention gates for Llama-3.1-8B-Instruct tie (57 KV groups exactly 1.0; 234 of 256 ≥ 0.5;
  verified by the council judge), so a small "retrieval head" set cannot be taken from them;
  DuoAttention is reported by the fraction of entries removed (its nominal head fraction stated
  alongside; §5, §6), and LU-KV's curve is the head-level rival.

**G2 coverage screen** (spec §2.4b; `G2_coverage`; needs no oracle; weeks 1–2).
- A unit covers an item only if it passes necessity AND sufficiency AND layer necessity at the
  context-necessary first content token of the gold answer (located by teacher-forcing the clean
  answer and skipping any preamble), on the Instruct model, with KL thresholds recalibrated on an
  Instruct slice of pool G, a fixed resample-ablation donor rule, and the hub list asserted for
  the Instruct model id.
- Coverage is split by Goodfire class and reported as a share of damaged items. Nulls: shuffled
  dictionary; matched random neurons.
- Branches, drafted in `configs/gates.yaml` (`G2_coverage.branches`) and signed with the coverage
  floor in the flagged commit before any G2 result (spec §10.2 R50): pass → communities are arm (c); fail
  → "drop community, keep neurons" (arm (b) stays primary), and the word "community" leaves the
  title and abstract. G2 passes only if coverage clears the floor AND the positive control
  (180900, below) passes AND both nulls fail (`G2_coverage.pass_requires`; spec §10.3 R55). The
  coverage floor and the primary coverage statistic (candidates: overall,
  by Goodfire class, or as a share of damaged items) are unset (set by the owner in a flagged
  commit before any G2 result; the statistic is named with the floor; spec §10.1 R25); so is the G2 null-failure criterion (when a null counts as failing; `G2_coverage.null_failure_criterion`; erratum E4): unset (set by the owner in a flagged commit before any G2 result). A failed
  coverage screen is a reportable finding only if the positive control (180900, below) passes and
  the nulls fail; otherwise the screen is void and the instrument is fixed, under the re-run rule
  (principle 9; spec §10.1 R25, spec §10.2 R49, spec §10.3 R54; `G2_coverage.void_rule`).
- G2-precision (paired fp16 vs fp32 on the released prompts, scoped to prompts of ≤ 121 tokens)
  stays as a precision test only.
- Context (class counts verified by the council judge from Goodfire `index.json`, S4 App. D;
  layers and sizes re-checked by the lead from `index.json`, release 2026-11-12-4c7e9dd, on
  2026-11-21; spec §2.4b): 34 of 1,941 released communities are "retrieval and computation"; only
  two are named copy units (180900: L23–27, 7 neurons, 135 prompts; 224555: main span L17–23, 24
  neurons, 43 prompts — whole community 44 neurons over L15–29).
- Positive control (must pass): community 180900 ("copy the title term from earlier in the
  document") on planted title-term copies, in chat format, at increasing distance. Needle answer
  tokens are a coverage test, not a control.
- Dose-response only on units that pass: planted sources plus source-mask and source-swap; grid
  L ∈ {128, 1k, 4k} × d ∈ {16, 1k, 4k}, Instruct vs base. The old construction (b) (moving the
  first part of a released prompt to distance d) is exploratory only.
- P3 (full-prefix re-certification) is a CPU-only manifest-match pilot; it gets GPU time only if
  the match rate is ≥ 0.99, there are ≥ ≈ 200 re-certified context-necessary pairs, and coverage
  fails on Instruct but passes on base. Presses are called directly as context managers (the
  pipeline always appends a suffix).

**Descriptive analyses (secondary).**
1. Context dependence of every community (masking distant context; necessity); distribution by
   class and depth (G3-concentration, §8.1).
2. Head → community map B, built only if the G2 coverage screen passes or fork B runs (the Axis-2
   head arm does not need it; spec §10.1 R29); overlap with published retrieval-head lists.
3. Replication on the second model family, only per the venue rule (§3), at reduced scale:
   targeted discovery (§9.4) and the Axis-2 reading on ≈300 contexts.
4. Measurements not found in the sources searched (unverified; not specifically searched, S1 §5):
   near-duplicate rate and functional coverage of kept sets (H5 step i); how evicting at layer ℓ
   changes damage attributed to layers above (cross-layer). Their pool is unset (set by the owner
   in a flagged commit before the run it governs, and before pool P opens if it affects pool P;
   default event, spec §10.2 R48).

Replaced (2026-11-21): the per-baseline Rec_f decomposition at $R$ = 0.75 / 0.875 by RULER sub-task (old §8.3 item 4) is replaced by Axis 2 on the best-rival residual; plain EA / SnapKV failures only validate the instrument (spec §2.4). Full text in git history before this commit.

### 8.4 Main results
Every cell in this section is pool P, run once after the freeze commit (§4.2).
Question hidden (the 8 baselines of §5; the rival-repair table of §8.3): Llama: RULER-4k sweep
(1,300 samples) over five budgets for all methods; full-size RULER-4k, RULER-16k and LongBench at
$R$ = 0.75 and 0.875 for the main methods (with the RULER-16k cut of §9.3, full-size RULER-16k
only for the top ≈ 3 methods). Second model family, only per the venue rule (§3): the same
full-size cells for the six strongest methods. Which methods count as the top ≈ 3, the six
strongest and the "top methods" below is decided on pool G, or fixed in a flagged commit before
pool P opens, never from pool-P results (spec §2.6 rules; `configs/data_pools.yaml` rules).
Fork B (optional, deferred; not in Phase 0): question visible, same pattern with RULER-4k and 8k;
Behavior-Preserving KV enters the main table only if fork B runs (§5).
Then SCBench, multi-query SQuAD, LongBench-v2 (fitting subset), IFEval, NeedleBench for the top
methods on Llama.

Withdrawn (2026-11-21): fork A withdrawn as specified — S2 M14.
Idea: report fork A on each host in the question-hidden matrix above.
Full text in git history before this commit.

### 8.5 Ablations

| Component | Ablation |
|---|---|
| Community structure | all neurons · size-matched random neurons · attribution-selected unclustered · community neurons · shuffled dictionary (Goodfire's own control); the C1 arms and nulls themselves are fixed in §8.3 |
| Withdrawn (2026-11-21): fork A withdrawn as specified — S2 M14 | Idea: ablate the conditioning variable, \|F\| and m, the prior π_f, document adaptation, aggregation, payload and host of fork A's function-conditioned score. Full text in git history before this commit. |
| Reader ladder (fork B; optional, deferred; not in Phase 0) | R0–R7 |
| Selection | top-k vs. functional-coverage greedy (if H5's measurement favours it) |
| Allocation | uniform physical · per-layer · global with floor |
| Dictionary source | released (base) · targeted Instruct discovery; 200k vs. 500k prompts |
| Resolution | γ ∈ {64, 256, 1024} separately and pooled |
| Robustness | context length 4k → 16k (→ 32k if feasible); calibration corpus changed; chat vs. raw format; fp16 vs. fp32 on a sample |

An ablation that picks a design (a setting carried into a reported result) runs on pool G or D,
never on P (§4.2). Ablations reported as results run once on pool P after the freeze commit: on
the 1,300-sample RULER-4k subset and a 500-sample LongBench subset, on Llama only, at $R$ = 0.75
and 0.875.

### 8.6 Experiments that can disprove the central claims

Every C1 branch is reportable (§10). The experiments below decide which branch holds, or void the
reading. A gate whose named null passes, or whose planted fault is not caught, is void (spec §10.3
R55). A repair after a failed control in this table (Step 0, a void G2 screen, a void G3 pilot,
G1b) follows the re-run rule (principle 9; spec §10.2 R49, §10.3 R54): the deciding reading uses
pool-G items not used in any earlier run of that control; at most two repairs per control (lead
proposal, fixed at the pool freeze); when the two reserved slices are used up, the last failure
stands.

| Claim under test | Experiment | Disproved, or void, if |
|---|---|---|
| A selection failure remains after the strongest training-free repairs (Axis 1) | G4-residual pilot on pool G (b* selected on half A; the trigger residual read on half B, outside the reserved slices; spec §10.3 R56); confirmatory residual table on pool P, its 4k cells on reserved-seed RULER-4k items that G0 did not run (§8.3; spec §10.3 R59) | no 4k residual exceeds the measured fp16 floor → the pre-declared move to 0.9375 removal or to 16k fresh-seed RULER / LooGLE on pool G (LongBench as pool-P reporting only; spec §10.2 R46), in an order that is unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; `G4_residual.pre_declared_move`, `move_order`; spec §10.1 R20), not a verdict; "rivals suffice" is declared only after the move and only by the rule of §10, which needs at least one task family with reachable n and judges each such family on the 95% CI upper bound, read on half B (spec §10.3 R56); if no family has reachable n, the verdict is "inconclusive", never "rivals suffice" (spec §10.1 R18, amended by spec §10.2 R43; `G4_residual.rivals_suffice_rule`) |
| The Step 0 search measures recoverability | positive control: on the same pool-G items it recovers at least as much as LU-KV + EA's keep-set at the same budget | it loses to that fixed keep-set → the search is broken; "not recovered by the search" is only ever a lower bound |
| The Axis-2 instrument can tell the outcomes apart | organisms: O1 head-sparse damage → "heads suffice"; O2 cross-head integrator (neuron-aligned) → "neurons beyond heads"; O3 diffuse damage → "not sparse"; planted rank-1 / rank-16 / neuron-sparse cases; a rank-1 rotated-direction injection that PLS must recover; the in-context-copy community zeroed, which the neuron arms must recover; wrong-context restoration ≤ 0.05; judged with δ, the recovery floor, the r*-selection rule and the band-placement rule fixed before the G3 pilot runs (week 4; the primary band is declared with the band-placement rule, spec §10.3 R53; §8.3, Axis 2 item 10; spec §10.2 R41) | **void rule:** any organism or planted case misclassified → the test is void and no Axis-2 reading is reported (report Axis 1 only, or fix and re-run the pilot under the re-run rule, spec §10.2 R49, §10.3 R54) |
| Neurons mediate the remainder beyond heads and beyond a same-space subspace (Axis 2) | two-sided test at r* against the head arm and the PLS / PCA arm (§8.3); nulls that must fail: random neurons at matched depth, random rotated directions, Goodfire's shuffled dictionary | the "neurons beyond heads and beyond PLS" rule of §8.3 item 7 fails: either Holm-adjusted 95% CI lower bound (neuron − head, neuron − PLS) is not > 0, the point estimate of neuron − head is below δ, or the 95% CI lower bound of the neuron arm's Rec is below the floor (spec §10.3 R53) → "heads suffice", "diffuse" or "inconclusive", mutually exclusive and each reportable, with the headline verdict read in the primary band (spec §10.3 R53); an inconclusive reading (pool P, analysed once at the pre-declared n, no data added; spec §10.1 R22, spec §10.2 R39) makes no claim in either direction, with the results reported descriptively (spec §10 R3) |
| The replay is the harness's experiment (C2) | G1b planted faults F1–F6; the anchor's common-mode faults F7, F8 | a planted fault passes → the replay labels nothing |
| Damage at the answer is read there, not relayed | G3b on hand-wired relay / direct / redundant / synergistic circuits, then on half B of pool G | a circuit is misclassified; the lower 95% bound of φ_dir/D_both < 0.5 → no read-path claim at the answer |
| Released communities cover the answer positions on Instruct | G2 coverage screen; positive control 180900; nulls: shuffled dictionary, matched random neurons | G2 passes only if coverage clears the floor AND the positive control passes AND both nulls fail (spec §10.3 R55); coverage below the floor, with the positive control passing and the nulls failing → "drop community, keep neurons" (reportable); the positive control fails or a null passes → the screen is void: fix the instrument (spec §10.1 R25) |
| Community structure matters | arm (c) vs arms (a), (b), (d); G3-concentration with its nulls (§8.1) | arm (c) fails the "beyond heads and beyond PLS" rule, a null is not beaten, or the passes were not obtained on the dictionary later phases load (checked by hash; spec §2.5) → the word "community" is not used |
| fp16 is safe for the community tests | G2-precision: paired fp16 vs fp32 on the same released prompts (≤ 121 tokens); null: Goodfire's shuffled dictionary must fail the necessity test in both precisions (lead addition, added in v2.1 of `configs/gates.yaml`) | < 0.80 reproduce → fp32 for the target-position tail |
| The MLP hop carries real effect (fork B; optional, deferred) | ladder R1 → R2; share of oracle damage explained | no overall gain (G6) |
| Findings replicate (only if the venue route adds a second family, §3) | Llama → second-model replication | findings do not replicate |
| Method gains (fork B, if run; a fork-A successor, if revived — spec §1 requires it to beat LU-KV + EA under both budget modes) are not masking artifacts | uniform physical budget | gains vanish |
| Gains of a question-hidden method (a fork-A successor, if revived) are not question leakage | question hidden | gains vanish |
| Old structural claim (SubKV, appendix) | SubKV in the new harness vs. token-level top-k with the same scorer | no difference — report it |

Withdrawn (2026-11-21): fork A withdrawn as specified — S2 M14.
Idea: two rows testing whether function conditioning beats cheap proxy controls and head weights
(within-head key discrimination).
Full text in git history before this commit.

---

## 9. Compute and storage (estimates, V100 32 GB, fp16)

### 9.1 Capacity

| Cards | Weeks of experiments (Phases 0–3) | Utilisation | V100-hours available |
|---|---|---|---|
| 3 dedicated | 18 | 50% | ≈ 4,500 |
| 4 dedicated | 18 | 50% | ≈ 6,000 |
| 3 shared (≈ half available) | 18 | 50% | ≈ 2,300 |

50% allows for debugging, failed runs, queueing and idle time between phases.

### 9.2 Unit costs (brackets until the smoke test)

| Item | Estimate | Basis |
|---|---|---|
| Model weights in memory | 8B ≈ 16 GB (1 card); 14B ≈ 28 GB (2 cards); 70B does not fit | parameters × 2 bytes |
| Peak memory, 8B prefill | ≤ 18 / 22 / 27 GB at 4k / 16k / 32k with the GQA fix (S3 estimates, pre-declared as the bounds of smoke assertion 6, §0; a breach fails the smoke test; the measurements replace this planning row, not the bounds; spec §10.1 R32) | weights + cache + MLP activations; `sdpa` with the GQA fix; logits for the last position only |
| One RULER-4k run, 6,500 samples | 3.5–6.5 V100-h; 2–3× for replay- or gradient-based scorers (KVzip, KVgrad) | ≈ 2–3.5 s per sample |
| One RULER-4k sweep run, 1,300 samples | 0.7–1.3 V100-h | — |
| One RULER-16k run, 1,300 samples | 3–6 V100-h | — |
| One LongBench run (16 tasks, ≤ 16k) | 5–10 V100-h | — |
| 1M single-entry knockouts at 8k | ≈ 3–6 V100-h in fp16 | segment-aware replay re-runs every question/template/answer row (m rows): at m = 64 in fp16 ≈ 44–57 variants/s unbatched, ≈ 63–94/s batched; ≈ 8–19/s with an fp32 tail (S3 §2) |

### 9.3 Budget by phase

| Phase | Content | V100-h |
|---|---|---|
| 0 | smoke test; nine G0 cells and the fp16-vs-fp32 check; segment-aware oracle; G1 and G1b; G2-precision and the G2 coverage screen; G3b; G4-residual pilot and Step 0 pilot; G3 pilot (organisms, power) and the secondary concentration checks (§2) | ≈ 90–240 |
| 1 | residual table (best rival fixed on pool G, measured on pool P); Step 0; the decisive two-sided G3 test; oracle at ≈ 1,000 contexts; head-level arm; causal-fidelity ranking (C2); targeted discovery on Llama-3.1-8B-Instruct, if needed | 280–650 |
| 2 | Llama main matrix: sweeps and full-size cells (RULER-4k, RULER-16k, LongBench) for the baselines of §5; fork B and its ladder controls only if run | 781–1,883; 565–1,451 with the RULER-16k cut |
| 3 | second model family per the venue rule (six methods, full-size cells; targeted discovery and C1 replication); ablations; efficiency; extra benchmarks | 600–1,300 |
| 3 (optional) | Qwen2.5-14B-Instruct on two cards: three methods × two budgets, RULER-4k | 100–200 |
| **Total** (without the optional 14B) | | **≈ 1,750–4,070; ≈ 1,535–3,640 with the RULER-16k cut** |

All figures are estimates (spec §6; S3 §4; the per-phase rows are from
`paper/review/raw/S3_verification_final.md` §5.3), not measurements. The Phase 0 bracket is S3's
line-item sum (≈ 62–157) times a 1.5 rerun factor, priced by S3 before the Stage 4 changes
(which replaced the earlier community transfer tests with the coverage screen and added the
8-cell pilot) and not re-derived; one Stage 4 proposer estimated ≈ 60–125 V100-h for all five
proposals together (spec §6, spec §10 R14). The spec's component estimates (pilot 3–8, coverage
screen 3–13, G1b 5–10 V100-h; §8.3) are not meant to add up to it. The Phase 1–2 rows were
priced on the earlier method matrix (sweeps over ≈ 20 methods, full-size cells for ≈ 12, fork-A
proxy controls, and a 30–50 V100-h LU-KV × EA factorial in Phase 1) and have not been re-derived
after the cut to 8 baselines and the 8–15 V100-h residual table. Phase 3 is the plan's own
figure, not re-derived; S3 judges its low end likely optimistic (the six-method full-size
RULER-16k alone is ≈ 180–360 V100-h if run at 6,500 samples;
`paper/review/raw/S3_verification_final.md` §5.3). An fp32-tail contingency (+15–35 V100-h in Phase 0)
is listed separately.
The RULER-16k cut (S3 §3): full-size RULER-16k only for the top ≈ 3 methods. The graph build is
0 V100-h (§9.4).

Phase 0 uses ≈ 7–19% of the 3-card capacity in weeks 1–5 (≈ 90–240 of 1,260 V100-h at 50%; the
capacity is S3's, `paper/review/raw/S3_verification_final.md` §5.2; lead arithmetic on S3's capacity,
spec §10.2 R50). The programme fits 3 dedicated cards (≈ 4,500); on 3 shared cards (≈ 2,300) it fits only near the low end, and the compute priority list in §2
applies (S3 §4).

### 9.4 Community discovery on a V100: targeted, not full

A full replication of the source pipeline (10M prompts, every community certified) is out of
reach. The plan uses a **targeted** variant, run only if targeted discovery becomes necessary
(S4; the released dictionary is screened first, §8.3):

1. Harvest attributions only at *context-necessary* positions (where masking distant context moves
   the next-token distribution by KL ≥ 0.7), 200k–500k prompts per model.
2. Build the co-attribution graph (on a CPU host, §0) and run CPM-Leiden as in the source.
3. Run the expensive causal tests **only on communities that read-path attribution flags as
   context-reading** (expected tens to a few hundred), not on all of them.

| Stage | Per model, targeted | Notes |
|---|---|---|
| Finding context-necessary positions | 10–30 V100-h | one masked replay per candidate position |
| Attribution harvest | 15–50 V100-h | forward + backward at the target position with cached prefix; fp16 gradient underflow checked in the smoke test |
| Graph construction (census) | **0 V100-h** (CPU only); ≈ 45–540 CPU core-hours per run, ≈ 135–1,620 over the ≥ 3 runs needed (200k, 500k, second model); ≈ 70–100 GB host RAM with 10 workers | needs a Linux host with ≥ 128 GB RAM and the fork start method (S3 §2, §4); 465 layer-pair tiles, 20 null replicates |
| Leiden | < 1 CPU-h | — |
| Causal tests on flagged communities | 20–100 V100-h | the stage that dominates a full run |
| **Total per model** | **≈ 35–150 V100-h**, S3's estimate, conditional on batched screening (target-row banded replays, 2–3) and a prefix-shared harvest (11–41), with causal tests at 20–100 (`paper/review/raw/S3_verification_final.md` §5.3); else **≈ 45–180 V100-h** (the sum of the GPU rows above); plus the CPU graph build in both cases. The earlier ≈ 50–200 bracket is retired: it priced the CPU-only graph build in V100-h (spec §10.1 R31) | |

Community-level C1 claims (arm (c), secondary) are therefore scoped to **context-reading**
communities. Whether the full dictionary would contain further context readers that the targeted
pass misses is stated as a limitation.

### 9.5 Storage

| Item | Estimate |
|---|---|
| Attribution incidence (500k prompts × 30 layers × 5) | ≈ 0.5 GB per model |
| Dense first-order oracle maps (1,000 contexts at 8k) | ≈ 4 GB |
| Per-sample outputs and logs | < 5 GB |
| Function statistics, static matrices (only if fork B or a fork-A successor revives them) | < 100 MB per model |
| Model weights cache | ≈ 60 GB |

### 9.6 Inference overhead of the methods

| | Estimate |
|---|---|
| Fork A | Withdrawn (2026-11-21): fork A withdrawn as specified — S2 M14. Idea: a single-pass score at ≈ +25% of Expected Attention's scoring cost. Full text in git history before this commit. |
| Fork B (optional, deferred; not in Phase 0) | same per-candidate cost as Behavior-Preserving KV (1.2–2.0 s per example at 8k in that paper's table, on newer hardware; expect 2.5–3.5× on a V100) |
| Extra memory at inference | tens of MB |
| Training | none |

---

## 10. Success and failure criteria

Pre-declared in `configs/gates.yaml` (version 2.4.1) `success_criteria`; full-size runs only, paired
bootstrap 95%.

**C1 — the two-axis audit** is decided by the G3 two-sided test (`G3_mediation`) and by
G4-residual (§8.3); every branch is reportable. Axis 1 reports the residual after the best rival
per sub-task and Step 0's split (recovered by the search / not recovered, a lower bound; the
(b)/(c) split for QA cells only, spec §10.1 R33). If no 4k residual exceeds the measured fp16
floor, that triggers the pre-declared move to 0.9375 removal or to 16k fresh-seed RULER / LooGLE
on pool G, with LongBench as pool-P reporting only (§8.3; spec §10.2 R46;
`G4_residual.pre_declared_move`), not a verdict. "Rivals suffice" is declared only after the move,
and only if at least one task family has reachable n: in every such family the 95% CI upper bound
of the best-rival residual must be ≤ the floor + the trigger margin, at 4k and after the move,
read on half B of pool G, outside the reserved slices, for the best rival b* selected on half A
(spec §10.3 R56; `G4_residual.best_rival_halves`).
Families without reachable n are reported as inconclusive; if no family has reachable n, the
Axis-1 verdict is "inconclusive", never "rivals suffice" (spec §10.1 R18, amended by spec §10.2
R43; `G4_residual.rivals_suffice_rule`). The trigger margin, the task-family definition and the
rule for reachable n (the power rule, the per-item ΔNLL margin, the Axis-2 item set and the rule
for cells whose best rival B3 cannot label) are venue-trigger rules (§2), unset (set by the owner
in a flagged commit before the G4-residual pilot runs, week 3; spec §10.2 R40; spec §10.3 R52);
the residual's endpoint and unit, the floor's definition and measurement procedure and the form
of the per-item margin relative to the floor are unset (set by the owner in a flagged commit
before the floor is measured in week 2, namely the week-1 gates commit; spec §10.3 R51, which
supersedes the event of spec §10.2 R44 for these); reachable n itself is
unset (set by the owner in a flagged commit before the decision meeting, week 5; spec §10.2 R40).
A trigger that cannot be evaluated has not held (spec §10.3 R60).
The reportable result is then the rival-repair table with the "rivals suffice" or "inconclusive"
branch, worded conditionally on which model and data built LU-KV's shipped curves. Axis 2 reports
"neurons beyond heads and beyond PLS", "heads suffice", "diffuse", or, if inconclusive, no claim
in either direction, with the results reported descriptively, as declared in advance (spec §10
R3; pool P is analysed once, at the pre-declared n, with no data added, spec §10.1 R22, spec
§10.2 R39); these verdicts are mutually exclusive by construction, and the headline verdict is
read in the primary band (§8.3, Axis 2 item 7; spec §10.3 R53); a void
pilot (§8.6) leaves Axis 1 only. **C2** (instrument) needs G1b: if G1b fails, the replay labels
nothing.

**Fork B** (optional, deferred; not in Phase 0; only if run): with the question visible at $R$ =
0.75 and 0.90, the Behavior-Preserving re-implementation must first reproduce ≥ 4 cells of the
original table within ±1.0, including its full-cache anchor, or fork B's end-task claim is
dropped; fork B must then improve on it by at least the re-implementation error + 1.5 points on
RULER 8k and be not worse on LongBench, on Llama and on the second model. (The earlier condition
"oracle agreement improved in early/middle layers" corresponds to G6's secondary, reported-only
criterion for layers 0–15, R2 − R1 ≥ 0.10 Spearman; spec §3.2, S2 M27; §8.1.) If fork B is not
run, Behavior-Preserving KV appears only in the question-visible appendix table, checked by the
rule of §5: at least two cells of the original table within 2 points, a failure reported, not
hidden (`success_criteria.behavior_preserving_appendix_check`; spec §10.1 R28).

**"Community" in the claim** only if the G2 coverage screen passes (coverage clears the floor AND
the positive control passes AND both nulls fail; spec §10.3 R55), arm (c) meets the G3 "beyond
heads and beyond PLS" rule, and G3-concentration (secondary) passes with every null failing, on
the dictionary later phases load (checked by hash; spec §2.5).

**Fork A.** Withdrawn (2026-11-21): fork A withdrawn as specified (LU-KV + EA removes its
motivating failure) — S2 M14.
Idea: a question-hidden, function-conditioned score that improves its host on the sub-tasks the
host fails; a successor only if it beats LU-KV + EA under both budget modes.
Full text in git history before this commit.

**Failure is reported as such.** Each gate's fail branch is in §8.1 and `configs/gates.yaml`; the
venue follows the trigger in §2. A negative result, with its controls, goes in the paper.

---

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Silent SDPA math-kernel fallback for the grouped-query model on the V100: it would invalidate memory and latency results and block 8k+ (S3 §5) | present on PyTorch 2.5–2.13 unless fixed (S3 §1, code reading: v2.8.0 re-checked by the lead; the v2.13.0 bound is agent-reported) | the GQA fix and the smoke-test assertions (§0) |
| Calendar, not GPU-hours, binds Phase 0: five weeks for harness, oracle, equivalence gate, coverage screen, rival-repair pilot and the G3 pilot with nulls is tight (S3 §5, applied to the Phase 0 schedule of §2) | binding (S3 judgement) | the fourth card, if available, takes reruns and the fp32 arms (S3 §3); when the schedule slips, nulls and controls are not what gets cut |
| Host RAM for the census: a ≥ 128 GB Linux host is not yet confirmed to exist (S3 §5) | unknown | owner decision (`MASTER_RESEARCH_PLAN.md` §6); needed only if targeted discovery becomes necessary (S4) |
| The fp16 precision test cannot isolate fp16 on the released community prompts, ≈ 95% of which are truncated (S3 §5) | known | redesigned as G2-precision (paired fp16 vs fp32 on the same prompts, ≤ 121 tokens) in the flagged gates commit (§8.1) |
| Unverified feasibility inputs: sm_70 support in PyTorch ≥ 2.14 wheels; the fp16 noise floor of single-entry KLs; all throughput figures (S3 §5) | unknown | measured on the box (smoke test, §0; fp16 noise floor in week 2, §2) before any gate that depends on them; which floor the best-rival residual is compared with is not chosen here: its definition and measurement procedure are a trigger rule, unset (set by the owner in a flagged commit before the floor is measured in week 2, namely the week-1 gates commit; §2; spec §10.3 R51, which supersedes the event of spec §10.2 R44 for it) |
| "Rival accounts suffice" at 4k: the stated prior (S4, from verified public cells that were not run on V100 in fp16) is that this is the most likely 4k answer; damage left after the best rival is thin (LU-KV + EA is 3.86 points below full cache at 0.875 removed: 95.69 − 91.83, lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`), §8.1), so n_max may be unreachable | most likely (S4 prior; judgement, not data) | first the pre-declared move to 0.9375 removal (KVzip 74.37, KVzip+ 74.16; lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`), also verified by the council judge) or to 16k fresh-seed RULER / LooGLE on pool G (LongBench as pool-P reporting only; spec §10.2 R46), in an order that is unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; lead proposal: 0.9375 first; §8.3; spec §10.1 R20); "rivals suffice" is declared only after the move, by the rule of §10, and the verdict is "inconclusive" if no task family has reachable n (spec §10.1 R18, amended by spec §10.2 R43); if n_max stays unreachable, Axis 2 is descriptive only and venue-trigger item (iii) fails; any "rivals suffice" verdict is worded conditionally on which model and data built the LU-KV curves |
| Harness cannot reproduce public numbers | medium; higher on V100: every leaderboard cell ran with flash_attention_2 and dtype auto (verified by the council judge), while the V100 runs SDPA in fp16 | pin commits; start from leaderboard configs; set the G0 tolerance after the fp16-vs-fp32 check, capped at 2.0 points; G0 blocks everything |
| fp16 overflow or degraded outputs for a model | unknown until the smoke test | per-model fp16-vs-fp32 check; finite-activation assertion (§0); switch the second model to Qwen2.5-7B-Instruct if Qwen3-8B fails; keep KL and score accumulation in fp32 |
| Attribution backward pass underflows in fp16 | medium | Goodfire loader in fp16 with the crosscheck capped (§0); underflow < 1% vs fp32 asserted in the smoke test; loss scaling; fp32 for the target-position tail |
| Contexts above 16k do not fit on one card | medium | the GQA fix; chunked prefill; last-position logits only; cap reported contexts at 16k and state it |
| GPU capacity lower than assumed (shared cards) | unknown | compute priority list in §2; 1,300-sample sweeps; the RULER-16k cut (§9.3); second model family only per the venue rule, reduced to six methods; if capacity rules out the NeurIPS schedule even when the trigger holds, the fallback venues of §2 apply (the pre-edit plan moved the primary target to ICLR 2028 in this case; git history) |
| Reviewers expect larger models and 128k contexts | high for a method claim, lower for the analysis | state the hardware; a second family at 7–8B per the venue rule; optional 14B on two cards; lead with the analysis contribution |
| Released communities do not cover the answer positions on the Instruct model, or fail in fp16; the released dictionary is mostly local (34 of 1,941 communities are "retrieval and computation"; only two are named copy units), so the community arm may be untestable (S4) | medium | G2-precision and the G2 coverage screen in weeks 1–2; on failure, drop community, keep neurons (a reportable finding only if the positive control passes and the nulls fail; otherwise the screen is void, §8.3; spec §10.1 R25); targeted discovery on Instruct only if needed |
| Context reading not concentrated in communities | medium | G3-concentration is secondary: on failure, no community-level claim; the two-sided test still decides Axis 2 with the neuron arm |
| Withdrawn (2026-11-21): fork A withdrawn as specified — S2 M14 | — | Idea: the risks that proxy controls match function conditioning and that EchoPress closes the gap first. Full text in git history before this commit. |
| Concurrent work on communities × caches | medium (source is days old) | move Phase 0 fast; the owner decides whether to publish the rival-repair table early as a workshop paper (Goodfire race) |
| Targeted discovery misses context readers or costs more than estimated | medium | smoke-test the attribution pass; start at 200k prompts; certify only flagged communities; graph build on a CPU host; state the targeted scope as a limitation |
| Non-uniform budgets not physically realisable | known | report uniform physical budgets |
| Behavior-Preserving KV re-implementation differs from the paper (appendix table if fork B is not run; main table if it runs) | medium | validate on its own table: appendix use, at least two cells within 2 points (§5); fork-B use, ≥ 4 cells within ±1.0, including its full-cache anchor (§10); a failure is reported, not hidden (spec §10.1 R28); contact authors; report differences |
| Field moves before submission | high | repeat novelty searches in Phase 4; a person with a browser reads the blocked sources before any novelty wording. Blocked list (spec §10.1 R35): OpenReview note endpoints (403) for t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev and Afterglow w2RJU9nP89 (full texts unread); Google Scholar (403); DBLP (bot check); Semantic Scholar (429 on most calls); one arXiv export-API batch |
