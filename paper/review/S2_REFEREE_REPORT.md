# Stage 2 — Scientific loopholes (adversarial review of the plan)

Date: 2026-11-20. **This is an in-project reading by separate AI sessions. It is not peer
review.** No experiments have been run; the subject is the plan in `research/` and
`configs/gates.yaml`.

## How this review was produced

| Step | Who | Output |
|---|---|---|
| Referee A — ML methods / evaluation / systems stance | one sub-agent, run on a **different model** (Fable) | `raw/S2_referee_A.md` |
| Referee B — mechanistic-interpretability stance | one sub-agent (Opus) | `raw/S2_referee_B.md` |
| Merge | one agent deduplicated both reviews into 51 issues (no new issues added) | `raw/S2_verification_full.json` |
| Adversarial verification | 2–3 independent checkers per issue, each with one lens: *doc-accuracy* (does the plan really say/omit this? quote it), *severity*, *fix-adequacy* (does the fix work, can its check fail?) — 119 checker runs | same JSON |
| Ranking | one agent; its input was truncated by the lead's script after issue M07, so it re-checked the remaining kill-level issues against the raw reports itself. The **full severity table below is recomputed by the lead from all 119 verdicts** (median of non-refuting verdicts) | this file |

All 51 issues survived the doc-accuracy check (none was a misreading of the plan). Severity was
re-judged independently and differs from the referees' in several places (e.g. M03, M05–M12 were
"kills" for one referee and "weakens" after verification).

Inside the verification, one checker ran a CPU simulation of gate G3 as written: random,
size-matched neuron sets passed the "top 10% carry ≥ 50%" criterion in 20 of 20 draws when 2–10%
of neurons carry long-range attribution. Status: numerical. Access: repository (agent-run script,
not re-run by the lead). It supports M04.

## The owner's six named risks — verdicts

| # | Risk | Verdict | Severity | Fix in one line |
|---|---|---|---|---|
| 1 | Multi-hop paths: B5 decomposes only the direct path at the predicting position | **Confirmed.** Damage reaches the answer three ways: the direct read (the only path B5 linearises), the answer token's own later layers, and a relay through question / template / earlier-answer tokens whose later-layer K/V change. Nothing measures (b) or (c) before F, B, μ_f, Σ_f are built; the plan only promises to "report" the share, and routes it to a fork-B gate. | **kills** as written (M02); unit-definition part weakens (M03) | Fix the oracle first (risk 2), then a new gate **G3b**: a factorial over masked edge groups (into the answer, into question/template, into earlier answers) with Shapley split of direct vs relayed damage, on held-out items, validated on hand-wired relay/direct circuits; restrict C1's claim to the direct read unless relay is decomposed too. |
| 2 | Oracle-to-harness equivalence (masked replay B3 vs physical pruning B1) | **Confirmed.** In the question-hidden regime B1 computes question, template and answer K/V *under the pruned cache*; B3's interface never says where those tokens go, and reusing Goodfire's single-row `CachedTail` would freeze them from the full-cache run — they would carry the evicted needle to the answer, so the oracle under-states damage most on retrieval and multi-hop items. G1 compares two versions of the same masked run, so it cannot see this. | **kills** (M01); teacher-forcing gap weakens (M07) | Define segments per regime (sinks / maskable context / never-masked tail recomputed under the mask / teacher-forced answer = targets); replay the tail as one causal block with B1's position ids; take method keep-set labels from B1's own pruned teacher-forced pass. New gate **G1b**: fp64 small-model tier (≤ 1e-10) + fp16 8B tier with a measured noise floor, and planted faults that must fail (frozen question K/V, single-row tail, layer-0 skip, shifted positions, wrong query-head mapping). |
| 3 | FunctionSet leakage | **Confirmed, and wider than stated.** Beyond μ/Σ/π: F, B, top_heads, \|F\|, m, the fork, the host and every ablation-chosen design are selected on RULER/LongBench subsets of the reported families; and RULER-shaped calibration gives a *format* prior even with disjoint samples. Two plan files contradict each other on where \|F\|, m and B come from. | **weakens** (M05, M06); decisive for fork A's headline | A data-flow table plus four hash-frozen pools: **E** estimation (web text only, no benchmark-format data), **G** gates/design (regenerated RULER with fresh seeds + LooGLE), **D** dev (λ, T), **P** report (the untouched leaderboard RULER-4k set, reserved-seed RULER-16k, all LongBench). Check: a format-prior holdout (FunctionSet from E vs E+G, evaluated once on P) with a pre-declared rejection rule. |
| 4 | Fork A's max(host, λ·function) after rank-normalisation is ad hoc | **Confirmed.** It is a union of two top lists with λ as a hidden budget share; function scores compete even in layers no function reads; π inside a max has no coherent reading; it contradicts the summed organising equation. | **weakens** as a design flaw; with risk 5's evidence it **kills fork A as specified** | Choose expectation (π-weighted sum) or worst case (max without π); calibrate both scores to one unit (e.g. P(exact damage > τ) per layer band on pool G); controls: within-layer-permuted s_A, a second scorer, EA + offline statistics, span proxies (host + dilation, host + chunk-atomic). |
| 5 | Does the community decomposition beat a plain head-level baseline? | **Untested for C1, and the method-side evidence already favours heads.** With context K/V frozen, head outputs at tail positions are a complete mediation basis; C1 has no head-level counterpart. On the leaderboard (recomputed from `metrics.json` by the lead), LU-KV's offline head budgets lift Expected Attention's `niah_single_3` from 11.4 to 100.0 at 0.75 removed, and from 0.0 to 92.6 at 0.875. | **kills** the community-level claim of C1 and fork A as specified (M13, M14) | Add **Rec_h** (per head / per KV group restoration, on the same items) to every C1 table and a gate **G3-heads**: nested, cross-validated incremental R² of communities *given heads*, CI lower bound above a margin on held-out contexts; a head-anchored readout dictionary and Goodfire's shuffled dictionary must both fail it. Make **LU-KV + Expected Attention a mandatory baseline and host**, reproduced in G0. |
| 6 | Gates G0–G8: falsifiability and loopholes | **Confirmed.** G3, the "programme falsified" gate, cannot fail as written (no null, free denominator, selection on the test contexts, undefined failure set, no and/or rule, no n or CI). It is also decided on the released base dictionary while the Instruct discovery comes later. Other loopholes: G0 tolerance unbounded and average-only; G2b's 30–60% zone undefined and non-blocking; G4 subset post-hoc and its arm (b) sees the answer; G5 evaluated on heads the method selected; G6 lets communities score below unclustered neurons; §10's "sub-tasks the host fails" is post-hoc; no gate states n, the resampling unit, CI rule, or multiplicity. | **kills** via G3; the rest **weakens** | Rewrite `configs/gates.yaml` before any gated run: one endpoint per gate, n from a power calculation, contexts as the resampling unit, decisions on CI bounds with Holm correction, a named null that must fail, recorded planted faults, a pool disjoint from the report pool, pass / fail / inconclusive zones. Split G3 into G3-read AND G3-matter with nulls, decided on the dictionary Phase 2 will load (checked by hash). |

## Kill-level issues (5)

| Rank | ID | Issue | Fix (verified) | Check that can fail |
|---|---|---|---|---|
| 1 | M01 | Oracle B3 is not the harness B1 (question/template K/V) | Segment definition + tail replay under mask + B1 teacher-forced labels for method keep-sets | G1b with planted faults F1–F6 that must fail; anchor: B1-TF reproduces B1's own logits row by row. Est. 5–10 V100-h |
| 2 | M02 | Relayed damage unmeasured and ungated | G3b factorial direct/relay split before F and B are built | Hand-wired 2-layer relay / direct / redundant / synergistic circuits must be classified correctly; forced-relay items must show relay share |
| 3 | M04 | G3 cannot fail as written | Halves A/B frozen by hash; F, Δ, nulls fixed on A, decided on B; denominator = all neurons, sinks excluded | Pseudo-dictionary (random same-layer, same-frequency neurons) must pass the *old* G3 (shows the fault) and fail the *new* one; Goodfire's shuffled dictionary must fail; the in-context-copy community (L23–L27) must be flagged (positive control) |
| 4 | M13 | No head-level baseline for C1 | Rec_h per head / KV group; G3-heads incremental R² of communities given heads | Head-anchored readout dictionary (relabelled heads by construction) must fail; if it passes, the statistic measures dimensionality, not function |
| 5 | M14 | LU-KV head budgets remove fork A's motivating failure | Withdraw fork A *as specified*; LU-KV+EA mandatory baseline/host; allocation × ranking factorial | If fork A's gain over LU-KV+EA has a 95% interval including 0 at both budgets, no method claim. Factorial: est. 30–50 V100-h |

## What this means

- **The analysis contribution (C1) survives only as a hypothesis that must beat heads.** The
  paper's interpretability claim is now: *do eviction failures factor through causally validated
  neuron communities better than through attention heads?* Either answer is publishable if the
  test is run properly; neither is publishable without the head arm and the nulls.
- **Fork A, as specified, is withdrawn.** Its motivating failure is a head-budget effect on the
  leaderboard. Any successor must be stated as a gain over LU-KV + Expected Attention, under both
  budget modes.
- **The oracle must be rebuilt before anything else is trusted.** M01 and M02 affect every label.
- **Gates must be rewritten before any gated run** (M04, M19–M29). The thresholds in
  `configs/gates.yaml` are unchanged so far; the rewrite in Stage 5 will be a separate, flagged
  commit.

## Full verified issue list (51)

Severity is the median of the non-refuting verifier verdicts; "Raised by" shows each referee's
own rating. Full problem statements, fixes and checks: `raw/S2_verification_full.json`.

| ID | Verified severity | Owner risk | Raised by (A / B) | Issue |
|---|---|---|---|---|
| M01 | **kills** | 2, 1 | both (kills / kills) | Oracle replay (B3) is not shown to be the same experiment as the harness (B1): where the question/template tokens sit is unspecified, and the default reuse leaks evicted content |
| M02 | **kills** | 1 | both (kills / kills) | Damage relayed through question, template and earlier-answer tokens is neither measured nor gated before F and B are built |
| M04 | **kills** | 6 | both (kills / kills) | G3, the gate that 'falsifies the programme', cannot fail as written: no null, a free denominator, selection on the test contexts, undefined failures, unstated and/or, no statistics |
| M13 | **kills** | 5 | both (weakens / kills) | C1 has no head-level baseline, although head outputs are a complete mediation basis and per-head restoration is cheap |
| M14 | **kills** | 5, 4 | A (kills / not raised) | On the project's own unverified leaderboard row, LU-KV head budgets on the same Expected Attention score almost entirely remove the failure that motivates fork A, yet LU-KV + EA is neither a baseline nor a host |
| M03 | **weakens** | 1 | both (kills / kills) | Community units and 'activity' are defined only at the predicting position, so they cannot describe the computation at the question positions where relayed damage is created |
| M05 | **weakens** | 3 | both (kills / weakens) | F, the head map B/top_heads, /F/, m, the fork, the host and the ablation-chosen design are all selected on subsets of the benchmarks that will be reported |
| M06 | **weakens** | 3 | both (kills / weakens) | Task-format (distributional) leakage even where samples are disjoint: RULER-shaped calibration prompts give fork A a prior its baselines lack |
| M07 | **weakens** | 2 | both (kills / weakens) | Teacher-forced 16-token KL is not validated against free-running end-task damage |
| M08 | **weakens** | 1 | both (kills / weakens) | The causal 'context-reading' test cannot separate a reader from a unit downstream of a reader |
| M09 | **weakens** | 1 | both (kills / weakens) | Rec_f measures clean-restoration mediation, not starvation: it is non-additive, favours late layers and has no random-restoration null, so 'decomposition of every method's damage by function' is overstated |
| M10 | **weakens** | 6 | both (kills / weakens) | Coverage of certified communities at context-necessary answer positions is never gated |
| M11 | **weakens** | 4, 5 | both (kills / weakens) | Fork A cannot reallocate budget across layers or heads: per-layer rank normalisation removes the lever the leaderboard shows matters |
| M12 | **weakens** | 6, 5 | both (kills / weakens) | G4 does not discriminate the decode-step hypothesis: arm (b) is an oracle that sees the answer, allocation differs between arms, the subset is undefined, and the both-pass branch is unresolved |
| M15 | **weakens** | 5 | A (kills / not raised) | Fork A has no head-importance arm obtained without communities, so the community → head map B is never tested against a plain head vector |
| M16 | **weakens** | 2 | A (kills / not raised) | The oracle averages KL over 16 target tokens and judges it with thresholds imported from single-token tests, which hides catastrophic tokens |
| M17 | **weakens** | 6 | B (not raised / kills) | The programme-deciding gate runs on the released base-model dictionary, while the targeted Instruct discovery that Phase 2 loads is scheduled after the decision |
| M18 | **weakens** | 4 | both (weakens / weakens) | Fork A's combination rule max(s̃_host, λ·s̃_A) after per-layer rank normalisation is an ad hoc budget split, confounded with ensembling and discarding calibration |
| M19 | **weakens** | 6 | both (weakens / weakens) | No gate has committed thresholds, a sample size, a power calculation or a rule for point estimate versus interval; 'pre-declared' is claimed before gates.yaml is committed |
| M20 | **weakens** | 6 | both (weakens / weakens) | Intervals resample the wrong unit, and there is no multiplicity plan |
| M21 | **weakens** | 6, 3 | both (weakens / weakens) | Variance across FunctionSet draws is not propagated, and the stability of F has no threshold |
| M22 | **weakens** | 6 | both (weakens / weakens) | G0's tolerance can grow without bound, it checks only averages, and it omits the needle sub-tasks and the LU-KV + EA cells |
| M23 | **weakens** | 6 | both (weakens / weakens) | The first-order attribution map is validated by a permissive all-entry Spearman, and it is unreliable on the high-α entries and set-level evictions that matter |
| M24 | **weakens** | 6 | both (weakens / weakens) | G2a/G2b re-test base-model communities only on their own web-text prompts, with necessity alone and no null; thresholds and hubs are not adapted to the Instruct model |
| M25 | **weakens** | 6 | both (weakens / weakens) | G2's fail branches never stop the work: G2b's 30-60% zone is undefined and not blocking, and a G2a failure only switches the tail to fp32 |
| M26 | **weakens** | 6 | both (weakens / weakens) | G5 has loopholes: thresholds not all-of, evaluation on heads the method selected, k unspecified, no intervals, pseudo-replicated units, a RULER-specific target |
| M27 | **weakens** | 6 | both (weakens / weakens) | G6 lets communities score below unclustered neurons and still be called 'communities', contradicting EP §10 and the RH falsifier, and its 'or' gives two chances to pass |
| M28 | **weakens** | 6, 3 | both (weakens / weakens) | Fork A's success criterion ('≥ 3 RULER points on the sub-tasks the host fails') allows three hosts, a post-hoc choice of sub-tasks, and an effect a random union can reach |
| M29 | **weakens** | 6 | both (weakens / weakens) | 'Distinguishes at least two method families by the functions they starve' has no statistic and invites reading patterns into noise |
| M30 | **weakens** | new | both (cosmetic / weakens) | Fork A's activity labels either carry an uncosted ablation bill or rest on an untested forward detector, and Σ_f has no sample-size floor |
| M31 | **weakens** | new | A (weakens / not raised) | Span protection, the obvious cheap remedy for the needle failure, is missing from the proxy controls |
| M32 | **weakens** | 6 | A (weakens / not raised) | Fork B's 1.5-point margin over its own re-implementation of Behavior-Preserving KV is smaller than that re-implementation's uncertainty |
| M33 | **weakens** | new | A (weakens / not raised) | Budget accounting: the default uniform physical budget makes the main table incomparable with the masked (NU) leaderboard it is anchored to |
| M34 | **weakens** | 6 | A (weakens / not raised) | The Phase 0 schedule and compute are not credible, and when the schedule slips, nulls and controls are cut first |
| M35 | **weakens** | 5, new | A (weakens / not raised) | Fork A is compared outside its cost class: offline-calibrated peers (LU-KV, RestoreKV+, Fast KVzip, GVote) are missing, and 'training-free, single-pass' understates its offline cost |
| M36 | **weakens** | 6 | A (weakens / not raised) | G7's '≥ 0.02 AUROC' margin has no interval and is of the order of its own noise |
| M38 | **weakens** | 6 | A (weakens / not raised) | The remaining EP §10 success criteria lack definitions, margins and intervals |
| M39 | **weakens** | new | B (not raised / weakens) | The long-range attribution share that defines context dependence is ill-posed: Δ is never fixed, (1.1) is uncentred, sinks may dominate, and absolute values inflate |
| M40 | **weakens** | new | B (not raised / weakens) | 'Active' is defined by zero-ablation necessity on single communities, which is off-distribution and blind to redundant backups |
| M41 | **weakens** | new, 6 | B (not raised / weakens) | Targeted discovery at 200k-500k prompts loses power against the source's thresholds, and selection stacked on context reading has no null pipeline |
| M42 | **weakens** | new | B (not raised / weakens) | The oracle is capped at 8k contexts, while C1 explains failures and the method claims are made at 16k |
| M43 | **weakens** | new | B (not raised / weakens) | On the second model the 'exact linear' query-side decomposition breaks (Qwen3 q_norm/k_norm; Qwen2.5 q/k/v biases) |
| M44 | **weakens** | new | both (not raised / weakens) | C1's novelty has not been checked against the interpretability literature (attention knockout, information-flow routes, path patching, induction and retrieval heads) |
| M50 | **weakens** | new | B (not raised / cosmetic) | The head map B is defined inconsistently (query side versus value side) |
| M37 | **cosmetic** | 6 | A (weakens / not raised) | G8 tests persistence at a single lag and leaves the communities, traces and n unstated |
| M45 | **cosmetic** | 1 | both (cosmetic / cosmetic) | 'Exact' is used for decompositions that are first-order, or exact only for one hop at one position with frozen norms and attention |
| M46 | **cosmetic** | new | both (cosmetic / cosmetic) | NOVELTY_AUDIT §5 objection numbering runs 16, 18, 17 |
| M47 | **cosmetic** | 4 | A (cosmetic / not raised) | The fork A score is written differently in RD §4.3 and ARCH B6 |
| M48 | **cosmetic** | new | A (cosmetic / not raised) | MRP §4 Phase 1 skips step 1.6 |
| M49 | **cosmetic** | 6, 2 | A (cosmetic / not raised) | G1's 'KL in fp32', with an fp16 model and a 1e-3 tolerance, does not say which tensors are fp32 |
| M51 | **cosmetic** | new | B (not raised / cosmetic) | The thesis opens with a sentence that cannot be false |

## Strengths both referees asked to protect

- [A, B] Harness-first design with real eviction, per-sample logging and pinned commits (EP §1; ARCH B1, §3). The old retention-proxy results are withdrawn, not rescued (MRP §1). B: the logging discipline reflects real lessons from the lost v1 logs.
- [A] The question is hidden by default, the two regimes are never mixed, and both budget types are reported (RD §3).
- [A, B] The control families are the right ones. A: size-matched random, unclustered attribution-selected and shuffled-dictionary controls. B: fork A's proxy controls (offline Gaussian, long-range-only Gaussian, query clusters, head weights only; RD §6) are the right adversaries for 'function conditioning'. A: extend these controls (A-W1, W2, W6 → M18, M13, M31); do not replace them.
- [A, B] The reader ladder R0-R7 (RH H4) is a well-designed ablation that isolates each ingredient. B adds: once G6 is fixed (M27).
- [A, B] Candour about limits. A: the self-reported confound on question-visible SnapKV (RH H3). B: an honest novelty audit that credits the attribution technique to Arora et al. and to attribution graphs, separately from its application (NA §3-§7). A and B: an explicit 'claims we must not make' list (NA §6). A: apply the same habit to the LU-KV row.
- [A, B] Framed for failure: an outcome map with a null branch ('programme falsified → C2 only'), fallback papers set in advance, and negative results promised in the paper (RD §6; EP §10).
- [A, B] Thresholds are to be committed in configs/gates.yaml before gated runs (ARCH B7). This mechanism is what makes the fixes enforceable. A: commit the n, interval rule, subsets and nulls in the same file.
- [A] Evidence labelling and the list of unverified items (MRP §7; NA labels).
- [B] G4's split into realised prompt-end versus decode-step attention is a sharp diagnostic that already partly probes the relay question. A-K2 argues that G4 as written does not discriminate; see M12.
- [B] Rec_f's counterfactual is the evicted-cache activation, not zero, which is a more natural baseline than the source's zero-ablation.
- [B] Keep-set damage is measured by exact replay rather than a first-order proxy, and G1 at least checks the first-order map.
- [B] Writer-side signatures (H6) are tested once, with a pre-declared stop, so nothing is built on an unsupported story.
- [B, from claims-table row 18, not B's 'what is strong' list] 'No claim depends on label text' (NA §5 obj. 14) is supported in design: classes are re-derived from measured dependence.

## Questions a real reviewer will ask (merged)

- [A-Q2 + B-Q4] In the oracle, are the question (and template) tokens' keys and values computed under the full cache or under the mask? With them recomputed under the mask, does the masked-replay oracle reproduce the logits of the physically pruned end-to-end harness for the same keep-set?
- [A-Q3 + B-Q1] What fraction of the exact oracle damage does the direct-path decomposition at the answer position explain? How much is relayed through question and earlier answer tokens, where your communities are not defined? Answer per sub-task and layer band, on held-out contexts.
- [A-Q1] Your own leaderboard table shows that offline head budgets take Expected Attention from 45.13 to 91.83 at 87.5% removed. What does a function-conditioned query model add on top of that, and why is that baseline not in your tables?
- [B-Q2] Head-level restoration is complete by construction. Given it, how much eviction damage do communities explain beyond heads and retrieval-head lists, on held-out contexts? What does a shuffled dictionary score on the same test?
- [A-Q4] Restoring any downstream bottleneck recovers KL. How do you know that Rec_f identifies functions that lost their inputs, and how does it compare with restoring matched random neurons or a single head's output?
- [B-Q3] Is your context-reading set defined on the same contexts on which you report concentration and recovery? What is the null distribution of the 'top-10% share' under size-preserving shuffles?
- [A-Q5] On what data were the function set, the head map, the number of functions, the host and the fork chosen, and is any of it from the benchmark families you report? What happens to the gain when those families are excluded from calibration?
- [B-Q5] Why should final-position communities, discovered on base-model web text, be the functional units of the Instruct model on chat-format RULER prompts? Do your conclusions survive resample-ablation and redundancy-aware joint ablations?