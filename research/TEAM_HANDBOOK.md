# STARK v2 — Team Handbook (start to end)

Last updated: 2026-11-22. Branch: `research/interp-kv-eviction`. This is the one document a new
team member reads first. It explains what we are doing, the rules, how to get onto the server, what
is already done, and **every step from G0 to submission**, written as task cards you can be
assigned. Details live in the documents linked from each section; this file never overrides them.

| If you need… | Read |
|---|---|
| The why (thesis, contributions, venue) | `MASTER_RESEARCH_PLAN.md` §1–§3, `RECOMMENDED_DIRECTION.md` §1 |
| Exact gate rules and thresholds | `configs/gates.yaml` (v2.4.2) — **the source of truth for every pass/fail** |
| Data pools and what may touch what | `configs/data_pools.yaml` (v1.4.1) |
| Code design, block by block (B0–B7) | `ARCHITECTURE.md` |
| Experiment details, metrics, compute | `EXPERIMENTAL_PLAN.md` |
| Why each rule exists (review history) | `review/S5_CHANGE_SPEC.md` (§10–§10.4 = resolutions R1–R61, errata E1–E5) |
| Every edit ever made, with source | `NOTES.md` |

---

## 1. The project in one paragraph

We run a **two-axis audit of KV-cache eviction damage** on Llama-3.1-8B-Instruct, with the question
hidden from the eviction method.
- **Axis 1 — why does selection still fail** after the strongest training-free repairs (LU-KV head
  budgets, KVzip+, span propagation)? Is the leftover damage not recovered by any subset of kept
  entries, recoverable only if the question is known, or simply missed?
- **Axis 2 — where is the recoverable damage carried?** In attention-head outputs, in MLP neurons
  (beyond heads *and* beyond a same-size learned subspace), or nowhere in particular?

A pre-registered two-sided test decides, and every outcome is publishable. We are **not** building
a new eviction method (fork A was withdrawn; fork B is optional and deferred). Venue: NeurIPS 2027
only if a Phase 0 trigger holds, otherwise TMLR / ICLR 2028 / an ICML 2027 workshop
(`PUBLICATION_STRATEGY.md`).

---

## 2. Ground rules (non-negotiable)

1. **Gates are pre-registered.** Every pass/fail threshold lives in `configs/gates.yaml`. Never change
   a threshold after seeing data it judges. A change is a separate **flagged commit** (message starts
   `gates(vX.Y): FLAGGED`) listing old value, new value, reason, and an entry in its `changes:` block.
2. **Unset values block evaluation.** If a gate field says `unset`, the gate cannot be run until the
   owner sets it in a flagged commit before the stated event. Never pick a value yourself.
3. **Data pools** (`configs/data_pools.yaml`):
   - **G** — gates and design (fresh-seed RULER; halves A / B; reserved slices for re-runs);
   - **D** — development (hyperparameters);
   - **E** — estimation (web text, only if community discovery runs);
   - **P** — report only. **Nobody reads pool P before its freeze commit.** The only exception is G0
     (reproducing the public leaderboard), and its per-item outputs are sealed (hashed, not read).
4. **Every check must be able to fail.** New checks ship with a planted fault or null that must be
   caught; record that it was.
5. **Compute runs on the server only** (never on laptops). Long jobs: `nohup … &`. Monitoring:
   read `STATUS.txt` on the server.
6. **Results come back to git.** Aggregate results (metrics JSON, gate verdicts) are copied into
   `results/` and committed. Large or per-item files stay on the server with their sha256 recorded.
7. **Research integrity.** Label how each claim is known (lead-recomputed / verified in full text /
   abstract only / estimate / judgement). No "first", "novel", "largest". Internal reviews are
   "in-project, not peer review".
8. **No secrets in git or chat.** Tokens live in `/workspace/cshsi/.hf/token` (mode 600) on the server.

---

## 3. Access and setup

| Item | Value |
|---|---|
| Server | SSH alias `QWERTY-GPU-proxy-2` via Cloudflare tunnel (`cloudflared access tcp`); user `cshsi`; **key-based login** (send your public key to the owner to be added; never share passwords) |
| Hardware | shared container: 8 × V100-SXM2-32GB (other users run jobs too), 503 GB RAM, 80 cores |
| Working dir | `/workspace/cshsi/stark` (a git snapshot of this branch) |
| Python env | `. /workspace/cshsi/stark/.venv/bin/activate` — torch 2.6.0+cu124 (sm_70), transformers 5.2.0, kvpress 0.5.5 (editable from `/workspace/cshsi/kvpress`, commit 6cf5e324); never touch the system Python |
| Pip | always `export PIP_CONFIG_FILE=/dev/null` (the system pip config points at an unreachable index) |
| Models / HF cache | `export HF_HOME=/tmp/cshsi_hf` — **not** `/workspace` (per-user disk quota, ~50 GB, nearly full); token: `export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)` |
| Other repos | KVPress `/workspace/cshsi/kvpress`; RULER `/workspace/cshsi/RULER`; pools `/workspace/cshsi/pools` |
| Status | `cat /workspace/cshsi/stark/STATUS.txt` (refreshed every 10 min by `stark/env/status_loop.sh`) |
| Getting code onto the server | the GitHub repo is private and the tunnel is slow (~15 KB/s): send a lean `git archive` tarball, or ask the owner to add a read-only deploy key on the server |

**GPU etiquette (shared machine).** Launch every GPU job through `stark/env/wait_gpu.sh <GB> …`
(one card) or `stark/env/wait_gpus.sh <N> <GB> …` (several). They wait for a card with enough free
memory. Set `STARK_RESERVE_GB=27` so the job reserves its memory at start (other users' jobs grabbed
memory mid-run and caused OOMs on 2026-11-21). Our current cap: **6 concurrent jobs**.

**Known V100 facts (measured, `results/smoke/`).** fp16 is safe (fp16 vs fp32 identical on 50 items);
the SDPA GQA patch is required (without it the efficient kernel refuses; outside a strict context
PyTorch silently uses the slow math kernel); contexts ≤ 16k are within memory bounds, 32k is not
(27.04 GB vs a 27.0 GB bound).

---

## 4. Repository map

```
configs/gates.yaml, data_pools.yaml     pre-registered rules (flagged commits only)
stark/env/        B0  smoke.py, wait_gpu.sh, wait_gpus.sh, status_loop.sh
stark/harness/    B1  kvpress_eval.py (runs KVPress evaluate.py with V100 fixes), gen_pools.sh, build_pools.py
stark/oracle/     B3  replay.py (tail replay, naive recomputation, first-order map), devtest.py
stark/analysis/   B7  g0_check.py
stark/{baselines,communities,paths,scores}/   to build (see task cards)
results/          committed aggregate results: smoke/, g0/, fp16_fp32/, oracle/
research/         plans, reviews, this handbook; review/checks/ = verification scripts
run_*.sh          server launch scripts (G0 queue, smoke, trials)
```

---

## 5. Status board (2026-11-22)

| Item | Status | Evidence |
|---|---|---|
| Plan, 5-stage review, gates v2.4.2, pools v1.4.1 | done | `research/`, `configs/` |
| B0 smoke test on V100 | done: 4/5 assertions pass; 32k memory bound missed by 0.04 GB (contexts capped at 16k) | `results/smoke/` |
| fp16 vs fp32 (G0 tolerance) | done: identical, difference 0.00 → tolerance ±1.0 | `results/fp16_fp32/` |
| **G0** harness reproduction (9 cells) | **running**: 6/9 done; the 5 checked are within 0.13 points of the leaderboard; SnapKV question-visible done (planted-fault check pending); EA 0.875, KVzip, KVzip+ running | `results/g0/`, `STATUS.txt` |
| B3 oracle | built; dev test passes every G1 threshold on a synthetic prompt (not a gate run) | `results/oracle/devtest_2k.json` |
| Pool G / D / P-reserved data | **generating** on server CPU (RULER, seeds 1001 / 2002 / 4004 / 3003) | `gen_pools.log` |
| Everything from G1 onward | not started (see §6) | — |

---

## 6. The whole process, start to end

Legend: **[gate]** = has a pass/fail rule in `gates.yaml`; **Dep** = must finish first;
**Owner sign-off** = a value the project owner must set before the step runs.
Compute figures are estimates from `review/S3_FEASIBILITY_REPORT.md` unless marked measured.

### Phase 0 — Smoke test, harness, oracle, gates (weeks 1–5)

Schedule (identical in all plan documents; `review/S5_CHANGE_SPEC.md` §5):

| Week | Card A | Card B | Card C | Decided |
|---|---|---|---|---|
| 1 | Smoke test; segment-aware oracle build | G2 coverage screen part 1 (Instruct recalibration slice; G2-precision paired fp16/fp32) | KVPress env; harness B1; G0 cells | gates commit (flagged) lands first; G2-precision |
| 2 | G1 (replay vs naive) and fp16 noise floor | G2 coverage screen part 2 (nulls; branches) | G0: nine cells incl. LU-KV + EA 0.75/0.875, EA 0.875, KVzip, KVzip+ | **G0, G1, G2** |
| 3 | G1b with planted faults F1–F8 | G3b relay split pilot (pool G) | G4-residual pilot (8 cells) + Step 0 pilot | **G1b, G3b** |
| 4 | G3 organisms O1–O3 and power pilot (pool G) | G3 secondary concentration checks with nulls (half B of pool G) | spare / reruns | **G3 (pilot), G4-residual** |
| 5 | Buffer; decision meeting with the venue trigger | | | decision |

#### P0.1 Smoke test (B0) — DONE
Measured memory, kernels, speed on V100. Output `results/smoke/`. Re-run only if the environment changes.

#### P0.2 G0 — harness reproduction [gate] — RUNNING
- **What:** reproduce 9 KVPress leaderboard cells (RULER-4k) on V100 fp16 with our harness.
- **Pass:** each cell within ±1.0 point (fp16-vs-fp32 difference 0.00, cap 2.0); LU-KV+EA sub-task
  floors (niah_single_3 / niah_multikey_3 ≥ 95 at 0.75, ≥ 87 at 0.875); planted fault: the
  question-visible SnapKV cell must be flagged against the hidden reference.
- **Remaining:** finish EA 0.875, KVzip, KVzip+; run `python -m stark.analysis.g0_check`; commit verdict.
- **On fail:** fix the harness; nothing else is accepted until it passes.

#### P0.3 Data pools and freeze
- **What:** generate pools (running), split G into A / B / B_reserve_1 / B_reserve_2, hash, overlap check
  (planted duplicate must be caught), write hashes into `configs/data_pools.yaml`.
- **Owner sign-off:** approve seeds and sign the freeze commit **before Phase 0 gates read pool G**.

#### P0.4 G1 — oracle validity [gate]
- **Dep:** pool G (P0.3); oracle (built).
- **What:** on pool G items: (a) replay vs naive recomputation under eviction masks, |ΔD| ≤ 1e-3;
  (b) first-order map vs sampled exact knockouts: Spearman ≥ 0.7 (CI lower bound); (c) top-1% stratum
  by exact damage: precision@k and Spearman, first-order must beat `attention × ‖W_O v‖` with the 95% CI
  lower bound of the paired difference > 0; (d) planted fault: a sign-flipped map must fail.
- **Also:** measure the **fp16 noise floor** of single-entry damage at the tail shape (needed by G3/G4).
- **Owner sign-off before week 2:** noise-floor definition, residual endpoint, item-margin form (R51).
- **Compute:** small (0.06 s per knockout measured).

#### P0.5 G2-precision and G2 coverage screen [gate] (needs no oracle; can start now)
- **What:** (a) G2-precision: Goodfire communities re-tested fp16 vs fp32 on the same released prompts
  (≤ 121 tokens), ≥ 0.80 reproduce. (b) Coverage screen: does a community pass necessity AND
  sufficiency AND layer necessity at the first content token of the gold answer, on the Instruct
  model? Nulls: shuffled dictionary, matched random neurons. Positive control: community 180900 on
  planted title-term copies must pass.
- **Outcomes:** pass → communities become a secondary arm; fail with valid controls → "drop community,
  keep neurons" (reportable); control fails or null passes → void, re-run on a reserved slice.
- **Owner sign-off before any G2 result:** coverage floor, primary statistic, null-failure criterion.
- **Code to build:** `stark/communities/coverage.py`. Data: Goodfire release `2026-11-12-4c7e9dd`.

#### P0.6 G1b — oracle ≡ harness [gate]
- **Dep:** G1; the harness teacher-forced pass (B1-TF, to build: `stark/harness/teacher_forced.py`).
- **What:** tier 1 — small Llama-architecture model (≥ 10 layers, GQA) in fp64 through the real KVPress
  path, clean max per-row KL ≤ 1e-10; tier 2 — Llama-3.1-8B fp16, ≥ 200 context-necessary items, both
  regimes and budget modes, 99th-percentile answer-token KL ≤ τ. Planted faults F1–F6 must fail; the
  anchor must catch F7–F8.
- **Owner sign-off before the smoke test of G1b:** anchor tolerance.
- **Code:** `stark/oracle/g1b.py`.

#### P0.7 G3b — relay split [gate]
- **Dep:** oracle; pool G half B.
- **What:** damage from masks on answer rows only / question rows only / both; Shapley direct vs relayed
  share per sub-task. Validate on hand-wired 2-layer CPU circuits (relay, direct, redundant,
  synergistic) first. Rule: answer-row claims only where the direct share's lower bound ≥ 0.5; relayed
  share ≥ 0.2 forces analysis on question rows too.
- **Code:** `stark/paths/relay.py`.

#### P0.8 G4-residual pilot and Step 0 [gate]
- **Dep:** G0, pool G.
- **What:** rival repairs (EA uniform budgets, LU-KV+EA, KVzip, KVzip+), question hidden, 0.75 and 0.875,
  per-item outputs; best rival chosen on half A, residual read on half B. Step 0: an answer-aware
  subset keep-set search gives a lower bound on recoverability; positive control: it must recover at
  least what LU-KV+EA's keep-set recovers.
- **Owner sign-off before week 3:** venue-trigger rules (margin, task families, reachable-n rule, testable
  neuron arm, post-move rule, move order), power rule, item margin, Axis-2 item set, best-rival rule,
  Step 0 procedure and recoverable share.
- **Code:** `stark/baselines/rivals.py`, `stark/baselines/step0.py`. **Compute:** 3–8 V100-h (estimate).

#### P0.9 G3 pilot — organisms and power [gate]
- **Dep:** G1b, G3b, G4-residual.
- **What:** the two-sided test's instrument must classify planted cases correctly — O1 head-sparse →
  "heads suffice", O2 cross-head integrator → "neurons beyond heads", O3 diffuse → "not sparse"; planted
  rank-1 / rank-16 / neuron-sparse cases; wrong-context restoration ≤ 0.05. Power pilot gives n_max.
- **Outcomes:** valid + n reachable → decisive test in Phase 1; any misclassification → Axis 2 void;
  n unreachable → Axis 2 descriptive only.
- **Owner sign-off before week 4:** δ, recovery floor, r* rule, band rule, primary band.
- **Code:** `stark/paths/organisms.py`, `stark/paths/arms.py` (head arm, neuron arm, PLS/PCA arm, nulls).

#### P0.10 Decision meeting (week 5)
Apply the pre-signed venue trigger: (i) best-rival residual above the noise floor in ≥ 2 task
families with reachable n; (ii) Step 0 says recoverable; (iii) a testable neuron arm remains. A
trigger that cannot be evaluated has not held. Decide NeurIPS vs TMLR / ICLR 2028 / workshop.

### Phase 1 — Rival-repair residual and the decisive test (weeks 5–10)

| Step | What | Dep |
|---|---|---|
| 1.1 | **Freeze commit for pool P**; owner signs strata, source of n, Axis-1 (b)/(c) margin, decisive-test null-failure criterion | Phase 0 |
| 1.2 | Rival-repair residual table: best rival fixed on pool G, measured **once** on pool P (reserved-seed RULER-4k items G0 never ran) | 1.1 |
| 1.3 | Step 0 on the residual cells | 1.2 |
| 1.4 | **Decisive two-sided test (G3)** on pool P: heads vs neurons vs PLS at matched rank, one look at the pre-declared n | 1.3, G3 pilot valid |
| 1.5 | Head-level arm Rec_h; G3-heads (secondary, pool G only) | oracle |
| 1.6 | Read-path analysis (where G3b allows); head → community map only if G2 passed | G3b, G2 |
| 1.7 | C2: entry-granular causal labels with set-level tests | G1, G1b |
| 1.8 | Secondary: retrieval-vs-readout taxonomy with its nulls | 1.2 |
| 1.9 | Targeted community discovery — only if needed (pool E; CPU graph build fits on this host's 503 GB RAM) | G2 |
| 1.10 | Scale the oracle set to ≈ 1,000 contexts (≤ 8k) | G1 |
| 1.11 | Missing measurements: kept-set redundancy, cross-layer propagation | — |

### Phase 2 — Main results (weeks 8–14)

| Step | What |
|---|---|
| 2.1 | Main results: the 8 baselines (StreamingLLM, SnapKV, Expected Attention, LU-KV+EA, DuoAttention [released + on-the-fly gates], KVzip, KVzip+, Behavior-Preserving KV [conditional]) + full-cache and random references, on pool P once after its freeze |
| 2.2–2.5 | Fork B only if the owner revives it (G6 reader ladder, Behavior-Preserving re-implementation check, main matrix question visible) |

### Phase 3 — Breadth and ablations (weeks 14–18)

| Step | What |
|---|---|
| 3.1 | Audit at 16k / LongBench (confirmatory only if 16k was declared as the source of n) |
| 3.2 | Second model family (Qwen3-8B, or Qwen2.5-7B-Instruct if fp16 is unsafe) |
| 3.3 | Optional Qwen2.5-14B on two cards |
| 3.4–3.6 | Ablations; efficiency (memory, latency vs SnapKV / full cache); SCBench, multi-query SQuAD, LongBench-v2, IFEval, NeedleBench |
| 3.7 | G7, G8 (out of Phase 0; G7's null must be named first) |
| 3.8 | Appendix: SubKV and GraphEviction ported to KVPress, KeyDiff |

### Phase 4 — Writing (weeks 18–22)

| Step | What |
|---|---|
| 4.1 | Repeat novelty searches; read the blocked papers (Afterglow w2RJU9nP89; t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) |
| 4.2 | Draft; in-project review against `NOVELTY_AUDIT.md` §5 objections |
| 4.3 | Release code, oracle data, dictionaries |
| 4.4 | Submit under the venue rule decided at P0.10 |

---

## 7. Task cards — ready to assign now

Each card: goal · depends on · deliverable · done when · suggested profile.

| ID | Workstream | Goal | Depends on | Deliverable | Done when | Profile |
|---|---|---|---|---|---|---|
| **T1** | Harness | Finish G0: wait for the last 3 cells, run `g0_check`, check the planted fault, commit verdict and sealed hashes | running | `results/g0/g0_check.json` | verdict PASS/FAIL committed | infra / ML engineer |
| **T2** | Data | Finish pool generation; verify counts (6,500 per length for G); overlap check passes and the planted duplicate is caught; put hashes in `data_pools.yaml`; prepare the freeze commit for owner sign-off | running | `pools/MANIFEST.json`, `data_pools.yaml` | owner signs freeze | data engineer |
| **T3** | Oracle | G1 runner (`stark/oracle/g1.py`) on pool G: masks from real presses, ≥ 2,000 sampled knockouts per item with oversampling of high-damage entries, CI over items, top-1% stratum vs baseline, sign-flip control; fp16 noise floor | T2 | `results/g1/` | G1 verdict committed | interpretability engineer |
| **T4** | Oracle | B1-TF teacher-forced harness pass + G1b (tier 1 fp64 small model on CPU; tier 2 8B; faults F1–F8) | T3 | `stark/harness/teacher_forced.py`, `stark/oracle/g1b.py` | G1b verdict | interpretability engineer |
| **T5** | Communities | G2-precision + coverage screen (`stark/communities/coverage.py`): Goodfire loader in fp16, necessity / sufficiency / layer-necessity at the gold answer's first content token, nulls, positive control 180900 | none (start now) | `results/g2/` | G2 verdict (after owner sets floor) | interpretability engineer |
| **T6** | Paths | G3b relay split + the hand-wired 2-layer CPU validation circuits | oracle | `stark/paths/relay.py` | circuits classified correctly; G3b verdict | ML researcher |
| **T7** | Rivals | G4-residual pilot (4 arms × 2 budgets on pool G) + Step 0 search (procedure to be signed by owner) | T1, T2 | `stark/baselines/rivals.py`, `step0.py` | residual table on half B | ML engineer |
| **T8** | Axis 2 | Arms (head-output directions, unclustered neurons, PLS/PCA same-space, nulls, ceilings) + organisms O1–O3 and planted cases | T3, T6 | `stark/paths/arms.py`, `organisms.py` | all planted cases classified correctly | interpretability researcher |
| **T9** | Statistics | Shared stats module: paired bootstrap over contexts, Holm, power calculation → n_max, two-look Bonferroni, decision zones; proposals for the owner's unset values (with justification, not values chosen after data) | none (start now) | `stark/analysis/stats.py`, a memo of proposals | unit-tested; owner has the memo | statistician |
| **T10** | Literature | Fetch and read the blocked full texts; update `NOVELTY_AUDIT.md`; ask the LU-KV authors which model/data built their curves | none (start now) | notes + novelty update | before any novelty wording | researcher |
| **T11** | Infra | Read-only GitHub deploy key on the server; tidy launch scripts; per-person SSH keys | none | working `git pull` on server | — | infra |

Rule for every card: work on a branch off `research/interp-kv-eviction`; run
`python -I research/review/checks/check_s5_docs.py <repo> 7ceba72` if you edit plan documents; add a
`NOTES.md` entry (what, source, how verified); open a PR; one other person reviews.

---

## 8. Decisions only the owner can make (with deadlines)

| By when | Decision |
|---|---|
| now | Confirm the two-axis claim and the conditional venue rule; KVzip+ replacing KeyDiff; resolutions R1–R61 and errata E1–E5; the 11 items in spec §10.4 |
| before pool G is read | Freeze pools (seeds, hashes) |
| week 1 | Noise-floor definition, residual endpoint, item-margin form; G1b anchor tolerance; G2 coverage floor, primary statistic, null-failure criterion |
| before week 3 | Venue-trigger rules, power rule, item margin, Axis-2 item set, unlabellable-cell rule, best-rival rule, Step 0 procedure and recoverable share, move order |
| before week 4 | δ, recovery floor, r* rule, band rule, primary band |
| before pool P opens | Strata, source of n, Axis-1 (b)/(c) margin, decisive-test null-failure criterion |
| ongoing | Disk quota (`/workspace/ntl`, 41 GB on the same login); rotate the server password and the HF token that were pasted in chat; push / merge policy |

---

## 9. Definition of done

A step is done when: its code is committed; it ran on the server through the GPU-wait scripts; its
gate verdict (or result) is computed from `configs/gates.yaml` by a script, not by eye; its planted
fault / null was run and recorded; aggregate results are committed under `results/`; and `NOTES.md`
says what was done, from which source, and how it was verified.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| Question hidden / visible | whether the eviction method sees the question before compressing |
| Fraction removed (0.75, 0.875…) | share of cache entries evicted |
| Residual | damage left after the best rival repair |
| Oracle (B3) | replays the question + answer under a cache mask to measure damage exactly |
| B1-TF | the harness's teacher-forced pass on the physically pruned cache |
| First-order map | gradient of the answer NLL w.r.t. each cache entry's gate (cheap damage estimate) |
| Organisms O1–O3 | small planted models with known answers that the Axis-2 test must classify correctly |
| PLS / PCA arm | non-neuron directions in the same space, at matched rank — the control for "neurons" |
| Pools E / G / D / P | estimation / gates & design / dev / report-only |
| Flagged commit | a commit that changes a gate rule or threshold, with reason and source |
