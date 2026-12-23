# STARK v2 — Team Handbook

*Start here. Read Part 1 to understand the project, Part 2 to see the whole road, Part 3 for the
phase you are assigned to, and Part 4 for how each experiment becomes part of the paper.*

Last updated 2026-11-22 · branch `research/interp-kv-eviction` · source of truth for every pass/fail
rule: `configs/gates.yaml` (v2.4.2)

**Contents**
- Part 1 — Understand the project
- Part 2 — The road at a glance
- Part 3 — Phase by phase (each phase in the same template)
- Part 4 — From experiments to the paper
- Part 5 — Who does what
- Part 6 — How we work (rules, server, definition of done)
- Appendix — Glossary and document map

---

# Part 1 — Understand the project

## 1.1 The problem

A language model stores a **key-value (KV) cache**: one entry per token, per layer, per attention
head. Long inputs make it huge. **KV-cache eviction** methods delete entries to save memory.

When the method cannot see the question yet ("question hidden", the realistic case for reused
documents), some methods fail badly on some tasks. Example, from the public KVPress leaderboard
(Llama-3.1-8B-Instruct, RULER-4k, re-computed by us): at 87.5% of entries removed, Expected
Attention scores **45.13** against **95.69** for the full cache.

## 1.2 What we already know (and why it shapes the project)

Much of that failure is already **repairable without any new idea**:
- **LU-KV** gives each attention head its own budget: Expected Attention goes from 45.13 to **91.83**.
- **KVzip / KVzip+** reconstruct the context and do well on aggregation tasks.

So the interesting question is no longer "how do we evict better?" but **"why does selection still
fail after the best repairs, and where in the network is the damage that remains?"**

## 1.3 Our research question: a two-axis audit

**Axis 1 — Why does selection still fail?** After the best repairs, is the leftover damage
- (a) not recovered even by the best subset of entries a search can find (a budget limit),
- (b) recoverable only if you know the question, or
- (c) recoverable but missed for other reasons?

**Axis 2 — Where is the recoverable damage carried?** Restore pieces of the network to their
undamaged values and see what fixes the answer:
- attention-head outputs ("heads suffice"),
- MLP neurons, beyond heads *and* beyond a same-size learned subspace ("neurons beyond heads"), or
- nothing sparse ("diffuse").

The test is **two-sided and pre-registered**: each outcome is a result we can publish, including
"heads suffice" and "rivals already explain it".

## 1.4 What we are NOT doing

- Not building a new eviction method. "Fork A" was withdrawn, and "fork B" is optional and deferred.
- Not claiming "first". The closest prior work is listed in `NOVELTY_AUDIT.md`.
- Not touching the report data (pool P) until it is frozen.

## 1.5 The tools we use, in plain words

| Tool | What it does |
|---|---|
| **Harness** (KVPress) | runs any eviction method on any benchmark and scores the answers |
| **Oracle** | replays the question + answer under a chosen cache mask and measures the damage *exactly* (how much the answer's probability drops) |
| **First-order map** | a cheap gradient estimate of every cache entry's damage, checked against the exact oracle |
| **Restoration** | puts chosen heads / neurons / directions back to their undamaged values and measures how much damage disappears |
| **Gates** | pre-registered pass/fail checks (G0, G1, …) that must pass before we trust the next step |
| **Pools** | separate datasets: G for building and gating, D for tuning, P only for the final reported numbers |

---

# Part 2 — The road at a glance

```mermaid
flowchart LR
    P0["Phase 0<br/>Validate the tools<br/>(gates G0–G4)<br/>weeks 1–5"] --> D{"Decision<br/>meeting<br/>week 5"}
    D --> P1["Phase 1<br/>The audit itself<br/>(Axis 1 + Axis 2)<br/>weeks 5–10"]
    P1 --> P2["Phase 2<br/>Main results<br/>(8 baselines)<br/>weeks 8–14"]
    P2 --> P3["Phase 3<br/>Breadth &amp; robustness<br/>weeks 14–18"]
    P3 --> P4["Phase 4<br/>Paper<br/>weeks 18–22"]
```

| Phase | Goal in one line | Exit criterion | Status |
|---|---|---|---|
| **0 — Validate the tools** | prove the harness, oracle and units are trustworthy before measuring anything | every Phase 0 gate has a verdict; decision meeting held | **in progress** |
| **1 — The audit** | measure the residual after the best rivals (Axis 1) and where it lives (Axis 2) | decisive two-sided test run once on frozen pool P | not started |
| **2 — Main results** | the standard comparison table of the 8 baselines | table on pool P | not started |
| **3 — Breadth** | does it hold at 16k, on a second model family, under ablations? | robustness tables | not started |
| **4 — Paper** | write, check novelty, release, submit | submitted | not started |

**Where we are today (2026-11-22):**
- **Phase 0:** the smoke test and the fp16 check are done.
- **G0** is 6/9 cells done, all within 0.13 points of the leaderboard.
- **The oracle** is built and dev-tested.
- **The data pools** are being generated.

---

# Part 3 — Phase by phase

Every experiment below uses the same card:
- **Question:** what it answers.
- **How:** the method.
- **Data:** which pool.
- **Pass rule:** from `gates.yaml`, if it is a gate.
- **Output:** what it produces.
- **Code:** where it lives.
- **Status.**

## Phase 0 — Validate the tools (weeks 1–5)

**Goal.** Before any scientific measurement, show that (1) our V100 setup reproduces published
numbers, (2) the oracle measures damage correctly, (3) the interpretability units are usable, and
(4) the statistical instrument can tell the outcomes apart on cases where we know the answer.

**Why it matters.** Each later claim rests on these. If a tool is wrong, every result is wrong.

**Inputs.** Llama-3.1-8B-Instruct (downloaded), KVPress (pinned), Goodfire community release, pool G.

### Week-by-week plan

| Week | Track A | Track B | Track C | Gates decided |
|---|---|---|---|---|
| 1 | Smoke test; oracle build | G2 coverage screen, part 1 | harness + G0 cells | G2-precision |
| 2 | G1 + fp16 noise floor | G2 coverage screen, part 2 | G0 (9 cells) | **G0, G1, G2** |
| 3 | G1b (planted faults F1–F8) | G3b relay pilot | G4-residual pilot + Step 0 | **G1b, G3b** |
| 4 | G3 organisms + power pilot | G3 secondary checks | reruns | **G3 pilot, G4-residual** |
| 5 | Buffer; **decision meeting** | | | venue decision |

### Experiments

**E0.1 Smoke test (B0)** — ✅ DONE
- **Question:** Does an 8B model run correctly and within memory on V100 in fp16?
- **How:** Five assertions, each with a planted control.
- **Output:** `results/smoke/`. Result: 4/5 pass; 32k misses its memory bound by 0.04 GB, so contexts are capped at 16k.

**E0.2 G0 — harness reproduces the leaderboard** [gate] — 🔄 RUNNING (6/9 cells)
- **Question:** Do our numbers match the public KVPress leaderboard?
- **How:** Run 9 published cells: full cache, SnapKV hidden and visible, EA 0.75 and 0.875, LU-KV+EA 0.75 and 0.875, KVzip, KVzip+.
- **Data:** the leaderboard RULER-4k set. This is the one allowed exception to the pool-P rule; per-item outputs are sealed.
- **Pass rule:**
  - each cell within ±1.0 point (the fp16-vs-fp32 difference was measured at 0.00);
  - the LU-KV+EA needle floors hold;
  - planted fault: the question-visible cell must be flagged.
- **Output / code:** `results/g0/`, `stark/harness/kvpress_eval.py`, `stark/analysis/g0_check.py`.
- **So far:** 5 cells checked, all within 0.13.

**E0.3 Data pools and freeze** — 🔄 GENERATING
- **Question:** Do we have clean, separated datasets?
- **How:** RULER with fresh seeds, using the KVPress recipe: G = seed 1001 at 4k/8k/16k; D = 2002; reserved P = 4004 and 3003. Split G into halves A / B plus two reserve slices, hash every file, and run an overlap check with a planted duplicate.
- **Output / code:** `/workspace/cshsi/pools/MANIFEST.json`, `stark/harness/build_pools.py`.
- **Exit:** the owner signs the freeze.

**E0.4 G1 — the oracle is correct** [gate] — ⏳ next (dev test already passes)
- **Question:** Is the oracle's damage exact, and is the cheap first-order map good enough?
- **How:**
  - replay vs naive recomputation under real eviction masks;
  - first-order map vs exact single-entry knockouts;
  - the `attention × ‖W_O v‖` baseline;
  - planted sign-flipped map.
- **Data:** pool G.
- **Pass rule:**
  - |ΔD| ≤ 1e-3;
  - Spearman ≥ 0.7;
  - in the top-1% stratum, the first-order map must beat the baseline (95% CI lower bound of the paired difference > 0);
  - the flipped map must fail.
- **Output / code:** `results/g1/`, `stark/oracle/`.
- **Also produces:** the fp16 noise floor used by every later gate.

**E0.5 G2 — can the community units be used?** [gate] — ⏳ can start now
- **Question:** Do Goodfire's neuron communities actually act at the answer positions on the Instruct model?
- **How:**
  - G2-precision: fp16 vs fp32 re-test, ≥ 0.80 must reproduce.
  - Coverage screen: necessity + sufficiency + layer necessity at the first content token of the gold answer.
  - Nulls: shuffled dictionary, random neurons.
  - Positive control: community 180900 on planted title-term copies.
- **Outcomes:**
  - pass → communities become a secondary arm;
  - fail with valid controls → "drop community, keep neurons", which is reportable;
  - control fails or a null passes → void.
- **Code:** `stark/communities/coverage.py` (to build).

**E0.6 G1b — oracle ≡ harness** [gate] — ⏳ after G1
- **Question:** Does the oracle's masked replay equal real physical pruning in the harness?
- **How:**
  - tier 1: a small model in fp64, KL ≤ 1e-10;
  - tier 2: the 8B model, 99th-percentile KL ≤ τ;
  - planted faults F1–F6 must fail, and the anchor must catch F7–F8.
- **Code:** `stark/harness/teacher_forced.py`, `stark/oracle/g1b.py` (to build).

**E0.7 G3b — does damage relay through the question?** [gate]
- **Question:** Is damage read directly at the answer, or relayed through the question rows?
- **How:**
  - mask answer rows / question rows / both;
  - Shapley split into direct vs relayed share;
  - first validate on hand-wired 2-layer CPU circuits.
- **Pass rule:**
  - answer-row claims are allowed only where the direct share's lower bound ≥ 0.5;
  - a relayed share ≥ 0.2 means the analysis must also run on question rows.
- **Code:** `stark/paths/relay.py` (to build).

**E0.8 G4-residual pilot + Step 0** [gate]
- **Question:** How much damage is left after the best rivals, and could any subset of entries recover it?
- **How:**
  - four rivals (EA uniform, LU-KV+EA, KVzip, KVzip+) at 0.75 and 0.875, question hidden;
  - best rival chosen on half A, residual read on half B;
  - Step 0: an answer-aware subset search, which must at least match LU-KV+EA's keep-set (positive control).
- **Output:** the residual table for pool G.
- **Code:** `stark/baselines/rivals.py`, `step0.py` (to build).

**E0.9 G3 pilot — can the Axis-2 test tell the answers apart?** [gate]
- **Question:** On planted cases with known answers, does the test give the right verdict?
- **How:**
  - organisms O1 head-sparse → "heads suffice", O2 cross-head integrator → "neurons beyond heads", O3 diffuse → "diffuse";
  - planted rank-1 / rank-16 / neuron-sparse cases;
  - wrong-context restoration ≤ 0.05;
  - a power pilot gives n_max.
- **Outcomes:**
  - all correct and n reachable → go to Phase 1;
  - any wrong → Axis 2 void;
  - n unreachable → Axis 2 descriptive only.
- **Code:** `stark/paths/arms.py`, `organisms.py` (to build).

**E0.10 Decision meeting** (week 5)
Apply the pre-signed trigger:
- (i) a best-rival residual above the noise floor in ≥ 2 task families with reachable n;
- (ii) Step 0 says the residual is recoverable;
- (iii) a testable neuron arm remains.

All three hold → aim for NeurIPS 2027. Otherwise → TMLR / ICLR 2028 / an ICML 2027 workshop.

**Phase 0 exit criteria.** G0, G1, G1b, G2, G3b, G4-residual and the G3 pilot all have committed
verdicts; the trigger is evaluated; the venue is decided.

**Owner decisions in Phase 0** (Part 5.2 has dates): the pool freeze; week-1 values (noise-floor
definition, G1b tolerance, G2 floor); week-3 values (trigger rules, power rule, Step 0 procedure);
week-4 values (δ, recovery floor, r*, bands).

---

## Phase 1 — The audit itself (weeks 5–10)

**Goal.** Measure Axis 1 and Axis 2 **once** on frozen, never-seen data (pool P).

**Why it matters.** This is the paper's main finding. It must be confirmatory: one look, rules
fixed in advance.

**Inputs.** Every Phase 0 gate has passed; pool P is frozen; the owner has signed strata, the source
of n, the Axis-1 margin and the null criterion.

**E1.1 Freeze pool P**
- **How:** a freeze commit with the owner's signed values.
- **Exit:** pool P is opened exactly once after this.

**E1.2 Rival-repair residual table** (Axis 1, part 1)
- **Question:** After the best rival, how much damage is left, per task?
- **How:** the best rival fixed on pool G, measured once on reserved-seed RULER-4k (pool P).
- **Output:** **Table: residual after the best rival.**

**E1.3 Step 0 on the residual** (Axis 1, part 2)
- **Question:** Is the residual recoverable by some subset of kept entries?
- **How:** the answer-aware subset search; a QA 2×2 separates "needs the question" from "missed".
- **Output:** **Figure: recoverable vs not recoverable.**

**E1.4 Decisive two-sided test (G3)** (Axis 2)
- **Question:** Heads, neurons beyond heads and PLS, or diffuse?
- **How:**
  - restore at matched rank (8–128) the head-output directions, unclustered neurons, PLS/PCA directions, and communities if G2 passed;
  - one primary rank r*;
  - Holm over bands × strata;
  - one look.
- **Output:** **Main figure: recovery vs rank per arm; the verdict.**

**E1.5 Head-level arm and G3-heads**
- **Question:** Which heads carry the damage?
- **How:** unmask or out-patch per KV group and per query head.
- **Output:** a supporting table.

**E1.6 Read paths, and the community map if G2 passed**
- **Question:** Where is evicted content read?
- **How:** restricted to where G3b allows.
- **Output:** analysis section.

**E1.7 C2 causal labels**
- **Question:** A reusable benchmark of entry-level damage.
- **How:** labels from the oracle, certified by G1b.
- **Output:** a released dataset.

**E1.8 Retrieval-vs-readout taxonomy (secondary)**
- **Question:** Is the failure in retrieving the content or in reading it out?
- **How:** threshold-defined head set R, with nulls.
- **Output:** a secondary figure.

**E1.9 Targeted community discovery** (only if needed)
- **Question:** Do we need new units on the Instruct model?
- **How:** pool E; the graph build runs on CPU (this host has 503 GB of RAM).
- **Output:** a dictionary.

**E1.10 Scale the oracle set to ≈ 1,000 contexts**
- **Question:** More power.
- **How:** pool G for design, pool P for reporting.

**Exit criteria.** E1.2–E1.4 are run once on pool P and their verdicts committed.

---

## Phase 2 — Main results (weeks 8–14)

**Goal.** The standard comparison every reviewer expects.

**E2.1 Main table.** The 8 baselines plus the full-cache and random references, on pool P after the
freeze:
- StreamingLLM
- SnapKV
- Expected Attention
- LU-KV+EA
- DuoAttention (released and on-the-fly gates, reported by fraction of entries removed)
- KVzip
- KVzip+
- Behavior-Preserving KV (conditional)

Output: **Table 1 of the paper.**

**E2.2–E2.5** (only if fork B is revived): G6 reader ladder, Behavior-Preserving re-implementation
check, the question-visible matrix.

**Exit criteria.** The main table is committed.

---

## Phase 3 — Breadth and robustness (weeks 14–18)

**Goal.** Show that the finding is not an artefact of one length, one model or one choice.

| ID | Experiment | Output |
|---|---|---|
| E3.1 | Audit at 16k / LongBench; confirmatory only if 16k was declared before pool P opened | robustness table |
| E3.2 | Second model family (Qwen3-8B, or Qwen2.5-7B-Instruct) | replication table |
| E3.3 | Optional: Qwen2.5-14B on two cards | scale check |
| E3.4 | Ablations (`EXPERIMENTAL_PLAN.md` §8.5) | ablation table |
| E3.5 | Efficiency: memory and latency vs SnapKV / full cache on V100 | efficiency table |
| E3.6 | SCBench, multi-query SQuAD, LongBench-v2, IFEval, NeedleBench | appendix tables |
| E3.7 | G7, G8 (writer side, decode state); G7's null must be named first | appendix |
| E3.8 | SubKV, GraphEviction (v1 code ported), KeyDiff | appendix |

**Exit criteria.** E3.1, E3.2, E3.4 and E3.5 are committed.

---

## Phase 4 — Paper (weeks 18–22)

**Goal.** Turn the committed results into a submission.

| ID | Step | Output |
|---|---|---|
| E4.1 | Repeat the novelty searches; read the blocked papers (Afterglow w2RJU9nP89; t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) | updated `NOVELTY_AUDIT.md` |
| E4.2 | Write the draft (Part 4 says what goes where) | draft |
| E4.3 | In-project review against the objections in `NOVELTY_AUDIT.md` §5 | revised draft |
| E4.4 | Release: code, oracle labels (C2), configs, results | public repo |
| E4.5 | Submit under the venue decided at E0.10 | submission |

---

# Part 4 — From experiments to the paper

Each part of the paper comes from a specific experiment. Nothing goes into the paper that is not
in `results/` with a committed verdict.

| Paper section | Content | Comes from |
|---|---|---|
| **1. Introduction** | Eviction fails when the question is hidden; known repairs fix part of it; our two questions | leaderboard cells (E0.2), LU-KV/KVzip facts |
| **2. Related work** | Eviction methods; head-level accounts (LU-KV, Afterglow, DuoAttention); neuron attribution and communities (Goodfire, Arora et al.) | `NOVELTY_AUDIT.md`, `paper/review/S1_LITERATURE_REPORT.md` §7 |
| **3. Setup** | Model, benchmarks, pools and pre-registration, V100 harness validation | E0.1, E0.2, E0.3, `configs/` |
| **4. Method: the oracle** | Segment-aware replay, first-order map, restoration, certification | E0.4 (G1), E0.6 (G1b), E0.7 (G3b) |
| **5. Axis 1 results** | Residual after the best rivals; recoverable vs not | E1.2, E1.3 |
| **6. Axis 2 results** | Heads vs neurons vs PLS, the verdict, planted-case validation | E1.4, E1.5, E0.9 |
| **7. Main comparison** | 8 baselines | E2.1 |
| **8. Robustness** | 16k, second model, ablations, efficiency | E3.1–E3.5 |
| **9. Limitations** | One model family at 4k (unless E3.2 is done), V100 fp16, unread papers, null outcomes | all |
| **Appendix** | Gate verdicts, all controls, sub-task tables, C2 dataset card | every gate result, E1.7, E3.6–E3.8 |

**Figures planned:**
1. Residual after the best rival, per task (E1.2).
2. Recovery vs rank for heads / neurons / PLS (E1.4).
3. Planted-case validation (E0.9).
4. Relay split (E0.7).

**Table 1:** the main comparison (E2.1).

---

# Part 5 — Who does what

## 5.1 Workstreams and task cards (ready to assign)

| Card | Workstream | Phase | Task | Can start | Profile |
|---|---|---|---|---|---|
| **T1** | Harness | 0 | Finish G0: last 3 cells → `g0_check` → planted-fault check → commit verdict | running | ML / infra engineer |
| **T2** | Data | 0 | Finish pools → counts, overlap check, hashes into `data_pools.yaml` → freeze commit for the owner | running | data engineer |
| **T3** | Oracle | 0 | G1 runner on pool G (real-press masks, ≥ 2,000 knockouts per item, CI, top-1% stratum, sign-flip) + fp16 noise floor | after T2 | interpretability engineer |
| **T4** | Oracle | 0 | Teacher-forced harness pass + G1b (tier 1 CPU fp64; tier 2 8B; faults F1–F8) | after T3 | interpretability engineer |
| **T5** | Communities | 0 | G2-precision + coverage screen (Goodfire loader in fp16, nulls, control 180900) | **now** | interpretability engineer |
| **T6** | Paths | 0 | G3b relay split + hand-wired CPU circuits | after oracle | ML researcher |
| **T7** | Rivals | 0 | G4-residual pilot (4 rivals × 2 budgets) + Step 0 search | after T1, T2 | ML engineer |
| **T8** | Axis 2 | 0→1 | Arms (heads, neurons, PLS/PCA, nulls, ceilings) + organisms O1–O3 | after T3, T6 | interpretability researcher |
| **T9** | Statistics | 0→1 | Shared stats module (bootstrap over contexts, Holm, power → n_max, two-look Bonferroni) + a proposals memo for the owner's unset values | **now** | statistician |
| **T10** | Literature | 0→4 | Read the blocked papers; update the novelty audit; ask the LU-KV authors about their curves | **now** | researcher |
| **T11** | Infra | 0 | Deploy key on the server, per-person SSH keys, tidy launch scripts | **now** | infra |
| **T12** | Writing | 1→4 | Paper skeleton from Part 4; fill sections as results are committed | after Phase 0 | writer / researcher |

**Dependency chain:**
- T2 → T3 → T4.
- T3 + T6 → T8 → Phase 1.
- T1 + T2 → T7 → decision meeting.
- T5, T9, T10 and T11 are independent and can start today.

## 5.2 Decisions only the owner makes (with deadlines)

| By when | Decision |
|---|---|
| now | Confirm the two-axis claim and the venue rule; KVzip+ replacing KeyDiff; resolutions R1–R61, errata E1–E5, and the 11 items in spec §10.4 |
| before pool G is read | Pool freeze (seeds and hashes) |
| week 1 | Noise-floor definition, residual endpoint, item-margin form; G1b anchor tolerance; G2 floor, statistic, null criterion |
| before week 3 | Venue-trigger rules; power rule; item margin; Axis-2 item set; best-rival rule; Step 0 procedure; move order |
| before week 4 | δ, recovery floor, r* rule, band rule, primary band |
| before pool P opens | Strata, source of n, Axis-1 margin, decisive-test null criterion |
| ongoing | Disk quota (41 GB in `/workspace/ntl` on the same login); rotate the server password and the HF token that were pasted in chat |

---

# Part 6 — How we work

## 6.1 Rules (non-negotiable)

1. **Pre-registration.** Pass/fail thresholds live only in `configs/gates.yaml`. Changing one is a
   flagged commit (`gates(vX.Y): FLAGGED …`) made **before** the data it judges is seen.
2. **Unset means stop.** A gate with an `unset` value cannot run until the owner sets it.
3. **Pools.** G for gates and design, D for tuning, E for discovery, P report-only. **Nobody reads pool
   P before its freeze commit** (G0's sealed reproduction is the only exception).
4. **Every check must be able to fail.** Each check ships with a planted fault or null, and its result is recorded.
5. **Compute only on the server.** Long jobs run under `nohup`. Monitor through `STATUS.txt`.
6. **Results back to git.** Aggregate results go in `results/`. Per-item files stay on the server with sha256 recorded.
7. **Integrity.** Label how each claim is known. No "first", "novel" or "largest".
8. **No secrets** in git or chat.

## 6.2 Server quick start

| Item | Value |
|---|---|
| Login | `ssh QWERTY-GPU-proxy-2` (Cloudflare tunnel, user `cshsi`, **your own SSH key**; ask the owner to add it) |
| Hardware | shared: 8 × V100 32 GB (other users too), 503 GB RAM, 80 cores |
| Code | `/workspace/cshsi/stark`; activate with `. .venv/bin/activate` (torch 2.6 cu124, transformers 5.2, kvpress 0.5.5 @ 6cf5e324) |
| Always set | `export PIP_CONFIG_FILE=/dev/null HF_HOME=/tmp/cshsi_hf HF_TOKEN=$(cat /workspace/cshsi/.hf/token)` |
| GPU jobs | `stark/env/wait_gpu.sh 30 …` (or `wait_gpus.sh N 30 …`) with `STARK_RESERVE_GB=27`; at most 6 of our jobs at once |
| Status | `cat /workspace/cshsi/stark/STATUS.txt` (refreshed every 10 min) |
| Disk | `/workspace` has a per-user quota (nearly full). Models go in `/tmp/cshsi_hf` |
| Known V100 facts | fp16 = fp32 on 50 items; the SDPA GQA patch is required; ≤ 16k fits, 32k does not |

## 6.3 Workflow for every task

1. Branch off `research/interp-kv-eviction`.
2. Write the code. Every check gets a planted fault.
3. Run on the server through the GPU-wait scripts.
4. Compute the verdict with a script from `gates.yaml`, never by eye.
5. Commit the aggregate results under `results/`, and add a `NOTES.md` entry: what, source, how verified.
6. If you edited plan documents, run `python -I research/review/checks/check_s5_docs.py <repo> 7ceba72`.
7. Open a PR; one teammate reviews.

**Done** means:
- the code is committed;
- it ran on the server;
- the verdict was computed by script;
- the control was recorded;
- the results are committed;
- `NOTES.md` is updated.

---

# Appendix

## A. Glossary

| Term | Meaning |
|---|---|
| KV cache / eviction | stored keys and values per token; deleting entries to save memory |
| Question hidden / visible | whether the eviction method sees the question before compressing |
| Fraction removed (0.75, 0.875) | share of cache entries deleted |
| Rival repair | an existing fix (LU-KV budgets, KVzip+, …) applied before we look for anything new |
| Residual | damage left after the best rival |
| Oracle | exact damage measurement by replaying the question + answer under a mask |
| B1-TF | the harness's teacher-forced pass on the physically pruned cache |
| First-order map | gradient estimate of each entry's damage |
| Restoration | putting chosen units back to undamaged values to see how much damage disappears |
| Organisms O1–O3 | planted cases with known answers that the Axis-2 test must classify correctly |
| PLS / PCA arm | non-neuron directions of the same size, the control for "neurons" |
| Pools E / G / D / P | estimation / gates & design / development / report only |
| Gate | a pre-registered pass/fail check in `configs/gates.yaml` |
| Flagged commit | a commit that changes a gate rule, with reason and source |

## B. Document map

| Need | Document |
|---|---|
| Why, contributions, venue | `MASTER_RESEARCH_PLAN.md`, `RECOMMENDED_DIRECTION.md`, `PUBLICATION_STRATEGY.md` |
| Gate rules | `configs/gates.yaml` |
| Data pools | `configs/data_pools.yaml` |
| Code design (blocks B0–B7) | `ARCHITECTURE.md` |
| Experiment details and compute | `EXPERIMENTAL_PLAN.md` |
| Hypotheses | `RESEARCH_HYPOTHESES.md` |
| Prior work and objections | `NOVELTY_AUDIT.md`, `KV_CACHE_SOTA.md`, `GOODFIRE_ANALYSIS.md` |
| Why each rule exists | `paper/review/S5_CHANGE_SPEC.md` (R1–R61, E1–E5), `paper/review/FINAL_SUMMARY.md` |
| Every edit and result log | `NOTES.md` |
