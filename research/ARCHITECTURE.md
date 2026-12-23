# STARK v2 — Implementation Architecture

Date: 2026-11-20; revised 2026-11-21 (Stage 5, see §2). Block-by-block design of the system
described in `RECOMMENDED_DIRECTION.md` and scheduled in `EXPERIMENTAL_PLAN.md`. Nothing here is
built yet. Interfaces are **proposed** signatures for implementation, not existing code.

Hardware target throughout: 3–4 × V100 32 GB — fp16, PyTorch `sdpa` attention, no FlashAttention,
one 8B model per card.

---

## 1. Overview

```
 OFFLINE  (once per model; audit objects fitted on pool G)
 ------------------------------------------------------------------------------------
   released Goodfire dictionary
              |
              v
   [B4 Communities: G2-precision, G2 coverage screen]
              | certified communities = arm (c), only if G2 passes
              v
   [B5 Read paths: G3b relay split, Rec_h head arm, Axis-2 arms (a)-(d), organisms]
              ^        (FunctionSet: fork-A uses withdrawn; the rest deferred with fork B)
              | restoration, knockout labels
              |
   [B3 Oracle: segments P/C/Q/A; G1b-certified replay] <--------+
                                                                |
 ONLINE  (per request)                                          |
 -------------------------------------------------------------- | ---------------------
                                                                |
   prompt --> prefill --> [press score] --> keep top-k --> prune cache --> decode --> answer
              \__ B1 Harness (KVPress; B1-TF teacher-forced pass) + B2 Baselines __/
                  B2 also: rival-repair runner (G4-residual), Step 0 subset search
                  B6: fork A withdrawn; fork B optional, deferred (not in Phase 0)
                                                                | keep-sets, outputs
 EVALUATION                                                     |
 -------------------------------------------------------------- v ---------------------
   [B7 Analysis: metrics, residual table, two-sided decision at r*, gates per gates.yaml version 2.4.1]
```

```mermaid
flowchart TB
    subgraph OFF["OFFLINE — once per model (audit objects fitted on pool G)"]
        GF[("Goodfire released<br/>dictionary")]
        B4["B4 Communities<br/>G2-precision · G2 coverage screen"]
        B3["B3 Oracle<br/>segments P/C/Q/A · replay under the mask<br/>certified by G1b"]
        B5["B5 Read paths<br/>G3b relay split · Rec_h head arm<br/>Axis-2 arms (a)–(d) · organisms O1–O3"]
        FS[("FunctionSet<br/>fork-A uses withdrawn<br/>rest deferred with fork B")]
        GF --> B4
        B4 -- "certified communities<br/>(arm (c), only if G2 passes)" --> B5
        B3 -- "restoration · knockout labels" --> B5
        B5 -.-> FS
    end

    subgraph ON["ONLINE — per request (KVPress)"]
        P0["prompt"] --> P1["prefill, fp16, sdpa"]
        P1 --> B6["press score<br/>B2 baselines · B6 fork B (optional, deferred)<br/>fork A withdrawn"]
        B6 --> P2["keep top-k per KV group"]
        P2 --> P3["prune cache"]
        P3 --> P4["decode"]
        P4 --> P5["answer"]
    end

    subgraph EV["EVALUATION"]
        B1["B1 Harness<br/>runs · budgets · logging<br/>B1-TF teacher-forced pass"]
        B2["B2 Baselines<br/>8 presses · rival-repair runner<br/>Step 0 subset search"]
        B7["B7 Analysis<br/>residual table · two-sided decision at r*<br/>gates per gates.yaml version 2.4.1"]
    end

    FS -. "fork B only, if run" .-> B6
    B2 -. "same interface" .-> B6
    B1 --> ON
    B1 -- "B1-TF labels" --> B2
    P5 --> B7
    P2 -- "keep-sets" --> B3
    B2 --> B7
    B3 --> B7
    B5 --> B7
```

| Block | Purpose | Main output |
|---|---|---|
| **B0** Environment | Pinned environment; V100 smoke test with the SDPA GQA fix and its assertions | `smoke_report.json` (measured unit costs) |
| **B1** Harness | Run any press on any benchmark under a stated regime and budget; log everything; teacher-forced pass B1-TF for keep-set labels | `results/<run_id>/` |
| **B2** Baselines | The 8 baselines as presses with one interface; rival-repair runner (G4-residual); Step 0 subset keep-set search | press classes, residual table |
| **B3** Oracle | Causal ground truth: damage from removing cache entries; segment-aware replay certified equal to B1-TF by G1b | knockout labels, first-order maps, set-test results |
| **B4** Communities | Functional units: released dictionary, G2-precision, G2 coverage screen; targeted discovery only if run | `dictionary.json`, `certification.parquet`, coverage table |
| **B5** Read paths | Where the residual damage is mediated: G3b relay split, head arm Rec_h, Axis-2 arms and organisms | relay and recovery tables |
| **B6** Scores | Fork A withdrawn (2026-11-21); fork B optional, deferred; not in Phase 0 | press classes (fork B, if run) |
| **B7** Analysis | Statistics, gates (`configs/gates.yaml` version 2.4.1), the two-sided decision, tables, figures | `gates.json`, paper tables |

---

## 2. What changes from v1

| | v1 (current repo) | v2 (this design) |
|---|---|---|
| Unit of eviction | one global set of token positions | entries per (position, layer, KV group) |
| Signal | one middle layer, head-averaged, full N×N attention | per layer and head, never materialises N×N |
| Eviction | none; kept tokens re-joined as text | physical pruning of the cache, then decoding |
| Metric | answer string present in kept text | benchmark-native scores from generated answers |
| Interpretability | none | restoration of eviction damage over head-output directions, MLP neurons and same-space PLS / PCA directions; communities only if the G2 coverage screen passes (a community-level claim needs more: B4) |
| Baselines | simplified re-implementations | KVPress implementations, validated against published cells |
| Logging | summary table, logs lost | per-sample outputs, config, seed, commits for every run |
| v1 code | — | kept unchanged; source of the SubKV and GraphEviction ports (appendix only, run once in the new harness) |

**Stage 5 (2026-11-21).** Revised to `paper/review/S5_CHANGE_SPEC.md` ("the spec", including its lead resolutions R1–R17 in §10, R18–R38 in §10.1, R39–R50 in §10.2 and R51–R61 in §10.3), whose §1 thesis is *a two-axis audit of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct* (owner sign-off pending): fork A withdrawn and fork B optional, deferred (B6); a segment-aware oracle certified against B1-TF by G1b (B1, B3); 8 baselines, the rival-repair runner and Step 0 (B2); the G2 coverage screen (B4); G3b, Rec_h and the two-sided Axis-2 test (B5); gates per `configs/gates.yaml` version 2.4.1 and data pools per `configs/data_pools.yaml` version 1.4.1 (§6, §7). The reviews behind these changes (S1–S4 in `review/`, including the Stage 2 referees and the Stage 4 council and its judge) are each an in-project AI reading, not peer review.

---

## 3. Repository layout

```
STARK/
├── research/                 plans and analyses (this file)
├── stark/                    NEW package
│   ├── env/                  B0  environment checks, smoke test (SDPA GQA fix, assertions)
│   ├── harness/              B1  runner, regimes, budgets, datasets, logging
│   │   └── teacher_forced.py B1  B1-TF pass and its anchor (to build)
│   ├── baselines/            B2  presses not in KVPress (Behavior-Preserving KV) + the SubKV and GraphEviction ports
│   │   ├── rivals.py         B2  rival-repair pilot and residual table, Afterglow wrapper (to build)
│   │   └── step0.py          B2  Step 0 answer-aware subset keep-set search (to build)
│   ├── oracle/               B3  segment-aware replay (P/C/Q/A), knockouts, set tests
│   │   └── g1b.py            B3  G1b oracle ≡ harness, planted faults F1–F8 (to build)
│   ├── communities/          B4  dictionary I/O, re-tests, targeted discovery
│   │   └── coverage.py       B4  G2 coverage screen, positive control 180900, nulls (to build)
│   ├── paths/                B5  attribution, context dependence, restoration; FunctionSet (deferred)
│   │   ├── relay.py          B5  G3b relay split (to build)
│   │   ├── heads.py          B5  head arm Rec_h: unmask, out-patch (to build)
│   │   ├── arms.py           B5  Axis-2 arms incl. the PLS / PCA arm, nulls, ceilings (to build)
│   │   └── organisms.py      B5  organisms O1–O3 and planted cases (to build)
│   ├── scores/               B6  fork B (optional, deferred), reader ladder; fork A withdrawn
│   └── analysis/             B7  statistics, gates, tables, figures
├── configs/                  YAML run configurations (one file per experiment)
│   ├── gates.yaml            gates, version 2.4 (draft; owner sign-off pending; unset values flagged)
│   └── data_pools.yaml       pools E / G / D / P, version 1.4 (draft; hashes null until the freeze commit)
├── tests/                    unit tests (existing + new)
├── artifacts/                git-ignored: dictionaries, FunctionSets, oracle labels
├── results/                  tracked: config, metrics, compressed per-sample outputs
│   └── sealed/g0/            sealed G0 per-item outputs (pool P); B7's loaders skip results/sealed/
├── engine/ eviction/ memory/ subkv/ benchmarks/    v1, unchanged
└── data/                     LongBench v1 (existing)
```

Third-party code is installed at pinned versions, not copied: **KVPress** (NVIDIA, Apache-2.0)
and **neuron-communities** (Goodfire, MIT). Record both commit hashes in every run.

**Results must not live only on the GPU server.** The v1 logs were lost that way. `results/` is
tracked (small JSON and compressed JSONL per run); anything larger goes to a backed-up location
named in the run's config.

---

## 4. Blocks

### B0 — Environment and smoke test

```mermaid
flowchart LR
    A["nvidia-smi<br/>cards free?"] --> B["load model<br/>fp16, sdpa<br/>use_gqa_in_sdpa patched to False"]
    B --> C["prefill 4k / 8k / 16k / 32k<br/>efficient-only backend · SDPA spy<br/>peak memory and its slope"]
    B --> D["s / sample<br/>RULER-4k, LongBench"]
    B --> E["fp16 vs fp32<br/>50 samples, 2 cards"]
    B --> F["Goodfire replay +<br/>attribution backward (fp16 loader)<br/>fits in 32 GB? underflow?"]
    B --> G["knockouts / s<br/>at 8k"]
    B --> H["finite activations<br/>G1b anchors"]
    C & D & E & F & G & H --> R[("smoke_report.json")]
```

- **SDPA GQA fix (spec §6).** With PyTorch 2.5–2.13 on sm_70, the memory-efficient SDPA kernel
  rejects unequal query and KV head counts, so a maskless GQA prefill silently falls back to the
  math kernel (S3 §1: read from source code, not measured; the lead re-checked PyTorch 2.8.0 and
  transformers 5.9.0; the rest of the 2.5–2.13 range is agent-reported; sm_70 support in ≥ 2.14
  wheels unverified). Fix: load in fp16 and patch
  `transformers.integrations.sdpa_attention.use_gqa_in_sdpa` to return `False`, so HF expands K/V
  with `repeat_kv`.
- **Smoke assertions** (each must fail if the problem is present): the prefill runs inside an
  efficient-only SDPA backend context; peak(8k) − peak(4k) < 2 GB; an SDPA spy records
  `enable_gqa` and the chosen backend on every layer; finite activations with max |activation|
  < 32,752; fp16 gradient underflow < 1% vs fp32 with top-5 agreement at a rate that is unset
  (set by the owner in a flagged commit before the smoke test) (spec §10.2 R50); prefill
  ≤ 18 / 22 / 27 GB at 4k / 16k / 32k (pre-declared bounds; a breach fails the smoke test); the
  G1b anchors, within a tolerance that is unset (set by the owner in a flagged commit before the
  smoke test) (B1; spec §10.2 R45). Measurements replace only the planning estimates in the
  compute plan, never these bounds (spec §10.1 R32).
- **Goodfire loader:** fp16 instead of bf16; cap or remove its full-sequence crosscheck; lower the
  49k-token sub-batch. S3 estimates that the attribution backward fits in 32 GB only after these
  changes.
- **Census (graph build):** CPU-only on a ≥ 128 GB Linux host (owner decision, to be confirmed;
  spec §6, §8); 0 V100-h.
- **Inputs:** model id, card ids.
- **Output:** `smoke_report.json` — replaces every estimate in `EXPERIMENTAL_PLAN.md` §9; decides
  the second model (fp16 safety) and the maximum context length.
- **Interface:** `python -m stark.env.smoke --model <id> --gpus 0,1`
- **Feeds:** G0 tolerance (capped at 2.0 points); the G1b anchors; all compute planning.

### B1 — Harness

```mermaid
flowchart LR
    CFG[("configs/*.yaml")] --> RUN["runner"]
    DS["datasets by pool (configs/data_pools.yaml)<br/>G: fresh-seed RULER 4k / 8k / 16k · LooGLE<br/>D: fresh-seed RULER, separate split<br/>P: leaderboard RULER-4k · reserved-seed RULER-4k / 16k<br/>LongBench · SCBench<br/>reported runs of multi-query SQuAD · IFEval"] --> RUN
    PR["press<br/>B2 or B6"] --> RUN
    RUN --> REG{"regime"}
    REG -- "question hidden<br/>(default)" --> QH["compress context,<br/>then append question"]
    REG -- "question visible" --> QV["compress context<br/>+ question"]
    QH & QV --> BUD{"budget mode"}
    BUD -- "uniform physical" --> U["equal entries per KV group<br/>(dense tensor)"]
    BUD -- "masked non-uniform" --> G["non-uniform via<br/>KVPress attention patch"]
    U & G --> GEN["generate, greedy"]
    U & G --> TF["B1-TF: teacher-force A after Q<br/>on the same pruned cache"]
    GEN --> SC["benchmark scorer"]
    SC --> LOG[("results/run_id/<br/>config · env · samples · metrics<br/>G0 per-item outputs: results/sealed/g0/")]
    TF --> LOG
```

**Proposed interface**

```python
@dataclass
class RunConfig:
    model: str                      # "meta-llama/Llama-3.1-8B-Instruct"
    dtype: str = "float16"          # V100: no native bf16
    attn_impl: str = "sdpa"         # V100: no FlashAttention-2
    benchmark: str                  # "ruler", "longbench", ...
    pool: str                       # "G" | "D" | "P" (configs/data_pools.yaml)
    context_len: int                # 4096, 16384, ...
    n_samples: int | None           # None = full; 1300 for RULER sweeps
    press: str                      # registry name
    press_kwargs: dict
    compression_ratio: float        # fraction REMOVED
    question_visible: bool = False
    budget_mode: str = "uniform_physical"   # or "masked_nonuniform" (gates.yaml key)
    protected: dict = field(default_factory=lambda: {"sink": 4, "recent": 0})  # counted in budget
    seed: int = 0

def run(cfg: RunConfig) -> Path:   # returns results/<run_id>/

def run_tf(cfg: RunConfig, answers: dict[str, list[int]]) -> Path:   # B1-TF
    # same press, compression, template and position ids as run(); feeds Q, then teacher-forces
    # A (the full-cache greedy answer) on the physically pruned cache; writes per-row
    # answer-token logits (KL and ΔNLL computed in fp32)
```

Every run writes: resolved config, git commit, KVPress and neuron-communities commits, GPU name,
driver and CUDA versions, dtype, seed, data pool and its content hash (`configs/data_pools.yaml`),
per-sample prompt hash / output / score, aggregate metrics, peak memory, wall time.

- **B1-TF (spec §2.1).** The harness's own physically pruned, teacher-forced pass. Method
  keep-set labels (C2 sufficiency, G4-residual, Rec baselines) come from B1-TF, not from the
  replay (B3).
- **Anchor (spec §2.2, G1b).** B1-TF fed B1's own greedy tokens reproduces B1's generation-time
  logits row by row. The anchor must FAIL the common-mode faults F7 (a helper shared by B3 and
  B1-TF puts the answer prefix into the compressed segment) and F8 (scored rows shifted by one).
  The tolerance within which the anchor counts as reproducing (for example a per-row KL bound
  plus argmax agreement) is unset (set by the owner in a flagged commit before the smoke test),
  so that "reproduces" and "F7, F8 fail" are judged on a pre-declared criterion (spec §10.2 R45;
  gates.yaml `G1b_oracle_equals_harness.anchor.tolerance`).
- **G0 (spec §3.2; gates.yaml `G0_harness`).** Nine leaderboard cells, each within ±1.0 point, or
  within the fp16-vs-fp32 difference plus 1.0 if that is larger, capped at 2.0 points; and the
  LU-KV + EA sub-task floors niah_single_3 / niah_multikey_3 ≥ 95 at 0.75 and ≥ 87 at 0.875.
  Planted fault (must fail): one cell run with the question left visible must be flagged out of
  tolerance (S2 M22). On fail: fix the harness; nothing else proceeds.
- **Pools (spec §2.6; `configs/data_pools.yaml`).** The runner refuses a pool whose content hash
  is null, and refuses pool P before its freeze commit except for G0 under its carve-out. The
  pool-overlap check (no item in two pools, by normalised-text hash) must fail on a planted
  duplicate (lead addition, data_pools.yaml `checks`). The reported runs of multi-query SQuAD
  (KVzip protocol) and IFEval belong to pool P (spec §10.1 R30; data_pools.yaml version 1.4.1
  `P_report.contents`). Pool P also holds reserved-seed RULER-4k, from which the confirmatory 4k
  residual cells come; G0 does not run these items, and this is disclosed (spec §10.3 R59;
  data_pools.yaml version 1.4.1 `P_report.contents`). Pool G holds fresh-seed RULER at 4k, 8k and
  16k (8k for the oracle's 8k subset; 16k used only if the pre-declared move goes to 16k) and
  LooGLE, and no LongBench; LongBench is in pool P, for reporting only (spec §10.2 R46;
  data_pools.yaml version 1.4.1 `G_gates_and_design.contents`). Half B of pool G contains two
  reserved slices, `B_reserve_1` and `B_reserve_2`, held back for the deciding readings after a
  first and a second repair of a failed control (at most two repairs per control, a lead
  proposal; B7) (spec §10.2 R49, §10.3 R54; data_pools.yaml
  version 1.4.1 `G_gates_and_design.halves.B_reserve_1`, `B_reserve_2`; the re-run rule is in B7).
- **Reuse:** KVPress `KVPressTextGenerationPipeline` and its `evaluation/` scorers; `data/*.jsonl`.
- **Feeds:** G0 (nine leaderboard cells, run on pool P under the G0 carve-out with per-item
  outputs sealed under `results/sealed/g0/`, §6); G1b (B1-TF and its anchor); G4-residual (B1-TF
  labels); all end-task results.

### B2 — Baselines, rival-repair runner and Step 0

```mermaid
flowchart LR
    subgraph KVP["from KVPress (commit pinned)"]
        K1["StreamingLLM · SnapKV · Expected Attention"]
        K2["LU-KV + Expected Attention<br/>DuoAttention: released gates · on-the-fly gates"]
        K3["KVzip · KVzip+"]
        K4["references: full cache · random"]
    end
    subgraph NEW["re-implemented here"]
        N1["Behavior-Preserving KV<br/>(conditional; no official code)"]
    end
    subgraph APX["appendix only"]
        A1["SubKV · GraphEviction (v1 ports;<br/>GraphEviction: fix weight-as-distance) · KeyDiff"]
    end
    KVP & NEW & APX --> IF["common press interface<br/>score(module, hidden, keys, values, attn, kw)<br/>→ scores [batch, kv_groups, seq]"]
    AG["Afterglow wrapper<br/>query-aware regime only"] -.-> IF
    IF --> RR["rival-repair pilot (pool G)<br/>best rival per sub-task × budget"]
    RR --> S0["Step 0: answer-aware<br/>subset keep-set search"]
    RR --> RT[("residual table<br/>pool P, Phase 1")]
    NEW --> VAL["validate against<br/>the original paper's cells"]
```

**Baselines (spec §4, cut to 8).** References (not counted): full cache; random.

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

DuoAttention anchor cells (RULER-4k leaderboard, at the leaderboard's own nominal ratios, not
converted to the fraction of entries removed): on-the-fly gates 0.75, mean 93.71 (also in
`paper/review/S1_citation_check.md`); released gates 0.75, mean 73.20, and 0.88, mean 26.50 (also
checked by the council judge, S4 App. D). All three are lead-recomputed (2026-11-21, Space commit
e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py). Different configurations; both
labelled (spec §7, §10 R1, §10.1 R36).
Rival-repair wrapper, not a standalone baseline: Afterglow, query-aware regime only, configured as
KVPress's registry entry `critical_adakv_snapkv_afterglow` (the leaderboard snapshot has no
Afterglow cell; S4 App. D).
**Owner decision (flagged):** KVzip+ replaces KeyDiff in the 8 on the council's recommendation
(KVzip+ cwe 93.94 vs KVzip 84.34 at 0.875; lead-recomputed (2026-11-21, Space commit
e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py), both cwe values as printed in
`paper/review/checks/recompute_leaderboard_cells.out.txt`; also checked by the council judge, an
in-project AI reading; cross-run); KeyDiff moves to the appendix.
Appendix only: SubKV and GraphEviction (v1 project code, ported and run once in the new harness),
KeyDiff. Dropped from main tables: EchoPress, KVgrad, KVzap, Compactor, CriticalKV, DropKV,
PyramidKV, Ada-KV, HeadKV, CAKE, LaProx, TOVA, Knorm, ChunkKV, R-KV, BeaconKV, ThinKV, CommunityKV,
CAOTE, DefensiveKV, GVote, LookaheadKV / LAQ, AgentKV, TRIM-KV, and Expected Attention with offline
statistics (a fork-A proxy control, withdrawn with fork A). "Random with the prompt kept" is a
variant of the random reference. `ObservedAttentionPress` and `KVComposePress` are not used
(memory, S3).
C2's score set (the causal-fidelity benchmark of eviction scores) is the scoring rules of these 8
plus the appendix entries (SubKV, GraphEviction, KeyDiff); it replaces "≥ 12 published scores"
(lead decision; the owner may widen it).

**Rival-repair runner (spec §2.3b; gates.yaml `G4_residual`).**
- **Pilot** (Phase 0, pool G, question hidden, 0.75 and 0.875 removed, per-item outputs, B1-TF
  labels; est. 3–8 V100-h): arms EA with uniform budgets as LU-KV's inner scorer (ε 0.02, sink 4,
  window 1), LU-KV + EA, KVzip, KVzip+. The leaderboard AdaKV-EA row is an anchor only (different
  scorer settings and allocation).
- **Residual table** (Phase 1, ≈ 25–35 cells, est. 8–15 V100-h): the best rival per sub-task
  (b*) is selected on half A of pool G; the trigger residual and any "rivals suffice" interval at
  the decision meeting are read on half B of pool G, outside the reserved slices; the
  confirmatory residual is this table, measured once on pool P (spec §10.3 R56; gates.yaml
  `G4_residual.best_rival_halves`). Its 4k cells come from pool P's reserved-seed RULER-4k items,
  which G0 did not run, and this is disclosed (spec §10.3 R59; data_pools.yaml version 1.4.1
  `P_report.contents`). The best rival's selection rule (endpoint: teacher-forced answer-token
  ΔNLL or task score; tie rule) is unset (set by the owner
  in a flagged commit before the G4-residual pilot runs, week 3) (spec §10.1 R23; gates.yaml
  `G4_residual.best_rival_selection_rule`). The public leaderboard aggregates on the RULER-4k
  cells are already known to the authors; this is stated wherever P results on those cells are
  reported (spec §2.6; data_pools.yaml `P_report.note`). Afterglow runs only in the query-aware
  regime. A 2×2 on the QA cells: question used for scoring (yes / no) × question K/V computed
  before or after compression.
- **Axis-1 branches (spec §1).** (a) not recovered by the Step 0 search at that budget;
  (b) recoverable only by a selection that knows the question; (c) recoverable and missed for
  other reasons. Branch (b) "needs the question" vs (c) "missed for other reasons" is read from
  the QA 2×2's contrasts with a margin that is unset (set by the owner in a flagged commit before
  pool P opens) (gates.yaml `G4_residual.axis1_b_vs_c_margin`; spec §2.3b, §10 R11). The (b)/(c)
  split is for QA cells only; non-QA cells report "recovered by the search" vs "not recovered by
  the search" (spec §10.1 R33; gates.yaml `G4_residual.step0.split_b_vs_c`).
- **Pre-declared move and "rivals suffice" (spec §2.3b, §10.1 R18, R20, §10.2 R42–R44, R46,
  §10.3 R51, R56; gates.yaml `G4_residual.pre_declared_move`, `move_order`,
  `rivals_suffice_rule`, `best_rival_halves`).** If no 4k residual exceeds the measured fp16
  floor, the move is taken (0.9375 removal, or 16k fresh-seed
  RULER / LooGLE on pool G; LongBench is pool-P reporting only, spec §10.2 R46); at 4k alone,
  "no residual above the floor" triggers the move, not a verdict. The residual's endpoint and
  unit (per-sub-task task-score points or per-item answer-token ΔNLL), the floor's definition
  and measurement procedure, and the form of the per-item margin relative to the floor are
  trigger rules, unset (set by the owner in a flagged commit before the floor is measured,
  week 2), i.e. in the week-1 gates commit (B7; spec §10.2 R44, §10.3 R51, which supersedes R44's
  event for these; gates.yaml `G4_residual.venue_trigger.residual_endpoint_and_floor`). Whether a
  residual seen only after the move counts for trigger item (i) is a trigger rule, unset (set by
  the owner in a flagged commit before the G4-residual pilot runs, week 3) (B7; spec §10.2 R42;
  `G4_residual.venue_trigger.post_move_residual_counts`). The move's order is unset (set by the
  owner in a flagged commit before the G4-residual pilot runs, week 3, with the trigger rules of
  B7); lead proposal: 0.9375 removal (no new data; public cells KVzip 74.37 and KVzip+ 74.16,
  cross-run, lead-recomputed (2026-11-21, Space commit e81fc403a5;
  paper/review/checks/recompute_leaderboard_cells.py)), then the 16k branch on pool G's 16k items only
  if still empty. "Rivals suffice" is declared only after the move, and only if at least one task
  family has reachable n: in every such family the 95% CI upper bound of the best-rival residual,
  read on half B of pool G outside the reserved slices (b* is selected on half A; spec §10.3
  R56), is ≤ the floor plus the trigger margin (B7), at 4k and after the move. Families without
  reachable n are reported as inconclusive; if no family has reachable n, the verdict is
  "inconclusive", never "rivals suffice" (spec §10.2 R43, amending §10.1 R18).
- The value-length arm and the secondary taxonomy: spec §2.3b. The primary definition of the
  taxonomy's retrieval-head set R is unset (set by the owner in a flagged commit before the
  Phase 1 residual table runs) (spec §10.1 R34).

**Step 0 (spec §2.3b; gates.yaml `G4_residual.step0`).** Before Axis 2, an answer-aware subset
keep-set search at the same budget splits damage into "recovered by the search" (recoverable) and
"not recovered by the search" (a lower bound; possibly budget-limited).
Search procedure: unset (set by the owner in a flagged commit before Phase 0 week 3).
The share of an item's damage the search must recover for the item to count as "recovered by the
search": unset (set by the owner in a flagged commit before Phase 0 week 3, with the search
procedure) (spec §10.1 R24; gates.yaml `G4_residual.step0.recoverable_share`).
Positive control (must pass): on the same pool-G items, the search recovers at least as much as
LU-KV + EA's keep-set at the same budget; a search that loses to a fixed published keep-set is
broken. On fail (gates.yaml version 2.4.1 `G4_residual.on_fail.step0_positive_control`, added in
v2.1): the search is broken; fix it before Axis 2. The repair is a new flagged commit that
records the failed run; the deciding reading is then taken on pool-G items not used in any
earlier run of this control (the reserved slices `B_reserve_1`, `B_reserve_2` of half B); at most
two repairs (lead proposal); when the slices are used up, the last failure stands (spec §10.2
R49, §10.3 R54; gates.yaml `global_rules.rerun_rule`). So that this control can fail, the
search may not be seeded with, or select among, the LU-KV + EA keep-set; this restriction is fixed in the same flagged commit as the
search procedure, before Phase 0 week 3 (Stage 5 review addition, an in-project AI reading;
flagged to the lead; not in the spec or gates.yaml).

**Engineering limits** (verified by the council judge on KVPress main, not on the pinned commit):
- `LUKVPress` keys curves by press type, so `LUKVPress(AfterglowPress(...))` raises `KeyError`.
- `AfterglowPress` asserts 0 < γ < 1 and fails on negative scores (KeyDiff scores are negative).
- DuoAttention and LU-KV key on different model-id strings.

**Comparability rules (council; spec §2.3b):**
- Compare all arms at the same retained fraction (LU-KV's row for 0.875 actually removes 0.880).
- Report DuoAttention by the fraction of **entries** removed, not of heads, with its nominal head
  fraction stated alongside (spec §10 R1; gates.yaml `G4_residual.comparability`).
- Pin the kvpress commit and patch the model-id keys so one model load serves LU-KV and
  DuoAttention.
- Holm across the hypothesis hierarchy.
- Planted faults for the Afterglow wrapper: (i) at γ = 1e-3 the keep-sets must be near-identical
  to the unwrapped press within an overlap tolerance (γ = 0 cannot run; spec §10 R5); (ii) no-op
  fault: at the configured γ, the keep-sets must differ from the unwrapped press beyond the overlap
  tolerance on at least one needle sub-task, or the wrapper is treated as broken (spec §10.1 R26;
  gates.yaml `G4_residual.afterglow_wrapper.noop_fault`). The tolerances are unset (set by the
  owner in a flagged commit before the Afterglow wrapper runs, Phase 1).

**Proposed interface**

```python
def rival_pilot(arms: list[str], budgets: list[float], items) -> pd.DataFrame
    # pool G, question hidden; per item × arm × budget: task score (B1), answer-token ΔNLL (B1-TF)
def step0_search(item, budget: float) -> BoolTensor
    # answer-aware subset keep-set at the same budget; search procedure: see Step 0 above
```

- **Interface:** KVPress `ScorerPress.score(module, hidden_states, keys, values, attentions,
  kwargs) -> Tensor[batch, kv_heads, seq]` for scoring methods; `BasePress` for methods that also
  change selection (Behavior-Preserving's mask refinement, SubKV's atomic communities).
- **V100:** all KVPress presses run under `sdpa` with the B0 GQA fix. Use KVPress's KVzip, not the
  official repo (needs FlashAttention).
- **Validation:** if fork B runs, the Behavior-Preserving re-implementation must reproduce ≥ 4
  cells of the original table within ±1.0, including its full-cache anchor, or fork B's end-task
  claim is dropped (S2 M32; gates.yaml `success_criteria.fork_B`). For the question-visible
  appendix table (fork B not run), the pre-edit `EXPERIMENTAL_PLAN.md` §5 rule applies: at least
  two cells of the original table within 2 points; a failure is reported, not hidden (spec §10.1
  R28; gates.yaml `success_criteria.behavior_preserving_appendix_check`).
- **Feeds:** G0, G4-residual; C1 (Axis 1) and the rival-repair table; every comparison table.

### B3 — Oracle

```mermaid
flowchart TB
    CTX["item: segments P · C · Q · A"] --> PF["prefill once at the harness's position ids<br/>keep full-prefill K, V of P and C"]
    PF --> RP["segment-aware replay: Q and A as one causal block,<br/>recomputed under the mask from the lowest<br/>layer with a removed entry (asserted)"]
    M[("keep-mask M on C<br/>[positions × layers × KV groups]")] --> RP
    RP --> KL["per-row KL(full ‖ masked) over targets T = A, fp32<br/>D_T(M) = mean over rows"]
    KL --> EX["exact knockouts<br/>single entries · positions · random sets"]
    PF --> FO["first-order map<br/>∂NLL/∂β_e at β = 1<br/>(one backward pass)"]
    EX --> CMP["G1: first-order vs exact"]
    FO --> CMP
    KL --> ST["set tests<br/>sufficient: D(S) ≤ 0.2<br/>necessary: D(S̄) ≥ 0.7<br/>context-necessary: D(∅) ≥ 0.7"]
    TF[("B1-TF labels (B1)")] --> G1B["G1b: replay ≡ harness<br/>planted faults must fail"]
    KL --> G1B
    EX & FO & ST --> OUT[("artifacts/oracle/model/<br/>labels · maps · set tests")]
```

**Segments (spec §2.1).** Per regime, the token sequence is split into:
- **P** — BOS and sink tokens; never masked.
- **C** — maskable context; K/V from one full prefill at the harness's position ids. In the
  question-visible regime C also contains the question.
- **Q** — everything the harness feeds after compression and before generation (question in the
  hidden regime, chat-template suffix, answer prefix). Never masked, recomputed under the mask,
  never scored.
- **A** — the full-cache greedy answer, teacher-forced and recomputed under the mask. Targets
  T = A.

Q and A are replayed as one causal block at every layer with the harness's position ids. The
replay starts at the lowest layer that has a removed entry (or from the embeddings if layer 0 is
masked); this asserted invariant replaces the old `split_layer` argument.

**What B3 may label.** Method keep-set labels (C2 sufficiency, G4-residual, Rec baselines) come
from B1-TF (B1). B3 is used for counterfactual masks at scale (single entries, positions, random
sets, first-order maps, restoration), where G1b certifies it. B3 may label only presses that keep
a subset of full-prefill entries at their original positions, prefill in one pass, and never
compress during decoding.

**G1 — replay and first-order map (spec §3.2; gates.yaml `G1_oracle`).** Mask-aware replay vs
naive recomputation: absolute KL difference ≤ 1e-3 (`replay_kl_abs_diff_max`); first-order map
vs sampled exact knockouts: Spearman ≥ 0.7; within the top 1% of entries by exact damage,
precision@k and Spearman are reported, and the first-order map must beat attention × ‖W_O v‖
there by a margin that is unset (set by the owner in a flagged commit before G1 runs). KL in
fp32. Planted fault (must fail): a sign-flipped first-order map. On fail: use sampled exact
knockouts only.

**G1b — oracle ≡ harness (spec §2.2; gates.yaml `G1b_oracle_equals_harness`).**
- Tier 1: a small Llama-architecture model (≥ 10 layers, GQA) in fp64 through the real KVPress
  path; clean build max per-row KL(B3 ‖ B1-TF) ≤ 1e-10.
- Tier 2: Llama-3.1-8B-Instruct fp16 both sides, KL in fp32; τ = max(1e-3, 10 × q99.9 of the
  per-row KL between two B1-TF computations of the same thing); ≥ 200 context-necessary items,
  both regimes, both budget modes, keep-sets {sinks-only, EA@0.75, EA@0.875, LU-KV+EA@0.875,
  KVzip@0.875, one uniform-physical press}; pass = 99th-percentile answer-token KL ≤ τ.
- Planted faults that must FAIL (every item in tier 1; ≥ 90% of needle-lost items in tier 2):
  F1 question/template/answer-prefix rows read full-prefill K/V; F2 single-row replays with
  earlier tail rows frozen; F3 tail starts at layer 1; F4 split_layer = 8 on a keep-set evicting
  only in layers 0–7; F5 position ids re-indexed in one pipeline only; F6 mask applied to the
  wrong query heads (h % 8 instead of h // 4). The anchor and its faults F7, F8: B1.
- Power: the smallest F1 KL on needle-lost items must exceed τ by ≥ 10×, otherwise tier 2 is
  redone in fp32. Strata are chosen with the harness, never with the replay under test.
  Est. 5–10 V100-h. On fail, B3 may not label anything; a repair is a new flagged commit that
  records the failed run, and the deciding G1b reading is then taken on pool-G items not used in
  any earlier G1b run (`B_reserve_1`, then `B_reserve_2`); at most two repairs (lead proposal);
  when the slices are used up, the last failure stands (spec §10.2 R49, §10.3 R54; gates.yaml
  `global_rules.rerun_rule`).

**Proposed interface**

```python
@dataclass
class Segments:                     # per regime (spec §2.1)
    P: slice                        # BOS and sink tokens; never masked
    C: slice                        # maskable context (+ the question when visible); full-prefill K/V
    Q: slice                        # fed after compression, before generation; recomputed, never scored
    A: slice                        # full-cache greedy answer; teacher-forced, recomputed; T = A
    position_ids: Tensor            # the harness's position ids (B1)

class CacheReplay:
    def __init__(self, model, input_ids, seg: Segments): ...
        # replay start = lowest layer with a removed entry (embeddings if layer 0 is masked);
        # asserted on every call
    def kl(self, keep: BoolTensor) -> Tensor                # keep: [|C|, L, G]; per-row KL over A, fp32
    def knockout(self, entries: list[tuple[int, int, int]]) -> Tensor   # one KL per entry
    def first_order_map(self) -> Tensor                      # [|C|, L, G]
    def restore(self, keep: BoolTensor, units, rows) -> Tensor
        # per-row ΔNLL under `keep` with these units reset to full-cache values at `rows` (for B5)

def set_tests(replay: CacheReplay, keep: BoolTensor) -> dict[str, float | bool]
def may_label(press) -> bool    # keeps a subset of full-prefill entries at original positions,
                                # prefills in one pass, never compresses during decoding
```

- **Reuse:** Goodfire `tail.py` (`CachedTail.precompute`, `step_logits`, `context_valid`),
  extended from one mask for all layers to a mask per (layer, KV group), and from a single-row
  tail to the Q + A block replayed under the mask (a single-row tail with earlier rows frozen is
  planted fault F2).
- **V100:** contexts ≤ 8k in Phase 0; a 16k oracle subset is built only if the pre-declared move
  to 16k is taken, with its cost re-estimated after the smoke test (spec §6, §10 R10). The
  oracle's 8k subset uses pool G's fresh-seed RULER at 8k, and a 16k subset, if built, pool G's
  16k items (spec §10.2 R46; data_pools.yaml version 1.4.1 `G_gates_and_design.contents`). The Q + A
  tail runs in fp16 on both sides for G1b tier 2 (redone in fp32 if its power check fails), KL in
  fp32; B3 then runs the tail at the precision G1b tier 2 certified (fp16, or fp32 if tier 2 was
  redone in fp32), so it never labels in a configuration G1b did not certify. Throughput measured
  in B0; the fp16 noise floor is measured with G1 (week 2, §7).
- **Feeds:** G1, G1b, G3b, G3 (pilot in Phase 0; decisive test in Phase 1), G3-concentration and
  G3-heads (secondary); C2. G6 only if fork B runs.

### B4 — Communities

```mermaid
flowchart TB
    subgraph REL["Released dictionary (Llama-3.1-8B base)"]
        R1[("1,941 communities<br/>neurons · hubs · spans")] --> R2["G2-precision: paired fp16 vs fp32<br/>same released prompts, base, ≤ 121 tokens<br/>null: shuffled dictionary must fail"]
        R1 --> R3["G2 coverage screen (Instruct)<br/>necessity AND sufficiency AND layer necessity<br/>at the gold answer's first content token"]
        PC["positive control: 180900<br/>planted title-term copies"] --> R3
        NU["nulls: shuffled dictionary ·<br/>matched random neurons"] --> R3
        R3 --> BR{"branch, fixed<br/>before any G2 result"}
    end
    subgraph TGT["Targeted discovery (Instruct; second model) — only if run; discovery on pool E"]
        T1["pool E prompts ≤ 4k"] --> T2["keep context-necessary positions<br/>(B3: KL ≥ 0.7 when distant context masked)"]
        T2 --> T3["attribution harvest<br/>|h · ∂log p/∂h|, top-5 per layer"]
        T3 --> T4["co-attribution graph<br/>popularity-preserving null → z"]
        T4 --> T5["CPM-Leiden<br/>γ ∈ {64, 256, 1024}"]
        T5 --> T6["flag context readers<br/>(B5 long-range share;<br/>F fixed on half A of pool G)"]
        T6 --> T7["certify flagged only<br/>necessity · sufficiency · layer-necessity"]
    end
    BR -- "pass: coverage clears the floor,<br/>positive control passes, nulls fail<br/>→ arm (c) in B5" --> D[("artifacts/communities/model/<br/>dictionary.json · certification.parquet")]
    BR -- "fail (positive control passes,<br/>nulls fail)" --> X["drop community, keep neurons<br/>(arm (b) stays primary)"]
    BR -- "positive control fails<br/>or a null passes" --> V["screen void: fix the instrument<br/>(new flagged commit; deciding<br/>reading on B_reserve_1 / B_reserve_2)"]
    T7 --> D
```

**G2 coverage screen (spec §2.4b; gates.yaml `G2_coverage`).**
- A unit covers an item only if it passes necessity AND sufficiency AND layer necessity at the
  context-necessary first content token of the gold answer (located by teacher-forcing the clean
  answer and skipping any preamble), on the Instruct model, with KL thresholds recalibrated on an
  Instruct slice of pool G, a fixed resample-ablation donor rule, and the hub list asserted for
  the Instruct model id. Coverage is split by Goodfire class and reported as a share of damaged
  items.
- Nulls (must fail): shuffled dictionary; matched random neurons. Positive control (must pass):
  community 180900 ("copy the title term from earlier in the document") on planted title-term
  copies, in chat format, at increasing distance. Needle answer tokens are a coverage test, not a
  control.
- Branches: pass → certified communities are arm (c) of the Axis-2 test (B5); fail → "drop
  community, keep neurons" (arm (b) stays primary) and the word "community" leaves the title and
  abstract. G2 passes only if coverage clears the floor AND the positive control passes AND both
  nulls fail (spec §10.3 R55; gates.yaml `G2_coverage.pass_requires`). A failed coverage screen is
  a reportable finding only if the positive control (180900) passes and the nulls fail. If the
  positive control fails or a null passes, the screen is void whether or not coverage clears the
  floor, and the instrument is fixed (spec §10.1 R25, §10.3 R55; gates.yaml
  `G2_coverage.void_rule`, `global_rules.void_rule`). The fix is a new flagged commit that records
  the failed run; the deciding reading is then taken on pool-G items not used in any earlier run
  of the screen (`B_reserve_1`, then `B_reserve_2`); at most two repairs (lead proposal); when the
  slices are used up, the last failure stands (spec §10.2 R49, §10.3 R54; gates.yaml
  `global_rules.rerun_rule`).
  Coverage floor and the primary coverage statistic (overall, by Goodfire class, or share of
  damaged items; named with the floor): unset (set by the owner in a flagged commit before any G2
  result); the branches, drafted in gates.yaml (`G2_coverage.branches`), are signed in the same
  commit (spec §10.1 R25, §10.2 R50; gates.yaml `G2_coverage.pass.primary_statistic`).
  A G2 pass is necessary, not sufficient: a community-level claim, and the word "community" in
  the claim, also require arm (c) to meet the Axis-2 "beyond heads and beyond PLS" rule (B5) and
  G3-concentration (secondary, B5) to pass with every null failing, on the dictionary later
  phases load (checked by hash) (spec §2.5; gates.yaml `success_criteria.community_word_in_claim`).
- Needs no oracle; runs in weeks 1–2. G2-precision (paired fp16 vs fp32 on the same released,
  truncated prompts) stays as a precision test only, scoped to prompts of ≤ 121 tokens; threshold
  0.80 unchanged (share reproducing source necessity). Null (must fail): Goodfire's shuffled
  dictionary fails the necessity test in both precisions (lead addition; gates.yaml, added in v2.1). On
  fail: fp16 is unsafe for attribution and tests, and the target-position tail runs in fp32
  (gates.yaml `G2_precision`). The dose-response on passing units, the P3 pilot and the cost
  estimate: spec §2.4b.

**Data pools (spec §2.6, §10 R8).** Discovery statistics are estimated on pool E: targeted
discovery, if run; the head → community map B, built only if G2 passes (community arm) or fork B
runs, and not needed by the Axis-2 head arm (spec §10.1 R29; data_pools.yaml
`E_estimation.note`); top_heads, μ_f, Σ_f, π_f and c_n, if the FunctionSet is revived (B5).
F (flagging context readers) and Δ are fixed on half A of pool G (spec §2.5), never on pool E.
The G2 KL-threshold recalibration (Instruct slice) and the resample-ablation donor rule are fixed
on pool G.

**Proposed interface**

```python
@dataclass
class Community:
    id: str
    neurons: list[tuple[int, int]]      # (layer, index); input of mlp.down_proj
    gamma: int
    source: str                          # "released" | "targeted"
    cls: str | None                      # label if any; no claim depends on it
    certified: dict                      # per-model, per-dtype test results

def load_released(path) -> list[Community]
def retest(model, comms, prompts, dtype) -> pd.DataFrame          # G2-precision
def coverage_screen(model, comms, items, kl_thresholds, donor_rule, hubs) -> pd.DataFrame
    # G2: per (unit, item) necessity, sufficiency, layer necessity at the gold answer's
    # first content token; hub list asserted for the model id
def targeted_discovery(model, corpus, n_prompts, replay_factory) -> list[Community]   # pool E; only if run
```

- **Reuse:** Goodfire `neuron-communities` pipeline (harvest, census, Leiden, eval); our additions
  are the coverage screen, the context-necessary prompt filter and certify-flagged-only.
- **V100:** attribution backward in fp16 with loss scaling and the B0 loader fixes, fp32 tail if
  gradients underflow; graph construction (census) is CPU-only on a ≥ 128 GB Linux host (B0),
  0 V100-h.
- **Feeds:** G2-precision, G2 (coverage screen); arm (c) of the Axis-2 test only if G2 passes.

### B5 — Read paths

```mermaid
flowchart TB
    RES[("primary cells: residual after the best rival<br/>(B2; fixed on pool G)")] --> ARM
    REL["G3b relay split (half B of pool G)<br/>D_ans · D_q · D_both → φ_dir, φ_rel"] --> RS{"row set: answer rows;<br/>Q rows too where<br/>φ_rel / D_both ≥ 0.2"}
    RS --> ARM["Axis-2 arms at matched rank k, per band<br/>(a) head-output directions (Rec_h: unmask · out-patch)<br/>(b) attribution-selected MLP neurons (primary)<br/>(c) certified communities, only if G2 passes<br/>(d) same-space PLS / PCA directions"]
    NUL["nulls: random neurons at matched depth ·<br/>random rotated directions · shuffled dictionary<br/>ceilings: per-item oracle top-k · all neurons in the band"] --> ARM
    ARM --> REC["Rec(arm) via B3.restore<br/>share of the item's ΔNLL removed"]
    ORG["organisms O1–O3 · planted rank-1 / rank-16 /<br/>neuron-sparse cases (must be classified correctly)"] --> REC
    REC --> DEC["two-sided decision at r* (B7)"]
    IN1[("communities")] --> SEC["secondary: value / query side · context dependence<br/>→ F (fixed on half A of pool G) → Rec_f (G3-concentration) · G3-heads"]
    SEC -.-> FS[("FunctionSet<br/>deferred with fork B")]
```

**G3b — relay split (spec §2.3; gates.yaml `G3b_relay`).** Before F, B, Δ or μ_f/Σ_f exist, on
held-out half B of pool G: masks on answer positions only (D_ans), on Q positions only (D_q), on
both (D_both). Report the two-player Shapley split φ_dir = ½(D_ans + D_both − D_q),
φ_rel = ½(D_q + D_both − D_ans) and the interaction, per sub-task × regime, ≥ 50
context-necessary items per family. Validation: hand-wired 2-layer CPU circuits (relay, direct,
redundant, synergistic) must each be classified correctly. Rule: C1 claims about "read paths at
the answer" are allowed only where the lower 95% bound of φ_dir/D_both ≥ 0.5; where
φ_rel/D_both ≥ 0.2, the analysis must also run at Q positions. On fail (gates.yaml version 2.4.1
`G3b_relay.on_fail`, added in v2.1): if any validation circuit is misclassified, G3b is void and no
answer-read-path claims are made until it is fixed; otherwise the rule above limits the claims.

**Head arm Rec_h (spec §2.4a; feeds arm (a)).** Per KV group (256 groups) and per query head in
the top-16 groups chosen on pool G: (i) *unmask* — the group gets the full cache under M;
(ii) *out-patch* — clean outputs of the group's heads patched at every tail position. Same items,
methods, budgets and sub-tasks as Rec_f. External head sets: LU-KV's KVPress curve, DuoAttention
gates. Both come from external calibration data, recorded but not controlled (spec §2.6;
data_pools.yaml `external_calibration_data`): the DuoAttention gates from BookSum plus passkeys
(council judge); the LU-KV curves from an unknown model (base or Instruct) and data (the owner
asks the authors). LU-KV curve regeneration is deferred; any "rivals suffice" verdict is worded
conditionally on the curves' provenance (spec §2.3b, §8) and is declared only after the
pre-declared move, under the reachable-n and CI-bound rule of B2 (spec §10.1 R18, §10.2 R43).
The DuoAttention gates for Llama-3.1-8B-Instruct tie (57 KV groups exactly 1.0; 234 of 256
≥ 0.5; verified by the council judge), so a small
"retrieval head" set cannot be taken from them; DuoAttention is reported by the fraction of
entries removed (its nominal head fraction stated alongside), and LU-KV's curve is the head-level
rival. G3-heads (secondary, descriptive; margin 0.02; on held-out contexts of pool G, never P,
spec §10.1 R38, §10.2 R47; gates.yaml `G3_heads_secondary.test`): nested, cross-validated
incremental R² of the neuron profile given the head profile; the head-anchored readout
dictionary and Goodfire's shuffled dictionary must fail it; on
fail it is reported only, never decisive (gates.yaml version 2.4.1 `G3_heads_secondary.on_fail`,
added in v2.1).

**Axis-2 test: two-sided, dimension-matched (spec §2.4; gates.yaml `G3_mediation`).**
- **Primary cells:** the residual after the best rival (B2), fixed on pool G (b* selected on
  half A; spec §10.3 R56). Plain EA / SnapKV failures are used only to validate the instrument:
  it must classify LU-KV-repairable needle damage as head-sparse. `may_label` (B3) is checked
  for every pilot arm before the best rival is fixed on pool G. Two choices decide reachable n, so they are trigger rules, unset (set by the
  owner in a flagged commit before the G4-residual pilot runs, week 3), and reachable n is
  computed under them (B7; spec §10.3 R52; gates.yaml
  `G4_residual.venue_trigger.unlabellable_best_rival_cells`, `axis2_item_set`): (i) the rule for
  a cell whose best rival B3 may not label (reported as not analysable by Axis 2, or analysed
  with the best B3-labellable rival); (ii) the Axis-2 item set, i.e. which items count toward n
  (every residual item above the ΔNLL margin, or only the items the Step 0 search recovers; the
  other subset is reported as secondary). (The options listed for (i) and (ii) are Stage 5 review
  additions, an in-project AI reading; the rules and their event are spec §10.3 R52.)
- **Space and rows:** restoration at the answer rows (and Q rows where G3b requires), in three
  bands of four layers each, placed within layers ≤ 25 on pool G by a band-placement rule fixed
  before the G3 pilot runs (week 4; Unset values below; spec §10.2 R41). The neuron arm restores k
  scalars of the MLP hidden activation (the `down_proj` input) at the chosen rows, k split
  equally over the band's layers; PCA / PLS directions are fitted per layer in that same space on
  pool G (components and ridge by cross-validation, whitening declared); the head arm restores
  head-output directions (rank-1 principal directions of each head's clean-minus-evicted output,
  fitted on pool G), counted one rank each.
- **Endpoint:** teacher-forced answer-token ΔNLL. Rec(arm) = share of an item's ΔNLL removed by
  restoring the arm's units to their full-cache values. An item counts only if its ΔNLL exceeds a
  margin above the measured fp16 floor. Margin: a trigger rule, because it is behind "reachable
  n"; unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0
  week 3); council proposal: 3 × the floor at the m-row tail shape (spec §10.2 R40; gates.yaml
  `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`). The margin's form relative to the
  floor, like the floor's definition and measurement procedure, is fixed earlier: unset (set by
  the owner in a flagged commit before the floor is measured, week 2), i.e. in the week-1 gates
  commit (B2; spec §10.3 R51; gates.yaml `G4_residual.venue_trigger.residual_endpoint_and_floor`).
- **Arms at matched rank k ∈ {8, 16, 32, 64, 128}:** (a) head-output directions; (b) primary unit
  arm: unclustered attribution-selected MLP neurons, fixed on pool G; (c) certified communities —
  secondary, only if G2 passes; (d) same-space PLS / PCA directions (non-neuron competitor;
  controls for fan-in). Nulls: random neurons at matched depth, random rotated directions,
  Goodfire's shuffled dictionary. Ceilings: per-item oracle top-k, all neurons in the band. Hubs
  are excluded from every arm. The head arm states its rank (a whole KV group is 4 × 128 = 512
  directions per row) and is also run at matched rank; per-item oracle head sets are an upper
  bound. No maximum is taken over unit families. A residual-stream-direction arm is optional if
  the smoke test shows it is cheap.
- **Primary endpoint:** recovery at one rank r*, picked from the pool-G band-ceiling curves by an
  r*-selection rule fixed before the G3 pilot runs (week 4; Unset values below; spec §10.2 R41);
  AUC secondary; full curves reported.
- **Decision (at r* only; Holm over bands × strata; the k-curves are secondary):**
  - *neurons beyond heads and beyond PLS*: the Holm-adjusted 95% CI lower bounds of both
    Rec(neuron arm) − Rec(head arm) and Rec(neuron arm) − Rec(PLS arm) are > 0, **and** the
    point estimate of Rec(neuron arm) − Rec(head arm) is ≥ δ, **and** the 95% CI lower bound of
    Rec(neuron arm) is ≥ the recovery floor (spec §10.3 R53);
  - *heads suffice*: the 95% CI upper bound of Rec(neuron arm) − Rec(head arm) is below δ (neurons do not exceed heads by δ; this covers heads beating neurons) **and** the head arm's 95% CI lower bound is ≥ the recovery floor (erratum E3, S5 §10.4);
  - *diffuse*: every arm's 95% CI upper bound is below the recovery floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3) (spec §10.3 R53);
  - anything else is *inconclusive*. The decisive test runs on pool P, which is analysed once, at
    the pre-declared n, with no interim looks: an inconclusive result means no claim in either
    direction, reported descriptively, as declared in advance, and no data are added on pool P;
    adding data up to n_max applies only to gates on pool G, with at most two looks (the initial
    n and n_max) and Bonferroni over looks (α/2 each; lead proposal) (spec §3.1, §10 R3, §10.1
    R22, §10.2 R39, §10.3 R57; gates.yaml `global_rules.pool_P_single_look`,
    `global_rules.look_schedule`, `G3_mediation.phase1_decisive.decision.inconclusive`).
  - The four verdicts are mutually exclusive: the first needs a point estimate ≥ δ, which a 95% CI upper bound below δ does not allow (intervals contain their point estimates; erratum E3), and *diffuse* needs every arm's upper bound below the recovery floor;
    *inconclusive* is everything else (spec §10.3 R53; gates.yaml
    `G3_mediation.phase1_decisive.decision.exclusivity`). The headline verdict is read in a
    primary band, declared with the band-placement rule: unset (set by the owner in a flagged
    commit before the G3 pilot runs, week 4); the other bands are secondary (spec §10.3 R53;
    gates.yaml `G3_mediation.phase1_decisive.decision.primary_band`).
- **Organisms** (must be classified correctly before any real reading): O1 head-sparse damage →
  "heads suffice"; O2 cross-head integrator (neuron-aligned) → "neurons beyond heads"; O3 diffuse
  damage → "not sparse". Plus: the planted rank-1 / rank-16 / neuron-sparse cases; a rank-1
  rotated-direction injection that PLS must recover; the in-context-copy community zeroed, which
  neuron arms must recover; wrong-context restoration ≤ 0.05. A misclassification voids the
  test (B7). The organisms are classified with δ, the recovery floor, the r*-selection rule and
  the band-placement rule signed before the G3 pilot runs (Unset values below), so the void rule
  can fail in week 4 (spec §10.2 R41); a repaired pilot is re-run under the re-run rule (B7; spec
  §10.2 R49, §10.3 R54). The in-context-copy community spans L23–L27 (7 neurons; spec §2.5,
  gates.yaml `G3_concentration_secondary.positive_control`), partly outside the bands (layers ≤ 25), so
  band-limited neuron arms cannot restore its neurons above layer 25 (the span ends at L27).
  Whether this planted case zeroes only the community's in-band neurons or is exempt from the
  band limit is unset (set by the owner in a flagged commit before the G3 pilot runs) (Stage 5
  review finding, an in-project AI reading, inherited from spec §2.4 / §2.5; flagged to the lead).
- **Strata and n:** QA vs aggregation (cwe / fwe); needles only if non-empty after the best rival;
  the moderator is exploratory unless powered. n is set from per-item damage measured on pool G
  (oversampling damaged sub-tasks; powered on ΔNLL above the floor).
- **Dependencies and phase:** needs G1b (oracle ≡ harness), G3b (row set) and G4-residual
  (primary cells: the residual after the best rival) (gates.yaml `G3_mediation.depends_on`).
  Organisms and the power pilot run in Phase 0 on pool G; the decisive held-out test runs in
  Phase 1 on pool P.
- **Unset values** (until each is set, the harness refuses to evaluate the gate):
  - δ, the recovery floor, the r*-selection rule (applied to the pool-G band-ceiling curves; r*
    council default 32) and the band-placement rule: unset (set by the owner in a flagged commit
    before the G3 pilot runs, week 4); explicit pilot values are allowed, and any later change is
    treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (spec §10.2 R41; gates.yaml
    `G3_mediation.phase0_pilot.decision_values_signed_before`).
  - The primary band, in which the headline verdict is read (the other bands are secondary):
    unset (set by the owner in a flagged commit before the G3 pilot runs, week 4), declared with
    the band-placement rule (spec §10.3 R53; gates.yaml
    `G3_mediation.phase1_decisive.decision.primary_band`).
  - The power rule (target power, α, effect size) and the item margin above the fp16 floor
    (Endpoint above): trigger rules, unset (set by the owner in a flagged commit before the
    G4-residual pilot runs, week 3) (B7; spec §10.2 R40, which supersedes §10.1 R21's "before the
    G3 pilot"; gates.yaml `G3_mediation.phase0_pilot.power_rule`,
    `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`). The margin's form relative to
    the floor: unset (set by the owner in a flagged commit before the floor is measured, week 2),
    i.e. in the week-1 gates commit (spec §10.3 R51;
    `G4_residual.venue_trigger.residual_endpoint_and_floor`).
  - The Axis-2 item set and the rule for cells whose best rival B3 cannot label (Primary cells
    above): trigger rules, unset (set by the owner in a flagged commit before the G4-residual
    pilot runs, week 3); reachable n is computed under them (B7; spec §10.3 R52; gates.yaml
    `G4_residual.venue_trigger.axis2_item_set`, `unlabellable_best_rival_cells`).
  - n_max: the same quantity as the venue trigger's "reachable n", computed under those trigger
    rules from the pilots and signed in a flagged commit before the decision meeting (week 5);
    pool P's n_max is that signed value (spec §10.2 R40; gates.yaml
    `G3_mediation.phase1_decisive.n_max`, `G4_residual.venue_trigger.reachable_n`).
  - Strata and the source of n (4k QA with fresh seeds, 0.9375 removal, or 16k fresh-seed RULER /
    LooGLE on pool G; LongBench is pool-P reporting only): unset (set by the owner in a flagged
    commit before pool P opens) (spec §2.4, §10.2 R46; gates.yaml
    `G3_mediation.phase1_decisive.n_source`, `G3_mediation.unset_values_signed_before`).

**Secondary decompositions (feed G3-concentration and, if revived, the FunctionSet; F and Δ
fixed on half A of pool G; spec §2.5, §10 R8).** As in the pre-Stage-5 B5 diagram:
- *Value side* — entry e → neuron n: α · (κ·w_in)ᵀ W_O v.
- *Query side* — neuron n → logit on key i: a_n · (R W_Q w_out)ᵀ k / √d; it gives the head →
  community map B (pool E), built only if G2 passes (community arm) or fork B runs; the Axis-2
  head arm does not need it (spec §10.1 R29; data_pools.yaml `E_estimation.note`).
- *Context dependence* — share from positions > Δ back.
- *Context reader* — flagged from the context dependence, plus a causal check (mask distant
  context); the flagged set is F.

**G3-concentration (secondary; spec §2.5; gates.yaml `G3_concentration_secondary`).** Halves A
and B of the oracle set (pool G) are frozen by hash, stratified by sub-task × length. Fixed on
half A only: Δ (or a pre-declared value), sink exclusion (positions 0–3), flagging (→ F), top-k
ranking, every null set with seeds, the head comparator, and a power calculation for n.
Evaluated only on half B (contexts resampled; paired bootstrap 95% CI).
- *G3-read:* denominator = centred, sink-excluded long-range direct-path input attribution into
  all MLP neurons in layers 0–29; pass = top-10% community share ≥ 0.50 and its CI lower bound
  above the 95th percentile of each null.
- *G3-matter:* mean KL recovered by restoring context-reading communities on a baseline's
  failures ≥ 0.30, with the CI lower bound above each null.
- Nulls (must fail): Goodfire's shuffled dictionary; size-, layer- and frequency-matched random
  neuron sets; the head-anchored readout dictionary; wrong-context controls. Positive control
  (must pass flagging): the in-context-copy community (L23–L27, 7 neurons). What a failure of
  this positive control means, and whether G3-concentration runs after a G2 fail: unset (set by
  the owner in a flagged commit before G3-concentration runs, Phase 0 week 4) (spec §10.2 R48).
- Secondary: the G3 decision is the two-sided test above. On fail: no community-level claim (the
  full conditions for one are in B4).

**Proposed interface**

```python
def value_side(replay, t: int, comms) -> Tensor        # [entries, communities]
def query_side(replay, t: int, comms) -> Tensor        # [heads, keys, communities]
def context_dependence(replay, comms, delta: int) -> pd.DataFrame   # G3-concentration (secondary)
def damage_by_function(replay, keep: BoolTensor, F) -> dict[str, float]
    # Rec_f; arm (c), G3-concentration (secondary)
def relay_split(replay, items, regime: str) -> pd.DataFrame
    # G3b: D_ans, D_q, D_both, φ_dir, φ_rel and the interaction, per sub-task × regime
def damage_by_head(replay, keep: BoolTensor, mode: str) -> Tensor   # Rec_h; "unmask" | "out_patch"

@dataclass
class Arm:                            # one Axis-2 arm (spec §2.4); membership fixed on pool G
    family: str                       # "heads" | "neurons" | "communities" | "pls_pca" | a null | a ceiling
    rank: int                         # k ∈ {8, 16, 32, 64, 128}
    band: tuple[int, int, int, int]   # four layers within layers ≤ 25
    units: Tensor                     # neuron ids or directions; hubs excluded

def recovery(replay, keep: BoolTensor, arm: Arm, rows) -> Tensor   # Rec(arm) per item
def organisms() -> list[dict]         # O1–O3 and the planted rank-1 / rank-16 / neuron-sparse cases

@dataclass
class FunctionSet:                # deferred with fork B (optional; not in Phase 0); if built:
                                  # F fixed on half A of pool G; B, top_heads, μ, Σ, π on pool E
    functions: list[str]          # ids of context-reading communities, |F| ≈ 8–32
    head_weight: Tensor           # B: [L, H, F]
    top_heads: Tensor             # [F, m] indices of (layer, head)
    mu: Tensor                    # [F, m, d_h]   pre-RoPE query means
    sigma: Tensor                 # [F, m, d_h, d_h]
    prior: Tensor                 # π: [F]
    q_static: Tensor | None       # optional (4.2) matrices [L, H, d_h, d_h]
```

**Fork-A uses of the FunctionSet — Withdrawn (2026-11-21):** fork A withdrawn as specified;
LU-KV + Expected Attention removes its motivating failure — S2 M14; spec §0.
Idea: `FunctionDemandPress` (B6) loaded μ, Σ, π, B and the top heads to score entries by
function-conditioned future demand. Full text in git history before this commit.

The rest of the FunctionSet is deferred with fork B (optional, deferred; not in Phase 0). If fork
B or a fork-A successor revives it, its discovery statistics (top_heads, μ_f, Σ_f, π_f, c_n, and
B if G2 passed or fork B runs, B4; spec §10.1 R29) are estimated on pool E, F and Δ are fixed
on half A of pool G (spec §2.5, §10 R8), and the format-prior holdout of spec §2.6 applies.

- **Exact vs. approximate:** exact for logit and pre-activation decompositions given the
  full-cache run; first-order through softmax, SiLU and renormalisation; later-attention paths
  ignored by these decompositions. The damage relayed through later attention is measured by G3b
  (above) before F, B, Δ or μ_f/Σ_f exist. If fork B runs, the share of true damage these
  decompositions explain is reported per layer (G6; optional, deferred; not in Phase 0).
- **Feeds:** G3b; G3 (pilot in Phase 0, decisive test in Phase 1); G3-concentration and G3-heads
  (secondary); C1 (Axis 2); the FunctionSet only if fork B runs.

### B6 — Scores (the methods)

**Fork A (`FunctionDemandPress`, `ProxyDemandPress`) — Withdrawn (2026-11-21):** fork A
withdrawn as specified; LU-KV + Expected Attention removes its motivating failure — S2 M14; spec §0.
Idea: rank entries by max(host score, λ · function-conditioned demand), question hidden.
Full text in git history before this commit.

**Fork B — neuron-mediated path (question visible): optional, deferred; not in Phase 0.**

```mermaid
flowchart LR
    subgraph B["Fork B — neuron-mediated path (question visible; optional, deferred)"]
        B1["removed term<br/>α/(1−α) · (v̄ − v)"] --> B2["readout Γ = W_K J · (I + Σ_n w_out κ w_inᵀ) · W_O"]
        B2 --> B3["logit-space KL<br/>per candidate"]
    end
    subgraph C["Controls"]
        C2["reader ladder R0–R7"]
    end
    B3 --> S[("scores [batch, kv_groups, seq]")]
    C2 --> S
```

**Proposed interface**

```python
class NeuronPathPress(BasePress):     # fork B; extends Behavior-Preserving KV; optional, deferred
    readers: str = "community"   # "none" | "all" | "random" | "attributed" | "community"
    top_k_tokens: int = 256
```

- **Fork B cost:** same per-candidate cost as Behavior-Preserving KV; Γ built once per scoring
  position.
- **If fork B runs:** G6 (gates.yaml `G6_mlp_path`; null, must fail: R3 drawn with a different
  random seed per rung must not pass R5's criterion, S2 M27; gates.yaml, added in v2.1; on fail: drop fork
  B, or keep the term without the word "community") and the Behavior-Preserving
  re-implementation check (B2).
- **Feeds:** G6 and the main tables, only if fork B runs.

### B7 — Analysis

```mermaid
flowchart LR
    R[("results/*<br/>except results/sealed/")] --> ST["paired bootstrap 95% CI<br/>per sub-task and average<br/>contexts as the resampling unit"]
    O[("oracle labels · B1-TF labels")] --> AG["oracle agreement<br/>Spearman · precision@k · sufficiency"]
    FN[("Rec(arm) · Rec_h · Rec_f tables")] --> DF["Axis-2 recovery<br/>× arm × band × rank"]
    TH[("configs/gates.yaml version 2.4.1<br/>thresholds fixed in advance")] --> GT["gate evaluator<br/>G0 · G1 · G1b · G2-precision · G2 · G3b<br/>G3 · G3-concentration · G3-heads · G4-residual"]
    ST & AG & DF --> GT
    GT --> DEC[("gates.json → outcome map")]
    ST & AG & DF --> TB["tables · figures"]
```

- Thresholds live in `configs/gates.yaml` (version 2.4.1; draft, owner sign-off pending) and are
  committed **before** any gated result is run. Each decision in `gates.json` records the
  gates.yaml version and commit (§6). A gate with an unset value cannot be evaluated: the
  evaluator refuses it. The global rules are in gates.yaml `global_rules` (spec §3.1). Global void
  rule (every gate): a gate whose named null passes, or whose planted fault is not caught, cannot
  pass; it is void and the re-run rule below applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (spec §10.3 R55; `global_rules.void_rule`).
  Pool rule: every gate decision, in any phase, uses pool G only, never P; the exceptions are the
  G0 carve-out, and the Phase 1 decisive test (`G3_mediation.phase1_decisive`) and the residual
  table (`G4_residual.best_rival`; its 4k cells on reserved-seed RULER-4k items that G0 did not
  run, B2; spec §10.3 R59), which run on pool P after the freeze commit; G3-heads uses held-out
  contexts of pool G (spec §10.1 R27, §10.2 R47; `global_rules.pool`). Pool P is analysed once,
  at the pre-declared n, with no interim looks; "add data up to n_max" applies only to gates on
  pool G (spec §10.1 R22; `global_rules.pool_P_single_look`), with at most two looks (the initial
  n and n_max) and Bonferroni over looks (α/2 each; lead proposal); venue-trigger items get one
  look, at the signed n (spec §10.3 R57; `global_rules.look_schedule`). Default event: an open
  choice that has no event of its own is unset (set by the owner in a flagged commit before the
  run it governs, and before pool P opens if it affects pool P) (spec §10.2 R48;
  `global_rules.default_event`).
- **Re-run rule (spec §10.2 R49, §10.3 R54; `global_rules.rerun_rule`).** A repair after a
  failed control (the Step 0 positive control, B2; a void G2 screen, B4; a void G3 pilot, below;
  G1b, B3), or after a gate made void by the global void rule above (spec §10.3 R55), is a
  new flagged commit that records the failed run; the deciding reading is then taken on pool-G
  items not used in any earlier run of that control, from the two reserved slices of half B:
  `B_reserve_1` after a first repair, `B_reserve_2` after a second (data_pools.yaml version 1.4.1
  `G_gates_and_design.halves.B_reserve_1`, `B_reserve_2`). At most two repairs per control (lead
  proposal, fixed at the pool freeze); when the slices are used up, the last failure stands.
- **Sealed G0 outputs (spec §2.6 G0 carve-out).** Every loader skips `results/sealed/`; only the
  G0 evaluator reads the sealed G0 per-item outputs, checks them against the hash recorded in
  `gates.json`, and returns the harness verdict alone. Any table that reports pool-P results on
  the leaderboard RULER-4k cells states that their public aggregates are already known to the
  authors (data_pools.yaml `P_report.note`).
- **G3 decision (two-sided test).** Evaluated at r* only with the B5 decision rule, Holm over
  bands × strata; the k-curves and AUC are secondary. The four verdicts are mutually exclusive,
  and the headline verdict is read in the primary band declared with the band-placement rule
  before the G3 pilot runs (week 4); the other bands are secondary (B5; spec §10.3 R53; gates.yaml
  `G3_mediation.phase1_decisive.decision.primary_band`). The decisive test runs once on pool P, at
  the pre-declared n, so no data are added: an inconclusive result means no claim in either
  direction, with the results reported descriptively, as declared in advance (spec §3.1, §10 R3,
  §10.1 R22, §10.2 R39; gates.yaml `G3_mediation.phase1_decisive.decision.inconclusive`).
- **Void rule.** If O1–O3 or the planted rank-1 / rank-16 / neuron-sparse cases are
  misclassified, the test is void and no Axis-2 reading is reported (report Axis 1 only, or fix
  and re-run the pilot under the re-run rule above; spec §10.2 R49, §10.3 R54). The organisms are
  classified with δ, the recovery floor, the r*-selection rule and the band-placement rule fixed in a flagged
  commit before the G3 pilot runs (week 4; explicit pilot values allowed), so this rule can fail
  in week 4; any later change to them is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (B5;
  spec §10.2 R41; gates.yaml `G3_mediation.phase0_pilot.decision_values_signed_before`).
- **Descriptive fallback.** If n_max cannot be reached, the residual results are descriptive, as
  declared in advance, and venue-trigger item (iii) fails.
- Outputs feed the Phase 0 decision meeting (`RECOMMENDED_DIRECTION.md` §6) and its venue trigger
  (spec §1; gates.yaml `G4_residual.venue_trigger`). The trigger **rules** are unset (set by the
  owner in a flagged commit before the G4-residual pilot runs, week 3): the margin over the noise
  floor; how "reachable n" is computed from the power pilot, including the power rule (target
  power, α, effect size) and the per-item ΔNLL margin above the fp16 floor (B5; spec §10.2 R40);
  the Axis-2 item set (which items count toward n) and the rule for cells whose best rival B3
  cannot label (B5; spec §10.3 R52; `axis2_item_set`, `unlabellable_best_rival_cells`); whether
  a residual seen only after the pre-declared move counts for item (i) (spec §10.2 R42;
  `post_move_residual_counts`); what counts as a "testable neuron arm"; what counts as a task
  family (proposal: RULER's own task categories, from memory, to be checked against the RULER
  paper); how cells are aggregated for item (ii); and the move's order (B2). Three trigger rules
  are fixed earlier, before the floor is measured: the residual's endpoint and unit (per-sub-task
  task-score points or per-item answer-token ΔNLL), the noise floor's definition and measurement
  procedure, and the form of the per-item margin relative to the floor; each is unset (set by the
  owner in a flagged commit before the floor is measured, week 2), i.e. in the week-1 gates
  commit (spec §10.2 R44, §10.3 R51; `residual_endpoint_and_floor`). The pilots (weeks 3–4) then
  supply the values; the decision meeting only applies the rules (spec §10.1 R19, R20). The
  trigger residual is read on half B of pool G, outside the reserved slices, with b* selected on
  half A (B2; spec §10.3 R56; `G4_residual.best_rival_halves`). "Reachable n" is n_max: the
  value computed under these rules from the pilots, signed in a flagged commit before the
  decision meeting (week 5); pool P's n_max is that signed value (B5; spec §10.2 R40). The
  venue-trigger items get one look, at that signed n (spec §10.3 R57;
  `global_rules.look_schedule`). A trigger that cannot be evaluated has not held (spec §10.3
  R60; `G4_residual.venue_trigger.evaluability`). If the trigger fails, the fallback venues of
  spec §1 apply (gates.yaml `G4_residual.on_fail.venue_trigger`).

---

## 5. One audit item, end to end (Axis 1 pilot → Step 0 → Axis 2 restoration)

**Fork-A walk-through — Withdrawn (2026-11-21):** fork A withdrawn as specified; LU-KV + Expected
Attention removes its motivating failure — S2 M14; spec §0.
Idea: one question-hidden request prefilled with `FunctionDemandPress` hooks that combined host
and function scores in every layer and kept the top (1−R)·N entries per KV group.
Full text in git history before this commit.

One item, question hidden (spec §2.3b–§2.4). In the Phase 0 pilot the item is from pool G; in the
Phase 1 decisive test it is from pool P, with everything fitted on pool G frozen.

1. **Full cache.** B1 generates the full-cache greedy answer A (targets T = A).
2. **Axis 1 pilot (B2).** For each pilot arm (EA with uniform budgets, LU-KV + EA, KVzip, KVzip+)
   at 0.75 and 0.875 removed, B1 generates and scores the item, and B1-TF teacher-forces A on the
   arm's physically pruned cache and returns the item's answer-token ΔNLL. The best rival per
   sub-task × budget (b*) is selected on half A of pool G; the item's residual is its damage under
   that rival (read for the venue trigger on half B, outside the reserved slices; the
   confirmatory residual is the pool-P table; B2, spec §10.3 R56).
3. **Step 0 (B2).** The answer-aware subset keep-set search at the same budget marks the residual
   "recovered by the search" or "not recovered by the search" (a lower bound). Axis 2 asks where
   the recoverable remainder is mediated (spec §1).
   Search procedure, and the share of the item's damage the search must recover for "recovered by
   the search": unset (set by the owner in a flagged commit before Phase 0 week 3) (spec §10.1
   R24).
4. **Axis 2 restoration (B3, B5).** If the item's ΔNLL exceeds the margin above the fp16 floor,
   B3 replays it under the best rival's keep-set (only if B3 may label that press); B5 restores
   each arm's units at matched rank k in each band, at the answer rows (and Q rows where G3b
   requires), and records Rec(arm) for arms (a)–(d), the nulls and the ceilings. What happens to
   a cell whose best rival B3 may not label, and the Axis-2 item set (every residual item above
   the margin, or only those the Step 0 search recovers), are trigger rules, unset (set by the
   owner in a flagged commit before the G4-residual pilot runs, week 3); reachable n is computed
   under them (B5, primary cells; spec §10.3 R52).
5. **Reading (B7).** In Phase 0 the item's damage (ΔNLL) feeds the power pilot, which computes n
   and n_max under the power rule and item margin fixed before the G4-residual pilot runs
   (week 3) (B5, B7; spec §10.2 R40), and its recovery curves over k feed the pool-G band-ceiling
   curves, from which the r*-selection rule fixed before the G3 pilot runs (week 4) picks r* (B5;
   spec §10.2 R41); the organisms validate the instrument. In Phase 1 the item enters the decision at r*, with Holm
   over bands × strata.

```mermaid
sequenceDiagram
    participant H as B1 Harness (B1-TF)
    participant R as B2 Rival-repair runner
    participant S as B2 Step 0 search
    participant O as B3 Oracle
    participant A as B5 Axis-2 arms
    participant E as B7 Analysis
    H->>H: full-cache greedy answer A (targets T = A)
    R->>H: pilot arms at 0.75 and 0.875 removed, question hidden
    H-->>R: per-item score (B1) and answer-token ΔNLL (B1-TF)
    R->>R: best rival per sub-task × budget, fixed on pool G
    R->>S: residual item at the same budget
    S-->>E: recovered by the search, or not recovered (a lower bound)
    R->>O: best rival's keep-set M (only if B3 may label the press)
    O->>A: replay under M at the answer rows (Q rows too where G3b requires)
    A->>A: restore each arm's units at matched rank k, per band
    A-->>E: Rec(arm) for arms (a)–(d), nulls and ceilings
    E->>E: Phase 0 power pilot from ΔNLL and r* from the curves, Phase 1 decision at r*
```

---

## 6. Artifacts and schemas

| Artifact | Producer → consumer | Format | Location |
|---|---|---|---|
| `smoke_report.json` | B0 → planning, B1 | JSON | `results/smoke/` |
| Run outputs | B1 → B7 | `config.yaml`, `env.json`, `samples.jsonl.gz`, `metrics.json` | `results/<run_id>/` (tracked) |
| G0 per-item outputs (sealed) | B1 → B7's G0 evaluator only, harness verdict only | `samples.jsonl.gz`; its hash recorded in `gates.json`; no design choice may read them; every other loader skips `results/sealed/` | `results/sealed/g0/<run_id>/` (G0 runs, pool P) |
| Pool manifests | freeze commit → every block | content hash per pool (E, G, D, P), per half (A, B) of pool G and for half B's two reserved slices `B_reserve_1`, `B_reserve_2` (data_pools.yaml version 1.4.1 `G_gates_and_design.halves_hash`; spec §10.2 R49, §10.3 R54); null until the freeze commit | `configs/data_pools.yaml` (tracked) |
| Oracle labels | B3 → B5, B7 | `.pt` per context: exact knockouts, first-order map, set tests | `artifacts/oracle/<model>/` |
| Community dictionary | B4 → B5 | `dictionary.json`, `certification.parquet` | `artifacts/communities/<model>/` |
| FunctionSet (deferred with fork B; fork-A uses withdrawn) | B5 → B6, only if fork B runs | `.pt` (tensors) + `.json` (ids, provenance) | `artifacts/functions/<model>/` |
| Gate decisions | B7 → Phase 0 decision | `gates.json`, with the `configs/gates.yaml` version and commit each decision used | `results/gates/` |

Every artifact records the model, dtype, git commit, the config that produced it, and the data
pool and content hash of every input it read. Report-pool (P) runs happen only after a freeze
commit; in Phase 0 only G0 reads pool P, under its carve-out (spec §2.6).

---

## 7. Build order and gates

Rename note (gates.yaml v2): G2a → G2-precision; G2b transfer → replaced by the G2 coverage screen; G4 routing ceiling → retired with fork A, replaced by G4-residual; G5 → retired with fork A; old G3 concentration → G3-concentration (secondary), and G3 is now the two-sided mediation test.

```mermaid
flowchart TB
    GC["gates commit (flagged)<br/>lands first"] --> S0["B0 smoke test<br/>SDPA GQA fix · assertions"]
    PF["pool freeze commit<br/>content hashes: E, G (halves A, B; slices B_reserve_1, B_reserve_2), D, P<br/>before Phase 0 (configs/data_pools.yaml)"] --> S0
    S0 --> S1["B1 harness · B1-TF"]
    S0 --> S3["B3 segment-aware oracle"]
    S0 --> S4["B4 released dictionary"]
    S1 --> G0{"G0<br/>nine leaderboard cells<br/>pool P carve-out"}
    S3 --> G1{"G1<br/>replay vs naive"}
    S4 --> G2P{"G2-precision"}
    S4 --> G2{"G2<br/>coverage screen"}
    G0 -- pass --> S2["B2 baselines<br/>rival-repair pilot · Step 0"]
    G0 -- fail --> XH["fix the harness;<br/>nothing else proceeds"]
    S2 --> G4R{"G4-residual"}
    G1 --> G1B{"G1b<br/>oracle ≡ harness"}
    S1 --> G1B
    G0 -- pass --> G1B
    S3 --> S5["B5 read paths"]
    S5 --> G3B{"G3b<br/>relay split"}
    G1B & G3B & G4R --> G3{"G3 pilot<br/>organisms · power (pool G)"}
    G2 -- "pass (coverage clears the floor, positive control passes, nulls fail): communities = arm (c)" --> G3
    G2 -- "fail (positive control passes, nulls fail)" --> XC["drop community, keep neurons"]
    G2 -- "positive control fails or a null passes" --> XG["G2 void: fix the instrument<br/>(re-run rule: new flagged commit,<br/>deciding reading on B_reserve_1 / B_reserve_2)"]
    G3 -- "instrument valid, n_max reachable" --> P1["Phase 1: decisive held-out<br/>G3 test on pool P"]
    G3 -- "organism or planted case misclassified" --> XV["Axis 2 void: report Axis 1 only,<br/>or fix and re-run the pilot<br/>(re-run rule: new flagged commit,<br/>deciding reading on B_reserve_1 / B_reserve_2)"]
    G3 -- "n_max unreachable" --> XD["Axis 2 descriptive only"]
    G4R & G3 --> DM["decision meeting<br/>venue trigger"]
    FB["B6 fork B · G6<br/>optional, deferred; not in Phase 0"]
    FA["B6 fork A<br/>withdrawn (2026-11-21)"]
```

**Phase 0 schedule (spec §5, copied verbatim).**

| Week | Card A | Card B | Card C | Decided |
|---|---|---|---|---|
| 1 | Smoke test; segment-aware oracle build | G2 coverage screen part 1 (Instruct recalibration slice; G2-precision paired fp16/fp32) | KVPress env; harness B1; G0 cells | gates commit (flagged) lands first; G2-precision |
| 2 | G1 (replay vs naive) and fp16 noise floor | G2 coverage screen part 2 (nulls; branches) | G0: nine cells incl. LU-KV + EA 0.75/0.875, EA 0.875, KVzip, KVzip+ | **G0, G1, G2** |
| 3 | G1b with planted faults F1–F8 | G3b relay split pilot (pool G) | G4-residual pilot (8 cells) + Step 0 pilot | **G1b, G3b** |
| 4 | G3 organisms O1–O3 and power pilot (pool G) | G3 secondary concentration checks with nulls (half B of pool G) | spare / reruns | **G3 (pilot), G4-residual** |
| 5 | Buffer; decision meeting with the venue trigger | | | decision |

Why G1b and G3b sit between G2 and G3: the G3 pilot depends on both (G1b certifies the oracle that
G3's restoration uses; G3b fixes the row set). G4-residual (week 3) defines the residual cells
that G3's primary test uses. Nothing else (no method work, no G6–G8) sits between G0/G1 and G2/G3.

**The decisive held-out G3 test is no longer in Phase 0**: Phase 0 runs only the G3 pilot
(organisms, instrument validation, power), with three outcomes (spec §3.2); the decisive test runs on
pool P in Phase 1.

Out of Phase 0 (council): the full rival factorial, KeyDiff × Afterglow, LU-KV curve regeneration,
construction (b) of the old G2, P3 GPU work; G6 (fork B) deferred; G7, G8 out.

| Phase (weeks) | Blocks built | Gates decided |
|---|---|---|
| 0 (1–5) | B0, B1 (with B1-TF), B2 (the presses G0 and G1b use, the four pilot arms, rival-repair runner, Step 0), B3 (segment-aware), B4 (released only), B5 (G3b, Rec_h, Axis-2 pilot), B7 (gates) | per the Phase 0 schedule above |
| 1 (5–10) | B2 residual table (pool P); B5 decisive held-out Axis-2 test (pool P); B4 targeted discovery, only if run | G3 (decisive test) |
| 2 (8–14) | B2 main matrix of the 8 baselines on pool P, after the freeze commit; B6 fork B, only if run (optional, deferred); fork A withdrawn | — |
| 3 (14–18) | B2 appendix baselines (SubKV, GraphEviction, KeyDiff); ablations (any ablation that picks a design runs on pool G or D); second model through B4–B5 (B6 only if fork B runs) | — |

---

## 8. Conventions

- **Precision:** model in fp16; KL, softmax over the vocabulary, score accumulation and statistics
  in fp32.
- **Budgets:** always "fraction removed" $R$; protected sink/recent tokens count inside the budget
  for every method.
- **Regimes:** question hidden by default; question visible in separate tables.
- **Seeds:** fixed per run and logged; three seeds for anything stochastic (random baselines,
  Leiden, sampling of knockout candidates).
- **Configs:** one YAML per experiment under `configs/`; no hyperparameter is tuned on a reported
  benchmark.
- **Tests:** each block ships unit tests on a small model (e.g. a 2-layer Llama-shaped config) that
  run on CPU; replay correctness (G1) is also a test.

## 9. Decisions left for implementation time

- Package name (`stark/` is a placeholder).
- Where large artifacts are backed up (oracle maps, attribution incidence).
- Whether KVPress and neuron-communities are pip-pinned or vendored as git submodules.
- Number of functions $|F|$ and heads per function $m$ — only if the FunctionSet is revived (fork B
  or a fork-A successor); fixed on pool G (spec §2.6), not here.
- A ≥ 128 GB Linux host for the census (B0; owner to confirm, spec §8).
- Unset quantities (spec §3.2, §8, §10.1, §10.2, §10.3); a gate that uses one cannot be evaluated until
  it is set. An open choice that has no event of its own is unset (set by the owner in a flagged
  commit before the run it governs, and before pool P opens if it affects pool P) (spec §10.2
  R48; gates.yaml `global_rules.default_event`):
  - Smoke test: the top-5 agreement rate of the fp16-vs-fp32 gradient check, and the G1b anchor
    tolerance (for example a per-row KL bound plus argmax agreement; gates.yaml
    `G1b_oracle_equals_harness.anchor.tolerance`): unset (set by the owner in a flagged commit
    before the smoke test) (B0, B1; spec §10.2 R45, R50).
  - G2 coverage floor and the primary coverage statistic (named with the floor): unset (set by the
    owner in a flagged commit before any G2 result); also the G2 null-failure criterion (when a null counts as failing; `G2_coverage.null_failure_criterion`; erratum E4): unset (set by the owner in a flagged commit before any G2 result); the branches, drafted in gates.yaml
    (`G2_coverage.branches`), are signed in the same commit (spec §10.1 R25, §10.2 R50).
  - Axis-2 δ, recovery floor, r*-selection rule (r* council default 32) and band-placement rule:
    unset (set by the owner in a flagged commit before the G3 pilot runs, week 4); explicit pilot
    values are allowed, and any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5)
    (B5; spec §10.2 R41).
  - Axis-2 primary band, in which the headline verdict is read (gates.yaml
    `G3_mediation.phase1_decisive.decision.primary_band`): unset (set by the owner in a flagged
    commit before the G3 pilot runs, week 4), declared with the band-placement rule (B5; spec
    §10.3 R53).
  - Axis-2 strata and source of n: unset (set by the owner in a flagged commit before pool P
    opens) (B5).
  - G3-concentration: what a failure of its positive control means, and whether it runs after a
    G2 fail: unset (set by the owner in a flagged commit before G3-concentration runs, Phase 0
    week 4) (B5; spec §10.2 R48).
  - Venue-trigger rules (gates.yaml `G4_residual.venue_trigger`): the margin over the noise
    floor; how "reachable n" is computed from the power pilot, including the power rule of the G3
    pilot (target power, α, effect size; `G3_mediation.phase0_pilot.power_rule`) and the per-item
    ΔNLL margin above the fp16 floor (`G3_mediation.phase1_decisive.item_margin_over_fp16_floor`;
    council proposal: 3 × the floor at the m-row tail shape) (spec §10.2 R40, which supersedes
    §10.1 R21's "before the G3 pilot"); the Axis-2 item set and the rule for cells whose best
    rival B3 cannot label (`axis2_item_set`, `unlabellable_best_rival_cells`; reachable n is
    computed under them; B5; spec §10.3 R52); whether a residual seen only after the move
    counts for item (i) (`post_move_residual_counts`; spec §10.2 R42); what counts as a "testable
    neuron arm"; what counts as a task family (proposal: RULER's own task categories, from memory,
    to be checked against the RULER paper); how cells are aggregated for item (ii); and the move's
    order (`G4_residual.move_order`; lead proposal: 0.9375 removal, then the 16k branch on pool
    G's 16k items only if still empty; LongBench is pool-P reporting only, spec §10.2 R46): unset
    (set by the owner in a flagged commit before the G4-residual pilot runs, week 3). The pilots
    supply the values; the decision meeting only applies the rules (spec §10.1 R19, R20). A
    trigger that cannot be evaluated has not held (spec §10.3 R60;
    `G4_residual.venue_trigger.evaluability`).
  - The residual's endpoint and unit (per-sub-task task-score points or per-item answer-token
    ΔNLL), the noise floor's definition and measurement procedure, and the form of the per-item
    margin relative to the floor (gates.yaml
    `G4_residual.venue_trigger.residual_endpoint_and_floor`): trigger rules, unset (set by the
    owner in a flagged commit before the floor is measured, week 2), i.e. in the week-1 gates
    commit (B2, B7; spec §10.2 R44, §10.3 R51, which supersedes R44's event for these).
  - n_max, the same quantity as the venue trigger's "reachable n" (gates.yaml
    `G3_mediation.phase1_decisive.n_max`, `G4_residual.venue_trigger.reachable_n`): computed under
    the trigger rules above from the pilots; unset (set by the owner in a flagged commit before
    the decision meeting, week 5); pool P's n_max is that signed value (spec §10.2 R40).
  - Best-rival selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie
    rule; gates.yaml `G4_residual.best_rival_selection_rule`): unset (set by the owner in a
    flagged commit before the G4-residual pilot runs, week 3) (spec §10.1 R23).
  - Step 0 search procedure, and the share of an item's damage the search must recover
    (gates.yaml `G4_residual.step0.recoverable_share`): unset (set by the owner in a flagged
    commit before Phase 0 week 3) (spec §10.1 R24).
  - G1 margin over attention × ‖W_O v‖ on the top-1% stratum:
    unset (set by the owner in a flagged commit before G1 runs).
  - Axis-1 (b)/(c) margin on the QA 2×2 (gates.yaml `G4_residual.axis1_b_vs_c_margin`):
    unset (set by the owner in a flagged commit before pool P opens).
  - Afterglow overlap tolerances for the γ = 1e-3 planted fault and the no-op fault (gates.yaml
    `G4_residual.afterglow_wrapper.overlap_tolerance`; the no-op rule is
    `G4_residual.afterglow_wrapper.noop_fault`): unset (set by the owner in a flagged commit
    before the Afterglow wrapper runs, Phase 1) (spec §10 R5, §10.1 R26).
  - Primary definition of the retrieval-head set R of the secondary taxonomy (B2): unset (set by
    the owner in a flagged commit before the Phase 1 residual table runs) (spec §10.1 R34).
- Choices added by the Stage 5 review of this file, or routed by it where the plan documents
  differ (an in-project AI reading, not peer review; flagged to the lead; not in the spec or
  gates.yaml):
  - Step 0: the search may not be seeded with, or select among, the LU-KV + EA keep-set, so that
    its positive control can fail; fixed in the same flagged commit as the search procedure,
    before Phase 0 week 3 (B2).
  - The in-context-copy planted case (zero only the community's in-band neurons, or exempt it
    from the band limit of layers ≤ 25): unset (set by the owner in a flagged commit before the
    G3 pilot runs) (B5).
- Items this review had routed to the lead, now resolved in spec §10.1 and §10.3 (the rule stands
  in the block named): the Behavior-Preserving appendix check (R28, B2); the pool of the reported
  multi-query SQuAD / IFEval runs (R30, B1); the condition for building the head → community
  map B (R29, B4, B5); the smoke-test prefill bounds (R32, B0); the rule for a cell whose best
  rival B3 may not label and the Axis-2 item set, now trigger rules set before the G4-residual
  pilot runs, week 3 (R52, B5, B7; the options listed in B5 remain this review's).
