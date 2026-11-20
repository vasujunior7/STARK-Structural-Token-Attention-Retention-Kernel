# STARK v2 — Implementation Architecture

Date: 2026-11-20. Block-by-block design of the system described in `RECOMMENDED_DIRECTION.md` and
scheduled in `EXPERIMENTAL_PLAN.md`. Nothing here is built yet. Interfaces are **proposed**
signatures for implementation, not existing code.

Hardware target throughout: 3–4 × V100 32 GB — fp16, PyTorch `sdpa` attention, no FlashAttention,
one 8B model per card.

---

## 1. Overview

```
 OFFLINE  (once per model)
 ------------------------------------------------------------------------------------
   released Goodfire dictionary
              |
              v
   [B4 Communities] -----> [B5 Read paths] -----> FunctionSet  (F, B, mu, Sigma, pi)
          ^                       ^                                   |
          | context-necessary     | knockout labels                   |
          | positions             |                                   |
   [B3 Oracle: cached-prefix replay, knockout KL, set tests] <-----+  |
                                                                   |  |
 ONLINE  (per request)                                             |  |
 ----------------------------------------------------------------- | -|-------------
                                                                   |  v
   prompt --> prefill --> [B6 score] --> keep top-k --> prune cache --> decode --> answer
              \______ B1 Harness (KVPress) + B2 Baselines as presses ______/
                                                                   |
 EVALUATION                                                        | keep-sets, outputs
 ----------------------------------------------------------------- v -----------------
   [B7 Analysis: task metrics, oracle agreement, damage by function, gates G0-G8]
```

```mermaid
flowchart TB
    subgraph OFF["OFFLINE — once per model"]
        GF[("Goodfire released<br/>dictionary")]
        B4["B4 Communities<br/>re-test · targeted discovery"]
        B3["B3 Oracle<br/>cached replay · knockout KL"]
        B5["B5 Read paths<br/>value side · query side · restoration"]
        FS[("FunctionSet<br/>F · B · μ · Σ · π")]
        GF --> B4
        B3 -- "context-necessary positions" --> B4
        B4 -- "communities" --> B5
        B3 -- "knockout labels" --> B5
        B5 --> FS
    end

    subgraph ON["ONLINE — per request (KVPress)"]
        P0["prompt"] --> P1["prefill, fp16, sdpa"]
        P1 --> B6["B6 Scoring press<br/>fork A / fork B"]
        B6 --> P2["keep top-k per KV group"]
        P2 --> P3["prune cache"]
        P3 --> P4["decode"]
        P4 --> P5["answer"]
    end

    subgraph EV["EVALUATION"]
        B1["B1 Harness<br/>runs · budgets · logging"]
        B2["B2 Baselines<br/>as presses"]
        B7["B7 Analysis<br/>metrics · gates G0–G8"]
    end

    FS --> B6
    B2 -. "same interface" .-> B6
    B1 --> ON
    P5 --> B7
    P2 -- "keep-sets" --> B3
    B3 --> B7
    B5 --> B7
```

| Block | Purpose | Main output |
|---|---|---|
| **B0** Environment | Pinned environment; V100 smoke test | `smoke_report.json` (measured unit costs) |
| **B1** Harness | Run any press on any benchmark under a stated regime and budget; log everything | `results/<run_id>/` |
| **B2** Baselines | Published methods as presses with one interface | press classes |
| **B3** Oracle | Causal ground truth: damage from removing cache entries | knockout labels, first-order maps, set-test results |
| **B4** Communities | Functional units: released dictionary, re-tests, targeted discovery | `dictionary.json`, `certification.parquet` |
| **B5** Read paths | Which communities read the cache, through which heads; damage by function | `FunctionSet`, analysis tables |
| **B6** Scores | The methods: fork A, fork B, controls | press classes |
| **B7** Analysis | Statistics, gates, tables, figures | `gates.json`, paper tables |

---

## 2. What changes from v1

| | v1 (current repo) | v2 (this design) |
|---|---|---|
| Unit of eviction | one global set of token positions | entries per (position, layer, KV group) |
| Signal | one middle layer, head-averaged, full N×N attention | per layer and head, never materialises N×N |
| Eviction | none; kept tokens re-joined as text | physical pruning of the cache, then decoding |
| Metric | answer string present in kept text | benchmark-native scores from generated answers |
| Interpretability | none | neuron communities linked to cache entries |
| Baselines | simplified re-implementations | KVPress implementations, validated against published cells |
| Logging | summary table, logs lost | per-sample outputs, config, seed, commits for every run |
| v1 code | — | kept unchanged as the source for two baselines (SubKV, GraphEviction) |

---

## 3. Repository layout

```
STARK/
├── research/                 plans and analyses (this file)
├── stark/                    NEW package
│   ├── env/                  B0  environment checks, smoke test
│   ├── harness/              B1  runner, regimes, budgets, datasets, logging
│   ├── baselines/            B2  presses not in KVPress + ports of v1 methods
│   ├── oracle/               B3  cached-prefix replay, knockouts, set tests
│   ├── communities/          B4  dictionary I/O, re-tests, targeted discovery
│   ├── paths/                B5  attribution, context dependence, restoration, FunctionSet
│   ├── scores/               B6  fork A, fork B, proxies, reader ladder
│   └── analysis/             B7  statistics, gates, tables, figures
├── configs/                  YAML run configurations (one file per experiment)
├── tests/                    unit tests (existing + new)
├── artifacts/                git-ignored: dictionaries, FunctionSets, oracle labels
├── results/                  tracked: config, metrics, compressed per-sample outputs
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
    A["nvidia-smi<br/>cards free?"] --> B["load model<br/>fp16, sdpa"]
    B --> C["prefill 4k / 8k / 16k / 32k<br/>peak memory"]
    B --> D["s / sample<br/>RULER-4k, LongBench"]
    B --> E["fp16 vs fp32<br/>50 samples, 2 cards"]
    B --> F["Goodfire replay +<br/>attribution backward<br/>fits in 32 GB?"]
    B --> G["knockouts / s<br/>at 8k"]
    C & D & E & F & G --> R[("smoke_report.json")]
```

- **Inputs:** model id, card ids.
- **Output:** `smoke_report.json` — replaces every estimate in `EXPERIMENTAL_PLAN.md` §9; decides
  the second model (fp16 safety) and the maximum context length.
- **Interface:** `python -m stark.env.smoke --model <id> --gpus 0,1`
- **Feeds:** G0 tolerance; all compute planning.

### B1 — Harness

```mermaid
flowchart LR
    CFG[("configs/*.yaml")] --> RUN["runner"]
    DS["datasets<br/>RULER · LongBench · SCBench<br/>multi-query SQuAD · IFEval"] --> RUN
    PR["press<br/>B2 or B6"] --> RUN
    RUN --> REG{"regime"}
    REG -- "question hidden<br/>(default)" --> QH["compress context,<br/>then append question"]
    REG -- "question visible" --> QV["compress context<br/>+ question"]
    QH & QV --> BUD{"budget mode"}
    BUD -- "uniform physical" --> U["equal entries per KV group<br/>(dense tensor)"]
    BUD -- "global masked" --> G["non-uniform via<br/>KVPress attention patch"]
    U & G --> GEN["generate, greedy"]
    GEN --> SC["benchmark scorer"]
    SC --> LOG[("results/run_id/<br/>config · env · samples · metrics")]
```

**Proposed interface**

```python
@dataclass
class RunConfig:
    model: str                      # "meta-llama/Llama-3.1-8B-Instruct"
    dtype: str = "float16"          # V100: no native bf16
    attn_impl: str = "sdpa"         # V100: no FlashAttention-2
    benchmark: str                  # "ruler", "longbench", ...
    context_len: int                # 4096, 16384, ...
    n_samples: int | None           # None = full; 1300 for RULER sweeps
    press: str                      # registry name
    press_kwargs: dict
    compression_ratio: float        # fraction REMOVED
    question_visible: bool = False
    budget_mode: str = "uniform_physical"   # or "global_masked"
    protected: dict = field(default_factory=lambda: {"sink": 4, "recent": 0})  # counted in budget
    seed: int = 0

def run(cfg: RunConfig) -> Path:   # returns results/<run_id>/
```

Every run writes: resolved config, git commit, KVPress and neuron-communities commits, GPU name,
driver and CUDA versions, dtype, seed, per-sample prompt hash / output / score, aggregate metrics,
peak memory, wall time.

- **Reuse:** KVPress `KVPressTextGenerationPipeline` and its `evaluation/` scorers; `data/*.jsonl`.
- **Feeds:** G0 (six leaderboard cells), all end-task results.

### B2 — Baselines

```mermaid
flowchart LR
    subgraph KVP["from KVPress (pinned)"]
        K1["KVzip · KVzip+ · KVgrad · KVzap"]
        K2["Expected Attention · KeyDiff · Knorm · TOVA"]
        K3["SnapKV · PyramidKV · Ada-KV · ChunkKV"]
        K4["DropKV · CriticalKV · DuoAttention<br/>StreamingLLM · random"]
    end
    subgraph NEW["re-implemented here"]
        N1["Behavior-Preserving KV<br/>(no official code)"]
        N2["CAOTE · LaProx"]
        N3["HeadKV · CAKE"]
        N4["EchoPress port"]
    end
    subgraph V1["ported from v1"]
        S1["SubKV"]
        S2["GraphEviction<br/>(fix weight-as-distance)"]
    end
    KVP & NEW & V1 --> IF["common press interface<br/>score(module, hidden, keys, values, attn, kw)<br/>→ scores [batch, kv_groups, seq]"]
    NEW --> VAL["validate on 2 cells<br/>of the original paper"]
```

- **Interface:** KVPress `ScorerPress.score(module, hidden_states, keys, values, attentions,
  kwargs) -> Tensor[batch, kv_heads, seq]` for scoring methods; `BasePress` for methods that also
  change selection (Behavior-Preserving's mask refinement, SubKV's atomic communities).
- **V100:** all KVPress presses run under `sdpa` except `ObservedAttentionPress` (H2O-style) and
  `KVComposePress`, which need `eager` (full N×N) → short contexts only. Use KVPress's KVzip, not
  the official repo (needs FlashAttention).
- **Feeds:** G0, every comparison table.

### B3 — Oracle

```mermaid
flowchart TB
    CTX["context + target tokens"] --> PF["prefill once<br/>keep full-context K, V"]
    PF --> RP["cached-prefix replay<br/>(extends Goodfire CachedTail)"]
    M[("keep-mask M<br/>[positions × layers × KV groups]")] --> RP
    RP --> KL["D_T(M) = mean KL(full ‖ masked)<br/>over target tokens, fp32"]
    KL --> EX["exact knockouts<br/>single entries · positions · keep-sets"]
    PF --> FO["first-order map<br/>∂NLL/∂β_e at β = 1<br/>(one backward pass)"]
    EX --> CMP["G1: first-order vs exact"]
    FO --> CMP
    KL --> ST["set tests<br/>sufficient: D(S) ≤ 0.2<br/>necessary: D(S̄) ≥ 0.7<br/>context-necessary: D(∅) ≥ 0.7"]
    EX & FO & ST --> OUT[("artifacts/oracle/model/<br/>labels · maps · set tests")]
```

**Proposed interface**

```python
class CacheReplay:
    def __init__(self, model, context_ids, target_ids, split_layer: int = 0): ...
    def kl(self, keep: BoolTensor) -> float                 # keep: [N, L, G]; fp32 KL
    def knockout(self, entries: list[tuple[int, int, int]]) -> Tensor   # one KL per entry
    def first_order_map(self) -> Tensor                      # [N, L, G]
    def restore(self, keep: BoolTensor, neurons: list[tuple[int, int]]) -> float
        # KL under `keep` with these neurons' activations reset to full-cache values (for B5)

def set_tests(replay: CacheReplay, keep: BoolTensor) -> dict[str, float | bool]
```

- **Reuse:** Goodfire `tail.py` (`CachedTail.precompute`, `step_logits`, `context_valid`),
  extended from one mask for all layers to a mask per (layer, KV group) and to multi-token targets.
- **V100:** contexts ≤ 8k; target tail and KL in fp32; throughput measured in B0.
- **Feeds:** G1, G3–G6; all of C2.

### B4 — Communities

```mermaid
flowchart TB
    subgraph REL["Released dictionary (Llama-3.1-8B base)"]
        R1[("1,941 communities<br/>neurons · hubs · spans")] --> R2["G2a: re-test on base, fp16"]
        R2 --> R3["G2b: re-test on Instruct"]
    end
    subgraph TGT["Targeted discovery (Instruct; second model)"]
        T1["corpus prompts ≤ 4k"] --> T2["keep context-necessary positions<br/>(B3: KL ≥ 0.7 when distant context masked)"]
        T2 --> T3["attribution harvest<br/>|h · ∂log p/∂h|, top-5 per layer"]
        T3 --> T4["co-attribution graph<br/>popularity-preserving null → z"]
        T4 --> T5["CPM-Leiden<br/>γ ∈ {64, 256, 1024}"]
        T5 --> T6["flag context readers<br/>(B5 long-range share)"]
        T6 --> T7["certify flagged only<br/>necessity · sufficiency · layer-necessity"]
    end
    R3 --> D[("artifacts/communities/model/<br/>dictionary.json · certification.parquet")]
    T7 --> D
```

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
def retest(model, comms, prompts, dtype) -> pd.DataFrame
def targeted_discovery(model, corpus, n_prompts, replay_factory) -> list[Community]
```

- **Reuse:** Goodfire `neuron-communities` pipeline (harvest, census, Leiden, eval); our addition
  is the context-necessary prompt filter and certify-flagged-only.
- **V100:** attribution backward in fp16 with loss scaling, fp32 tail if gradients underflow;
  graph construction needs ≈ 50–100 GB host RAM.
- **Feeds:** G2a, G2b; C1.

### B5 — Read paths

```mermaid
flowchart TB
    IN1[("communities")] --> ACT["active at t?<br/>(necessity at t)"]
    IN2["replayed target positions"] --> ACT
    ACT --> VS["value side<br/>entry e → neuron n<br/>α · (κ·w_in)ᵀ W_O v"]
    ACT --> QS["query side<br/>neuron n → logit on key i<br/>a_n · (R W_Q w_out)ᵀ k / √d"]
    VS --> CD["context dependence<br/>share from positions > Δ back"]
    QS --> HM["head → community map B"]
    CD --> CR{"context reader?<br/>+ causal check:<br/>mask distant context"}
    CR -- yes --> F[("context-reading set F")]
    F --> REC["damage by function<br/>Rec_f(M) via B3.restore"]
    F --> QST["query statistics μ_f, Σ_f<br/>at generation positions"]
    HM --> FS[("FunctionSet")]
    F --> FS
    QST --> FS
    REC --> TAB["C1 tables: which functions<br/>each method starves"]
```

**Proposed interface**

```python
def value_side(replay, t: int, comms) -> Tensor        # [entries, communities]
def query_side(replay, t: int, comms) -> Tensor        # [heads, keys, communities]
def context_dependence(replay, comms, delta: int) -> pd.DataFrame
def damage_by_function(replay, keep: BoolTensor, F) -> dict[str, float]   # Rec_f

@dataclass
class FunctionSet:
    functions: list[str]          # ids of context-reading communities, |F| ≈ 8–32
    head_weight: Tensor           # B: [L, H, F]
    top_heads: Tensor             # [F, m] indices of (layer, head)
    mu: Tensor                    # [F, m, d_h]   pre-RoPE query means
    sigma: Tensor                 # [F, m, d_h, d_h]
    prior: Tensor                 # π: [F]
    q_static: Tensor | None       # optional (4.2) matrices [L, H, d_h, d_h]
```

- **Exact vs. approximate:** exact for logit and pre-activation decompositions given the
  full-cache run; first-order through softmax, SiLU and renormalisation; later-attention paths
  ignored. Share of true damage explained is reported per layer (G6).
- **Feeds:** G3, G5; C1; the FunctionSet that B6 loads.

### B6 — Scores (the methods)

```mermaid
flowchart LR
    subgraph A["Fork A — function-conditioned demand (question hidden)"]
        A1["keys, values<br/>(layer ℓ)"] --> A2["host score<br/>Expected Attention · EchoPress · KVzip"]
        A1 --> A3["per function f, top heads:<br/>ẑ = exp(μ̄ᵀk/√d + kᵀΣ̄k / 2d)"]
        A3 --> A4["max over f, h of<br/>π_f · B · α̂ · ‖W_O v‖"]
        A2 & A4 --> A5["rank-normalise<br/>max(host, λ·function)"]
    end
    subgraph B["Fork B — neuron-mediated path (question visible)"]
        B1["removed term<br/>α/(1−α) · (v̄ − v)"] --> B2["readout Γ = W_K J · (I + Σ_n w_out κ w_inᵀ) · W_O"]
        B2 --> B3["logit-space KL<br/>per candidate"]
    end
    subgraph C["Controls"]
        C1["proxies: offline Gaussian · long-range Gaussian<br/>query clusters · head weights only"]
        C2["reader ladder R0–R7"]
    end
    A5 --> S[("scores [batch, kv_groups, seq]")]
    B3 --> S
    C1 & C2 --> S
```

**Proposed interface**

```python
class FunctionDemandPress(ScorerPress):          # fork A
    host: ScorerPress
    function_set: FunctionSet
    lam: float = 1.0
    def score(self, module, hidden_states, keys, values, attentions, kwargs) -> Tensor

class NeuronPathPress(BasePress):                 # fork B; extends Behavior-Preserving KV
    readers: str = "community"   # "none" | "all" | "random" | "attributed" | "community"
    top_k_tokens: int = 256

class ProxyDemandPress(ScorerPress):              # G5 controls
    mode: str                    # "offline_gaussian" | "longrange_gaussian" | "clusters" | "heads_only"
```

- **Fork A cost:** ≈ +25% of Expected Attention's scoring; no extra forward pass.
- **Fork B cost:** same per-candidate cost as Behavior-Preserving KV; Γ built once per scoring
  position.
- **Feeds:** G4–G6; main tables.

### B7 — Analysis

```mermaid
flowchart LR
    R[("results/*")] --> ST["paired bootstrap 95% CI<br/>per sub-task and average"]
    O[("oracle labels")] --> AG["oracle agreement<br/>Spearman · precision@k · sufficiency"]
    FN[("Rec_f tables")] --> DF["damage by function<br/>× method × budget"]
    TH[("configs/gates.yaml<br/>thresholds fixed in advance")] --> GT["gate evaluator G0–G8"]
    ST & AG & DF --> GT
    GT --> DEC[("gates.json → outcome map")]
    ST & AG & DF --> TB["tables · figures"]
```

- Thresholds live in `configs/gates.yaml` and are committed **before** any gated result is run.
- Outputs feed the Phase 0 decision (`RECOMMENDED_DIRECTION.md` §6).

---

## 5. One request, end to end (fork A, question hidden)

```mermaid
sequenceDiagram
    participant H as B1 Harness
    participant M as Model (fp16, sdpa)
    participant P as B6 FunctionDemandPress
    participant FS as FunctionSet (B5)
    H->>M: prefill(context) with press hooks attached
    loop every layer ℓ
        M->>P: forward hook: keys, values, hidden states
        P->>FS: μ_f, Σ_f, B, π for layer ℓ
        P->>P: host score, function score, combine
        P->>M: keep top (1−R)·N entries per KV group
    end
    H->>M: append question, generate (greedy)
    M-->>H: answer tokens
    H->>H: score answer, log sample, peak memory, time
```

---

## 6. Artifacts and schemas

| Artifact | Producer → consumer | Format | Location |
|---|---|---|---|
| `smoke_report.json` | B0 → planning, B1 | JSON | `results/smoke/` |
| Run outputs | B1 → B7 | `config.yaml`, `env.json`, `samples.jsonl.gz`, `metrics.json` | `results/<run_id>/` (tracked) |
| Oracle labels | B3 → B5, B7 | `.pt` per context: exact knockouts, first-order map, set tests | `artifacts/oracle/<model>/` |
| Community dictionary | B4 → B5 | `dictionary.json`, `certification.parquet` | `artifacts/communities/<model>/` |
| FunctionSet | B5 → B6 | `.pt` (tensors) + `.json` (ids, provenance) | `artifacts/functions/<model>/` |
| Gate decisions | B7 → Phase 0 decision | `gates.json` | `results/gates/` |

Every artifact records the model, dtype, git commit and the config that produced it.

---

## 7. Build order and gates

```mermaid
flowchart TB
    S0["B0 smoke test"] --> S1["B1 harness"]
    S1 --> G0{"G0<br/>leaderboard cells"}
    G0 -- pass --> S2["B2 baselines"]
    G0 -- pass --> S3["B3 oracle"]
    S3 --> G1{"G1<br/>replay correct"}
    G1 -- pass --> S4["B4 communities"]
    S4 --> G2{"G2a / G2b<br/>fp16 · Instruct"}
    G2 -- pass --> S5["B5 read paths"]
    S5 --> G3{"G3<br/>concentration"}
    G3 -- fail --> X1["C2 benchmark only"]
    G3 -- pass --> G4{"G4 · G5<br/>fork A"}
    G3 -- pass --> G6{"G6<br/>fork B"}
    S2 --> G6
    G4 -- pass --> SA["B6 fork A"]
    G6 -- pass --> SB["B6 fork B"]
    G4 -- fail --> X2["drop fork A"]
    G6 -- fail --> X3["drop fork B"]
    SA & SB --> S7["B7 main matrix · ablations"]
    X2 & X3 --> S7
```

| Phase (weeks) | Blocks built | Gates decided |
|---|---|---|
| 0 (1–5) | B0, B1, B3, B4 (released only), B5 (pilot), B2 (core), B7 (gates) | G0–G8 |
| 1 (5–10) | B4 targeted discovery, B5 full | — |
| 2 (8–14) | B6 surviving fork(s) | — |
| 3 (14–18) | B2 remaining baselines; second model through B4–B6 | — |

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
- Exact number of functions $|F|$ and heads per function $m$ — set from B5 results, not here.
