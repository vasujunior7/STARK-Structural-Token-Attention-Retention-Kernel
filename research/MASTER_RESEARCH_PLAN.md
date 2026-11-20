# Master Research Plan

Date: 2026-11-20. Consolidates the eight documents in this directory. Read this one first.

| Document | Content |
|---|---|
| `REPOSITORY_AUDIT.md` | What the repo implements and what its numbers mean |
| `GOODFIRE_ANALYSIS.md` | Neuron Communities and the Neuron Atlas: methods, limits, what transfers |
| `KV_CACHE_SOTA.md` | Methods, formulas, benchmark numbers, documented weaknesses, gaps |
| `RESEARCH_HYPOTHESES.md` | Ten hypotheses with verdicts |
| `NOVELTY_AUDIT.md` | Closest prior work, comparison table, reviewer objections |
| `RECOMMENDED_DIRECTION.md` | Thesis, exact method, Phase 0 gates |
| `EXPERIMENTAL_PLAN.md` | Models, data, baselines, metrics, ablations, compute, criteria |
| `ARCHITECTURE.md` | Block-by-block implementation design (B0–B7), diagrams, interfaces, build order |
| `PUBLICATION_STRATEGY.md` | Venues and deadlines |
| `NOTES.md` | Running log: what was checked, by whom, against which source |

---

## 1. Where the project stands

**What exists** (`REPOSITORY_AUDIT.md`)
- A prototype that builds a graph over 32-token chunks from one layer's attention, runs Louvain,
  and keeps or drops whole clusters ("SubKV"); a betweenness variant; simplified baselines; a demo.
- 22 passing unit tests of data structures and selection logic.

**What does not exist**
- Real KV-cache eviction. No code edits `past_key_values`; no policy acts per layer or head.
- Generation-based evaluation. Reported "accuracy" is whether the answer string survives in the
  kept text, with context cut to 2,000 tokens.
- Any neuron-level, MLP or interpretability code.
- Run logs. They were on a remote server and cannot be recovered.

**What follows**
- No empirical claim about task quality under eviction is currently validated.
- Differences between SubKV and the SnapKV stand-in (0.5–1.0 points at n = 200) are within noise.
- The manuscript states things the code does not do (a decoding metric, a scoring formula, a
  latency table, proportional allocation). These must be removed before anything is submitted.
- The Goodfire-inspired direction starts from zero and is unconstrained by existing code.

---

## 2. What the field looks like

**Goodfire** (`GOODFIRE_ANALYSIS.md`)
- Neuron communities are small sets of MLP neurons, found by attribution co-occurrence and
  CPM-Leiden, shown necessary and sufficient for next-token predictions — at the predicting
  position only, on Llama-3.1-8B base, covering ≈10% of held-out prompts.
- They need a gradient to find. Activation alone did not find them.
- 1,941 communities with neuron IDs are public, and the code includes a cached-prefix replay
  harness directly usable for cache knockouts.
- Nothing in the work connects communities to past positions, attention heads, or caches.

**KV-cache eviction** (`KV_CACHE_SOTA.md`)
- Two regimes. Question hidden: reconstruction scoring (KVzip family) leads; cheap estimators
  collapse above 75% removed (Expected Attention 45.13 vs KVzip 92.80 at 87.5% removed, RULER-4k,
  Llama-3.1-8B-Instruct). Question visible: output-aware scoring leads; Behavior-Preserving KV is
  the bar.
- Method families fail on different sub-tasks — reconstruction on aggregation, attention
  estimators on needle retrieval — with no published explanation.
- Best-documented weakness: not knowing future queries. Asserted but unmeasured: redundancy among
  kept entries, cross-layer dependency. Not studied at all: which internal functions eviction
  breaks.
- Evaluation is fragile: question visibility, masking versus real eviction, and incomparable
  anchors each move results by tens of points.

**Novelty** (`NOVELTY_AUDIT.md`)
- The existing SubKV idea has concurrent near-neighbours (CommunityKV, PRKV, ChunkKV).
- "Downstream-aware payload", "mixture of future queries", "knockout oracle", "functional head
  budgets" and "learned predictor" are each already published in some form.
- Not found in KV-cache work: decomposing eviction damage over causally validated neuron groups;
  linking communities to cache entries across positions; conditioning a future-query estimate on
  interpretable functional units; the MLP-neuron path in output-aware scoring.
- Caveat: the attribution technique behind the first two is established in interpretability
  (neuron circuits across positions; attribution graphs). The novelty is the application, and the
  interpretability literature was searched only narrowly.

---

## 3. The proposal

**Thesis.** A cache entry matters to the extent that some future computation reads it. Those
computations are a small number of identifiable functions — neuron communities that read distant
context through specific heads. Eviction methods differ in which functions they protect.

**Contributions**

| | Contribution | Status |
|---|---|---|
| C1 | Functional read paths: context-reading communities, their head interfaces, and a decomposition of every method's damage by function | lead; publishable alone |
| C2 | Causal knockout benchmark of eviction scores at entry granularity | instrument |
| C3 | Function-conditioned demand for unseen queries (extends Expected Attention; hosted on Expected Attention / EchoPress / KVzip) | gated method fork A |
| C4 | Neuron-mediated path term (extends Behavior-Preserving KV) | gated method fork B |

**The bridge.** Two exact linear decompositions connect a community at the predicting position to
a cached entry at a past position: which keys the community's neurons request (query side), and
which values they consume (value side). See `RECOMMENDED_DIRECTION.md` §2 for the diagram and
equations, and for what is exact versus approximate.

**What decides the method.** A five-week pilot with nine gates (G0–G8) and pre-declared
thresholds. Outcomes:

| Result | Paper |
|---|---|
| Functions concentrated; fork A passes | Analysis + function-conditioned score (question hidden) |
| Functions concentrated; only fork B passes | Analysis + neuron-mediated extension (question visible) |
| Functions concentrated; neither fork passes | Analysis paper: what eviction breaks |
| Functions not concentrated | Benchmark only, or stop and reconsider |

**What the interpretability does.** It is the selection mechanism in both forks (function-specific
terms in the score), the explanation of baseline failures in C1, and the subject of the controls
that could remove it from the claim.

---

## 4. Roadmap

Start: 23 Nov 2026. Each step lists its deliverable and what blocks the next step.

### Phase 0 — Smoke test, harness, oracle, gates (weeks 1–5)

| # | Step | Deliverable | Blocks |
|---|---|---|---|
| 0.0 | **V100 smoke test** (half a day): peak memory at 4k–32k with `sdpa`; seconds per sample; fp16 vs. fp32; whether Goodfire's replay and attribution pass fit in 32 GB; knockout throughput (`EXPERIMENTAL_PLAN.md` §0) | measured unit costs; choice of second model | every compute estimate |
| 0.1 | Correct the record: mark the old results as a retention proxy in `README.md` and the results file; do not circulate the old PDF | cleaned repo text | — |
| 0.2 | Install KVPress at a pinned commit; set up `results/` logging | reproducible environment | everything |
| 0.3 | fp16-vs-fp32 check, then reproduce six leaderboard cells on Llama-3.1-8B-Instruct | **G0** | everything |
| 0.4 | Port SubKV and GraphEviction to KVPress presses with real eviction; run once | honest internal baseline | — |
| 0.5 | Re-implement Behavior-Preserving KV; validate on two cells of its table | question-visible bar | G6 |
| 0.6 | Mask-aware cached-prefix replay; correctness tests | **G1** | G3–G8 |
| 0.7 | Build the 300-context oracle set; exact and first-order knockouts | labels | G3–G8 |
| 0.8 | Load released communities; re-test on the base model in fp16, then on Instruct | **G2a, G2b** | G3 |
| 0.9 | Read-path attribution; context dependence; restoration tests | **G3** | forks |
| 0.10 | Routing ceiling; function-conditioned vs. proxies | **G4, G5** | fork A |
| 0.11 | Reader ladder against the oracle | **G6** | fork B |
| 0.12 | Writer-side and decode-state tests | **G7, G8** | H6, H8 |
| 0.13 | **Decision meeting:** apply the outcome map; record which gates passed | written decision | Phase 2 |

### Phase 1 — Functional analysis (weeks 5–10)

| # | Step | Deliverable |
|---|---|---|
| 1.1 | Targeted discovery on context-necessary prompts, Llama-3.1-8B-Instruct (200k–500k prompts; certify flagged context readers only) | context-reading dictionary |
| 1.2 | Scale oracle set to ≈1,000 contexts (≤ 8k tokens) | benchmark data |
| 1.3 | Full read-path analysis; head → community map; causal checks | C1 figures |
| 1.4 | Damage decomposition for all baselines at two budgets | C1 tables |
| 1.5 | Causal-fidelity ranking of ≥12 scores | C2 tables |
| 1.7 | Missing measurements: kept-set redundancy and coverage; cross-layer propagation | two short results |

### Phase 2 — Method (weeks 8–14)

| # | Step | Deliverable |
|---|---|---|
| 2.1 | Implement surviving fork(s) as KVPress presses | code |
| 2.2 | Fix hyperparameters on the development split | frozen configs |
| 2.3 | Main matrix on Llama: 1,300-sample sweeps, full-size cells at two budgets | main tables |
| 2.4 | Proxy and ladder controls at full scale | control tables |

### Phase 3 — Breadth and ablations (weeks 14–18)

| # | Step | Deliverable |
|---|---|---|
| 3.1 | Second model (Qwen3-8B, or Qwen2.5-7B-Instruct if fp16 is unsafe): six methods, full-size cells; targeted discovery and reduced C1 replication | cross-model evidence |
| 3.1b | Optional: Qwen2.5-14B-Instruct on two cards, three methods, RULER-4k | scale check |
| 3.2 | Ablations (`EXPERIMENTAL_PLAN.md` §8.5) | ablation tables |
| 3.3 | Efficiency: peak memory (comparable), and prefill / selection / decode latency relative to SnapKV and full cache (V100, no FlashAttention) | efficiency table |
| 3.4 | SCBench, multi-query SQuAD, LongBench-v2, IFEval, NeedleBench | extra tables |
| 3.5 | Decode-time extension only if G8 passed | optional section |

### Phase 4 — Writing (weeks 18–22)

| # | Step | Deliverable |
|---|---|---|
| 4.1 | Repeat the three novelty searches; update related work | current audit |
| 4.2 | Draft; internal review against `NOVELTY_AUDIT.md` §5 objections | draft |
| 4.3 | Release plan: code, oracle data, dictionaries | artefacts |
| 4.4 | Submit — primary target NeurIPS 2027 (deadline estimated early May 2027, not announced) | submission |

Optional earlier output: a short analysis paper from Phase 1 to an interpretability workshop
(ICML 2027 workshops, estimated early May; non-archival in 2026).

---

## 5. Resources

- **Compute:** 3–4 × NVIDIA V100 32 GB (stated by the project owner). fp16 only, no
  FlashAttention; 8B models on one card, 14B on two, 70B not possible; contexts up to 16k
  (32k if the smoke test allows). Planned use ≈ 1,650–3,700 V100-hours over 18 weeks against
  ≈ 4,500 available on 3 dedicated cards at 50% utilisation. Phase 0 ≈ 150–300. No training.
  All estimates until the smoke test (`EXPERIMENTAL_PLAN.md` §0, §9).
- **Storage:** < 200 GB including model weights.
- **Software:** KVPress (NVIDIA), Goodfire `neuron-communities` (MIT), `leidenalg`, Hugging Face
  Transformers.
- **Access needed:** gated Llama-3.1 weights on Hugging Face.
- **People:** at least one author who qualifies as a reviewer at the target venue (reciprocal
  reviewing rules; `PUBLICATION_STRATEGY.md` §3).

---

## 6. Decisions needed from the project owner

1. **Model order.** Start on Llama-3.1-8B-Instruct rather than Qwen2.5-7B
   (`RECOMMENDED_DIRECTION.md` §5). This departs from the original brief.
2. **Old manuscript.** Withdraw its empirical claims now (step 0.1), or keep it private until the
   new harness reproduces or replaces them.
3. **Venue.** NeurIPS 2027 as primary, with the analysis-paper fallback accepted in advance.
4. **Gate thresholds.** Confirm or change the proposed thresholds before any gated result is seen.
5. **Are the 3–4 V100s dedicated to this project?** The old scripts pin `cuda:4` and `cuda:5`,
   which suggests a shared machine. At half availability the plan fits only at the low end of its
   estimates, and the priority list in `EXPERIMENTAL_PLAN.md` §2 starts cutting.
   *Status (2026-11-20): open. The owner will provide SSH access to the GPU server later; card
   availability will be checked there (`nvidia-smi`) as part of the smoke test (step 0.0).*
6. **Venue given the hardware.** Two 7–8B model families and contexts ≤ 16k fall below the usual
   main-track depth for a *method* claim (3–5 models, often 70B, 32k–128k). Options: (a) keep
   NeurIPS 2027, lead with the analysis, accept the scale objection; (b) target ICLR 2028 (late
   September 2027, estimated) and seek larger-GPU time for the scale experiments only; (c) aim the
   analysis at TMLR or the EMNLP interpretability track. My recommendation is (a), deciding
   between (a) and (b) at the Phase 0 decision meeting once real costs are known.
   *Status (2026-11-20): **accepted** by the owner — NeurIPS 2027, analysis-led; revisit (b) at the
   Phase 0 decision meeting.*

---

## 7. What is incomplete or unverified in this investigation

**Not verified by me (agent-reported only)**
- The Neuron Atlas / "Neurons as an Interpretable Basis" content (Qwen3.6-35B-A3B).
- Most numeric tables in `KV_CACHE_SOTA.md` beyond the cells marked as recomputed or verified.
- Most venue details other than the ICML 2027 and ACL 2027 dates.
- Method details of roughly 60 papers read by agents in full text.

**Abstract-only evidence used in arguments**
- SWIFT; "How Active Readout Paths Shape KV-Cache Sensitivity"; "Binding Breaks First";
  KVDiagnosis; "The risk of KV cache compression" (theorem statements were read by an agent, not
  by me); Random Attention's controlled experiments; KVgrad's paper text (code read instead).

**Could not be accessed**
- OpenReview forum pages and PDFs (browser challenge). ICLR 2027 submissions were searched by API
  title and abstract only.
- Semantic Scholar forward citations for part of the search.

**Not covered**
- About half of the 2025–26 eviction papers on arXiv.
- Architecture-venue work on KV-cache hardware.
- Figure-only results (most of KVzip's curves, Fast KVzip, the L2-norm paper).
- LongBench truncation lengths, which most papers do not state.
- Whether a full community dictionary (beyond 1,941) can be downloaded.
- How hub neurons are computed for a new model in the released code.

**Claims corrected late that still rest on thin evidence**
- *Novelty of C1.* All three literature searches targeted KV-cache papers. The path-attribution
  technique C1 uses is prior work in interpretability (neuron circuits across positions;
  attribution graphs). That nobody has applied it to communities and cache entries holds within
  KV-cache work; the interpretability literature was not searched systematically. Do that before
  writing "first".
- *Motivation for fork A.* The leaderboard shows attention methods failing two needle sub-tasks
  even when they see the question, so "averaging over local queries" is not established as the
  cause. The decode-step-read explanation is a hypothesis that gate G4 tests.
- *Regime of Behavior-Preserving KV.* Question-visible is inferred from its use of prompt-end
  scoring positions, not stated. Its budget accounting differs from the leaderboard's and its
  KVzip numbers are far lower, so its table is not comparable with other sources.
- *Discovery compute.* The source paper reports no cost. On V100s only a targeted variant is
  planned (≈50–200 V100-hours per model), costed from the code layout, not measured.
- *Hardware.* Every compute, memory and context-length figure assumes V100 behaviour that has not
  been measured; the smoke test (step 0.0) replaces them. Whether fp16 is safe for the chosen
  models, and whether the leaderboard can be reproduced in fp16, is unknown.
- *Repository audit coverage.* The demo app, most planning notes, the tests' source and several
  scripts were not read (`REPOSITORY_AUDIT.md` §12).

**Unresolved conflicts between sources**
- SnapKV on Llama-3.1-8B RULER-4k: Expected Attention's Table 1 versus the leaderboard files.
- KVzip on Qwen3-8B LongBench at 75% removed: 49.8 versus 38.00 in two papers.
- Behavior-Preserving KV's RULER-16K full-cache score (79.5) versus ≈93 elsewhere.

**Estimates, not measurements**
- Every compute, storage and overhead figure.
- Every unannounced deadline.
- Novelty confidence percentages.

**Not done because the plan forbids it at this stage**
- No code for the proposed method was written.
- No experiment was run. No claim in these documents that interpretability improves eviction is
  supported by our own data.

---

## 8. One-paragraph summary

The repository holds a prototype and a manuscript whose results are a retention proxy, not model
accuracy; its structural idea now has concurrent neighbours. The field is saturated with scoring
rules but has no account of which internal computations eviction breaks. Goodfire's neuron
communities supply causally validated functional units, but only at the predicting position. The
proposal is to connect those units to cache entries through exact query-side and value-side path
decompositions, use that to explain why each family of eviction methods fails where it does, and
let a five-week pilot with pre-declared controls decide whether a function-conditioned score for
unseen queries, or a neuron-mediated extension of output-aware scoring, earns a place as the
method. If neither does, the analysis and the causal benchmark are the paper.
