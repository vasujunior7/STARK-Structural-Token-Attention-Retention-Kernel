# S1: Sweep of KV-cache eviction work posted 2026-06-01 to 2026-11-20

**Stopped: yes (time-box, about 25 minutes, overrun).** This sweep is incomplete:
- About 55 abstracts were read, out of about 1,180 new in-window arXiv records and 461 OpenReview notes. The rest were screened on title or keyword only.
- Full text was read for only two papers: EchoPress (method and main tables) and Causal Evidence Sets (in part).
- OpenReview PDFs were blocked (HTTP 403), so every ICLR 2027 item below is abstract-only.

Date of sweep: 2026-11-20. Author: one AI session (Claude) working on the project. This is not an outside review. Tools: arXiv export API, arXiv abs/HTML pages, the OpenReview API v2 search endpoint, the Semantic Scholar Graph API (all via `curl`), and two WebSearch queries. Local Python scripts did the parsing.

Access labels:
- **verified-in-full-text**: I read the passage in the paper itself.
- **partial-full-text**: I read named sections only.
- **abstract-only**: the abstract, from the arXiv API or the OpenReview API. For arXiv items the abs page was also opened to confirm title and date.
- **S2-record-only**: only the Semantic Scholar metadata was seen.
- **inferred**: my own reasoning.

---

## 1. Bottom line

**C1** (eviction damage decomposed over neuron communities):
- **Not killed or shrunk by anything that loaded.** I grepped title and abstract text for `neuron|sparse autoencoder|SAE|transcoder|circuit|MLP|feed-forward|interpretab|mechanistic`.
  - arXiv: the new, in-window records that also passed the eviction/compression topic filter.
  - OpenReview: the 336 KV-filtered notes.
- I read about 120 characters of context around each hit (18 arXiv, 14 OpenReview). None decomposes eviction damage over neurons, SAE features, transcoders or neuron communities.
  - The OpenReview hits are "mechanistic analysis" in Binding Breaks First and Periodic Weak Spots (both already in the docs), KOVER, and Compression-Aware Fine-Tuning; MLP predictors (KVpop, KVgrad, Dim Them); and FFN mentions in architecture papers (Internal Attention, NCSA, From Recurrent Computation…).
  - The arXiv hits are interpretability of MLA (2607.23054, no eviction-damage decomposition), GateWatch monitoring, and "interpretable" in a generic sense.
- The Goodfire paper (2611.23112) has **0 citations** in Semantic Scholar.
- Head-level functional work does exist and must be cited:
  - *A Systematic Study of Functional Attention Heads* (ICLR 2027, withdrawn, abstract-only): "the labels improve KV-cache allocation".
  - PeekKV (2610.23939, abstract-only): active heads shift between prefill and decode.
  - *Bridges over Heavy Hitters* (ICLR 2027, abstract-only): a question-seeded walk over **coreference heads**.
- Mechanistic measurement of evicted information also exists: *Out of Sight, Still in Mind?* (ICLR 2027, abstract-only) uses cache-interchange patching.
- Limits: this is absence in abstracts. Full texts were not searched, and no outside interpretability-literature search was done.

**C2** (causal knockout benchmark at entry granularity):
- **Shrinks further; not killed.** Causal masking with necessity and sufficiency labels now exists at block level: *Learning What Matters: Causal Evidence Sets for Global Context Pruning* (2607.21692, partial-full-text).
  - It uses synthetic retrieval with known evidence and 8-token blocks. Its abstract says the labels win "through 32B".
- Further causal or counterfactual measurement protocols, all abstract-only:
  - *Deletion Cost, Not Salience* (ICLR 2027): perturb, replay with teacher forcing, placebo control; element level, in agent contexts.
  - *Bridges over Heavy Hitters* / BridgeBench: a counterfactual benchmark with known bridges, 3B–14B, physical eviction.
  - GateSight (2610.14754): "future utility" of an entry, defined from the model's own continuations.
  - *Whether a KV Cache Can Be Evicted Blind…* (ICLR 2027): output error over "the best set each query could have kept".
- None found works at (position, layer, KV-group) granularity, at 10⁶ scale, or across many published scores. All but 2607.21692 are abstract-only.

**C3** (training-free, single-pass future-attention estimate conditioned on functional units):
- **The niche shrinks; the conditioning idea is not anticipated.**
- EchoPress (verified-in-full-text, §4 below) shows parity with KVzip at 50–90% removed, question hidden, on Qwen3-8B and Llama-3.1-8B-Instruct.
  - The cost is prefill plus **one exact reconstruction of the first chunk (≤ 2,048 tokens)**, so it is not prefill-only.
  - At 75% removed it keeps `niah_single_3` at 100.0 and `niah_multikey_3` at 99.2–99.8 on both models. Those are the sub-tasks that sink Expected Attention on the leaderboard (11.4 / 28.2 on Llama).
- RECAP-KV (ICLR 2027, abstract-only) claims a **single-prefill** approximation of reconstruction importance "without an additional transformer pass". Its abstract reports 12 tasks and 6 models.
- *Evicted Blind* (abstract-only) predicts per head, from query mean direction and concentration, whether single-set ("blind") eviction works (Spearman ≥ +0.89). Its mean-direction rule is "level with Expected Attention" on LongBench.
  - Its own limit: for questions appended after the document, the prediction "holds on Olmo-3 and fails on Llama, Qwen2.5 and Qwen3.5". That is the project's models and regime, so its threat to C3 there is weaker.
- ReadSpan (ICLR 2027, withdrawn, abstract-only) anticipates decode-time read spans. That is the project's own "decode-step reads" hypothesis, but question-visible.
- No paper found conditions a future-query model on interpretable functional units.
- C3 can no longer claim the "cheap and good, question hidden" slot at ≤ 90% removed. It must beat EchoPress and RECAP-KV, or target what they leave open:
  - under 10% kept;
  - decode time;
  - uniform physical per-head budgets;
  - EchoPress's own regressions: CWE at 90% on Qwen (59.4 vs 78.2), and code completion at ≥ 75%.

**C4** (MLP-neuron-mediated path in output-aware scoring):
- **Not anticipated in what loaded; marginal shrink.**
- Nearest new work, all abstract-only except the partial read of 2607.21692:
  - *Same Memory, Better Answers* (ICLR 2027): selects whole caches by next-token-distribution shift; unembedding geometry. Cache-level, not entry-level.
  - *Predicting Output Preservation and First Divergence* (ICLR 2027, withdrawn): first-order cache-read perturbation × dense-model sensitivity. A gradient form, like KVgrad, which covers all downstream paths implicitly.
  - RippleKV (2608.08684): per-layer value-cache perturbation → output KL, used for layer budgets.
  - ProjCache (ICLR 2027): an exact single-pair post-W_O score; layer-local.
  - 2607.21692 (partial-full-text): a first-order Behavior-Preserving-style estimate tracks exact KL (rank 0.50–0.67) but **not** the exact gold-answer drop (−0.29 to 0.14). That bears directly on how C4's target is defined.

**Nothing read here kills C1–C4.** The papers that most need full-text reading, whose full text was blocked or not fetched:
- *Evicted Blind* and RECAP-KV (C3);
- *Bridges over Heavy Hitters* (C2; its abstract also conflicts with the line in `KV_CACHE_SOTA.md` that says no bridge-token measurement was found);
- *Functional Attention Heads* (C1);
- ReadSpan and PeekKV (C3 motivation).

---

## 2. New papers relevant to C1–C4

"New" means not named, by arXiv ID or title, in `research/*.md`.
- I deduplicated against the 97 arXiv IDs cited there and grepped the docs for a distinctive title fragment of every item below.
- Two items are already named in the docs without an arXiv ID: **EpiKV** (`RESEARCH_HYPOTHESES.md` l. 446) and **MomentKV** (`PUBLICATION_STRATEGY.md` l. 169). They are kept below for their IDs, marked "named in docs".
- Every other item matched nothing.

**Columns.** OR = OpenReview, ICLR 2027 submission unless marked. Threat: none / minor / shrinks / kills. "Kills" is never used on abstract-only evidence. Dates are arXiv v1 dates from the abs page, or "ICLR 2027 sub." for OpenReview-only items.

### 2.1 Most consequential

| ID | Date | Title | What it does | Threat to C1–C4 | Access |
|---|---|---|---|---|---|
| arXiv 2607.21692 (v5) | 2026-07-23 | Learning What Matters: Causal Evidence Sets for Global Context Pruning | Labels context blocks as necessary or sufficient by attention masking at every layer, on retrieval tasks with known evidence. Trains a block router on these labels versus attention imitation. Compares a first-order Behavior-Preserving-style estimate with exact eviction. | **C2 shrinks**: set-level necessity and sufficiency via masking exists at block level (n = 32 blocks of w = 8 tokens; synthetic tasks; natural-language tasks in the appendix). C2 still differs in entry granularity, scale and number of published scores. **C4 evidence**: the first-order estimate tracks exact KL but not the gold-answer drop. | partial-full-text (§2.3 in full; isolated lines of §1–2.2; one appendix paragraph, "Behavior-preserving scores"; Table 26 in part) |
| OR f1yZIgAT2V | ICLR 2027 sub. | Whether a KV Cache Can Be Evicted Blind Is a Property of Its Queries | Two per-head query statistics (mean direction, concentration) predict whether a head can be evicted with one query-independent set. Builds a mean-direction scoring rule and measures excess output error over each query's best possible set. | **C3 shrinks, qualified**: a per-head account of where single-pass estimators work, but for appended questions it "holds on Olmo-3 and fails on Llama, Qwen2.5 and Qwen3.5". **C2 minor**: per-query oracle baseline. Not conditioned on functional units. | abstract-only (PDF 403) |
| OR y5WiK71CrM | ICLR 2027 sub. | RECAP-KV: Single-Prefill Approximation of Reconstruction Importance for Reusable KV Cache Eviction | Approximates KVzip-style reconstruction attention from prefill attention-input states at virtual RoPE positions, with no extra transformer pass. Allocates the budget across layers, heads and blocks. | **C3 shrinks**: the training-free, single-pass, question-hidden slot is claimed by a reconstruction approximation (with EchoPress). | abstract-only (PDF 403) |
| OR BBTGt5IzyY | ICLR 2027 sub. | Bridges over Heavy Hitters: A Causal-HITS Theory and Counterfactual Benchmark for Attention-Graph KV-Cache Compression | HITS view of graph-centrality scores. Symmetry theorem: one-hop question-dependent scores cannot separate a gold bridge from its twin. BridgeBench with known bridges; physical eviction at 3B–14B. A question-seeded walk over coreference heads recovers the chain. | **C2 shrinks**: a counterfactual benchmark with known ground truth, synthetic. **C1 minor**: head-function-guided selection. Contradicts the docs' "no bridge-token measurement found". | abstract-only |
| OR 3DeUudQbpw | ICLR 2027 sub. (withdrawn) | A Systematic Study of Functional Attention Heads in Language Models | Tests head-function labels (induction, retrieval) across 5 models with matched-control interventions; labels transfer coarsely. | **C1 minor**: functional units → KV allocation exists at **head** level. Neurons and communities untouched. | abstract-only |
| arXiv 2610.14754 | 2026-10-10 | GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs | Defines an entry's future utility by the change in attention output over the model's own continuations. Gated DeltaNet (GDN) signals at prefill predict it; learned per-head MLPs. Hybrid models only (Qwen3.8-27B). | **C2 minor**: a continuation-based utility oracle. **C3 minor**: anticipates future utility from internal signals, but trained and hybrid-only. | abstract-only |
| OR uwMWFXeMyw | ICLR 2027 sub. (withdrawn) | ReadSpan: Anticipating Where Decoding Reads for KV Cache Eviction | Anticipates the span decoding reads, from the first output token predicted at prefill. Training-free; observation window, so question-visible. | **C3 minor**: the "decode-step reads" motivation is already stated and targeted. | abstract-only |
| arXiv 2610.23939 | 2026-10-08 | PeekKV: The First Content Token Already Knows Which Heads Matter | Finds active heads shift between prefill and decode; a one-token peek after prefill sets head-group budgets and token scores. | **C3 minor** (motivation); **C1 minor** (head roles, not neurons). | abstract-only |
| arXiv 2611.02230 | 2026-11-01 | Who Should Score the Cache? Mid-Depth Layers Are the Best Judges of KV-Cache Eviction | Across 21 models, the depth of the scoring layer governs quality, and mid-depth is best. An answer-survival model from prefill attention reproduces the curve. | **C1 minor**: a mechanistic account of one failure (layer depth). **C3 minor**: choice of scoring layer. Question-visible. | abstract-only |
| OR YRA5w87sYs | ICLR 2027 sub. | Same Memory, Better Answers: Choosing KV Caches by Their Outputs | Scores candidate caches from different compressors by next-token-distribution shift and picks per question. Internal-state distances lose on QA but win on needle retrieval. | **C4 minor**: supports output-space scoring. Cache-level selection; no MLP path. | abstract-only (PDF 403); no arXiv match in fetched sets |
| OR zKxUf16XnW | ICLR 2027 sub. (withdrawn) | Predicting Output Preservation and First Divergence under KV-Cache Compression | Output Crossing Predictor (OCP): local cache-read perturbation × local sensitivity of the dense model predicts token flips and first divergence. | **C4 minor**: first-order full-network sensitivity, like KVgrad (already known), covers the MLP path implicitly. C4 must show the explicit neuron term beats a gradient form. | abstract-only |
| arXiv 2608.08684 | 2026-08-09 | RippleKV: Cross-Layer KV Cache Allocation via Perturbation Propagation | Injects norm-adaptive perturbations into each layer's value cache, measures output KL on a calibration set, and maps the result to layer budgets. (Coordinator lead; OR QOPYltZRV4 not opened by me; titles match.) | **C4 minor**: full-network propagation, at layer granularity, for allocation. Partly addresses the docs' "cross-layer dependency" gap. | abstract-only |
| OR lBIad4tLia | ICLR 2027 sub. | Deletion Cost, Not Salience: Causal Measurement for Context Eviction in LLM Agents | Perturbs one context element, replays under teacher forcing, and reads the log-odds change, with a placebo control. 8 models; power-law causal half-lives. | **C2 minor/shrinks in kind**: same protocol family, but the unit is an agent context element, not a KV entry. | abstract-only |
| OR UawTnXqsM3 | ICLR 2027 sub. | Out of Sight, Still in Mind? Separating Internal and Answer-Level Effects of Retained Key-Value History | Paired cache-interchange (patching): retained bridge states stay causally active after the source prefix is neutralised; answer-level effects are small. | **C1 minor**: a mechanistic method on caches. **C2 minor.** | abstract-only |
| OR JBy9Au1cJ5 | ICLR 2027 sub. | ProjCache: Output-Projected KV Cache Eviction with OBS-Inspired Compensation | Exact single-pair score of post-W_O reconstruction error, including renormalisation and GQA cross terms; OBS compensation. Llama-3.1-8B, Qwen3-8B. | **C4 none/minor**: layer-local payload (the CAOTE/OBCache family). | abstract-only |

### 2.2 Other new papers read at abstract level (minor or no threat)

| ID | Date | Title | What it does | Threat | Access |
|---|---|---|---|---|---|
| arXiv 2609.16617 (v2) | 2026-09-15 | Divergence Timing and Cumulative Disagreement under KV-Cache Eviction | Exact decomposition: mismatch = first-mismatch term + post-divergence exposure × mismatch rate. Llama-3.1-8B, Qwen2.5-7B. | C2 none; sequence-level metric. Appears to be the arXiv version of OR zAjwpbNAIJ (*How Does KV-Cache Eviction Shape Output Divergence?*); the abstracts share the decomposition and "85–90%" vs "85–92%" (inferred). | abstract-only |
| OR zAjwpbNAIJ | ICLR 2027 sub. | How Does KV-Cache Eviction Shape Output Divergence? | As above. | C2 none. | abstract-only |
| arXiv 2608.28293 | 2026-08-28 | A Probabilistic Interpretation of KV Cache Eviction | Proves eviction hard; recasts it as expectation estimation by sampling; decode-time correction. Also ICLR 2027 (OR 7iccUQ2Se9). | C3 minor (sampling view, like LORE-KV). | abstract-only |
| arXiv 2607.21475 (v3) | 2026-07-23 | Error Certificates for KV-Cache Eviction via Randomized Design | Poisson-sampled tail gives a per-step error certificate. Impossibility result for deterministic schemes; 12,096 replay cells. | C2 none/minor. | abstract-only |
| arXiv 2607.13205 (v2) | 2026-07-14 | Adaptive Filtering of the KV Cache: Diagnosing and Correcting Structural-Role Bias | On JSON, H2O over-retains KEY and delimiter tokens. Counterfactual experiment; a linear role probe conditions allocation. | C1 minor (token roles, not model functions). | abstract-only |
| arXiv 2608.01676 | 2026-08-03 | Understanding Sparse Attention Selectivity … via Counterfactual Evaluation | Gold, Poison and Benign probe-card audit of block-sparse attention. | C2 minor (sparse attention, block level). | abstract-only |
| arXiv 2610.03109 | 2026-10-02 | Emergent Structure in the Marginal Attention Space of Language Models | Marginal attention relates to the input-output Jacobian; offline per-head budget. | C3/C4 minor. | abstract-only |
| arXiv 2611.05903 | 2026-11-04 | EchoKV: Self-Corrective KV Cache Eviction via Iterative Query Feedback | LAQ-style lookahead with workspace repair. | C3 minor. | abstract-only |
| arXiv 2606.26472 (v4), named in docs | 2026-06-25 | EpiKV: Epiphany-Aware KV Cache Eviction Without the Attention Matrix | In reasoning traces, most accuracy loss comes from looping. Scores with hidden-state shifts plus recent query-key relevance. | C1 minor (behavioural failure account). | abstract-only |
| arXiv 2609.08131 | 2026-09-08 | Jacap: … Jacobian-Based Nonlinear Information Capacity Preservation | First-order Taylor expansion of the attention map plus leverage scores. | C4 none (attention-local Jacobian). | abstract-only |
| arXiv 2608.08878 | 2026-08-09 | DistillCache: KL-Guided Adaptive KV-Cache Eviction | Reinforcement learning (RL) policy with a per-step KL reward; Mistral-7B. | C4 minor (trained). | abstract-only |
| arXiv 2610.02235 (v2) | 2026-09-28 | One Distribution, Two Channels: Coverage-Calibrated KV Retention and Compensation | Exact factorisation: eviction error = evicted mass × directional gap; log-det coverage. | Bears on the docs' H5 (redundancy), not C1–C4. | abstract-only |
| arXiv 2606.01563, named in docs (COLM 2026 per `PUBLICATION_STRATEGY.md`) | 2026-06-01 | MomentKV | Moment statistics of the evicted set; a directional-mismatch account of damage. | minor. | abstract-only |
| arXiv 2608.03276 (v2) | 2026-08-04 | TaskPress (EMNLP 2026 per arXiv comment) | Task guide used as a meta-query; query-agnostic. | C3 minor. | abstract-only |
| arXiv 2609.36835 | 2026-09-29 | ARC-KV | Trained indexer for reconstruction-based compaction (Attention Matching). | C3 minor. | abstract-only |
| arXiv 2607.27600 | 2026-07-30 | Back from the Future: KV Cache Management by Counter-Causal Surprise | Counter-causal masked pass scores how predictable a past token is from later tokens. | C3 minor. | abstract-only |
| arXiv 2609.34049 | 2026-09-28 | Thinking Outside the Box | Latent information relay through a rolling cache. | C1 none/minor. | abstract-only |
| arXiv 2609.27981 | 2026-09-23 | Risk-Controlled KV-Cache Eviction | Finite-sample certification of retention policies. | none. | abstract-only |
| arXiv 2608.01631 (v2) | 2026-08-03 | Does Accuracy Equal Evidence? (EMNLP 2026 Findings per arXiv comment) | Answer-evidence gap under eviction. | none. | abstract-only |
| OR n70H3twrPz | ICLR 2027 sub. | LARK: … Linear Expected-Attention Scoring | Linear operator equivalent to pre-RoPE expected-query phase scoring; low-rank archival for long chain-of-thought (CoT). | C3 minor (decode-time, Expected-Attention family). | abstract-only |
| OR hyTorr2WXN | ICLR 2027 sub. | Balancing Query Coverage in KV Cache Compression | Geometric-mean query-coverage objective. | C3 minor (aggregation). | abstract-only |
| OR 9DloiVhj1m | ICLR 2027 sub. | DisenKV | Separates shared and query-specific directions in observation queries. | C3 minor. | abstract-only |
| OR lzzM23NcIO | ICLR 2027 sub. | MEMENTO: Query-Agnostic KV Cache Eviction in Multi-Turn Inference | Rereads completed chunks (KVzip-like) in streaming multi-turn inference. | C3 minor. | abstract-only |
| OR IKzzezuLKc | ICLR 2027 sub. | Not All Queries Are Equal (Q-Trust) | Picks informative prefill queries; 2-hop attention; question-visible. | C3 minor. | abstract-only |
| OR 6azVM7Amce | ICLR 2027 sub. | What Transfers Across Models in KV Cache Eviction? | Physical-eviction harness on 5 models; "dilution regularity". | Evaluation-pitfalls relevance. | abstract-only |
| OR PZDTTxXJ36 | ICLR 2027 sub. | Restoring Evidence Routing Does Not Restore Exact Matching | Restoration experiments under question-agnostic compression. | C1/C2 minor. | abstract-only |
| OR GQpzASXYUm | ICLR 2027 sub. | QueryLens: Lightweight Query Recalibration for Reused KV Caches | Learned query-side correction for cache *reuse* or blending, not eviction. (Coordinator lead.) | none. | abstract-only; no arXiv match in fetched sets |
| OR fimb0fTeOA | ICLR 2027 sub. | Reprieve: What Survives When Memory Eviction Becomes Reversible | Agent-memory tiers (live, cold, dead); evaluation artefacts. Not KV entries. (Coordinator lead.) | none. | abstract-only; no arXiv match in fetched sets |
| OR TgUIFZtPO0, OQhOBMNVeN | ICLR 2027 sub. | State Substitution; Exact Finite-Query KV Cache Compilation | Theory: when current-output error controls future error; minimum slot counts. | none. | abstract-only |
| S2: LevelKV; GAP-KV | S2 dates 2026-12-01 / 2026-09-01 | (cite Expected Attention) | Not opened; no arXiv ID in S2. | unknown. | S2-record-only |

All 23 arXiv IDs listed above were opened at `arxiv.org/abs/<id>`, each returning HTTP 200 with a matching title and submission date (log in §5).

**Title-flagged but abstract not read.** These could matter and need a later pass:
- OpenReview: *Still: Amortized KV Cache Compaction in a Single Forward Pass* (u2c7V0D5Cu); *DeltaKV: Beyond Attention Magnitude* (mg1dsg9gsE); *WriteKV: Query-Agnostic KV Cache Eviction via Native Writes* (zDbTe5ORx5); *KVPath: Connecting Key-Value Representations Across Transformer Layers* (YeJfe5W0RD); *Focus-KV* (okGS6velwf, read: static per-head budgets for reasoning heads, minor); *Lifetime* (UOktzAiG6j, read: question-visible attention trajectories, minor); *RESCUE: Gated Correction*; *RefineKV: Attention-Error Bounds*; *TokenButler*; *Beyond Linear Surrogates: Softmax-Aware Information Capacity* (withdrawn); *Reversing the Matthew Split*; *Count Competitors, Not Context*; *KV Cache Eviction as System One Memory Control*.
- arXiv/S2: MM-ShiftKV 2607.22586 ("Decode-Aware Prefill-Stage KV Selection", multimodal); 2608.27128 *Small Frequency Corrections…*; 2609.33334 *When to Evict, Not What to Keep*; 2610.06286 DeferKV; 2609.06663 ECOKV; 2606.29563 *Coverage-Driven KV Cache Eviction*; 2606.03928 *Value-Aware Stochastic KV Cache Eviction*.

---

## 3. Forward-citation findings (Semantic Scholar Graph API)

| Seed | Result | Notes |
|---|---|---|
| Goodfire neuron communities, arXiv:2611.23112 | `citations`: HTTP 200, **0** items. Paper record (HTTP 200 after one 429): `citationCount 0`, title "Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models", date 2026-11-17. | S2-record-only. Three days old; S2 lag likely. |
| Behavior-Preserving KV, arXiv:2610.06479 | HTTP 200 (after one 429): **1** citing paper, arXiv 2607.21692 (Causal Evidence Sets; v5 adds this comparison). Record: `citationCount 1`; externalIds include DOI `10.18653/2026.emnlp-main.2010`. | The DOI supports EMNLP 2026 main (S2-record-only; the ACL Anthology was not opened). |
| Expected Attention, arXiv:2510.00636 | HTTP 200: 91 items (`citationCount 91`); 50 dated ≥ 2026-06-01, plus one undated ("Expanding the Physical Design Space of LLM Data Systems"). New items, title-screened only unless they also appear in §2: 2611.02230, 2610.03109, 2609.36835, 2610.02235, 2608.28293, 2608.27128, 2608.14191, 2608.03276, 2608.01631, 2608.01676, 2607.21692, 2607.15498, 2607.10582, 2607.05061, 2606.26875, 2606.09916, 2606.03928, 2607.22586 (MM-ShiftKV, "Decode-Aware Prefill-Stage KV Selection", multimodal), LevelKV and GAP-KV (no arXiv ID). | S2 is incomplete. OpenReview-only submissions such as LARK ("Linear Expected-Attention Scoring") and *Evicted Blind* (compares with Expected Attention) are not in the list. |
| BeaconKV, arXiv:2609.04971 | `citations`: HTTP 200, **0** items. Paper record: **429 four times, Blocked**. | The empty list is not cross-checked. |
| EchoPress, arXiv:2610.00412 | HTTP 200: 2 items, Attic-KV 2610.12133 (already known) and 2607.21692. Record: `citationCount 2`. | |

The research-desk `reference-lookup` MCP server (OpenAlex/arXiv lookups) failed to connect (CONNECTION_CLOSED), so it is **Blocked** and was not used.

---

## 4. EchoPress (arXiv:2610.00412): what supports "parity with KVzip from 50% to 90% removed"

**Access: verified-in-full-text for the parts named here.** From arXiv HTML v1 (30 Sep 2026):
- Read: abstract; §1–6; Tables 1, 2, 3, 6, 7, 8, 9; Appendix B up to Table 10.
- Not read: Tables 4–5 (LongBench per task), Tables 11–14, and Appendix C.
- The code repository was not inspected and nothing was reproduced.

Also an ICLR 2027 submission (OR kmxFD1i4br).

### 4.1 Method: not prefill-only

- Score being approximated (§2.1): KVzip's rule as implemented in KVPress, $s_i=\max_{g,u}\exp(\tilde q_u^g\cdot k_i/\sqrt d)/Z_u^g$. A softmax over sink keys, the target chunk and the causal prefix of the repeated chunk; then "a global threshold removes the ⌊rLH_kv n⌋ lowest-scoring pairs across layers, heads, and positions." This is non-uniform per-head allocation.
- Virtual reconstruction:
  - §1: "It reuses prefill queries and cached keys, corrects the queries' RoPE positions, and adds a causal virtual-copy branch."
  - §2.2 on the remaining error: "The remaining approximation error comes from reusing causal prefill states and omitting the prompt from the scoring softmax."
- **One extra exact pass** (§2.3): "We use a 2,048-token reconstruction-input budget. The exact first chunk therefore contains at most 2,048−P₁ context tokens … If the context fits in the exact first chunk, EchoPress coincides with KVzip." A per-request, per-layer, per-KV-head quantile map, built from the first chunk's exact and virtual scores, maps later virtual scores onto the exact scale.
- **Inferred:** on RULER-4K, roughly half of each ~4K context gets exact KVzip scores. The RULER-4K parity is therefore partly by construction. At 32K/64K the exact chunk is ≤ ~6% / ~3% of the context.
- Calibration is load-bearing. Table 1 (Qwen3-8B, fixed 25% RULER-4K subset, r = 0.9; RULER avg / NIAH(8)):

  | Variant | RULER avg | NIAH(8) |
  |---|---|---|
  | Exact first chunk, no calibration | 71.0 | 72.4 |
  | Per-layer/head exact → virtual | 50.8 | 43.8 |
  | Global virtual → exact | 77.3 | 83.5 |
  | **EchoPress** (per-layer/head virtual → exact) | **87.6** | **95.7** |
  | KVzip | 87.5 | 92.5 |

- Within-head rank agreement with exact scores (§3.4, Spearman):

  | Step | Qwen | Llama |
  |---|---|---|
  | Causal prefill attention | 0.208 | 0.237 |
  | Plus key visibility | 0.305 | 0.288 |
  | Plus RoPE offset | 0.678 | 0.740 |
  | Plus virtual copy | 0.720 | 0.768 |

### 4.2 Setting

- **Question hidden: verified.** §3.1: "The evaluator compresses each distinct context once without its questions, then answers its questions independently from that shared cache." Table 9: "compression before the question. Question and generated tokens remain uncompressed."
- Models: Qwen3-8B and Llama-3.1-8B-Instruct, with "Qwen thinking disabled" (Table 9).
- Harness: KVPress, bf16, SDPA, batch size one, greedy decoding. Table 10: accuracy engine "KVPress / SDPA"; timing engine "KVzip / FlashAttention-2", with physical compaction.
- **Whether the accuracy runs physically evict, or mask a full-size cache, is not stated in the passages read.**
- Benchmarks:
  - LongBench: 12 English tasks, "truncating contexts to 32K tokens".
  - RULER-4K: 13 tasks × 500.
  - "one run with seed 42".
  - RULER 32K/64K: **20 examples per task** (260 per model and length), r ∈ {0.75, 0.9}.

### 4.3 Main numbers (copied from Tables 2, 3, 6, 7, 8; as printed)

LCC (code completion) values come from Table 2's "Code" column ("Code denotes LCC"), not from the unread Tables 4–5.

The prose deltas (e.g. "0.38 … below", "1.53 … exceeds") come from unrounded values. The cells below are the printed table values.

| Benchmark (full) | Model | r = 0.5 KVzip / Echo | r = 0.75 KVzip / Echo | r = 0.9 KVzip / Echo |
|---|---|---|---|---|
| LongBench avg (47.5) | Qwen3-8B | 48.5 / 48.2 | 49.8 / 49.6 | 39.6 / 41.1 |
| LongBench avg (46.5) | Llama-3.1-8B-Instruct | 44.0 / 44.3 | 45.3 / 46.1 | 40.4 / 42.1 |
| RULER-4K avg (95.4) | Qwen3-8B | 95.2 / 95.2 | 95.1 / 94.9 | 87.3 / 87.6 |
| RULER-4K avg (95.7) | Llama-3.1-8B-Instruct | 95.5 / 95.4 | 95.3 / 95.3 | 90.4 / 90.7 |

- At leaderboard ratios (§3.2, prose): "At r=0.875, EchoPress scores 92.1 on Qwen3-8B and 92.9 on Llama-3.1-8B-Instruct, compared with 92.2 and 92.8 for the leaderboard's published KVzip runs."
- For contrast, from `KV_CACHE_SOTA.md` §3 (leaderboard, not this paper): Expected Attention at 0.875 scores 72.78 (Qwen3-8B) and 45.13 (Llama).
- Needle sub-tasks behind the doc's Expected Attention failure (Tables 6–7, KVzip / Echo):

  | Model | r | S3 (`niah_single_3`) | MK3 (`niah_multikey_3`) |
  |---|---|---|---|
  | Qwen | 0.75 | 100.0 / 100.0 | 99.8 / 99.2 |
  | Qwen | 0.9 | 98.4 / 99.0 | 92.0 / 90.6 |
  | Llama | 0.75 | 99.8 / 100.0 | 100.0 / 99.8 |
  | Llama | 0.9 | 100.0 / 96.4 | 95.6 / 97.0 |

- Regressions the paper itself flags (§5: "at r≥0.75, EchoPress trails KVzip on LongBench code completion on both models, and at r=0.9 on RULER common-word extraction for Qwen"):

  | Task | Model | r | KVzip | Echo |
  |---|---|---|---|---|
  | LCC (code completion) | Qwen | 0.75 | 63.1 | 54.0 |
  | LCC | Qwen | 0.9 | 47.0 | 37.6 |
  | LCC | Llama | 0.75 | 49.0 | 43.2 |
  | LCC | Llama | 0.9 | 41.3 | 30.3 |
  | CWE (RULER) | Qwen | 0.9 | 78.2 | 59.4 |

- At 32K/64K (Table 8, KVzip / Echo, Δ):

  | Length | r | Qwen | Llama |
  |---|---|---|---|
  | 32K | 0.75 | 86.98 / 86.19 (−0.79) | 87.47 / 86.31 (−1.17) |
  | 32K | 0.9 | 73.99 / 71.83 (−2.15) | 74.12 / 76.65 (+2.53) |
  | 64K | 0.75 | 77.75 / 78.08 (+0.33) | 81.13 / 83.85 (+2.72) |
  | 64K | 0.9 | 69.11 / 69.87 (+0.76) | 65.79 / 65.94 (+0.15) |

- Cost (§3.3): at 128K, compression overhead "from 77.02 to 3.94 seconds on Qwen3-8B, a 19.6× speedup"; 1.7× to 19.6× across 4K–128K, on one 80 GB A100.
- Limitation (§5): "EchoPress compresses the prefilled context but performs no further eviction during decoding".

### 4.4 Verdict on the parity claim and on C3

- **The claim is supported in the paper's own tables:**
  - question hidden;
  - Qwen3-8B and Llama-3.1-8B-Instruct;
  - RULER-4K and LongBench (≤ 32K);
  - r = 0.5 / 0.75 / 0.9, with r = 0.875 on leaderboard ratios;
  - one seed;
  - with one exact first-chunk reconstruction.
- **Not shown in the paper:**
  - under 10% kept;
  - decode-time eviction;
  - a uniform physical per-head budget (allocation is global);
  - more than two model families;
  - more than 20 examples per task beyond 4K.
- Not independently reproduced.
- **Effect on C3:**
  - C3 cannot claim the cheap, question-hidden, prefill-time slot at ≤ 90% removed, nor a fix for the S3/MK3 failure, as new against this family.
  - Its remaining niche is the conditioning variable (interpretable functions), regimes EchoPress did not test, and the aggregation and code regressions above.
  - RECAP-KV (abstract-only) may occupy the "no extra transformer pass" variant.

---

## 5. Search log

Each entry: Query / Opened / Blocked / Stopped / Conclusion. Date of every entry: 2026-11-20.

**arXiv export API.** `https://export.arxiv.org/api/query?search_query=<q>&sortBy=submittedDate&sortOrder=descending&start=<k·200>&max_results=200`, 3 s between calls.

| Query | Pages | Total results | Oldest entry reached | Notes |
|---|---|---|---|---|
| `abs:"KV cache"` | 5 | 2,346 | 2026-05-26 | window fully covered |
| `abs:"key-value cache"` | 1 | 232 | 2024-11-04 | |
| `abs:"cache eviction"` | 1 | 160 | — | |
| `abs:"token eviction"` | 1 | 43 | — | |
| `abs:"KV compression"` | 1 | 83 | — | |
| `abs:"KV eviction"` | 1 | 32 | — | |
| `abs:"token pruning"` | 1 | 476 | 2026-04-13 | |
| `abs:"KV-cache"` | 3 | 2,346 | — | identical totals and page boundaries to `abs:"KV cache"`, so **no added coverage** |

- Opened: 1,564 unique entries; 1,205 with v1 ≥ 2026-06-01; 1,182 not cited in `research/*.md` (23 in-window IDs already known).
- Screening:
  - regex title/abstract screens;
  - titles read for about 270 per-contribution hits plus about 95 eviction-titled papers;
  - **27 abstracts read**;
  - one discriminating grep for `neuron|sparse autoencoder|SAE|transcoder|circuit|MLP|feed-forward|interpretab|mechanistic` over new, in-window, eviction-topic records.
- Grep result: 18 hits, each read with about 120 characters of context. None is an eviction-damage decomposition; examples are 2607.23054 (MLA interpretability), 2611.24619 (GateWatch monitoring), and generic "interpretable" uses. The same grep over the 336 KV-filtered OpenReview notes gave 14 hits, with the same conclusion (§1).
- Blocked: none.
- Stopped: yes. `abs:` only, no `ti:` queries; about 1,150 records not read beyond title or regex.
- Conclusion: within the abstracts read, no in-window paper decomposes eviction damage over neurons, features or communities, or adds an MLP-neuron term to entry scoring. EchoPress-like single-pass reconstruction approximations and causal or counterfactual measurement protocols do exist.

**OpenReview API v2.** `https://api2.openreview.net/notes/search?term=<t>&group=ICLR.cc/2027/Conference&source=forum&limit=25&offset={0,25,50,75}`, plus `term=KV%20cache&limit=25` ungrouped.

- Terms: "KV cache", "KV cache eviction", "key-value cache", "token eviction", "KV cache compression", "cache eviction", "KV eviction interpretability", "KV cache attention heads", "future queries KV", "expected attention", "KV cache neurons".
- All 45 calls returned HTTP 200. The API reported `count=1258` for "KV cache", but **only 100 results per term were fetched**.
- Opened: 461 unique notes: 370 ICLR 2027 submissions, 49 withdrawn, 17 desk-rejected, plus a few review notes. 336 were KV-relevant; all titles screened; **28 abstracts read**.
- Blocked:
  - `openreview.net/pdf?id=` → **403** for f1yZIgAT2V, y5WiK71CrM, YRA5w87sYs;
  - `api2.openreview.net/pdf?id=` → **403** for f1yZIgAT2V, y5WiK71CrM;
  - forum page `openreview.net/forum?id=f1yZIgAT2V` → **307** (not pursued).
- Stopped: yes. Past offset 100, about 1,150 matches per term were not fetched.
- Conclusion: several abstract-level threats to C2/C3 (§2.1). None to C1/C4 beyond head-level and output-level neighbours. Full texts unread.

**Semantic Scholar Graph API.** `/paper/arXiv:<id>/citations?fields=title,externalIds,year,publicationDate,abstract&limit=100` and `/paper/arXiv:<id>?fields=title,citationCount,externalIds,publicationDate`, with backoff on 429.

- Opened: citations for all five seeds; paper records for 4 of 5.
- Blocked: BeaconKV paper record (429 four times). Several first attempts 429, then 200 on retry.
- Stopped: no.
- Conclusion: §3.

**WebSearch.**

| Query | Result | Status |
|---|---|---|
| `KV cache eviction mechanistic interpretability neurons circuits 2026 arXiv` | Surfaced 2608.28293, 2606.26472 and older items | search-summary; both papers then opened via arXiv |
| `"neuron communities" Goodfire 2611.23112` | No matching result | not evidence of anything |

**Full texts fetched.**
- EchoPress `arxiv.org/html/2610.00412` and abs page: HTTP 200. Read: abstract, §1–6, Tables 1–3 and 6–10. Not read: Tables 4–5 and 11–14, Appendix C.
- `arxiv.org/html/2607.21692`: HTTP 200. Read: abstract; §2.3 in full; isolated lines of §1–2.2; appendix paragraph "Behavior-preserving scores"; Table 26 (partial).

**abs-page existence checks.** `arxiv.org/abs/<id>`, all HTTP 200 with matching titles. v1 dates and latest versions:

| ID | v1 date | Latest |
|---|---|---|
| 2607.21692 | 23 Jul | v5 |
| 2611.02230 | 1 Nov | v1 |
| 2610.14754 | 10 Oct | v1 |
| 2608.08684 | 9 Aug | v1 |
| 2609.16617 | 15 Sep | v2 |
| 2608.28293 | 28 Aug | v1 |
| 2607.21475 | 23 Jul | v3 |
| 2607.13205 | 14 Jul | v2 |
| 2608.01676 | 3 Aug | v1 |
| 2609.08131 | 8 Sep | v1 |
| 2610.03109 | 2 Oct | v1 |
| 2610.23939 | 8 Oct | v1 |
| 2611.05903 | 4 Nov | v1 |
| 2606.26472 | 25 Jun | v4 |
| 2608.01631 | 3 Aug | v2 |
| 2610.02235 | 28 Sep | v2 |
| 2606.01563 | 1 Jun | v1 |
| 2608.03276 | 4 Aug | v2 |
| 2609.34049 | 28 Sep | v1 |
| 2609.27981 | 23 Sep | v1 |
| 2608.08878 | 9 Aug | v1 |
| 2609.36835 | 29 Sep | v1 |
| 2607.27600 | 30 Jul | v1 |

All dates are 2026.

**Not searched:**
- NeurIPS 2026 accepted-paper lists (no OpenReview NeurIPS group query);
- ACL/EMNLP 2026 Anthology;
- Google Scholar;
- arXiv full text;
- the mechanistic-interpretability literature outside KV-cache queries.

**Coordinator leads** (OpenReview IDs from the coordinator; the abstracts read are from my own OpenReview fetch):

| Lead | Where it is in this report |
|---|---|
| RippleKV | arXiv 2608.08684, §2.1 |
| QueryLens | §2.2; no arXiv match in fetched sets |
| Reprieve | §2.2; no arXiv match in fetched sets |
| How Does KV-Cache Eviction Shape Output Divergence? | §2.2; probable arXiv twin 2609.16617 (inferred) |
| Same Memory, Better Answers | §2.1; no arXiv match in fetched sets |

"No arXiv match in fetched sets" is not evidence that no arXiv version exists.

---

## 6. Sources

- EchoPress: https://arxiv.org/abs/2610.00412 ; https://arxiv.org/html/2610.00412 (v1)
- Causal Evidence Sets: https://arxiv.org/abs/2607.21692 ; https://arxiv.org/html/2607.21692
- arXiv abs pages: https://arxiv.org/abs/ + each ID in §2
- OpenReview notes (abstracts via API): https://openreview.net/forum?id= + each OR ID in §2
  - f1yZIgAT2V, y5WiK71CrM, BBTGt5IzyY, 3DeUudQbpw, uwMWFXeMyw, YRA5w87sYs, zKxUf16XnW, lBIad4tLia, UawTnXqsM3, JBy9Au1cJ5, zAjwpbNAIJ, n70H3twrPz, hyTorr2WXN, 9DloiVhj1m, lzzM23NcIO, IKzzezuLKc, 6azVM7Amce, PZDTTxXJ36, GQpzASXYUm, fimb0fTeOA, TgUIFZtPO0, OQhOBMNVeN, 7iccUQ2Se9, kmxFD1i4br
- arXiv API: https://export.arxiv.org/api/query (queries in §5)
- OpenReview API: https://api2.openreview.net/notes/search (terms in §5)
- Semantic Scholar: https://api.semanticscholar.org/graph/v1/paper/arXiv:{2611.23112,2610.06479,2510.00636,2609.04971,2610.00412}/citations
- Project docs used for deduplication: `research/KV_CACHE_SOTA.md` §10, `research/NOVELTY_AUDIT.md`, `research/NOTES.md`

### Key verbatim passages (abstracts unless stated)

- **f1yZIgAT2V:** "Two summary statistics of an attention head's queries, their average direction and how tightly they cluster around it, predict whether the head's KV cache can be evicted blind … with nothing fitted, at a Spearman correlation of at least +0.89 on held-out queries"; "on the LongBench benchmark, whose questions are appended, it is level with Expected Attention within its interval."
- **y5WiK71CrM:** "uses rotary positional embeddings at virtual positions to approximate the attention that cached keys would receive during context reconstruction, without an additional transformer pass or a learned importance predictor."
- **BBTGt5IzyY:** "unseeded scores retain at most 8% of full-cache accuracy at a 10% budget and 21% at 20%. A beam-restricted walk seeded at the question over coreference heads recovers the gold chain".
- **3DeUudQbpw:** "patching the selected retrieval heads restores most of the retrieval loss, and the labels improve KV-cache allocation."
- **2610.14754:** "we define the future utility of a KV entry by how much removing it changes the attention output over the model's own continuations".
- **uwMWFXeMyw:** "decoding jumps from the cue that the window attends to onto a nearby entry point and then reads forward through a span that the window barely sees and eviction removes first."
- **2610.23939:** "we find that the active heads shift between the prefill and decode stages even within a single input."
- **YRA5w87sYs:** "each candidate is scored by how far it moves the next-token distribution from the full cache's. The geometry of the unembedding explains what the output score measures".
- **zKxUf16XnW:** "OCP combines the local cache-read perturbation with the local sensitivity of the dense model."
- **2607.21692**, full text:
  - §2.3: "A block is necessary if masking it changes the full-context answer. A set is sufficient if restriction to that set preserves the answer".
  - §2.2: "Masking a block adds −10⁴ to the attention logits of its positions at every layer for every query outside the block".
  - Appendix: "The first-order estimate tracks exact KL, rank correlation 0.50 to 0.67. It does not track exact gold-drop scores, −0.29 to 0.14."
  - Appendix: "The adaptation uses a different objective, unit, and selection from the cited method."
- **lBIad4tLia:** "perturb one element, replay the identical continuation under teacher forcing, and read the change in log-odds on the decisions it governs, with a placebo control at each distance."
- **2608.08684:** "RippleKV independently injects norm-adaptive perturbations into each layer's value cache and measures the induced KL divergence at the model output over a small calibration set."

*File not committed. The task allowed writing this one file only.*
