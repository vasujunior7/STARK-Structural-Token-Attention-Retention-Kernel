# Novelty Audit

Date: 2026-11-20. Three literature searches fed this audit: a broad threat search on the original
ideas, a targeted search on downstream-aware payload metrics, and a targeted search on
future-query models. Search logs, including queries that returned nothing, are in `NOTES.md`.

Evidence labels: **[V]** I opened the primary source; **[FT]** an agent read the full text;
**[ABS]** abstract only; **[SRC]** source code read.

---

## 1. Verdict

| Proposed contribution | Status | Confidence |
|---|---|---|
| **C1.** Decompose eviction damage over causally validated neuron communities; identify context-reading communities and their head interfaces by neuron-level QK/OV path attribution (H1) | **Application apparently unexplored; the attribution technique is prior work** (neuron circuits across positions, attribution graphs) | ≈75–80% *within KV-cache work*; the interpretability literature was searched only narrowly |
| **C2.** Large-scale causal knockout benchmark of eviction scores with set-level necessity/sufficiency tests (H2) | **Exists in kind at small scale**; ours adds scale, granularity, protocol | ≈85% that the idea is not new |
| **C3.** Future-attention estimate conditioned on interpretable functional units (H3) | Mixture/cluster future-query models: **already done** (decode-time, empirical). Conditioning on functional units: **apparently unexplored**. Closed form: trivial. | high / ≈75% / — |
| **C4.** MLP-neuron-mediated path term in output-aware scoring (H4) | Downstream-aware payload: **already done**. MLP-neuron reader term: **not found**; a variation of Behavior-Preserving KV. | ≈85–90% / ≈65–75% |
| Functional redundancy / coverage (H5) | **Minor variation** of R-KV / KeyDiff / SCTS | high |
| Per-layer/head budgets from functional importance (H7) | **Already done** in several forms | high |
| Oracle-distilled predictor (H9) | **Already done** | high |
| Attention-chunk communities — the existing SubKV (H10) | **Minor variation and combination**; concurrent near-neighbours exist | high |

**Consequence.** The paper cannot be sold as "a better eviction score" or as "graph communities
for eviction". Its defensible core is **C1** — an interpretability result about how cached context
is consumed — with **C3** and **C4** as methods that the analysis motivates and that are honest
extensions of named prior work. If neither method beats its controls, C1 + C2 remain a complete
analysis paper.

---

## 2. The five closest prior works

### 2.1 Behavior-Preserving KV Cache Compression — arXiv:2610.06479 [V, from LaTeX source]
Hwang, Jang, et al., 5 Oct 2026. Scores an eviction by the estimated KL between full-cache and
compressed-cache next-token distributions. The removed term (with attention renormalisation) is
propagated along the **direct residual path** through the final-norm Jacobian and unembedding;
quote: "treats the responses of later attention, MLP, and normalization layers as approximation
error". Mask is shared across KV heads within a layer; scoring positions are prompt-end or recent
generated tokens; greedy pool refinement. Validated against true masked-cache KL on Llama-3.1-8B.
RULER 8K at 75% evicted: 73.8 vs CAOTE 63.1 vs SnapKV 56.8 (full 80.2).

### 2.2 Expected Attention — arXiv:2510.00636 [V, arXiv HTML; code details FT/SRC]
Devoto, Jeblick, Jégou. Models future queries in a head as **one Gaussian** fitted to the prompt's
own pre-RoPE queries (a variant loads offline statistics), closed-form expected attention, score
$(\hat a_i+\epsilon)\lVert W_ov_i\rVert$. Appendix states activations are "predominantly unimodal"
and that explaining this "is not our goal"; multimodality is not listed as a limitation.

### 2.3 BeaconKV — arXiv:2609.04971 [V abstract; method FT] and AgentKV — arXiv:2609.14872 [FT]
BeaconKV (ICML 2026): most decode-time queries attend locally; rare "thought revisiting" queries
read distant context and "cluster into a small number of similarity groups"; keeps 16–32 beacon
queries by farthest-point sampling and max-pools their attention. AgentKV: "future queries form a
mixture over think, act, tool, and others phases", components from a chat-template parser, equal
static weights. Both are decode-time and non-parametric.

### 2.4 KVzip — arXiv:2505.23416, and EchoPress — arXiv:2610.00412 [V abstracts; leaderboard V]
KVzip scores entries by the attention they receive while the model reconstructs its own context
(≈2× prefill) and leads the question-hidden leaderboard. EchoPress approximates that from prefill
queries and keys, reconstructing only the first chunk, and claims parity from 50% to 90% removed.
In our framing these simulate one function — verbatim reconstruction — applied everywhere.

### 2.5 Neuron Communities — arXiv:2611.23112 [V]
Shilov et al. (Goodfire), 17 Nov 2026. Source of the functional units. Attribution and causal tests
"only at the final token position"; states this "will inevitably miss communities that operate
across multiple positions"; interaction with attention heads untested. No application to caches,
pruning or compression; no citing papers yet.

### Also close (cited, not in the top five)
- **Arora, Wu, Steinhardt, Schwettmann, *Language Model Circuits Are Sparse in the Neuron Basis*
  — arXiv:2601.22594 [V]**: gradient-based circuit tracing on raw MLP neurons of
  Llama-3.1-8B-Instruct; "the same unit at different token positions" are distinct nodes, and the
  attention pattern is treated "as a constant elementwise multiplier … on the value activations".
  This is cross-position neuron-to-neuron attribution through frozen attention — the machinery
  behind our value-side decomposition. No mention of caches. Its list of always-on neurons
  overlaps Goodfire's hub list (e.g. L23/N306, L20/N3972, L18/N7417, L16/N1241, L13/N4208), a
  small sign that such units carry over between the base and Instruct models.
- **Anthropic, *Tracing Attention Computation Through Feature Interactions* (2025)** [FT]: attention
  scores as a bilinear function of transcoder-feature activations at query and key positions — the
  precedent for our query-side attribution, at feature rather than raw-neuron level.
- **KVgrad** [SRC + ABS]: $\max_p A\cdot\lVert vW_O\rVert\cdot\lVert\nabla\Phi\rVert$; a downstream
  gradient enters as a scalar norm.
- **SWIFT** (ICLR 2027 submission) [ABS]: second-order output damage, reports ≈0.995 correlation
  with measured damage over 1,792 interventions.
- **"How Active Readout Paths Shape KV-Cache Sensitivity"** (ICLR 2027, withdrawn) [ABS]: asks
  what a score must observe; static vector magnitude ≈ 0 rank correlation, reader routing ≈ 0.75.
- **AvoKV-E** — arXiv:2610.03007 [FT]: leave-one-out replay oracle, 8-step KL, 892 and 5,440
  token-level candidates, one model, diagnostic only.
- **CommunityKV** — arXiv:2610.00418 [FT], **PRKV** — arXiv:2611.24969 [FT], **ChunkKV** —
  arXiv:2502.00299: the neighbours of the existing SubKV prototype.
- **SCTS** — ACL 2026 [FT]: greedy maximum SAE-concept coverage for visual-token pruning.
- **HeadKV, DuoAttention, retrieval heads**: functional roles at head level.
- **CALFA-KV** — arXiv:2611.10511 [FT]: precomputed diagonal Fisher weighting per KV head, for
  quantisation anchors.

---

## 3. Direct comparison

| Research aspect | Closest prior work | Our proposed approach | Actual difference |
|---|---|---|---|
| Unit of functional analysis | Head roles (retrieval heads, DuoAttention, HeadKV); neuron communities at the final position only (Goodfire) | Neuron communities **linked across positions** to cache entries | We connect a causally validated functional unit to the specific keys it requests and values it consumes. Goodfire stops at the predicting position; head-role work has no functional units. |
| How a community is tied to the cache | Goodfire: not studied ("we have not tested that interaction"). Arora et al.: neuron circuits across token positions through frozen attention. Anthropic: attribution graphs across positions, and QK attribution over transcoder features | The same decompositions, with **cache entries** as the source nodes and **communities** as the units: attention logits over upstream neuron writes (query side), neuron inputs over cached values (value side) | **The technique is not new.** Cross-position attribution through frozen attention exists for neurons and features; QK attribution exists for features. New: applying it to causally validated communities, treating individual cache entries as sources, and using it to explain eviction. |
| Explaining eviction failures | Behavioural (Pitfalls), probing (Binding Breaks First, ABS), sensitivity analysis (Active Readout Paths, ABS), diagnostic benchmark (KVDiagnosis, ABS) | Damage decomposed by function: restore one community's activations under the evicted cache and measure recovered KL | Prior analyses say *that* and *where* methods fail; none attributes the failure to named internal functions. Three of the four were read as abstracts only — residual risk. |
| Causal ground truth | AvoKV-E (≤5,440 positions, one model); Behavior-Preserving (mask-level, for validation); SWIFT (1,792 interventions, ABS) | Per-(layer, group, position) knockouts at 10⁶ scale, set-level necessity / sufficiency / context-necessity tests, ≥12 published scores | Scale, granularity and protocol. **Not a new idea.** |
| Future-query model | One Gaussian per head (Expected Attention, GVote); query clusters at decode time (BeaconKV); parser-defined phase mixture (AgentKV); Monte-Carlo rollouts (LORE-KV); reconstruction (KVzip, EchoPress) | Components conditioned on **which context-reading function is active**, statistics estimated offline, applied at prefill with the question hidden | The mixture idea exists. New: the conditioning variable (interpretable, causally validated units), the prefill/query-agnostic regime, and the claim that existing estimators each cover a subset of functions. |
| Payload metric | Isotropic norms (CAOTE, DropKV, LaProx, OBCache, ReST-KV, Expected Attention); unembedding rows on the direct path (Behavior-Preserving); gradient norm (KVgrad) | Add a single hop through selected MLP neurons; static per-head matrix for write-time use | Extends Behavior-Preserving along the path it explicitly omits. The general idea of a downstream-aware payload is **not** new. |
| Role of community structure | — | Tested against all neurons, size-matched random neurons, and attribution-selected unclustered neurons | The paper states its own negative control. If communities do not beat the controls, the claim is withdrawn. |
| Redundancy | Key cosine (R-KV, KeyDiff, GraphKV, MixKV); SAE-concept coverage in vision (SCTS) | Redundancy in function space; measured before any method is built | The measurement itself is missing from the literature. As a method it is a minor variation. |
| Budget allocation | PyramidKV, CAKE, Ada-KV, HeadKV, LU-KV, LaProx, learned gates | Global top-k on scores in common functional units | Not claimed as a contribution. |
| Graph communities on attention (existing SubKV) | CommunityKV, PRKV, ChunkKV, EpiCache | Kept as an internal baseline | We no longer claim this. |

---

## 4. Is each contribution already implemented, a minor variation, a combination, or unexplored?

**C1 — functional read paths.** *A new application of existing attribution machinery.* The
path-attribution technique is prior work (Arora et al.; Anthropic). What was not found is its use
to link communities to cache entries or to decompose eviction damage. On that narrower claim:
*unexplored*, on current evidence. Searches for neuron-, SAE-,
circuit- or interpretability-guided analyses of KV eviction returned no work that decomposes
damage by functional unit (47 arXiv abstracts read under "KV cache" × interpretability terms; 690
ICLR 2027 submissions mentioning KV cache filtered to 20, none matching). The Goodfire paper has no
citing papers. Limits: OpenReview full texts were inaccessible; four nearby analysis papers were
read as abstracts; **all three searches were aimed at KV-cache papers**, so work in the
interpretability literature that extends neuron communities or neuron circuits across positions
for other purposes may exist and was not systematically searched.

**C2 — knockout benchmark.** *Combination and scale-up.* Present it as an instrument, cite
AvoKV-E, Behavior-Preserving, SWIFT, ForesightKV's Golden Eviction, AT2, ContextCite.

**C3 — function-conditioned demand.** *Minor variation in form, new in content.* A reviewer can
fairly call the estimator "Expected Attention with a mixture" — and note that BeaconKV and AgentKV
already use clusters and mixtures. The paper must therefore show (i) that function-defined
components beat query clusters, a long-range-attention proxy and an offline single Gaussian, and
(ii) that the functional view explains *which* failures each existing estimator has.

**C4 — neuron-mediated path.** *Minor variation of Behavior-Preserving KV.* Worth doing because it
targets that method's stated approximation error and has a clean test (reader ladder), not because
it is a new principle.

**Existing SubKV.** *Minor variation and combination.* Do not submit it as the contribution.

---

## 5. Likely reviewer objections

| # | Objection | Answer available now | Evidence still needed |
|---|---|---|---|
| 1 | "Neuron communities describe the predicting position. Why would they say anything about which past entries matter?" | We do not use them at the context position. The link runs through exact decompositions from a community's neurons to the keys it requests and the values it consumes. | H1 results: concentration of context dependence; causal checks by distant-context masking. |
| 2 | "This is Behavior-Preserving KV with a different projection." | Yes for fork B, and we say so. It adds the path that paper names as approximation error, and the ladder isolates each ingredient. | R2–R5 vs R1 on oracle agreement and end task. |
| 3 | "This is Expected Attention with a mixture; BeaconKV and AgentKV already cluster queries." | Agreed on form. The claim is about the conditioning variable and the regime. | Function-conditioned vs query-cluster vs long-range-proxy controls. |
| 4 | "Do communities matter, or would any neuron subset do?" | Pre-registered controls: all neurons, size-matched random, attribution-selected unclustered. | The ladder. If communities do not win, the claim is dropped. |
| 5 | "The dictionary covers ≈10% of prompts and comes from the base model on web text." | Known. We test base → Instruct transfer and run discovery on context-necessary prompts. | Transfer rates; coverage on RULER/LongBench answer positions. |
| 6 | "Direct-path attribution ignores most of the network." | It is exact for the direct path; we measure the share of true knockout damage it explains, by layer. | H2 + H4 measurement. |
| 7 | "The value-side metric barely changes retention sets" (LORE-KV ablation; arXiv:2609.03515). | Behavior-Preserving's singleton score is ≈9 RULER points above the isotropic version of the same term at 75% evicted. The evidence conflicts; we measure it against an oracle. | Oracle agreement by rung. |
| 8 | "EchoPress already gives KVzip quality cheaply." | Then it is a host and a baseline. Our target is the reads the reconstruction family under-protects (aggregation; ≤6% kept; decode-time). | Function-level damage tables for KVzip and EchoPress. |
| 9 | "Your non-uniform budgets are masks, not memory savings." | Report both non-uniform and physically enforced uniform per-head budgets, and measured peak memory. | Harness support. |
| 10 | "Question-visible results flatter attention methods." | Question hidden is the default; question visible reported separately. | — |
| 11 | "Only one model has communities." | Targeted discovery (context-reading communities only) on one second model — Qwen3-8B, or Qwen2.5-7B-Instruct if fp16 is unsafe for Qwen3 on our V100s; report which findings replicate. A full second dictionary is out of reach on the available hardware, and this is stated. | Targeted discovery run. |
| 12 | "Zero-ablation and next-token KL are artificial." | Same conventions as the source work; add mean-ablation and multi-token targets; show oracle-optimal keep-sets also win end-to-end. | H2 validation. |
| 13 | "Random eviction with the prompt kept matches everything on reasoning" (arXiv:2609.03430). | We do not claim the decode-time regime unless H8's prerequisites pass; that baseline is included. | — |
| 14 | "Labels of communities come from an LLM and may be wrong." | No claim depends on label text; classes are re-derived from measured context dependence. | H1. |
| 15 | "The earlier STARK/SubKV manuscript reports different results." | Those were a retention proxy and are withdrawn (`REPOSITORY_AUDIT.md`). | — |
| 16 | "Your path attribution is standard circuit tracing in the neuron basis." | Yes, and it is credited. The contribution is what it is applied to and what it shows about eviction. | The C1 findings themselves. |
| 18 | "Two 7–8B models and ≤ 16k contexts are not enough; where are 70B and 128k?" | Hardware limit (V100 32 GB). Lead with the analysis, which needs depth more than scale; optional 14B on two cards. | Cannot be fully answered on this hardware. |
| 17 | "Attention methods fail the same needle sub-tasks even when they see the question, so your 'unseen query' story is wrong." | Stated in our own motivation. The hypothesis is about decode-step reads, tested by splitting the routing ceiling into prompt-end and decode-step attention. | Gate G4. |

---

## 6. Claims we must not make

- That this is the first downstream-aware or non-isotropic eviction score.
- That this is the first mixture or clustered model of future queries.
- That this is the first causal knockout oracle for KV entries.
- That graph or community structure over the attention matrix is new.
- That interpretability improves eviction — until the controls say so.
- That neuron communities encode token importance.
- Any number from the old manuscript.

## 7. Claims that are available if the experiments support them

- First identification of context-reading neuron communities and their head interfaces (no prior
  instance found; the interpretability literature must be searched properly before this is
  written as "first").
- First decomposition of eviction damage over causally validated functional units, with an
  account of why each family of methods fails where it does.
- A training-free, single-pass score whose components are interpretable functions, evaluated
  against proxy controls.
- The largest public causal-fidelity benchmark of eviction scores, at entry granularity.

---

## 8. Limits of this audit

- OpenReview forum pages and PDFs returned a browser challenge; ICLR 2027 submissions were
  searched by API title/abstract only. SWIFT, Active Readout Paths, Binding Breaks First, KVgrad's
  paper text and several others rest on abstracts or code.
- Semantic Scholar forward citations were rate-limited in the first search and only partly
  available later.
- arXiv searches matched abstracts and, for broad queries, only the top results were read.
- Roughly half of the 2025–26 eviction literature was looked at.
- The mechanistic-interpretability literature was not surveyed beyond the Goodfire-related
  works, one neuron-circuits paper and Anthropic's attribution work. **Run a dedicated search
  there before making any "first" claim for C1.**
- The field moves weekly: four of the papers cited here are less than seven weeks old. **Repeat
  the three searches before submission.**
