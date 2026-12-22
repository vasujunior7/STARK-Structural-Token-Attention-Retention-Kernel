# Stage 1 — Literature gap, novelty verdicts, citation check

Date: 2026-11-20. Labels (Research integrity): **[full]** the relevant passage was read
(verified-in-full-text); **[abs]** abstract or landing page only; **[unv]** unverified (memory or
search snippet). "Within reach" means within the searches listed in §6, with the blocked sources
listed there; it is never evidence of absence.

## 1. What was searched, by whom

| Pass | Scope | Agents | Output |
|---|---|---|---|
| L1 | Interpretability: cross-position attribution, circuit tracing, neuron communities, long-context mechanisms | 1 | `raw/S1_interp_literature.md` |
| L2 | Retrieval / readout heads, head-importance for KV compression, analyses of what eviction breaks | 1 | `raw/S1_head_level_literature.md` |
| L3 | KV-eviction papers Jun–Nov 2026 (≈1,180 arXiv records + 461 OpenReview notes screened; ≈55 read past the title), forward citations, EchoPress full text | 1 | `raw/S1_recent_2026.md` |
| Gap-fill workflow | Seven further modalities (Goodfire / Alignment Forum / Anthropic; attribution machinery; binding and retrieval mechanisms; the four blocked OpenReview papers; new 2026 threats; alternative indexes; venue lists), then **2–3 independent skeptics per kill/shrink candidate**, a completeness critic, and a second sweep on the critic's five gaps | 189 | `raw/S1_gapfill_full.json` |
| Citation check | Every reference in the plan | lead | `S1_citation_check.md` |

Totals: 226 candidates in the workflow (138 rated "none" by their finders, 88 adversarially
verified: **45 confirmed, 43 refuted, 0 unverifiable**). Earlier agents add about 60 papers read
at full or abstract level.

## 2. Bottom line

1. **No paper found kills any contribution.**
2. **C1 survives, but only in a narrower form.** The *machinery* (cross-position neuron and
   feature attribution, QK/OV decomposition, restore-and-measure) is established; even the
   *idea* of linking MLP neurons across positions through specific heads has been shown
   qualitatively (Goodfire's "Already Clean" essay). What was not found: **decomposing KV-eviction
   damage over causally validated neuron groups, at cache-entry resolution, tested against a
   head-level account.**
3. **The head-level account is stronger than the plan assumed.** Several 2026 works localise
   compression damage to a few heads or predict per-head damage well (§4). C1 must show what
   communities add beyond heads.
4. **C2's protocol has a 2019 ancestor** (ERASER's comprehensiveness / sufficiency) and several
   2026 neighbours; only entry granularity and scale remain distinctive.
5. **C3 (fork A) is crowded and already withdrawn as specified** (Stage 2, M14).
6. **C4 remains a marginal extension**, and one paper reports that a first-order estimate of the
   kind C4 extends tracks exact KL but not the gold-answer drop.

## 3. Updated novelty table

| Claim | Closest prior work (access) | What it already does | What remains | Verdict (within reach) |
|---|---|---|---|---|
| **C1a** — context-reading neuron communities linked across positions to heads and cache entries | Cammarata, *Neural Networks Are Already Clean*, Goodfire essay, Oct 2026 **[full]** · Tigges et al., *Neurons as an Interpretable Basis*, Goodfire, Nov 2026 **[full]** · Neo, Cohen, Barez, *Interpreting Context Look-ups in Transformers: Investigating Attention-MLP Interactions*, arXiv:2402.15055, EMNLP 2024 **[full]** · *From Embeddings to Attention Heads* (ICLR 2027 sub., 4aYh43qOZi) **[abs]** · IRCAN, arXiv:2406.18406 **[full]** · Goodfire Neuron Communities, arXiv:2611.23112 **[full]** | Essay: in Qwen3-32B, specific heads read neurons at source tokens and write onto a destination neuron, with head-ablation and attention-blocking tests, on hand-picked examples. Tigges et al.: exact same-position input decomposition of neurons plus community grouping; name attention mediation as next work. 2402.15055: neurons → responsible upstream heads. | Systematic (not hand-picked), causally certified communities; KV-group / cache-entry resolution; a null-calibrated comparison with heads | **Minor-to-moderate extension. Not "first".** Live race: the Goodfire team (incl. Haklay, lead author of position-aware circuit discovery, arXiv:2502.04577 **[abs]**) has named this as its next step |
| **C1b_i** — exact value-side and query-side attributions at raw-neuron level | Arora et al., arXiv:2601.22594 **[full]** · *Every Component Is a Lookup*, arXiv:2605.23393 **[full]** · Kamath et al. 2025 QK attribution; Ameisen et al. 2025 attribution graphs **[full]** · Anthropic *HeadVis* 2026 **[full]** · *Few Neurons, Many Roles* (ICLR 2027 withdrawn, lsAebgJ9sd) **[abs]** · DePass 2510.18462, AtP* 2403.00745, *Pinpointing Attention-Causal Communication* (NeurIPS 2025) **[full]** | Cross-position neuron graphs with frozen attention; recursive Q/K/V-branch credit to upstream writers including MLP neurons' pre-activations; exact softmax decomposition with live restoration for raw MLP neurons acting through later queries/keys | Nothing as a method | **Already done. A tool, not a contribution.** Cite |
| **C1b_ii** — decompose eviction damage over neuron groups by restoration | *Few Neurons, Many Roles* (restore-and-measure precedent, sink pathway) **[abs]** · *Pinpoint Quantization* (ICLR 2027 sub., mcts2oO1Og: traces quantization damage to heads and MLP neurons, restores precision there) **[abs]** · *Binding Breaks First* (IhsolEaSIb) **[abs]** · *How Active Readout Paths Shape KV-Cache Sensitivity* (t8K5QVa4lU) **[abs]** | Mechanistic accounts of *quantization* damage; probing / readout-path analyses of eviction damage at abstract level | Restoration-based decomposition of *eviction* damage over certified neuron groups, vs heads | **Apparently unexplored within reach; moderate confidence.** Four closest papers are abstract-only (OpenReview PDFs blocked) |
| **C2** — entry-granular causal knockout benchmark with set-level tests | ERASER, arXiv:1911.03429 (comprehensiveness / sufficiency) **[full]** · *Learning What Matters: Causal Evidence Sets*, arXiv:2607.21692 (block-level necessity / sufficiency by attention masking) **[full]** · *Beyond Attention Entropy* (Zenodo, ≈1.5M single-head interventions) **[full]** · SWIFT (1,792 interventions) **[abs]** · *Pixel Decodability…*, arXiv:2609.13012 **[full]** · AvoKV-E **[full]** · *Protection Is (Nearly) All You Need*, arXiv:2605.18053 **[full]** · BridgeBench (BBTGt5IzyY) **[abs]** | Set-level necessity / sufficiency metrics (2019); block-level causal evidence sets for KV pruning; massive head-level intervention studies | Entry (position, layer, KV-group) granularity at scale; oracle certified equal to the physical-pruning harness | **Minor variation in protocol; scale and granularity only.** Never "largest" without a count |
| **C3** — function-conditioned future-attention estimate | LU-KV 2602.08585 (recomputed leaderboard cells) **[full]** · EchoPress 2610.00412 **[full]** · FAS-KV (thWVV8EJLU: one shared linear direction in key space predicts future attention) **[abs]** · LookaheadKV, GateSight, MM-ShiftKV 2607.22586, *Evicted Blind* (f1yZIgAT2V) **[full/abs]** · BeaconKV, AgentKV **[full]** | Cheap question-hidden scoring; offline head budgets; decode-aware prefill selection; query-statistics predictors | Conditioning on functional units only | **Crowded; fork A withdrawn as specified (Stage 2)** |
| **C4** — MLP-neuron path in output-aware scoring | Behavior-Preserving KV 2610.06479 **[full]** · KVgrad **[abs + code]** · SWIFT **[abs]** · Causal Evidence Sets **[full]** | Downstream-aware payloads; Causal Evidence Sets reports a first-order estimate tracks exact KL (rank 0.50–0.67) but not gold-answer drop (−0.29 to 0.14) (agent-reported numbers, full text) | The MLP hop specifically | **Minor variation of Behavior-Preserving KV** |

## 4. Evidence that bears on the hypotheses (not on novelty)

These do not take priority away; they make the central hypothesis harder to win.

| Finding | Source (access) | Bearing |
|---|---|---|
| A forward-only per-head score predicts single-head approximation damage with AUROC 0.93–0.96 (≈1.5M interventions, three models); attention entropy only 0.58–0.81 | *Beyond Attention Entropy*, Zenodo 10.5281/zenodo.23687858 (not peer reviewed) **[full]** | Head-level damage is highly predictable → communities must add *beyond* heads |
| Multi-key retrieval loss in sparse-attention models traced to 3–4 "blind" KV heads; full attention in those heads alone recovers most of it | *Lost in a Few Heads*, arXiv:2611.21917 / A3NX4PJc0I **[full]** | Same |
| LU-KV head budgets lift Expected Attention's `niah_single_3` from 11.4 to 100.0 (0.75 removed) and 0.0 to 92.6 (0.875) | KVPress leaderboard, recomputed by the lead from `metrics.json` **[repository]** | Same; fork A's niche closes |
| Depth of the scoring layer governs eviction quality across 21 models | *Who Should Score the Cache?*, arXiv:2611.02230 **[full]** | Simple structural variables explain much |
| With prompt-boundary protection, simplified scorers are TOST-equivalent to LRU at K = 32 | *Protection Is (Nearly) All You Need*, arXiv:2605.18053 (single author) **[full]** | Scoring may matter less than structure in some regimes |
| Neuron-attribution studies of context reliance in RAG report distributed reliance and use attribution as a readout only | ReNA (BK3VnIymLp), NADM (vzEZrd9Bee) **[abs]**; skeptics rejected them as *novelty* threats | Adverse prior for G3 ("concentration") — record, test |
| The Neuron Communities paper is ICLR 2027 submission eU753ZhN5y; its OpenReview abstract reports coverage 13.9 / 11.8 / 4.2% vs 10.3 / 8.7 / 3.3% in arXiv v1 | OpenReview search API **[abs]**; arXiv v1 **[full]** | Version difference to cite correctly; reviews of the anchor paper are in progress |

## 5. Verdict on every priority sentence in the plan

| Where | Sentence (abridged) | Verdict | Replacement wording |
|---|---|---|---|
| `NOVELTY_AUDIT.md` §7 | "First identification of context-reading neuron communities and their head interfaces" | **Withdraw.** Shown qualitatively in Goodfire's essay; neuron→head links in 2402.15055 and 4aYh43qOZi | "A systematic, null-calibrated identification of context-reading neuron communities, resolved to KV groups" |
| `NOVELTY_AUDIT.md` §7 | "First decomposition of eviction damage over causally validated functional units" | **Keep only with the search statement.** | "Searches of arXiv, OpenReview (search API), ACL Anthology, Semantic Scholar/OpenAlex and transformer-circuits found no earlier decomposition of KV-eviction damage over causally validated neuron groups; four close OpenReview submissions could not be opened (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev)" |
| `NOVELTY_AUDIT.md` §7 | "The largest public causal-fidelity benchmark … at entry granularity" | **Withdraw "largest".** ≈1.5M head-level interventions already exist; no count of entry-level studies was made | "An entry-granular causal benchmark of eviction scores with set-level tests, certified against the physical-pruning harness" |
| `NOVELTY_AUDIT.md` §7 | "A training-free, single-pass score whose components are interpretable functions" | **Withdraw for now** (fork A withdrawn as specified) | — |
| `NOVELTY_AUDIT.md` §1 C1 row | "Application apparently unexplored" | **Narrow** to C1b_ii and the head comparison | as above |
| `RESEARCH_HYPOTHESES.md` H5 | "a measurement nobody has published" (kept-set redundancy) | **Unverified** — not specifically searched | "not found in the sources searched" |
| `EXPERIMENTAL_PLAN.md` §4.1 | multi-query SQuAD "fills a stated gap: no paper tabulates this" | **Unverified.** QueryLens (GQpzASXYUm) is about chunk-assembled caches, not second-question accuracy **[abs]**; no systematic search was run | "We found no table of second-question accuracy in the papers read" |
| `KV_CACHE_SOTA.md` §6 | "Bridge tokens are systematically evicted" — "no measurement of this was found" | **Contradicted.** BridgeBench (BBTGt5IzyY) is a counterfactual benchmark with known bridges **[abs]** | Cite BridgeBench; drop the sentence |
| `MASTER_RESEARCH_PLAN.md` §2, §7 | "Not found in KV-cache work: … linking communities to cache entries across positions" | **Narrow**; the linking itself is shown qualitatively outside KV work | as for C1a |

## 6. Searches, and what did not load

Full query logs are in the raw reports. Blocked or partial, and therefore **not** evidence of
absence:

- **OpenReview full texts** (403 challenge on every PDF / attachment / note endpoint): SWIFT,
  *How Active Readout Paths…*, *Binding Breaks First*, *What Survives Eviction?*, BridgeBench,
  *Evicted Blind*, *Functional Attention Heads*, QueryLens, OCP, KVgrad. **A person with a
  browser should fetch these four first: t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev.**
- **OpenReview discussion of the anchor paper** (eU753ZhN5y) — forum blocked; time-sensitive.
- **Google Scholar** (403), **DBLP** (bot check on every call), **Semantic Scholar** (429 on most
  calls), **arXiv export API** (429 on one batch; queries listed in the raw report did not run).
- The Research Desk local reference checker failed to start; the hosted checker was rate-limited.
- Stopped early by time-box: attribution-machinery, binding/retrieval and alternative-index
  sweeps.

The completeness critic's remaining gaps: interpretability-side ICLR 2027 submissions that never
mention caches were not listed systematically; most of the 87 works citing Expected Attention
were not screened; C2 was not compared with the full context-attribution evaluation literature.

## 7. Related-work outline (Research Desk *related-work* format)

Cites only sources in the project's own documents and these reports; `[citation needed]` marks
gaps.

1. **Scoring and allocating the KV cache.** Attention-mass and observation-window scores
   (H2O, SnapKV), output-aware scores (CriticalKV, CAOTE, DropKV, Behavior-Preserving KV),
   reconstruction scoring (KVzip, EchoPress), and head- or layer-level allocation (Ada-KV,
   HeadKV, DuoAttention, LU-KV). Limitation that matters here: they score entries without saying
   *which computation* the entry serves.
2. **Explaining eviction failures.** Retrieval heads explain long-context factuality and
   compression failure (Wu et al., ICLR 2025 oral); per-head damage is predictable
   (*Beyond Attention Entropy*) and localised (*Lost in a Few Heads*); probing and readout-path
   analyses report binding failures (*Binding Breaks First*, *Active Readout Paths*, abstract
   only). Limitation: units are heads or probes, not causally validated functional units of the
   MLP.
3. **Functional units inside the model.** Neuron communities (Goodfire, arXiv:2611.23112), neuron
   circuits across positions (Arora et al.), attribution graphs and QK attribution (Anthropic),
   neuron-to-head links in context look-ups (Neo et al.; Cammarata's essay). Limitation: never
   applied to what eviction removes.
4. **Causal evaluation of importance.** Comprehensiveness and sufficiency (ERASER), causal evidence
   sets for context pruning (arXiv:2607.21692), large intervention studies (SWIFT, abstract only).
   Limitation: block or head granularity; not certified against physical pruning.

**Gap (to be earned by the experiments, not asserted):** whether eviction damage factors through
causally validated neuron communities beyond what attention heads explain — and, if so, which
communities each family of eviction methods starves. `[citation needed: any work that decomposes
KV-eviction damage over MLP neurons or features — none found within reach]`

## 8. Citation check

See `S1_citation_check.md`. All 97 cited arXiv IDs exist and match; two descriptions need
correction (2611.07605 named by its title; 2509.04479 described as clustering analysis, not
community detection); venue claims spot-checked hold. A planted fake ID and a planted mislabel
were both caught.

## Appendix — all 88 adversarially verified candidates

Outcome = majority of accessible skeptic votes. "shrinks" = substantive overlap with the claim;
"refuted" = skeptics judged the overlap topical or the description wrong.

| Outcome after skeptics | Level | Claims touched | Paper | Identifier | Verifier access |
|---|---|---|---|---|---|
| confirmed | shrinks | C3 | A Shared Future-Attention Direction in Key Space for KV Cache Eviction (FAS-KV) | OpenReview thWVV8EJLU | abstract-only |
| confirmed | shrinks | PREMISE, C2 | Afterglow: Propagating Importance Forward to Retain Answer Spans in Query-Aware KV Cache Eviction | OpenReview w2RJU9nP89 | abstract-only |
| confirmed | shrinks | C1b_i | AtP*: An efficient and scalable method for localizing LLM behaviour to components | arXiv:2403.00745 | verified-in-full-text |
| confirmed | shrinks | PREMISE | Beyond Attention Entropy: Predicting the Damage of Approximating Attention Heads | doi:10.5281/zenodo.23687858 (Zenodo record 23688548, v1.0.1) | verified-in-full-text |
| confirmed | shrinks | PREMISE, C1b_ii | Binding Breaks First: Diagnosing Contextual Hallucinations under KV-Cache Compression | OpenReview IhsolEaSIb (ICLR 2027 Submission58174) | abstract-only |
| confirmed | shrinks | C2, PREMISE, C1a | Bridges over Heavy Hitters: A Causal-HITS Theory and Counterfactual Benchmark for Attention-Graph KV-Cache Compression (BridgeBench) | OpenReview BBTGt5IzyY | abstract-only |
| confirmed | shrinks | C1b_i | DePass: Unified Feature Attributing by Simple Decomposed Forward Pass | arXiv:2510.18462 | verified-in-full-text |
| confirmed | shrinks | C1b_i | Dictionary Learning Improves Patch-Free Circuit Discovery in Mechanistic Interpretability: A Case Study on Othello-GPT | arXiv:2402.12201 | verified-in-full-text |
| confirmed | shrinks | C2 | ERASER: A Benchmark to Evaluate Rationalized NLP Models | arXiv:1911.03429v2 | verified-in-full-text |
| confirmed | shrinks | C3 | EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction | OpenReview kmxFD1i4br | verified-in-full-text |
| confirmed | shrinks | PREMISE, C3 | Emergent Structure in the Marginal Attention Space of Language Models (ICLR 2027 version titled 'Emergent Structure in the Attention Space o | arXiv:2610.03109; OpenReview FvXof9xMtt | verified-in-full-text |
| confirmed | shrinks | C1b_i, C1a | Every Component Is a Lookup: One Linear Graph for Interaction, Composition and Attribution | arXiv:2605.23393 | verified-in-full-text |
| confirmed | shrinks | C1b_i | Feature-Resolved Attention | OpenReview qXsKQgD1FV | abstract-only |
| confirmed | shrinks | C1b_i, C1b_ii | Few Neurons, Many Roles: Sparse MLP Neurons That Control Attention Sinks | lsAebgJ9sd | abstract-only |
| confirmed | shrinks | C1b_i | Finding Interpretable Prompt-Specific Circuits in Language Models (ACC++) | arXiv:2602.13483 | verified-in-full-text |
| confirmed | shrinks | C1a, C1b_i | From Embeddings to Attention Heads: Input-Agnostic Tracing of Embedding-MLP-Attention Circuits in LLMs | 4aYh43qOZi | abstract-only |
| confirmed | shrinks | C3 | GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs | OpenReview Y0PcaDAZZ9 | verified-in-full-text |
| confirmed | shrinks | C2, C4, PREMISE | How Active Readout Paths Shape KV-Cache Sensitivity | OpenReview t8K5QVa4lU (ICLR 2027 Submission21676) | abstract-only |
| confirmed | shrinks | C1a | IRCAN: Mitigating Knowledge Conflicts in LLM Generation via Identifying and Reweighting Context-Aware Neurons | arXiv:2406.18406 | verified-in-full-text |
| confirmed | shrinks | C1b_i | Interpreting Attention Layer Outputs with Sparse Autoencoders | arXiv:2406.17759 | verified-in-full-text |
| confirmed | shrinks | C1a, C1b_i | Interpreting Context Look-ups in Transformers: Investigating Attention-MLP Interactions | arXiv:2402.15055 | verified-in-full-text |
| confirmed | shrinks | C2 | Is Attention Interpretable? | arXiv:1906.03731v1 | verified-in-full-text |
| confirmed | shrinks | C4, C3 | KVgrad: Query-Agnostic KV Cache Eviction via Gradient-based Global Importance Scoring (author project page) | OpenReview sNzMoG8Zxe / cg1wTCJjjk (not opened, bot check); project pa | abstract-only |
| confirmed | shrinks | PREMISE | LKV: End-to-End Learning of Head-wise Budgets and Token Selection for LLM KV Cache Eviction | ACL Anthology 2026.emnlp-main.1183 | verified-in-full-text |
| confirmed | shrinks | C1b_i | Layer-wise Target Propagation: Efficient Component Attribution through Target Centric Propagation (published at ICML 2026 as 'Dual Path Attr | arXiv:2603.19742 | verified-in-full-text |
| confirmed | shrinks | C2, C4, PREMISE | Learning What Matters: Causal Evidence Sets for Global Context Pruning (v5; earlier title 'Causal Evidence Sets') | arXiv:2607.21692 | verified-in-full-text |
| confirmed | shrinks | C2 | Learning to Attribute with Attention | arXiv:2504.13752 | verified-in-full-text |
| confirmed | shrinks | C3 | LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation | OpenReview RVLMGPXt2i | verified-in-full-text |
| confirmed | shrinks | PREMISE | Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention (OpenReview title adds '... Language Models') | arXiv 2611.21917 (v1 2026-11-16); OpenReview A3NX4PJc0I | verified-in-full-text |
| confirmed | shrinks | PREMISE | Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention Language Models | OpenReview A3NX4PJc0I | verified-in-full-text |
| confirmed | shrinks | C3 | MM-ShiftKV: Decode-Aware Prefill-Stage KV Selection for Multimodal Large Language Models | arXiv:2607.22586 | verified-in-full-text |
| confirmed | shrinks | C1a, C1b_i, C2 | Neural Networks Are Already Clean | https://already-clean.goodfire.com/ (redirect from https://www.goodfir | verified-in-full-text |
| confirmed | shrinks | C1a | Neuron Atlas - Qwen3.6 (Goodfire, Tigges et al.), subcircuit-mode data release 2026-11-09-082204 | https://static.goodfire.ai/neuron-atlas/2026-11-09-082204/ (subcircuit | verified-in-full-text |
| confirmed | shrinks | C1a, C1b_i | Neurons as an Interpretable Basis | https://www.goodfire.com/research/neurons-as-an-interpretable-basis | verified-in-full-text |
| confirmed | shrinks | PREMISE | PeekKV: The First Content Token Already Knows Which Heads Matter | arXiv:2610.23939 | verified-in-full-text |
| confirmed | shrinks | C1b_ii | Pinpoint Quantization: A Mechanistic Account of Tail-Capability Failures in Quantized LLMs | OpenReview mcts2oO1Og | abstract-only |
| confirmed | shrinks | C1b_i | Pinpointing Attention-Causal Communication in Language Models | NeurIPS 2025 (DOI 10.52202/085713-1239) | verified-in-full-text |
| confirmed | shrinks | C2 | Pixel Decodability Is Not a Compression Signal: Causally Evaluating Importance Proxies for Visual KV-Cache Eviction | arXiv:2609.13012 | verified-in-full-text |
| confirmed | shrinks | C2, PREMISE | Protection Is (Nearly) All You Need: Structural Protection Dominates Scoring in Globally Capped KV Eviction | arXiv:2605.18053v1 | verified-in-full-text |
| confirmed | shrinks | C2, C4 | SWIFT: Second-order Weighted Importance For Tokens | OpenReview mzHYHjcJev (ICLR 2027 Submission15944) | abstract-only |
| confirmed | shrinks | C1b_i | Sparse Attention Decomposition Applied to Circuit Tracing | arXiv:2410.00340 | verified-in-full-text |
| confirmed | shrinks | C2 | The KV-Surgeon: Compensation-Aware Offline KV-Cache Compaction | arXiv:2610.25933 | verified-in-full-text |
| confirmed | shrinks | C3, PREMISE, C2 | Whether a KV Cache Can Be Evicted Blind Is a Property of Its Queries ('Evicted Blind') | OpenReview f1yZIgAT2V | abstract-only |
| confirmed | shrinks | PREMISE | Who Should Score the Cache? Mid-Depth Layers Are the Best Judges of KV-Cache Eviction | arXiv:2611.02230 | verified-in-full-text |
| confirmed | none | C4 | Reformulating KV Cache Eviction Problem for Long-Context LLM Inference (LaProx) | IomgdYliGM | verified-in-full-text |
| refuted | none | C2 | A Benchmark for Interpretability Methods in Deep Neural Networks (ROAR) | arXiv:1806.10758v3 | verified-in-full-text |
| refuted | none | PREMISE | A Circuit for In-Context Learning | arXiv:2611.05344 | verified-in-full-text |
| refuted | none | C2 | A Comparative Study of Faithfulness Metrics for Model Interpretability Methods | arXiv:2204.05514v1 | verified-in-full-text |
| refuted | none | PREMISE, C2 | A Sparse Circuit for Context To Query Information Transfer | VOfnXx520k | abstract-only |
| refuted | none | PREMISE | A Systematic Study of Functional Attention Heads in Language Models | OpenReview 3DeUudQbpw | abstract-only |
| refuted | none | C2 | Adaptive Filtering of the KV Cache: Diagnosing and Correcting Structural-Role Bias in LLM Inference | arXiv:2607.13205v2 | verified-in-full-text |
| refuted | none | C3, PREMISE | Attention Mean Fields Predict Average Representation Dynamics and Reveal Context-Specific Computation (ICLR 2027 version titled 'Attention M | arXiv:2609.16382; OpenReview vVAKQE4hAE | verified-in-full-text |
| refuted | none | C2 | Attention is not Explanation | arXiv:1902.10186v3 | verified-in-full-text |
| refuted | none | C2 | AttriBoT: A Bag of Tricks for Efficiently Approximating Leave-One-Out Context Attribution | arXiv:2411.15102v3 | verified-in-full-text |
| refuted | none | C1b_ii, PREMISE | Attributing Response to Context: A Jensen-Shannon Divergence Driven Mechanistic Study of Context Attribution in Retrieval-Augmented Generati | arXiv:2505.16415 | verified-in-full-text |
| refuted | none | C2 | CASK: Core-Aware Selective KV Compression for Reasoning Traces | arXiv:2604.10900v1 | verified-in-full-text |
| refuted | none | C4 | CausalPrune: Counterfactual Causal Token Pruning for Efficient Large Vision-Language Models | arXiv:2611.00058 | verified-in-full-text |
| refuted | none | PREMISE, C1b_ii | Different Heads, Same Fragile Tasks: Cross-Model Correspondence in Retrieval-Head Effects | OpenReview OaVF3mtujz | abstract-only |
| refuted | none | PREMISE, C3 | Distance-KV: Exploiting Relative Distance for Efficient Long-Context Inference | arXiv:2609.32663 | verified-in-full-text |
| refuted | none | C3 | ER-KV: Eviction Risk-Aware KV Cache Compression for Efficient Long Reasoning | OpenReview 7uecAMB3Wj | abstract-only |
| refuted | none | C2 | Evaluating the Faithfulness of Importance Measures in NLP by Recursively Masking Allegedly Important Tokens and Retraining | arXiv:2110.08412v3 | verified-in-full-text |
| refuted | none | C1b_ii, C1a | From Detection to Mitigation: Neuron Attribution for Contextual Hallucination in RAG (NADM) | vzEZrd9Bee | abstract-only |
| refuted | none | C3 | Future Forcing: Future-aware Training-free KV Cache Policy for Autoregressive Video Generation | arXiv:2605.30083; OpenReview z6I3thBB6N (ICLR 2027 desk rejected), B5m | verified-in-full-text |
| refuted | none | C3, C2 | GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs | arXiv:2610.14754 | verified-in-full-text |
| refuted | none | C1b_i | HeadVis: An Interactive Tool For Investigating Attention Heads | https://transformer-circuits.pub/2026/headvis/index.html | verified-in-full-text |
| refuted | none | PREMISE | How LLMs Are Persuaded: A Few Attention Heads, Rerouted | NmBQnuR6vh | verified-in-full-text |
| refuted | none | C2, C1b_ii | How to use and interpret activation patching | arXiv:2404.15255v1 | verified-in-full-text |
| refuted | none | C3 | LARK: Low-Rank Archived Retention of KV Cache via Linear Expected-Attention Scoring | OpenReview n70H3twrPz | abstract-only |
| refuted | none | C1a, C1b_ii | Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models (ICLR 2027 OpenReview version of the covered arXiv | eU753ZhN5y | verified-in-full-text |
| refuted | none | PREMISE, C4 | Logit-Contribution Scoring Identifies Non-Literal Retrieval Heads | arXiv:2607.01002 | verified-in-full-text |
| refuted | none | C3 | Lookahead Q-Cache: Achieving More Consistent KV Cache Eviction via Pseudo Query | OpenReview:RSgZLj3F2L | verified-in-full-text |
| refuted | none | C2 | On the Efficacy of Eviction Policy for Key-Value Constrained Generative Language Model Inference (RoCo) | arXiv:2402.06262v2 | verified-in-full-text |
| refuted | none | C2 | Quantifying Context Mixing in Transformers (Value Zeroing) | arXiv:2301.12971v2 | verified-in-full-text |
| refuted | none | C2 | RISE: Randomized Input Sampling for Explanation of Black-box Models | arXiv:1806.07421v3 | verified-in-full-text |
| refuted | none | C1a, C1b_ii | ReNA: Detecting Contextual Hallucinations in RAG via Reference-Contrast Neuron Atlas | BK3VnIymLp | abstract-only |
| refuted | none | PREMISE | Reading Attribution from Attention: Evidence Heads as Latent Attribution Mechanisms in LLMs | 0QJyU7Bb8Y | abstract-only |
| refuted | none | PREMISE, C3 | Retrieval Heads are Dynamic | arXiv:2602.11162 | verified-in-full-text |
| refuted | none | C1a | SCoNE: Selective Context-aware Neuron Editing for Robust Retrieval-Augmented Generation | arXiv:2609.00689 | verified-in-full-text |
| refuted | none | C2 | SelfCite: Self-Supervised Alignment for Context Attribution in Large Language Models | arXiv:2502.09604v3 | verified-in-full-text |
| refuted | none | C1a | Stable MLP Pools with Task-Dependent Communication Geometry in Context-Memory Arbitration | Y2TkqyeZyi | abstract-only |
| refuted | none | PREMISE | Tangram: Unlocking Non-Uniform KV Cache Compression for Efficient Multi-turn LLM Serving | arXiv:2606.06302 | verified-in-full-text |
| refuted | none | C1a, C1b_i | The Communication Map of a Transformer | IHLizuY9lH | verified-in-full-text |
| refuted | none | C2 | The Out-of-Distribution Problem in Explainability and Search Methods for Feature Importance Explanations | arXiv:2106.00786v2 | verified-in-full-text |
| refuted | none | C2 | TracLLM: A Generic Framework for Attributing Long Context LLMs | arXiv:2506.04202v3 | verified-in-full-text |
| refuted | none | C1a | Understanding Context Utilization via Neuron Sinks | lxLiDWpG89 | abstract-only, verified-in-full-text |
| refuted | none | C1a | Where Does Robustness Live? Neuron-Guided Adaptation for Retrieval-Augmented Language Models (NeuRIT) | arXiv:2604.02194 | verified-in-full-text |
| refuted | none | C3 | Where Matters More Than What: Decoding-aligned KV Cache Compression via Position-aware Pseudo Queries (DapQ) | arXiv:2603.11564v1 | verified-in-full-text |
| refuted | none | C1b_ii | Why Do Some Inputs Break Low-Bit LLM Quantization? | arXiv:2506.12044 | verified-in-full-text |