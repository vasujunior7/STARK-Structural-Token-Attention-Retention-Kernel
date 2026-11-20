# S1 — Head-level literature and analyses of what KV eviction breaks

Date: 2026-11-20. Literature search by one AI session (Claude, agent run). Time-boxed at about 25 minutes, then slightly over to read passages that decide table cells. **Not an outside review.**

**Tools used.** curl against the arXiv API, arXiv HTML/PDF, the GitHub REST API and raw.githubusercontent; pdftotext. The WebSearch and WebFetch tools: their results pass through a summarising model, so search summaries are labelled as such. An AI "advisor" reviewer read this session's transcript twice and suggested checks and edits; that is not an outside review either.

**Label legend**, mapped to the brief's terms:

| My label | Brief's term | Meaning |
|---|---|---|
| read-directly (named passages) | verified-in-full-text, passage-level | I read the quoted or named passages of the full text, not the whole paper |
| abstract-only | abstract-only | Only the abstract was read |
| keyword search | (not a reading) | I searched the downloaded full text for terms. Used for "0 hits" statements only |
| repository | repository | Taken from code or a README I opened |
| unverified (blocked) | unverified | The source could not be opened |

**First, the limits.** The four OpenReview-only analysis papers were **not opened** in this session. They are "How Active Readout Paths Shape KV-Cache Sensitivity", "Binding Breaks First", "What Survives Eviction?" and SWIFT. OpenReview returned a 403 challenge for the API v1, API v2, forum and PDF URLs. Their titles, statuses and content come only from the task brief and from `research/NOVELTY_AUDIT.md`, so they are **unverified** here. Nothing below shows that a neuron- or path-level account of eviction damage is absent from them.

For papers whose full text was downloaded, I read the **passages quoted or named**, not the whole paper. Each row says how far it was read. "Keyword search" means I searched the downloaded text for terms. It is a search result, not a reading.

---

## 1. Bottom line

1. **Head-level accounts of eviction damage already exist, are published, and are partly causal.** The accounts based on restricting or protecting a head's cache are all in the retrieval / passkey regime. For decode-time reasoning there is a head-redundancy account (Random Attention), plus head sets optimised against outcomes (RLKV, PruLong; Focus-KV as a repo only).
   - **DuoAttention (ICLR 2025)** defines a "retrieval head" by the damage caused when *that head's* KV cache is cut to sinks plus recent tokens. That is an eviction intervention, applied per head. It also shows passkey retrieval failing when the middle tokens of retrieval heads are pruned.
   - **RazorAttention** protects the caches of different head groups and measures the result: retrieval heads, random heads, none.
   - **Wu et al. (ICLR 2025 oral)** state outright that some compression methods fail "because they removes the retrieval head". Their causal test is head *masking*, not cache eviction.
   - **Random Attention (2609.03430)** pins a planted fact to chosen KV heads. It finds that a value stays usable while some heads keep a copy, which is a head-level redundancy account of why eviction does little damage on reasoning traces.

   A reviewer can therefore point to published, causal, head-level explanations of eviction damage. C1 cannot be "the first account of which internal components read cached context". It has to show **explanatory power beyond a head-level model**.

2. **Keyword search result: no decomposition of eviction damage over neurons, SAE features, transcoder features or circuits was found** in the 18 downloaded full texts, read at the cited passages, or in 8 extra abstracts.
   - In all 18 texts, the terms "sparse autoencoder" and "transcoder" have zero hits.
   - The nonzero "neuron" and "circuit" hits are reference-list entries. These are in QRHead (Knowledge neurons; Confidence regulation neurons) and Wu et al. (Transformer Circuits Thread).
   - PruLong's "patching" means chunked-eviction patching, not activation patching.
   - 2607.20524 *recommends* "head-level analysis, activation patching [10], or residual stream decomposition" over aggregate attention statistics. Within the passages read, it does not run them on eviction.

   This is not a novelty claim. The blocked OpenReview papers are the main residual risk: per the project's earlier abstract-only notes, Active Readout Paths reports "reader routing" and Binding Breaks First uses probing.

3. **The head-level control a reviewer would expect is DuoAttention's per-head gate.**
   - Its definition is causal and tied to cache restriction.
   - Published scores exist for `Meta-Llama-3.1-8B-Instruct`, among other models.
   - NVIDIA kvpress loads those scores in `DuoAttentionPress`, and kvpress patches the `sdpa` attention function. That is from reading the code; it was **not run**.

   Add the retrieval-head score (Wu et al.) or the QRHead score as the "mechanistic" attention-statistic control. Add a direct per-head cache-restriction knockout on the project's own models as the strongest control. Details are in §4.

---

## 2. Table

Unit of analysis: head / feature / neuron / token / layer. "Causal?" means the paper intervenes (masking, ablation, cache restriction, learned gates against output) rather than only reading attention statistics.

| Paper | ID / venue (how verified) | Unit | Causal? | Explains eviction damage mechanistically? | Access label |
|---|---|---|---|---|---|
| Wu et al., *Retrieval Head Mechanistically Explains Long-Context Factuality* | arXiv:2404.15574. ICLR 2025 **oral**: iclr.cc page opened ("2025 Oral"); Random Attention's references also cite it as Thirteenth ICLR | head | **Yes, head masking.** The score itself is attention-based (copy-paste frequency) | **Partly.** It asserts that compression fails by removing retrieval heads. The test is masking heads, not evicting KV | read-directly (arXiv v1 HTML, §2 score definition, §4.1, introduction). The ICLR camera-ready was not read |
| QRHead, *Query-Focused Retrieval Heads Improve Long-Context Reasoning and Re-ranking* | arXiv:2506.09944. EMNLP 2025 (arXiv comment and repo README) | head | Score is attention-based (query–context attention mass). Validation by masking the top 32 heads | No. It is a retrieval and interpretability paper, not about eviction | abstract and Fig. 1 caption, plus keyword search |
| DuoAttention | arXiv:2410.10819. ICLR 2025 (citing papers' reference lists: 2609.03430, 2605.06676 "Thirteenth ICLR"; not checked on iclr.cc) | head | **Yes.** Trainable per-head gate α, model frozen, L2 distillation loss between full-attention and mixed last hidden states on passkey tokens | **Yes, at head level, for passkey retrieval.** It defines heads by output change under a streaming-restricted cache and shows passkey failure when retrieval heads' middle tokens are pruned | read-directly (§2.1 "Impact of Token Pruning…", §2.2 definition and loss) |
| HeadKV / HeadKV-R2, *Not All Heads Matter* | arXiv:2410.19258. ICLR 2025 (arXiv comment "Accepted to ICLR2025") | head | No. The score sums attention mass when top-i attended positions fall in the correct answer c² | No. It allocates budget | read-directly (§3.1 score definitions) |
| RazorAttention | arXiv:2407.15891. "In ICLR" in RLKV's reference list, **no year given**; arXiv v1 read | head (echo and induction heads) | **Yes, cache protection by head group** (Table 1). How heads are identified (§3.3) was **not read** | **Partly.** It shows that protecting retrieval heads' caches keeps most of the quality and protecting random heads does not | read-directly (Table 1 and surrounding text, §2) |
| CompressKV | arXiv:2508.02401. Later version arXiv:2606.24467 (admin note: substantial overlap). Venue not checked (DBLP blocked) | head (semantic retrieval heads), layer error | Attention-based identification. A "Masking-Based Ablation of Different Head Types" section exists (contents list seen); **body not read** | No. It allocates budget and selects tokens | abstract, introduction and contents list. 2606.24467 abstract-only |
| PruLong, *Cache Me If You Can* | arXiv:2506.17121. Venue not checked | head | **Learned.** Hard-concrete masks trained on next-token loss | No. It learns which heads keep full KV | read-directly (§4 objective) |
| RLKV, *Which Heads Matter for Reasoning?* | arXiv:2510.08525 (v3, 2026-05-27). Venue not shown | head | **Learned by RL against generation outcomes**, with gating adapters and an L1 penalty | Partly. It argues retrieval-head methods fail on reasoning and finds a small set of reasoning-critical heads | abstract, introduction, §3 headings, start of App. A |
| Focus-KV (GitHub `Maverick720/Focus-KV-…`) | **No paper found.** Repo README only | query head | **Yes.** Each head's output is scaled by ε = 1e-9 and the change in next-token cross-entropy on a reasoning probe set is measured | No. A static budget allocator, though its README claims a causal reasoning-head finding | repository (README read; code not read) |
| Ada-KV | arXiv:2407.11550. NeurIPS 2025 (arXiv comment) | head (budget) | No. Abstract: "a theoretical loss upper bound between pre- and post-eviction attention output". Cross-head top-k as described by kvpress README and ChampionKV abstract | No | abstract-only, plus keyword search |
| LU-KV | arXiv:2602.08585 (v2). Venue not shown | head (budget) | No intervention. Offline-profiled "oracle importance" I = max over future steps of A·‖v W_O‖ per head and token | No. Allocates budget | read-directly (§4.1 oracle definition, App. F.3) |
| LKV | arXiv:2605.06676. Venue not shown | head (budget) and token | Learned end to end | No. It finds "learned budgeting as the dominant driver of fidelity" | abstract-only, plus keyword search |
| ChampionKV | arXiv:2610.18026 | head (budget) | No. Maximum aggregated observation-window attention as a concentration proxy | No | abstract-only, plus keyword search |
| BaKlaVa | arXiv:2502.13176 | KV head (budget) | No. Importance = 1 − cosine(head input V, head output softmax(QKᵀ)V), profiled once | No | read-directly (Algorithm 1 box) |
| KVDiagnosis | arXiv:2608.09412. Venue not shown | row / evidence span / token; cache, likelihood and attention diagnostics | **Yes.** A 4× evidence-attention boost, compared with a count-matched sham | Partly, at token/evidence level. "treats signatures as component-specific routes, not causal labels". No head or neuron decomposition | abstract, §3.5 sentence, keyword search ("neuron" 0 hits; "attention head" 1 hit, in related work) |
| *The Pitfalls of KV Cache Compression* | arXiv:2510.00231. ACL 2026 (arXiv comment) | instruction / token (behavioural) | No mechanistic intervention found | No. Behavioural: eviction bias across instructions | abstract, plus keyword search of the PDF text ("attention head" and "neuron" 0 hits) |
| *Trust the Mass: Forced Weights in KV-Cache Eviction* | arXiv:2608.25230 (v3). NeurIPS 2026 workshop (arXiv comment) | token subset per head | Exact best-subset search (an oracle), not a mechanistic intervention | No. Shows top-weight keeping is near-optimal; kvpress non-uniform head budgets are masks | abstract and one §3 passage, plus keyword search |
| *Attention Degradation, Function Token Anchoring, …* | arXiv:2607.20524 | attention mass, function tokens | Yes, an attention-logit intervention (RAA) | No eviction experiment found in passages read. A discussion passage says something "may be measuring a correlate rather than a cause"; the subject of that sentence was cut off in my extract | abstract and one discussion passage |
| *Random Attention* | arXiv:2609.03430 (v2) | **KV head** (copies) and prompt vs trace tokens | **Yes.** A planted fact is pinned to chosen heads (probe on Qwen3-4B) | **Yes, at head-redundancy level for decode-time reasoning.** But "no claim in the paper depends on [the carrier heads'] identity" | read-directly (§5.2 passages, App. B caveats) |
| *Understanding the Physics of KV Cache Compression…* | arXiv:2603.01426 | token routing, "head-level consensus" | Unknown | Possibly (abstract: "retaining KV pairs does not guarantee semantic accessibility"; "excessive head-level consensus collapses routing flexibility") | **abstract-only. Lead, not a finding** |
| *When Does Value-Aware KV Eviction Help?* | arXiv:2605.08234 | block / token decision slots | Yes, at block level (estimated output change from removal) | Partly. Says a selector "can fail at three steps" | abstract-only |
| *Protection Is (Nearly) All You Need* | arXiv:2605.18053 | boundary tokens, sink | Pilot only (attention mass) | Partly: boundary tokens dropped | abstract-only |
| RippleKV | arXiv:2608.08684 | **layer** | Yes, value-cache perturbation, measuring output KL | No. Allocates budget by layer | abstract-only |
| RTPurbo, *Full Attention Strikes Back* | arXiv:2605.16928 (v2) | head (retrieval heads) plus a 16-dim token indexer | Unknown | No. Keeps full KV only for retrieval heads; abstract: "only a small subset of attention heads truly requires full long-context processing" | abstract-only |
| *What Matters for Aggressive Decoding-Time KV Eviction?* | arXiv:2609.03515. EMNLP 2026 (arXiv comment) | token scores and temporal aggregation | Unknown | No. Scorer variants under EMA aggregation give "nearly unchanged retention sets" | abstract-only |
| Coverage-Verified Sparse Attention (CVSA) | arXiv:2611.10634. NeurIPS 2026 (arXiv comment) | head (per-head coverage) | Unknown | No. Sparse attention, not eviction; uses per-head attention-mass coverage | abstract-only |
| *How Active Readout Paths Shape KV-Cache Sensitivity* | OpenReview t8K5QVa4lU (brief: ICLR 2027 submission, withdrawn) | unknown here | unknown | unknown | **unverified (blocked)**. Project's earlier abstract note: "static vector magnitude ≈ 0 rank correlation, reader routing ≈ 0.75" |
| *Binding Breaks First* | OpenReview IhsolEaSIb (brief: ICLR 2027 submission) | unknown here (project note: probing) | unknown | unknown | **unverified (blocked)** |
| *What Survives Eviction? Information Recall Locality in Transformer KV Caches* | OpenReview eAMLpW74rV (brief: TMLR) | unknown | unknown | unknown | **unverified (blocked)** |
| SWIFT | OpenReview mzHYHjcJev (brief: ICLR 2027 submission) | unknown here (project note: second-order output damage) | unknown | unknown | **unverified (blocked)** |

### Key passages, verbatim

- **Wu et al., 2404.15574 (introduction):** "(2) it explains why certain context-compression methods fail to keep factuality (because they removes the retrieval head, e.g., in Xiao et al. 24), and suggests future research on KV cache compression [7, 15], a key problem for deploying long-context models, should consider the influence of retrieval heads."
- **Same paper:** "For the model to precisely utilize input information at arbitrary location, it is crutial for the retrieval heads to work on the full KV cache."
- **Same paper, score:** "We define the retrieval score as the frequency of a head's copy-paste operations."
- **DuoAttention, 2410.10819 §2.2:** "we define “retrieval heads” as the attention heads that: significantly alter model outputs when restricted to recent tokens and attention sinks. … Note that this definition differs from existing works (Ge et al., 2024; Wu et al., 2024; Tang et al., 2024a) that rely solely on attention scores to identify retrieval heads, which overlook 1) the end-to-end impact of compressing the KV cache for specific attention heads, 2) the role of value states, and 3) the variability of attention distributions across layers and heads."
- **DuoAttention §2.1:** "the model's performance drops significantly when the middle tokens in the KV cache of retrieval heads are pruned, i.e., replaced with streaming attention. In contrast, removing the middle tokens for streaming heads has no significant impact on passkey retrieval accuracy."
- **RazorAttention, 2407.15891:** "a significant decrease in accuracy of 16% is observed when the KV cache size is reduced for these retrieval heads. Conversely, dropping remote tokens within non-retrieval heads results in a comparatively minor performance degradation of 1.5%."
- **RazorAttention Table 1** (MultiFieldQA-en): "Protection heads All Retrieval heads Random heads None MultiFieldQA-en 46.94% 45.48% 40.7% 40.81%".
- **HeadKV, 2410.19258 §3.1:** "the importance score for each head h no longer depends solely on the token with the highest attention score."
- **QRHead, Fig. 1 caption:** "Top: Masking the top 32 original retrieval heads Wu et al. (2025b) of Llama-3.1-8B. Bottom: Masking the top 32 QRHeads of the same model, which has a more pronounced impact on Needle-in-a-Haystack."
- **RLKV, 2510.08525:** "head-reallocation methods, designed for retrieval tasks, fail to preserve the heads essential for generative reasoning" (abstract), and "we propose RLKV, which employs reinforcement learning (RL) as a probe to directly observe the relationship between each head's KV cache compression and reasoning quality."
- **Random Attention, 2609.03430, introduction:** "A planted-fact probe shows the model reading a value from whichever heads still hold it: a fact kept in one head is almost never retrieved, kept in several it almost always is".
- **Random Attention, §5.2:** "For an eviction policy the consequence is direct: a value stays usable as long as some heads keep a copy".
- **Random Attention, App. B caveats:** "The probe runs on Qwen3-4B; which heads act as carriers is a property of the model, and no claim in the paper depends on their identity."
- **Focus-KV README:** "for each query head at position (k,h), we scale the output of that query head by ε=10^{-9} to disable it and compute the next-token cross-entropy loss again". Importance is defined as I(k,h) = L_ablation(k,h) − L_baseline.
- **KVDiagnosis, 2608.09412 §3.5:** "KVDiagnosis treats signatures as component-specific routes, not causal labels; the low-EAR intervention, sham, and C→C safety control validate one route."
- **2607.20524:** "The correlation-to-intervention gap documented here suggests head-level analysis, activation patching [10], or residual stream decomposition provide more causally informative views than aggregate attention statistics."
- **LU-KV App. F.3, Table 11** (LongBench averages, HeadKV fixed-budget setting): HeadKV (SnapKV) 45.27, LU-KV (SnapKV) 46.37, HeadKV (EA) 45.34, LU-KV (EA) 47.12, Full Cache 49.29.

---

## 3. Which papers shrink a neuron-level "functional account of eviction damage", and how

Status of this section: `reasoning`, built on the passages above.

**Strong shrink: published head-level causal accounts tied to the cache.**

1. **DuoAttention (2410.10819).** Its head score is close to a per-head eviction-damage measure: output deviation when heads' caches are cut to sinks plus recent tokens. One difference: the gates of all heads are optimised **jointly**, with a regulariser pushing gates down, so a gate is not a single-head knockout. That joint optimisation is what separates it from the per-head knockout control in §4.
   - A reviewer can say: "the damage decomposition over heads already exists; you only refine it to neurons."
   - Shrink: C1 must show variance in damage that DuoAttention-style head scores do not explain. Example: the same heads starved, different damage, explained by which neuron group reads them.
2. **Wu et al. (2404.15574).** This is the canonical "mechanistic" claim that compression fails by removing retrieval heads, and it comes with masking causality.
   - Shrink: the narrative "eviction starves the context-reading units" is already published at head granularity for retrieval and factuality.
   - Limit: the test masks heads, it does not evict KV. It was run only on NIAH, extractive QA and CoT.
3. **RazorAttention (2407.15891).** Protecting caches by head group is a direct test of "which heads' cached context matters".
4. **Random Attention (2609.03430).** For decode-time reasoning, head-level copy redundancy explains why eviction does little damage.
   - Shrink: any neuron-level account in the decode regime must beat a "number of surviving copies across heads" model.
   - Limit: the paper says no claim depends on head *identity*, so it is not a functional-role account.

**Moderate shrink: causal or learned head-importance for reasoning, and token-level causal diagnosis.**

5. **RLKV (2510.08525)**, **Focus-KV** (repo only) and **PruLong (2506.17121).** "Which heads' full cache matters" is learned or ablated against outcomes. A reviewer will cite these as the reasoning-regime analogue of retrieval heads.
6. **KVDiagnosis (2608.09412).** It gives a causal *token/evidence-level* repair of eviction failures, with a sham control, and a C→W row-selection protocol. This shrinks any "diagnostic of why eviction fails" framing that lacks a functional-unit level. It does not decompose by heads or neurons.

**Weak or indirect: budget allocators with no mechanism claim, and behavioural or selection-theory papers.**

7. HeadKV, CompressKV, LU-KV, Ada-KV, LKV, ChampionKV and BaKlaVa allocate budgets by head. They supply head scores a reviewer could use as controls but do not explain damage.
8. Pitfalls is behavioural. Trust the Mass is about selection optimality.
9. 2607.20524 is a methodological caution that attention mass is not causal. It supports the project's causal framing.

**Not assessed.** These are possible kill or shrink risks.

- *Blocked:* Active Readout Paths ("reader routing", per the project's earlier note), Binding Breaks First (probing), What Survives Eviction (recall locality), and SWIFT (second-order damage).
- *Unread for time; full text is on arXiv:*
  - **2603.01426.** Its abstract mentions routing, "retaining KV pairs does not guarantee semantic accessibility", and "head-level consensus". **Read it in full before submission.**
  - **2605.08234.** A diagnostic of why selectors fail. Its abstract says a selector "can fail at three steps" (missing evidence, mis-scoring output value, breaking coupled evidence). This is at block level.

**What C1 must demonstrate to survive the hostile question** (reasoning; design suggestion, not a finding):

- (a) Fit a head-level damage model on the same evictions. Candidate predictors: DuoAttention gate × fraction of that head's attention or value mass evicted, retrieval and QRHead score, surviving-copy count across KV heads. Report the *additional* KL variance explained by neuron-group terms.
- (b) Run a head-restoration control (restore one head's full cache) next to the neuron-group restoration, at matched restored compute or matched restored KV.
- (c) Show cases where the head-level model predicts no damage and the neuron-level account predicts it correctly, or the reverse.

If the neuron terms add nothing, the hostile reviewer is right for that regime.

---

## 4. Recommended head-level baseline(s)

| Baseline | Why a reviewer expects it | Score definition | Published for project models? | Runs without FlashAttention? |
|---|---|---|---|---|
| **DuoAttention gates (primary)** | The only published head score defined by **output damage under per-head cache restriction**, which is the head-level twin of C1's damage measure | Trained per-head gate α against L2 hidden-state deviation on passkeys | **Yes for Instruct.** `mit-han-lab/duo-attention/attn_patterns/` contains `Meta-Llama-3.1-8B-Instruct/` and Mistral-7B-Instruct v0.2/v0.3, among others. kvpress `PATTERNS_DICT` key: `"meta-llama/Meta-Llama-3.1-8B-Instruct"`. No base-model or Qwen pattern seen | **Using the published scores:** kvpress `DuoAttentionPress` asserts `_attn_implementation != "eager"`. kvpress `attention_patch.py` wraps every function in `ALL_ATTENTION_FUNCTIONS`, including `"sdpa"` (`attention_patch(func, is_sdpa=name == "sdpa")`). From reading the code this should run on sdpa; **not run**. **Training new gates** (for example on Qwen3-8B): the original repo's install list includes `flash-attn==2.6.3`, FlashInfer and Block-Sparse-Attention. I infer from that list alone, without reading the training code or testing it, that it will not run on V100 unchanged. kvpress has an "experimental" `on_the_fly_scoring`, but that is an attention-statistic approximation, not the trained gates |
| **Retrieval-head score (Wu et al.)** | The canonical "mechanistic" head account, ICLR 2025 oral, and what "plain head-level account" usually means | Attention-based copy-paste frequency on NIAH | **No Llama-3 file.** `head_score/` holds Mistral-7B-v0.2, Mixtral, Qwen1.5-14B(-Chat), Yi-6B-200K, llama-2-7b-80k, llama-2-13b-64k. It must be recomputed | README: "this algorithm is implemented by first caching with FlashAttention and apply normal attention for decoding". The algorithm needs only decode-step attention rows, so an sdpa or eager re-run is a small port (reasoning; not tested) |
| **QRHead** | A stronger attention-based retrieval head on real tasks (EMNLP 2025); the "you picked the weak head score" rebuttal | Query–context attention mass on about 70 examples | README lists Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Llama-3.2-1B/3B, Llama-3.1-70B | README lists `flash_attn` as a requirement. sdpa **untested** |
| HeadKV-R2 | Common head-budget baseline (ICLR 2025) | Attention-based (top-i attention ∈ answer) | README scripts use Meta-Llama-3-8B-Instruct and Mistral. The `Important_Head/head_score/` folder exists; file list not fetched | Scripts pass `flash_attention_2`; untested on sdpa |
| LU-KV curve | Budget-allocation baseline only (not explanatory) | Offline oracle A·‖vW_O‖ | kvpress ships one curve, keyed `("meta-llama/Llama-3.1-8B-Instruct", "ExpectedAttentionPress")`. Note this key differs from DuoAttention's `Meta-Llama-3.1-8B-Instruct` | kvpress; same sdpa caveat |
| **Direct per-head cache-restriction knockout (recommended control)** | Answers the hostile question with the same damage metric (KL) and the same models as C1. Justified by DuoAttention's own definition | For each head (or KV group), restrict its cache to sinks plus recent, or apply the eviction method's mask to that head only, and measure KL | Computed by the project | Plain PyTorch with sdpa or eager attention masks |

**Recommendation** (reasoning):

- Report three baselines: (1) DuoAttention gates for Llama-3.1-8B-Instruct, (2) the retrieval-head and QRHead scores recomputed on the project's models with sdpa or eager, and (3) the project's own per-head knockout.
- The head-level model of damage should use (3), with (1) and (2) as published reference points.
- The DuoAttention patterns exist only for Instruct models. If C1's communities come from the base Llama-3.1-8B, either run C1 on Instruct or state the mismatch.

---

## 5. Search log

All dates 2026-11-20.

**Searches that returned results**

```
Query: arXiv export API id_list (18 IDs from brief)
Opened: metadata + abstracts for all 18 (all exist)
Blocked: none   Stopped: no
Conclusion: all 18 arXiv IDs exist; venues from arXiv comments where present.
```
```
Query: arxiv.org/html/<id> for 18 IDs (PDF fallback for 2510.00231, HTML 404)
Opened: 17 HTML + 1 PDF (pdftotext); only passages cited in §2 were read; others keyword-searched
Blocked: none   Stopped: yes (time box; full reading not done)
Conclusion: see table labels.
```
```
Query: GitHub search API "FocusKV OR Focus-KV"
Opened: Maverick720/Focus-KV-Head-wise-KV-Cache-Compression-Focus-on-Reasoning-Heads README
Blocked: none   Stopped: no
Conclusion: Focus-KV exists as a repo; no paper link was found in the README section read.
```
```
Query: GitHub REST contents listings and raw files (duo-attention, attn_patterns, HeadKV, Retrieval_Head, head_score, QRHead, PruLong, kvpress presses, duo_attention_press.py, lukv_press.py, attention_patch.py, READMEs)
Opened: all listed
Blocked: gh CLI not installed (used curl to api.github.com instead)   Stopped: no
Conclusion: availability facts in §4.
```
```
Query: WebSearch "Retrieval Head Mechanistically Explains Long-Context Factuality" ICLR 2025
Opened: https://iclr.cc/virtual/2025/oral/31890 (WebFetch: "2025 Oral")
Blocked: none   Stopped: no
Conclusion: ICLR 2025 oral, verified on iclr.cc.
```
```
Query: arXiv API abs:"KV cache" AND abs:heads AND (abs:ablation OR abs:causal OR abs:mechanistic), newest first, 25
Opened: titles only
Blocked: none   Stopped: yes (top 25; arXiv tokenised matching returned mostly irrelevant hits)
Conclusion: relevant hits were 2404.15574 and Locret 2410.01805 (title only); no new eviction analysis.
```
```
Query: arXiv API abs:"readout heads", newest first
Opened: titles (8, all unrelated: EEG, electron density, diffusion, etc.)
Blocked: none   Stopped: yes (first parse crashed on encoding; rerun completed)
Conclusion: this query found no LM "readout heads" paper. Not evidence of absence.
```
```
Query: arXiv API abs:eviction AND abs:"retrieval heads", newest first
Opened: titles: Page-EntroKV 2610.03135; CompressKV v2 2606.24467; RTPurbo 2605.16928
Blocked: none   Stopped: no
Conclusion: no eviction-damage analysis among them (titles/abstracts only).
```
```
Query: arXiv id_list for leads 2603.01426, 2605.08234, 2605.18053, 2608.08684, 2609.03515, 2606.24467, 2605.16928, 2611.10634
Opened: abstracts of all 8
Blocked: none   Stopped: no
Conclusion: 2603.01426 is the closest head/routing-level lead (abstract-only).
```

**Searches for the four OpenReview-only papers (all blocked or empty)**

```
Query: OpenReview API v2 notes?id= (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev)
Opened: none
Blocked: all four, 403 ChallengeRequiredError   Stopped: no
Conclusion: no metadata or full text obtained.
```
```
Query: OpenReview API v1 notes?id= and openreview.net/pdf?id= (same four IDs)
Opened: none
Blocked: all, 403 (challenge HTML instead of PDF)   Stopped: no
Conclusion: full texts not obtained.
```
```
Query: WebFetch https://openreview.net/forum?id=t8K5QVa4lU
Opened: browser-verification interstitial only
Blocked: yes   Stopped: no
Conclusion: no content.
```
```
Query: arXiv API ti:"readout paths"; abs:"readout paths" AND abs:KV; ti:"Binding Breaks First"; ti:"What Survives Eviction"; ti:SWIFT AND abs:"KV cache"
Opened: totalResults = 0 for each
Blocked: none   Stopped: no
Conclusion: no arXiv version found by these queries. arXiv phrase search is unreliable, so this is not evidence there is none.
```
```
Query: arXiv API abs:"recall locality"
Opened: 4 unrelated titles
Blocked: none   Stopped: no
Conclusion: no match.
```
```
Query: WebSearch "Active Readout Paths" KV-Cache Sensitivity / "Binding Breaks First" KV cache / "What Survives Eviction" Information Recall Locality Transformer KV Caches
Opened: none (search summaries only; no exact title match reported)
Blocked: none   Stopped: no
Conclusion: no web copy located; search-summary level only.
```
```
Query: Semantic Scholar /paper/search for the four titles
Opened: none
Blocked: all four, HTTP 429   Stopped: yes
Conclusion: none.
```

**Other searches**

```
Query: WebSearch Focus-KV github KV cache attention heads
Opened: none (summary only; did not surface the repo)
Blocked: none   Stopped: no
Conclusion: superseded by the GitHub API search.
```
```
Query: DBLP publ API for 10 titles (venue checks)
Opened: none
Blocked: all, bot-challenge HTML ("Making sure you're not a bot!")   Stopped: yes
Conclusion: venues taken from arXiv comments, iclr.cc (Wu et al. only), or citing reference lists.
```
- The research-desk reference-lookup MCP server **failed to connect** (CONNECTION_CLOSED). That is **Blocked**.
- **Not searched (time box):** copy suppression, attention sinks, and induction or copy heads in long context. No row is written for them. The brief's item 1 is therefore only partly covered.

---

## 6. Sources

**arXiv papers.** All were opened via the arXiv API, and full-text HTML or PDF was downloaded unless marked abstract-only.

| Paper | Link |
|---|---|
| Wu et al., 2404.15574 | https://arxiv.org/abs/2404.15574 (ICLR page: https://iclr.cc/virtual/2025/oral/31890) |
| QRHead | https://arxiv.org/abs/2506.09944 |
| DuoAttention | https://arxiv.org/abs/2410.10819 |
| HeadKV | https://arxiv.org/abs/2410.19258 |
| RazorAttention | https://arxiv.org/abs/2407.15891 |
| CompressKV | https://arxiv.org/abs/2508.02401 and https://arxiv.org/abs/2606.24467 (abstract-only) |
| PruLong | https://arxiv.org/abs/2506.17121 |
| LU-KV | https://arxiv.org/abs/2602.08585 |
| RLKV | https://arxiv.org/abs/2510.08525 |
| Ada-KV | https://arxiv.org/abs/2407.11550 |
| LKV | https://arxiv.org/abs/2605.06676 |
| ChampionKV | https://arxiv.org/abs/2610.18026 |
| BaKlaVa | https://arxiv.org/abs/2502.13176 |
| KVDiagnosis | https://arxiv.org/abs/2608.09412 |
| Pitfalls | https://arxiv.org/abs/2510.00231 |
| Trust the Mass | https://arxiv.org/abs/2608.25230 |
| Attention Degradation | https://arxiv.org/abs/2607.20524 |
| Random Attention | https://arxiv.org/abs/2609.03430 |

**Abstract-only leads**

- https://arxiv.org/abs/2603.01426
- https://arxiv.org/abs/2605.08234
- https://arxiv.org/abs/2605.18053
- https://arxiv.org/abs/2608.08684
- https://arxiv.org/abs/2609.03515
- https://arxiv.org/abs/2605.16928
- https://arxiv.org/abs/2611.10634

**Repositories**

- https://github.com/mit-han-lab/duo-attention
- https://github.com/NVIDIA/kvpress (`kvpress/presses/duo_attention_press.py`, `kvpress/presses/lukv_press.py`, `kvpress/attention_patch.py`)
- https://github.com/nightdessert/Retrieval_Head
- https://github.com/princeton-pli/QRHead
- https://github.com/FYYFU/HeadKV
- https://github.com/princeton-pli/PruLong
- https://github.com/Maverick720/Focus-KV-Head-wise-KV-Cache-Compression-Focus-on-Reasoning-Heads

**Blocked**

- https://openreview.net/forum?id=t8K5QVa4lU, and the api.openreview.net and api2.openreview.net notes and PDFs for t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV and mzHYHjcJev
- Semantic Scholar API (429)
- DBLP API (bot wall)
