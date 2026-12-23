# S1: Interpretability literature search for C1a / C1b

A search done inside the project by one AI session (Claude, running in Claude Code), dated 2026-11-20. It is not an outside review and not peer review.
Tools used: arXiv export API, arXiv abs/HTML pages (curl), Semantic Scholar Graph API, OpenReview search API, transformer-circuits.pub (curl), one WebSearch query. Scratch downloads are kept in the Git Bash temp folder `/tmp/s1` and are not part of the repo.

Access labels used below:
- **FT**: verified-in-full-text. I read the passage quoted (targeted passages, not the whole paper, unless the entry says otherwise).
- **ABS**: abstract-only, read through the arXiv API record.
- **UNV**: unverified. The source is known only from a listing title, a citation entry, a search snippet or memory.
- ABS caveat: for most papers I printed the abstract cut at 800–1100 characters, so an ABS reading may be truncated.
- In ABS and UNV rows, "No" means "not indicated in the portion read". It does not mean the paper does not do it.

---

## 1. Bottom line

**The search was time-boxed (~25 min budget, overran to ~35 min) and STOPPED before it was complete.** Only these sources were read beyond the abstract, and only in targeted passages:
- arXiv:2611.23112 (abstract, §2, §3 steps 1 and 4, the §4.2 heads passage, §7, §8, plus a keyword scan);
- Kamath et al. 2025, "Tracing Attention Computation Through Feature Interactions";
- Ameisen et al. 2025, "Circuit Tracing";
- arXiv:2601.22594 (Arora et al.);
- arXiv:2510.06182 (targeted passages plus a keyword scan, not a full read).

Everything else is ABS or UNV.

- **No paper found here kills C1a or C1b** within the reach of the searches listed in §5. Several papers shrink them.
- **C1a. The gap is real, but so is the scoop risk.**
  - The neuron-communities paper itself (FT) restricts attribution *and* interventions to the final prompt position. It names cross-position extension as "an important direction for future research". It says the interaction of its in-context-copying community with induction heads was "not tested".
  - Its third author (Tal Haklay) is first author of a position-aware circuit-discovery paper (arXiv:2502.04577, ABS). The team that would most naturally do C1a already holds both ingredients.
  - Neuron-level attribution across positions with linearised attention already exists: Arora et al. (FT, targeted passages). The arXiv comment says "ICML Spotlight, camera-ready"; NC's reference entry says "Forty-third International Conference on Machine Learning".
  - Feature-level head-mediated cross-position edges plus QK attribution exist: Kamath et al. 2025 (FT).
  - What is left for C1a is *community-level* (recurring, causally certified) discovery at non-final positions, with explicit head interfaces.
- **C1b splits in two.**
  - **(i) The attribution machinery shrinks.** The value-side and query-side linear attributions are a port to the native-neuron basis of frozen-attention OV tracing (Ameisen et al. 2025; Arora et al. 2026) and of QK attribution (Kamath et al. 2025). Kamath et al. cite earlier users of the same strategy under the cite keys `ge2024automatically` and `wynroe2024bilinear`. Their bib entries could not be read in the page HTML, so mapping the first key to arXiv:2405.13868 is my inference (UNV).
  - **(ii) No paper was found that decomposes KV-eviction damage over neuron groups**, i.e. restoring a group's activations under an evicted cache and measuring the recovered KL. Every topic-4 neighbour found is ABS, or ABS plus a keyword scan. They show that "looking inside the model at what KV compression breaks" is already an active line of work: representation probing, block-sparse counterfactual audits, causal interventions on chunked compression, safety-subspace damage under KV quantisation, SAEs on the KV cache. So C1b must not be framed as the first interpretability study of KV compression.

---

## 2. Per-paper table

Abbreviations: NC = neuron communities (arXiv:2611.23112); EAP = edge attribution patching; CLT = cross-layer transcoder.

| Paper | ID / venue (how verified) | What it does (relevant part) | C1a already done? | C1b already done? | Access |
|---|---|---|---|---|---|
| Shilov, Fel, Haklay, Bushnaq, Lewis, "Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models" | arXiv:2611.23112v1, 17 Nov 2026 (arXiv API + HTML). Affiliations in HTML: Goodfire; Imperial College London | Gradient attribution at the final position. Co-occurrence graph, then Leiden communities. Necessity/sufficiency tested by interventions at the prediction position, measured with KL. Llama-3.1-8B, 10M prompts. Includes an in-context-copying community (7 neurons, L23 to L27). | **No, but it names the gap.** Final position only; cross-position extension is stated as future work; the interaction with induction heads is untested. | No. No mention of attention, KV or cache (0 hits each in extracted text). | FT (targeted sections) |
| Arora, Wu, Steinhardt, Schwettmann, "Language Model Circuits Are Sparse in the Neuron Basis" | arXiv:2601.22594v2. arXiv comment "ICML Spotlight, camera-ready" (no year given); NC reference entry: "Forty-third International Conference on Machine Learning" | MLP-neuron circuit tracing (RelP-style) with nodes = neuron × token position. QK path detached, attention treated as a constant multiplier on values. | **Partly.** Cross-position neuron attribution through frozen attention exists. It does not do recurring communities or head interfaces (QK detached). | **Partly.** It supplies the value-side linearisation in the neuron basis. No query-side attribution, no eviction. | FT (targeted passages) |
| Kamath, Ameisen, et al. (Anthropic), "Tracing Attention Computation Through Feature Interactions" | transformer-circuits.pub/2025/attention-qk, published 31 Jul 2025 (page fetched) | QK attribution: attention scores as sums of query-feature × key-feature dot products. Tracks which heads mediate each cross-position edge of an attribution graph. | **Partly.** "Head interfaces" exist for transcoder features. Not native neurons, not communities. | **Partly.** The query-side decomposition exists in the feature basis. No eviction. | FT (targeted passages) |
| Ameisen et al. (Anthropic), "Circuit Tracing: Revealing Computational Graphs in Language Models" | transformer-circuits.pub/2025/attribution-graphs/methods.html (page fetched). Author list and title from NC's reference entry (FT): "E. Ameisen, J. Lindsey, A. Pearce, W. Gurnee, … C. Olah, and J. Batson Circuit tracing: revealing computational graphs in language models. Transformer Circuits Thread" | Attribution graphs over CLT features at every token position, with frozen attention: OV captured, QK ignored. | Partly. Cross-position graphs, but feature basis and no communities. | Partly (value-side analogue in the feature basis). No eviction. | FT (targeted passages) |
| Haklay, Orgad, Bau, Mueller, Belinkov, "Position-aware Automatic Circuit Discovery" | arXiv:2502.04577v1. **Venue unverified**: no arXiv comment or journal-ref, and the S2 metadata call got 429 | Extends EAP to tell token positions apart; "dataset schema" for variable-length inputs. | Partly. Position-aware circuits at component (edge) level, not neuron communities, as far as the abstract shows. Its first author co-authors NC, which raises scoop risk. | Not indicated in abstract. | ABS |
| Gur-Arieh, Geva, Geiger, "Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context" | arXiv:2510.06182v2. arXiv comment "Accepted to ICLR 2026 Main Conference"; S2 venue ICLR. Affiliation not checked | Positional, lexical and reflexive binding mechanisms. The positional one is unreliable in middle positions (echoing lost-in-the-middle). Interchange interventions on the last-token residual stream, plus attention knockout. | No. Residual-stream causal abstraction: "MLP" 0 hits, "attention head" 0, "neuron" 1 (in a reference title). | No. "KV" 0 hits, "cache" 0. | FT (targeted passages + keyword scan) |
| Ge, Zhu, Shu, Wang, He, "Automatically Identifying Local and Global Circuits with Linear Computation Graphs" | arXiv:2405.13868v2 (arXiv API). Possibly the paper behind Kamath et al.'s cite key `ge2024automatically`; that mapping is UNV | SAE and transcoder linear computation graphs; OV and MLP paths linear; "Hierarchical Attribution". | Partly (feature-level, cross-position via OV). | Partly (QK use per Kamath et al.; not checked in this paper's text). | ABS (QK detail UNV) |
| He, Wang, Lin, Ge, Shu, "Towards Understanding the Nature of Attention with Low-Rank Sparse Decomposition" (Lorsa) | arXiv:2504.20938v1 (arXiv API) | Sparse replacement of attention, "to understand attention-mediated interaction between features in different token positions". | Partly (attention-side units, not MLP neurons). | No (not indicated in abstract). | ABS |
| Marks, Rager, Michaud, Belinkov, Bau, Mueller, "Sparse Feature Circuits" | arXiv:2403.19647v3. Journal-ref "ICLR 2025" | SAE-feature causal graphs; unsupervised discovery of thousands of circuits. | Partly. Cross-position nodes: UNV (from memory, not in the abstract). | No (not indicated in abstract). | ABS |
| Dunefsky, Chlenski, Nanda, "Transcoders Find Interpretable LLM Feature Circuits" | arXiv:2406.11944v2. Comment "NeurIPS 2024" | Weights-based circuit analysis through MLPs via transcoders. | Partly (feature basis). | No (not indicated in abstract). | ABS |
| Kissane et al., "Interpreting Attention Layer Outputs with Sparse Autoencoders" | arXiv:2406.17759v1 | SAEs on attention outputs; long-range, short-range and induction feature families. | Marginal (attention-output features). | No. | ABS |
| Tufanov, Hambardzumyan, Ferrando, Voita, "LM Transparency Tool" | arXiv:2404.07004v1 | Information-flow tracing; attributes block updates "to individual attention heads and feed-forward neurons". | Partly (a tool for head/neuron attribution along flow routes; no communities). | No. | ABS |
| Ferrando & Voita, "Information Flow Routes" | arXiv:2403.00824v2 (listing only) | n/a (not read) | n/a | n/a | UNV |
| Geva, Bastings, Filippova, "Dissecting Recall of Factual Associations…" | arXiv:2304.14767v3 (listing only) | Attention knockout (as used by 2510.06182, FT). | n/a | n/a | UNV |
| Rezaei Jafari, Eberle, Khakzar, "RelP: … Relevance Patching" | arXiv:2508.21258v2 (listing only; S2 metadata 429) | n/a (not read) | n/a | n/a | UNV |
| Voita, Ferrando, Nalmpantis, "Neurons in LLMs: Dead, N-gram, Positional" | arXiv:2309.04827v1. Cited by NC as Findings of ACL 2024 | Token/n-gram neurons; positional neurons (title). | No (single neurons, no communities across positions). | No. | ABS |
| Gurnee et al., "Universal Neurons in GPT2 Language Models" | arXiv:2401.12181v1 | Neuron families. A possible "attention (de)activation neuron" family is from memory. | UNV for the attention-neuron detail. | UNV (would be a precedent for query-side neuron→attention effects if confirmed). | ABS (detail UNV) |
| Wu et al., "Retrieval Head Mechanistically Explains Long-Context Factuality" | arXiv:2404.15574v1 | Sparse "retrieval heads" responsible for long-context retrieval. | No (head level). | No (head level; motivates head-level KV methods). | ABS |
| Fu et al., "Not All Heads Matter" (HeadKV) | arXiv:2410.19258v4. Comment "Accepted to ICLR2025" | Head-level KV budget from estimated retrieval and reasoning importance. | No. | Shrinks the "interpretability-guided eviction" framing (head level, not neurons). | ABS |
| RazorAttention (2407.15891); DuoAttention (2410.10819) | listing only | Retrieval/streaming-head KV compression (titles). | No | Framing only | UNV |
| Hsieh et al., "Found in the Middle" | arXiv:2406.16008v2. Comment "ACL Findings 2024" | Lost-in-the-middle linked to a U-shaped positional attention bias; calibration. | No | No | ABS |
| Feng & Steinhardt, "How do Language Models Bind Entities in Context?" | arXiv:2310.17191v2 | Binding-ID vectors via causal interventions. | No | No | ABS |
| Sun, Chen, Kolter, Liu, "Massive Activations in LLMs" | arXiv:2402.17762v2. Comment "COLM 2024" | Massive activations concentrate attention on their tokens (sink-like). | No | Background (relevant to which cache entries matter). | ABS |
| Ma et al., "Unlocking the Address Book … KV Caches via Sparse Autoencoders" (STA-Attention) | arXiv:2512.10547v1 | Top-K SAEs on K/V vectors; key/value asymmetry; dual-budget compression. | No | Shrinks framing: interpretability of the KV cache itself (SAE atoms), but no neuron-group damage decomposition is indicated. | ABS |
| Ma et al., "S³-Attention" | arXiv:2601.17702v2 | SAE features of K/Q used as a retrieval index in place of the KV cache. | No | Framing only. | ABS |
| Ananthanarayanan, Sengupta, Chakraborty, "Understanding the Physics of KV Cache Compression … through Attention Dynamics" | arXiv:2603.01426v1 (abstract + HTML keyword scan) | "moderate compression degrades internal representations with little accuracy loss"; Global Eviction Ratio; hallucination cliff near 90%. | No | **Closest topic-4 neighbour.** Looks inside the model under compression.<br>Full-text keyword scan: "neuron" 0, "MLP" 0, "patch" 0, "restor" 0, "KL" 0, "probe" 12, "recover" 3, "ablat" 1.<br>The "recover" hits are about probe tags that "may partially recover", "accidental recoverability", and models being "less able to recover". The paper says "compression functions as a controlled ablation of token-route structures". No restoration patching appears in these contexts. | ABS + keyword scan |
| Ren, Sun, Yi, Yang, "Understanding Sparse Attention Selectivity … via Counterfactual Evaluation" | arXiv:2608.01676v1 (abstract + HTML keyword scan) | Counterfactual audit of block-sparse attention; "Integration loss: discarding blocks severs cross-block attention". | No | Shrinks framing (causal audit of what sparsification breaks).<br>Keyword scan: "neuron" 0, "MLP" 0, "restor" 0, "recover" 0, "KL" 0, "ablat" 7, "interven" 9.<br>All 8 "patch" hits are the "patched eager attention" kernel, not activation patching. | ABS + keyword scan |
| Zhu et al., "Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression" | arXiv:2609.36322v1 | "causal interventions … reveals phase specialization: different attention components contribute asymmetrically". | No | Shrinks framing (mechanistic analysis of compression failure at component level). | ABS |
| Xu, Kumarappan, Zhou, "Alignment Collapse Under KV Cache Quantization" | arXiv:2606.09864v3 | Safety features in a low-dimensional subspace that is vulnerable to KV-quantisation noise; three "mechanistic failure modes". | No | Shrinks framing (internal diagnosis of KV-compression damage; quantisation, subspace level). | ABS |
| Zhang et al., "When Does Value-Aware KV Eviction Help? A Fixed-Contract Diagnostic" | arXiv:2605.08234v1 | Diagnoses why eviction selectors fail. | No | Framing only (selector level). | ABS |
| Mao, Mackey, Lin, "Contiguity, Not Importance: Budgeted Repair of Stale KV Caches" | arXiv:2609.17983v1 | Includes a "Mechanistic analysis" of stale-KV repair via transplantation. | No | Framing only. | ABS |
| Dangal & Shakya, "Attention Degradation, Function Token Anchoring…" | arXiv:2607.20524v1 | Causal tests that attention-mass degradation is "descriptive rather than prescriptive"; implications for KV eviction. | No | Framing only. | ABS |
| Chodavarapu & Xu, "The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference" | arXiv:2604.15409v1 (the only hit for `abs:"KV cache" AND abs:"activation patching"`) | FP16 cache-on vs cache-off divergence: "activation patching of the entire residual stream fails to recover the cache-free trajectory, localizing the causal variable to the stateful KV cache." | No | No (numerical divergence, not eviction; whole-residual patching, not neuron groups). It is a precedent for patching-based causal localisation under KV-cache conditions. | ABS |
| Geh et al., "A Probabilistic Interpretation of KV Cache Eviction" | arXiv:2608.28293v1 | Eviction as expectation estimation; decode-time correction. | No | No ("interpretation" is probabilistic, not mechanistic). | ABS |
| Gu et al., "The Gating Mechanism of KV Cache Eviction" | arXiv:2611.07605v1 (5 Nov 2026) | Learnable softmax-internal gates; why they collapse to a no-op. | No | No (attention math, not model internals). | ABS |
| Mandal, "Adaptive Filtering of the KV Cache: … Structural-Role Bias" | arXiv:2607.13205v2 | H2O-style scores over-retain sink/structural tokens on JSON. | No | No. | ABS |
| Swann … Haklay … Lewis … Fel, Kowal, "Causal Analysis of Robot Foundation Models Enables Efficiency Gains" | arXiv:2610.20750v1 | Activation patching locates an "action-conditioning interface", which is then used to cut FLOPs (VLA). | No | No (precedent for "interpretability → efficiency" from the same group; not KV). | ABS |
| Chowdhury et al., "From Patching to Pruning Visual Computation in VLMs" | arXiv:2610.03389v1 | "converts activation patching from a diagnostic tool into an inference-time computation bypass". | No | No (framing precedent). | ABS |
| Der, Kamath, Thompson, "Turn-Averaged SAEs for Feature Discovery and Long-Context Attribution" | arXiv:2606.28548v1 (found as a citer of 2601.22594 via S2) | Turn-level SAEs that simplify attribution graphs on long transcripts. | No (long-context attribution, feature level). | No. | ABS |
| Yavuz, "Are Causal Neuron Circuits Unique and Transferable?" | arXiv:2611.13885v2 (S2 citer of 2601.22594) | Exhaustive subset necessity analysis of 12-neuron groups. | No (relevant to certifying neuron groups). | No. | ABS |
| Lindsey et al. 2025, "On the biology of a large language model" (title and authors from NC's reference entry); Tigges et al. 2026, "Neurons as an interpretable basis" (Goodfire); Cammarata 2026, "Neural networks are already clean" (Goodfire); Kamath's cite key `wynroe2024bilinear` (bib entry not readable) | Known only from the NC or Kamath reference lists | n/a (not opened) | n/a | n/a | UNV (content) |

Goodfire-author output from 2025–2026 that I checked (arXiv author listings, sorted by date): none of these titles extends neuron communities across positions or touches the KV cache. Checked: 2610.04183 (error-correcting basins, ABS), 2610.20748 (Interpreting LM Parameters, title), 2608.19611, 2611.07071, 2605.01148 (Arithmetic in the Wild), 2603.20101, 2605.11161, 2604.28119, 2512.05648, 2510.24256, 2506.20790. Apart from 2610.04183 and 2610.20750, these are title-only (UNV for content).

### Key verbatim passages (FT)

**arXiv:2611.23112.** Math tokens are rendered once below; in the HTML-to-text extraction they appear twice.
- §3 step 1: "For a prompt x, we compute neuron attributions only at the final token position of the prompt."
- §3 step 4: "we test community necessity, sufficiency, and layer necessity through interventions at the prediction position, measuring KL divergence from the clean next-token distribution"
- §7: "Final token position. We restrict attribution and interventions to the final prompt position only. This will inevitably miss communities that operate across multiple positions." … "We see this approach as a reasonable first step, which allowed us to ignore the complexities associated with cross-position communities; we believe extending community discovery to cross-position setup is an important direction for future research."
- §4.2: "Other communities support copying information from the context. Table 1 shows how ablating seven neurons prevents the model from retrieving the filename ( Delta.exe ) mentioned in the context and leads it to produce a generic continuation instead. Induction heads provide a known mechanism for copying continuations from context ( Olsson et al., 2022 ) . The community may work alongside such heads, although we have not tested that interaction."
- Method summary (abstract): "The method combines gradient-based attribution, a graph connecting neurons that are repeatedly attributed together, and community detection." The Fig. 1 caption says "run the Leiden community detection algorithm".
- *Not verified this session:* that the Leiden quality function is CPM. The reference list contains Traag et al. (2011), "Narrow scope for resolution-limit-free community detection", but I did not read where it is cited.
- The term "context-reading" does not occur in the paper (0 hits).

**arXiv:2601.22594.**
- "We treat the same unit at different token positions j as distinct nodes."
- "For multi-head attention, we similarly detach the entire QK-path softmax(QK⊤/√d_k) and treat it as a constant elementwise multiplier A on the value activations. (Here, j indicates the query token position.)"

**Kamath et al. 2025.**
- "we can rewrite the attention scores as a sum of dot products between feature-feature pairs (one on the query position, one on the key position). We call this decomposition “QK attribution”"
- "One of the key tricks in doing this is to freeze the attention patterns , treating them as a constant linear operation"
- "for each edge in an attribution graph, we keep track of the extent to which that edge was mediated by different attention heads."
- "Note that the same strategy was used by [ge2024automatically] and [wynroe2024bilinear] to analyze QK circuits, but explored in less depth." The bracketed names are the page's d-cite keys.

**Ameisen et al. 2025.**
- "we account for the information which flows from one token position to another, but not why the model moved that information. That is, our model ignores the "QK-circuits" but captures the "OV-circuits"."
- "The intermediate nodes correspond to active cross-layer transcoder features at each prompt token position."

**arXiv:2510.06182.**
- "we perform interchange interventions on the full last-token residual stream vector at different layers of the LM"
- "To further trace how binding signals flow through the model, we apply attention knockout ( Geva et al., 2023 )"
- "This mechanism is unreliable for the middle positions in long lists of entity groups—a pattern that echoes the “lost-in-the-middle” effect ( Liu et al., 2024 )"

---

## 3. Papers that KILL or SHRINK C1a / C1b (ranked)

None was found that KILLS either claim. SHRINK, from strongest to weakest:

1. **arXiv:2611.23112 (NC itself; FT).**
   - Explicitly names cross-position community discovery as the next step, and head interaction as untested.
   - Already contains a final-position in-context-copying community. A "context-reading" community found only at the final position would be a re-discovery.
   - Same-team scoop risk, because co-author Haklay leads 2502.04577. This bears on C1a.
2. **arXiv:2601.22594, Arora et al. (ICML: arXiv comment plus NC reference entry "Forty-third ICML"; FT targeted).**
   - Neuron × position nodes with linearised attention already exist. C1a cannot claim cross-position neuron attribution.
   - The value-side half of C1b's attribution is the same linearisation, applied to cache entries.
3. **Kamath et al. 2025, QK attribution (FT targeted).**
   - Query-key decomposition plus head-mediation of cross-position edges, in the transcoder-feature basis.
   - C1b's query-side attribution and C1a's "head interfaces" become a basis change (features to native neurons) of this method.
4. **Ameisen et al. 2025, Circuit Tracing (FT targeted).** Cross-position attribution through frozen attention (OV), in the feature basis. Shrinks the value-side attribution.
5. **arXiv:2502.04577, Haklay et al. (ABS; venue UNV).** Position-aware circuit discovery at component level. Shrinks the "first position-aware" angle of C1a.
6. **Earlier QK/OV linear decompositions.** Kamath et al. cite these under the keys `ge2024automatically` and `wynroe2024bilinear`; the bib entries were not readable. arXiv:2405.13868 (Ge et al. 2024, ABS) is probably the first, but the mapping is UNV. Its abstract does state that OV and MLP paths are linear.
7. **Topic-4 neighbours.** These shrink the *framing* of C1b ("interpretability of what KV compression breaks"), not the neuron-group decomposition:
   - 2603.01426 (ABS + scan): internal representations degrade under compression;
   - 2608.01676 (ABS + scan): counterfactual audit of sparsification;
   - 2609.36322 (ABS): causal interventions and attention-component phase specialisation;
   - 2606.09864 (ABS): safety-subspace damage under KV quantisation;
   - 2512.10547 (ABS): SAE atoms of the KV cache;
   - 2605.08234 (ABS): eviction-selector failure diagnostic.
8. **Head-level interpretability-guided KV compression:**
   - 2404.15574 (ABS), 2410.19258 (ABS);
   - RazorAttention and DuoAttention (UNV).
   - These shrink any claim that interpretability-guided eviction is new. They work at head level, not neuron level.

---

## 4. Verdicts (within the reach of the searches in §5 only)

**C1a: apparently unexplored within reach as a combination, but it is a minor-to-moderate extension of NC (2611.23112) plus Arora et al. (2601.22594) plus Kamath et al. 2025. Confidence: low-to-moderate.**
- Already done (verified):
  - cross-position neuron attribution through linearised attention (Arora, FT);
  - head-mediation and QK attribution for cross-position edges, in the feature basis (Kamath, FT);
  - a final-position in-context-copying community (NC, FT).
- Not found: recurring, causally certified neuron *communities* discovered or certified at non-final (context) positions, with explicit head interfaces.
- NC's own authors flag exactly this as future work. So treat it as a live race, not an open field.
- Why confidence is low:
  - the S2 citation list for 2611.23112 is empty, most likely indexing lag for a 3-day-old paper, not evidence of zero citers;
  - OpenReview titles could not be resolved;
  - Goodfire's blog and research site, LessWrong/AF and Google Scholar were not searched.

**C1b, split:**
- **(i) Exact value-side and query-side linear attributions: minor variation of Kamath et al. 2025 (QK attribution) and Ameisen et al. 2025 / Arora et al. 2026 (frozen-attention OV tracing), moved to the native-neuron basis.** Confidence: moderate-to-high that this part is not a standalone contribution. It is based on FT passages of all three.
- **(ii) Decomposing KV-eviction damage over causally validated neuron groups (group restoration under the evicted cache, recovered KL): apparently unexplored within reach.** No paper found does this.
  - Confidence: moderate.
  - Every topic-4 neighbour was read only as an abstract, or an abstract plus a keyword scan. The two scans (2603.01426, 2608.01676) show no neuron, MLP or restoration vocabulary.
  - OpenReview (ICLR 2027 submissions) could not be read beyond review snippets.
  - The framing "first interpretability analysis of KV compression" is NOT supported. Several 2026 papers already analyse internal effects of KV compression (§3 item 7).

This note does not claim:
- that no such work exists outside the indexes that loaded;
- anything about the content of UNV entries.

---

## 5. Search log (date for all: 2026-11-20)

**Semantic Scholar**
- Query: citations of arXiv:2611.23112 (first call)
  - Opened: response `{"offset": 0, "data": []}`.
  - Blocked: none on this call.
  - Stopped: no.
  - Conclusion: no citers indexed. The paper is 3 days old, so this is likely indexing lag and not evidence of absence.
- Query: metadata for 2611.23112, 2601.22594, 2502.04577, 2508.21258 (S2 Graph API; one call plus one background job with retries)
  - Opened: metadata for 2510.06182 only (venue ICLR).
  - Blocked: HTTP 429 (rate limit) on the other four metadata calls.
  - Stopped: yes (rate limit).
  - Conclusion: the venue of 2502.04577 is unverified.
- Query: citations of 2611.23112 (retry), 2601.22594, 2502.04577
  - Opened: 0 / 30 / 18 citing titles. Two citers' abstracts were read (2606.28548, 2611.13885); also 2607.07128 and 2609.18612.
  - Blocked: none.
  - Stopped: no.
  - Conclusion: no citer title of Arora et al. or Position-aware ACDC indicates KV eviction or cross-position neuron communities. Titles only, except the four abstracts listed.

**arXiv export API** (relevance-sorted unless noted; "viewed" = entries printed)
- `ti:"position-aware" AND abs:circuit`: 2 results, both viewed. Found 2502.04577.
- `abs:"KV cache" AND abs:interpretability`: 33 total, 25 viewed. Found 2512.10547, 2608.28293, 2607.20524 and others.
- `abs:"KV cache" AND abs:mechanistic`: 11, all viewed. Found 2609.36322, 2606.09864, 2609.17983.
- `abs:"neuron communities"` and `abs:"neuron community"`: 67 total each; 15 and 10 viewed.
  - All viewed hits were neuroscience or SNN. 2611.23112 did not surface in the viewed entries, a ranking artefact.
  - Conclusion: uninformative.
- `au:Shilov_I`, `au:Haklay_T`, `au:Bushnaq_L`, `au:Fel_T…`, `au:Lewis_O…`: 0 results each.
  - This is a query-syntax artefact, not evidence.
  - Redone as `au:Shilov` (62 total, 15 viewed), `au:Haklay` (18, 15), `au:Bushnaq` (28, 15), `au:"Thomas Fel"` (62, 25), `au:"Owen Lewis"` (25, 15), sorted newest first.
  - Stopped: partially; older entries were not viewed.
  - Conclusion: no 2025–2026 title by these authors extends communities across positions or concerns the KV cache.
- First topic-4 batch: all 9 queries returned HTTP 400, a URL-encoding artefact. Fixed and rerun:
  - `abs:"KV cache" AND abs:"sparse autoencoder"`: 3
  - `…circuit AND attention`: 4
  - `…neurons AND eviction`: 0
  - `…"activation patching"`: 1
  - `abs:eviction AND abs:"causal intervention"`: 0
  - `abs:"token pruning" AND abs:mechanistic`: 2
  - `abs:"KV cache compression" AND abs:interpretability`: 1
  - `abs:"retrieval heads" AND abs:"KV cache"`: 11
  - `…features AND "mechanistic interpretability"`: 0
  - Zero-hit multi-AND queries are narrow by construction and are not evidence of absence.
- Topic 1–3 batch:
  - `ti:"information flow routes"`: 1
  - `ti:"dissecting recall"`: 1
  - `abs:"attention knockout" AND abs:"language model"`: 13
  - `abs:"relevance patching"`: 41, 10 viewed
  - `abs:"attribution graphs" AND attention AND "QK"`: 0
  - `abs:"cross-position" AND abs:neurons`: 0
  - `abs:"across token positions" AND abs:circuit`: 1
  - `abs:"lost in the middle" AND (mechanistic OR neurons OR circuit)`: 1
  - `abs:"long-context" AND neurons AND retrieval AND interpretability`: 1
  - `abs:"positional neurons" OR abs:"position neurons"`: 3, all irrelevant
  - `abs:"needle" AND haystack AND mechanistic`: 6, which surfaced 2608.27580 and 2606.21249
- Topic-4 follow-up batch:
  - `…eviction AND "hidden states" AND analysis`: 0
  - `…eviction AND why AND fail`: 0
  - `abs:"KV cache compression" AND abs:internal`: 3
  - `abs:"KV cache" AND probing AND compression`: 14, which surfaced 2603.01426, 2608.01676, 2605.08234, 2607.13205
  - `abs:"token eviction" AND "attention heads" AND analysis`: 0
  - `abs:neurons AND "attention scores" AND "mechanistic interpretability"`: 0
  - `abs:"MLP neurons" AND attention AND positions AND circuit`: 1, irrelevant
- id_list abstract fetches: 38 IDs in 4 calls. All loaded.

**arXiv HTML full text** (all loaded)
- 2611.23112: targeted sections plus keyword scan.
- 2510.06182v2: targeted passages plus keyword scan.
- 2601.22594: keyword-located passages.
- 2603.01426 and 2608.01676: keyword scan only.

**transformer-circuits.pub**
- attention-qk/index.html and attribution-graphs/methods.html: loaded and read in targeted passages.
- The biology page was not fetched.

**OpenReview** (`api2.openreview.net/notes/search`, 7 terms, limit 25)
- Terms: "KV cache eviction interpretability", "KV cache mechanistic", "neuron communities", "cross-position neuron circuits", "KV cache compression neurons", "attribution graph attention QK", "lost in the middle mechanism neurons".
- Opened: the search endpoint returned 200 OK, mostly Official_Review notes from ICLR 2024–2026. I read their summary snippets.
  - ICLR 2027 hits: 2o3WkABHqk (QK-norm MLA, desk-rejected), 2mxC8kqrzb (low-precision attention collapse through one QK channel), FvgUDXagiM (QK-Norm), RbJ9huejIo (visual QK alignment in VLMs). None concerns neuron communities or KV-eviction interpretability, judging from the snippets.
  - ICLR 2026 Submission22530 (review snippet): KV compression degrading some instructions in multi-instruction prompts. This is behavioural, title unresolved.
  - For every term, the snippets of all unique forums were displayed, including the last four of term 5 (AR-image KV compression, GaugeKV, an alternative to KV compression, and a KV-compression benchmark on reasoning). None concerns neuron-level or eviction-damage interpretability.
- Blocked: `notes?ids=` and `notes?id=` returned HTTP 403 ChallengeRequiredError, so forum titles could not be resolved.
- Stopped: yes. Only the top 25 per term were seen.
- Conclusion: snippet-level only. UNV.

**WebSearch** (extended, 1 query)
- Query: "mechanistic interpretability of KV cache eviction: which neurons or features break when tokens are evicted, activation patching".
- Opened: the search summary only. Surfaced 2611.07605 and 2604.15409 (abstracts later read via the API) and 2607.03502 (UNV).
- Conclusion: the summary reported no neuron- or feature-level eviction study. A summary is not a reading.

**Blocked or not reached:**
- research-desk reference-lookup MCP: failed to connect (CONNECTION_CLOSED), not used.
- Semantic Scholar: 429 on several calls.
- OpenReview note and forum endpoints: 403.
- Never searched:
  - Google Scholar, ACL Anthology, DBLP;
  - LessWrong / Alignment Forum;
  - Goodfire research blog: Tigges et al. 2026, Cammarata 2026, and possible NC follow-ups or demos;
  - Neuronpedia / circuit-tracer docs;
  - Anthropic's biology paper.
- Topics not specifically searched:
  - cross-layer transcoder papers beyond Anthropic's page;
  - path patching (Wang et al. IOI; Goldowsky-Dill et al.);
  - successors to Geva et al. 2023 attention knockout;
  - binding follow-ups (Prakash et al. "lookback", Dai et al., Wu et al. 2025);
  - the RelP abstract and full text;
  - the full text of Information Flow Routes.

---

## 6. Source list (opened in this session unless marked UNV)

- arXiv:2611.23112: https://arxiv.org/abs/2611.23112 , HTML https://arxiv.org/html/2611.23112 (FT targeted)
- arXiv:2601.22594: https://arxiv.org/html/2601.22594 (FT targeted)
- Kamath et al. 2025: https://transformer-circuits.pub/2025/attention-qk/index.html (FT targeted)
- Ameisen et al. 2025: https://transformer-circuits.pub/2025/attribution-graphs/methods.html (FT targeted)
- arXiv:2510.06182v2: https://arxiv.org/html/2510.06182v2 (FT targeted + keyword scan)
- arXiv:2603.01426, arXiv:2608.01676: https://arxiv.org/html/2603.01426 , https://arxiv.org/html/2608.01676 (abstract + keyword scan)
- Abstract-only records via https://export.arxiv.org/api/query?id_list=… :
  - 2502.04577, 2512.10547, 2606.09864, 2609.36322, 2607.20524, 2608.28293, 2609.17983, 2604.25975;
  - 2610.20750, 2610.04183, 2405.13868, 2504.20938, 2401.12181, 2403.19647, 2406.11944, 2406.17759;
  - 2309.04827, 2404.15574, 2410.19258, 2608.27580, 2610.03389, 2601.17702, 2601.21709, 2406.16008;
  - 2310.17191, 2402.17762, 2404.07004, 2611.07605, 2605.08234, 2607.13205, 2606.28548, 2611.13885;
  - 2607.07128, 2609.18612, 2604.15409.
- Semantic Scholar: https://api.semanticscholar.org/graph/v1/paper/arXiv:{2611.23112,2601.22594,2502.04577}/citations (titles)
- OpenReview: https://api2.openreview.net/notes/search?term=… (review snippets only)
- UNV (listing, snippet or reference entry only):
  - 2508.21258 (RelP), 2403.00824 (IFR), 2304.14767 (Dissecting Recall);
  - 2407.15891 (RazorAttention), 2410.10819 (DuoAttention), 2607.03502;
  - Lindsey et al. 2025 (Biology; reference entry only), Kamath cite key `wynroe2024bilinear`, Tigges et al. 2026, Cammarata 2026.

This file has not been committed (see the project's research-docs branch workflow).
