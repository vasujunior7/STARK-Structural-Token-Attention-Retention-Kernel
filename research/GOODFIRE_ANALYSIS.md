# Goodfire Analysis — Neuron Communities and the Neuron Atlas

Date: 2026-11-20. Both works are days old (Atlas and its companion post: 10 Nov 2026; Neuron
Communities paper: 17 Nov 2026). No independent replication exists yet.

Evidence labels: **[P]** published by the source; **[V]** I opened the primary source and confirmed
it; **[A]** reported by the research agent, not re-opened by me; **[I]** our inference;
**[N]** not found.

Sources:

| Key | Source |
|---|---|
| NC-paper | Shilov, Fel, Haklay, Bushnaq, Lewis. *Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models.* arXiv:2611.23112, 17 Nov 2026. https://arxiv.org/abs/2611.23112 · https://arxiv.org/html/2611.23112v1 |
| NC-blog | https://www.goodfire.com/research/neuron-communities |
| NC-code | https://github.com/goodfire-ai/neuron-communities (MIT) |
| NC-data | https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/index.json and `communities/<id>.json` |
| Atlas-post | Tigges, Kowal, McGrath, Lewis, Cammarata. *Neurons as an Interpretable Basis.* https://www.goodfire.com/research/neurons-as-an-interpretable-basis |
| Atlas | https://www.goodfire.com/research/public_neuron_atlas (JS shell over https://static.goodfire.ai/neuron-atlas/2026-11-09-082204/) |
| Clean | Cammarata. *Neural Networks Are Already Clean.* https://already-clean.goodfire.com/ |

---

## 1. Summary for this project

1. **Neither work gives a signal about past context positions.** Communities are discovered, and
   causally tested, only at the position where the next token is predicted. The Atlas attributes
   neuron inputs and readers at the same position. [V: NC-paper §3, §7]
2. **Forward-only neuron activation did not find the important neurons.** Selecting neurons by
   activation magnitude gave 2.5–2.7% coverage, no better than a shuffled control (2.91%), against
   9.94% for |activation × gradient|. [V: NC-paper App. B] That experiment measures how well a
   score *discovers communities* for the same position's prediction. It is not a test of whether a
   token's neuron activity predicts its later usefulness, so it is absence of support for a
   "which communities does this token activate" score, not evidence against one. That question
   needs its own cheap test (see `RESEARCH_HYPOTHESES.md`, H6).
3. **The released artefacts are enough to start on Llama-3.1-8B without rerunning discovery.**
   The public data holds 1,941 communities with full neuron membership, class labels, hub neurons
   and causal test statistics. [V: NC-data]
4. **The most directly reusable item is code.** `tail.py` caches context K/V, replays only the
   target position, and takes a per-position validity mask. That is close to a ready instrument for
   measuring the causal effect of removing context entries. [V: NC-code]
5. **The statistical recipe is reusable for other entities:** attribution top-k incidence →
   popularity-preserving null z-score → CPM-Leiden at several resolutions → hub removal →
   necessity / sufficiency / layer-necessity tests. [V]
6. **Models differ and must not be mixed:** Communities = Llama-3.1-8B (base, dense).
   Atlas = Qwen3.6-35B-A3B (mixture-of-experts). The "≈90% of poles have one main job" figure is
   from "preliminary audits of Qwen3-32B". [A]

---

## 2. Neuron Communities

### 2.1 Method

**Model and unit.** Llama-3.1-8B base, 32 layers, 14,336 MLP neurons per layer (458,752 total).
A neuron is the SwiGLU product entering `down_proj`:
$h_{\ell j}=\mathrm{SiLU}(w^{g}_{\ell j}\!\cdot\!\tilde x)\,(w^{u}_{\ell j}\!\cdot\!\tilde x)$,
hooked with `mlp.down_proj.register_forward_pre_hook`. IDs are `L<layer>:<index>`. [V: `config.py`,
`harvest/attribution.py`]

**Data.** 10M "prompts" from 50% FineWeb-Edu, 25% English Wikipedia, 25% FineMath, plus 500k from
curated smaller sources; a further 10M held out. [V] A prompt is a (document, target position)
pair: the document prefix up to a uniformly sampled position, documents truncated to 4,096 tokens.
[A: `data/manifest.py`, `data/tokens.py`] So each attributed position has its full left context.

**Step 1 — attribution, final position only.**
$$a_{\ell j}(x)=\big|\,h_{\ell j}(x)\cdot \partial \log p(\hat y\mid x)/\partial h_{\ell j}(x)\,\big|,$$
with $\hat y$ the model's own top-1 next token. Keep the top $k=5$ neurons per layer; discard the
rest. One forward and one backward pass per prompt. [V]

**Step 2 — co-attribution graph.** Nodes are neurons. For each pair, count the prompts whose
top-k sets contain both. Convert to a z-score against a **popularity-preserving null**: curveball
shuffles of the binary prompt × neuron matrix that keep each prompt's number of active neurons and
each neuron's number of prompts (20 replicates),
$z=(C-\mu)/\max(\sigma,\sqrt{\max(\mu,0.25)})$. Keep edges with count ≥ 5 and z ≥ 8. Layers 30–31
are excluded as less neuron-sparse. [V thresholds; A null details from `graph/census.py`]

**Step 3 — community detection.** Leiden with the Constant Potts Model objective
$Q=\sum_{ij}(A_{ij}-\gamma)\,\delta(\sigma_i,\sigma_j)$, weights = z, at
$\gamma\in\{32,64,128,256,512,1024\}$; partitions pooled and de-duplicated; sizes 2–128. No
hierarchy; each γ gives a flat disjoint partition. [V]
[I] With z as weight, a group survives only if its mean pairwise z exceeds γ, which is why
communities are small near-cliques (released set: median 4 neurons).

**Hubs.** Neurons in the top-k for more than 20% of prompts ("always on") — 17 of them — are
removed from clustering and kept alive in every sufficiency test. [V]

**Step 4 — causal tests.** Zero-ablation at the prediction position; effect = KL(clean ‖
intervened) on the next-token distribution; $S$ = a contiguous sub-span of the community's layers.

| Test | Intervention | Pass |
|---|---|---|
| Necessity | zero the community's neurons in $S$ | KL ≥ 0.7 |
| Sufficiency | zero all MLP neurons in $S$ except community + hubs | KL ≤ 0.2 |
| Layer necessity | zero all MLP neurons in $S$ except hubs | KL ≥ 0.7 |

The third test guards against trivial sufficiency: it confirms those layers matter for that prompt
at all. [A: `eval/subspan.py`]

### 2.2 Results

- **Coverage [V]:** 10.3% of held-out prompts have at least one layer's contribution explained by a
  community of ≤128 neurons; 8.7% for ≥4 layers; 3.3% for ≥12 layers. Shuffled baseline ≈3%.
- **Attribution ablation [V]:**

  | Neuron-selection score | Coverage (first 10k communities, 1M-prompt scale) |
  |---|---|
  | \|h\| × \|∂ log p(top-1)\| (used) | 9.94% |
  | standardized activation × gradient | 9.04% |
  | corpus-token gradient / top-2 margin gradient | 8.88% / 8.74% |
  | gradient only | 6.31% |
  | \|h\| × ‖w_out‖ | 2.74% |
  | \|h\| only | 2.72% |
  | z(h) only | 2.53% |
  | shuffled dictionary | 2.91% |

- **Redundancy [V]:** the "an"+vowel community acts as "redundant voting" — removing any single
  neuron does almost nothing. The in-context-copy community is the opposite: removing `L23:6134`
  alone raises mean KL from 0.05 to 7.37.
- **Function classes in the released set [V: NC-data]:** 786 token suppression, 661 common phrases,
  211 formatting, 201 grammar, 48 topic, **34 retrieval and computation**. Resolutions 64 / 256 /
  1024 hold 716 / 944 / 281 communities.
- **Depth [A]:** token suppression concentrates in the last layers; grammar from L18 on; retrieval
  and computation peak around L17–L22; in-context copy sits in L23–L27 (7 neurons).
- **Cross-layer:** edges are computed for all layer pairs, so communities span layers natively
  (released example: 77 neurons over 17 layers in total, certified on a 10-neuron, 4-layer span).

### 2.3 Stated limitations [V]

- "We restrict attribution and interventions to the final prompt position only. This will
  inevitably miss communities that operate across multiple positions."
- Disjoint partitions: each neuron belongs to one community per resolution.
- "We find community discovery to be sensitive to the data used to construct the graph, as well as
  to the resolution threshold."
- Coverage is a lower bound for this pipeline, not a ceiling on neuron-sparse behaviour.
- Sufficiency is local: attention, other layers' MLPs and all context positions stay clean. [A, I]
- Labels come from an LLM and "may be inaccurate or overly broad". [A]
- Interaction with attention heads in the copy case is untested. [A]

### 2.4 Assessment

| Question | Answer |
|---|---|
| What is novel? | Unsupervised, corpus-scale discovery (not per-task circuits). Edges from **attribution co-occurrence** rather than activation correlation or weights. Degree-preserving null. Multi-resolution CPM-Leiden aimed at very small groups. Layer-necessity control and sub-span certification. |
| What makes it work? | The gradient term in the selection score (Table above), the null model that removes popularity effects, and hub removal. |
| Assumptions | First-order act×grad ranks causal importance well enough; 5 neurons per layer is a sufficient budget; the final-position MLP neuron is the right unit; zero-ablation is a meaningful counterfactual; co-attribution implies co-operation. |
| Demonstrated | Small neuron sets pass all three causal tests on held-out prompts at ≈3.5× a shuffled control; redundancy structure in example communities. |
| Suggested, not shown | That communities are reusable units with understood mechanisms; the taxonomy; the Qwen replication (a footnote, no data). |
| Unexplored | Cross-position communities; attention heads as nodes; overlapping communities; whether member firing alone signals that a community is active; steering; instruct models; the ≈90% of prompts not covered. |

---

## 3. Neuron Atlas / "Neurons as an Interpretable Basis"

All items here are **[A]** unless marked.

**Model.** Qwen3.6-35B-A3B: mixture-of-experts, 40 layers, 256 experts per layer of 512 neurons, 8
routed per token plus one shared expert; ≈5M neurons.

**Neuron ID.** `L4_E1_N177` = layer 4, **expert** 1, neuron 177. "E" is the MoE expert index
(0–255); N is 0–511.

**Poles.** SwiGLU neurons take both signs. The positive and negative tails ("poles") "usually (but
not always)" have unrelated roles, so the unit of analysis is the neuron-pole (≈10.5M poles).
The example `L4_E1_N177` negative pole is labelled "Fishing and boating conditions…"; its positive
pole is "'private' in any sense, strongest as the army rank".

**Sparsity evidence.** Keeping the top 320 of routed neurons per token (92.2% sparsity) and zeroing
the rest changes web-text loss from 1.886 to 1.940; reasoning benchmarks drop 11–21 points before
fine-tuning. Per-token circuits found with relevance patching use 0.2–0.8% of active units to
recover 90% of the logit margin.

**Subcircuits and modes.** For each pole: decompose gate and up pre-activations exactly into
upstream contributions (RMSNorm linearised at its actual scale); build a four-part input profile
(gate drivers/suppressors, up drivers/suppressors); cluster firings by kNN + Leiden; attach
downstream "readers" (first-order effect on later neurons at the same position); merge into
subcircuits (median 19 per pole); an LLM groups subcircuits into modes. 47% of poles have one mode;
69% are dominated by one.

**Labels and scoring.** Cheap labels for all poles from a fine-tuned small model; deep descriptions
from an agent loop. Detection accuracy 0.914 over all bands; simulated activations substituted into
the model recover 73% of an oracle ceiling.

**Stated limits.** Mode counts depend on the procedure's granularity; text features explain only
≈14% of variance in firing size versus 59% for gate inputs; weak and "Q3" activations are
unexplained yet matter for reasoning; some neurons were hard to interpret "until we discovered that
their primary downstream readers (and in some cases, inputs) were attention layers"; and "we've
made less progress on attention than on neurons".

**Context dependence — the passages closest to our problem.**
- Re-running on a short window alone, ≈15% of top exemplars stop firing.
- With intact history a token's circuit is ≈520 neurons and does not grow with text length; when
  earlier tokens are also sparsified, "the number of neurons needed grows about linearly with the
  length of the text".
- Authors' summary: "the model writes each new token with a few hundred neurons, leaning on what it
  already computed for the previous tokens."

How that dependence is distributed over past positions is not reported. That distribution is the
eviction signal, and it is the gap.

| Question | Answer |
|---|---|
| What is novel? | Poles as the unit; four-part gate/up input profiles; firing-level clustering into subcircuits; causal scoring of descriptions by substituting simulated activations. |
| Assumptions | Strong-tail activations carry the computation; same-position first-order attribution with frozen norms is adequate; LLM judges are reliable; a sample of 8 layers generalises. |
| Demonstrated | Tolerance to high activation sparsity on non-reasoning tasks for one MoE model; detection / simulation scores. |
| Suggested, not shown | Neurons as a privileged basis in general; transfer to dense models at this depth of study. |
| Unexplored | Cross-position structure; attention; weak activations. |

**Layer-wise behaviour.** No systematic layer-wise result for the Atlas was found in the parts of
the post that were read — only scattered remarks (the last layer "is largely used to suppress
single tokens"; layer 39 has no downstream routed readers; the explorer defaults to layers 9–36).
The layer-wise findings in §2.2 are for Llama-3.1-8B communities, not for the Atlas model.

**Relevance to us.** Low as a data source — it is a 35B MoE model outside our target class, with no
released per-position data. Useful for two methods: (a) the *exact linear decomposition of a
neuron's pre-activation into upstream contributions with frozen normalisation*; (b) poles — a
neuron's two signs should be treated as separate functional units.

---

## 4. Can neuron communities reveal what KV-eviction methods miss?

### 4.1 The units are different, and the link must be built

| Object | Indexed by | Meaning |
|---|---|---|
| Neuron | (layer ℓ', index j), evaluated at a position | one MLP hidden unit |
| Community | set of neurons across layers | units that are jointly causal for a next-token prediction **at the predicting position** |
| KV entry | (position i, layer ℓ, head h) | what position i offers to future queries at one head |
| Token importance | position i | an aggregate over that position's KV entries |

A community being active at position $t$ explains the prediction made at $t$. It does not say
which earlier positions were read. KV eviction asks the reverse question about position $i<t$.

There are two physical interfaces between the two:

- **Writer side.** $k_i^{\ell h},v_i^{\ell h}$ are functions of the residual stream at position $i$
  below layer ℓ, which is the sum of attention and MLP outputs there. Neuron activity at $i$
  determines what the entry contains.
- **Reader side.** Evicting the entry changes head $(\ell,h)$'s output at every later position $t$
  by removing the term $\alpha_{t i}^{\ell h}\,W_O^{\ell h}v_i^{\ell h}$ (and renormalising). That
  change enters the residual stream at $t$ and alters the pre-activations of neurons at $t$ in
  layers ≥ ℓ — including community neurons — and through them the output.

### 4.2 What the evidence supports

- **Writer-side activation signatures: untested, with one discouraging neighbour result.**
  Appendix B shows activation magnitude does not pick out the neurons that matter for the same
  position's prediction. Nothing in either work relates neuron firing at $i$ to later usefulness of
  $i$, in either direction. [V] Hypotheses that represent a token by "which communities fire on it"
  therefore start with no supporting evidence and must pass a direct test before anything is built
  on them.
- **Reader-side path attribution: defensible and exact on the direct path. [I]** The Atlas already
  decomposes a neuron's pre-activation into upstream contributions with normalisation frozen. An
  attention head's output is itself a sum over source positions, so the same decomposition extends
  one step further, to individual KV entries:
  $$\Delta z^{g/u}_{\ell' j}(t)\;\big|_{(i,\ell,h)}\;=\;\alpha^{\ell h}_{t i}\;\big(w^{g/u}_{\ell' j}\odot \gamma^{\ell'}/\mathrm{rms}^{\ell'}_t\big)^{\!\top} W_O^{\ell h}\,v_i^{\ell h},\qquad \ell'\ge \ell .$$
  This is attention weight × the projection of the entry's output onto a neuron's read direction.
  It is measurable, it factorises into a query-dependent part ($\alpha$) and an entry-dependent
  part computable when the entry is written, and it ignores indirect paths through later attention
  layers — a limitation that must be quantified, not assumed away.
- **Communities as a filter on which read directions matter. [H]** Most existing scores weight an
  entry's payload by $\lVert W_O v\rVert$ or $\lVert\Delta o\rVert$, treating every residual
  direction alike. One does not: *Behavior-Preserving KV Cache Compression* (arXiv:2610.06479)
  reads the removed term through the unembedding rows along the direct residual path, and
  explicitly leaves the MLP-mediated path as approximation error. Communities supply a causally
  validated set of MLP neurons whose read directions could cover that omitted path. Whether a
  neuron-reader term adds to the unembedding read, and whether *community* neurons beat all
  neurons, attribution-selected neurons, or random sets of equal size, is an empirical question
  with a clean control (Goodfire's own shuffled-dictionary design). See `NOVELTY_AUDIT.md`.
- **Which communities read from context at all is unknown. [H]** Most released communities are
  local (token suppression, common phrases, formatting, grammar: 1,859 of 1,941). Only 34 are
  labelled retrieval/computation. If long-range dependence concentrates in few communities, they
  are the ones eviction must protect; if it is spread evenly, communities add nothing over all
  neurons. Measuring this extends the source work exactly where its authors say it stops (final
  position only).

### 4.3 Transferable pieces, ranked by readiness

| # | Piece | Use for KV eviction | Status |
|---|---|---|---|
| 1 | `tail.py` cached-prefix replay with `context_valid` mask | Causal ground truth: KL(clean ‖ context entries removed) at a target position, cheap per variant | Code exists [V]; one mask for all tail layers, single next-token step — needs per-layer/head masks and multi-step targets |
| 2 | Necessity / sufficiency / layer-necessity protocol with KL thresholds | Evaluate *sets of KV entries* the same way: necessary (evicting hurts), sufficient (keeping only these preserves), plus "context necessity" (evicting everything hurts, so the step needs context) | Protocol transfers directly [I] |
| 3 | Released community dictionary for Llama-3.1-8B | Read directions and class labels for a pilot | Available [V]; base model, 1,941 communities |
| 4 | Exact pre-activation decomposition (Atlas) | KV-entry → neuron path attribution (§4.2) | Method described [A]; our extension to source positions is new [I] |
| 5 | Null-model z-score, CPM-Leiden, hub removal | Any co-attribution graph we build (e.g. over heads × communities) | Code exists [V] |
| 6 | act×grad attribution | Offline labels on KV entries; too costly at inference | Transfers as an oracle only |
| 7 | Community activity as a "read is happening" detector | Dynamic budgets during decoding | Untested by the authors; second-order priority |

### 4.4 Honest answer to the central question

As published, **no**: neuron communities carry no information about past positions, and the cheap
forward signal one would want was shown not to work. What they do provide is (i) a validated list
of *which downstream units are causally responsible for predictions*, and (ii) the tools to test
causal claims at scale. The defensible bridge runs from a KV entry forward to those units, not from
a token's own neuron activity to its importance. Whether that bridge improves eviction is an open
empirical question; `RESEARCH_HYPOTHESES.md` states it in falsifiable form.

Two limits on what can be claimed for it:

- The general idea of scoring an evicted entry by its downstream effect, rather than by an
  isotropic norm, is already published (unembedding readers, gradient norms). The part with no
  precedent found is the *decomposition of eviction damage over functional neuron groups* and the
  *extension of communities across positions*. That is where the Goodfire connection is strongest.
- The decompositions themselves are established technique: neuron circuits across token positions
  through frozen attention (Arora et al., arXiv:2601.22594, which I checked) and attribution
  graphs over features. Their application to communities and to cache entries is what is new.
- The second interface also runs through weights: community neurons at the querying position write
  into the residual stream that forms later heads' queries, so a head's attention score to a key
  decomposes exactly over upstream neuron writes, just as a neuron's input decomposes over head
  outputs. A community's full interface with the cache is therefore *which keys its neurons ask
  for* and *which values its neurons consume*. Neither work studies either half.

---

## 5. Other Goodfire work worth knowing [A]

| Work | Relevance |
|---|---|
| *Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context* (arXiv:2510.06182) | Positional retrieval becomes unreliable in middle positions as bound entities grow — a mechanistic account of lost-in-the-middle, relevant to what eviction must keep. |
| *Interpreting Language Model Parameters* (May 2026; code https://github.com/goodfire-ai/param-decomp) | Parameter decomposition that claims to identify algorithms distributed across attention heads; small model only. |
| *Priors in Time* (arXiv:2511.01836) | SAEs assume independence across positions while representations are non-stationary — a caution for position-wise feature signatures. |
| *Forking Fast* (arXiv:2608.19611) | Cheaper resampling analysis of which steps in a rollout decide the answer; relevant to choosing target positions for a causal oracle. |
| *Arithmetic in the Wild* (arXiv:2605.01148) | The Llama-3.1-8B arithmetic neurons used to validate the communities attribution. |
| SAE line (Llama 3 / 3.3 70B SAEs, 2024) | The alternative feature basis a reviewer will ask us to compare against. |

## 6. Related non-Goodfire work [A]

- Arora, Wu, Steinhardt, Schwettmann, *Language Model Circuits Are Sparse in the Neuron Basis*
  (arXiv:2601.22594): MLP neurons + relevance patching give circuits as sparse and faithful as SAE
  circuits on Llama-3.1-8B-**Instruct**. Direct precursor, and evidence that the neuron basis is
  usable on the instruct model.
- RelP (arXiv:2508.21258); Universal Neurons (arXiv:2401.12181); transcoders (arXiv:2406.11944);
  sparse feature circuits (arXiv:2403.19647).
- Earlier co-activation graphs with community detection: arXiv:2106.04693, arXiv:2501.17077,
  arXiv:2509.04479. Goodfire's additions over these are attribution-based edges, the null model,
  scale, and held-out causal certification.

## 7. Not found or not checked

- Whether a full community dictionary (beyond the 1,941 in the explorer) is downloadable.
- How the 17 hub neurons were computed for a new model (hard-coded for Llama; `configure()` clears
  them for other models).
- Method or data for the Qwen community replication.
- The Atlas's modifications to RelP; any code or dataset release for the Atlas beyond static JSON.
- Figure-only numbers in both works.
- I did not independently re-open the Atlas post; its content above rests on the agent's reading.
