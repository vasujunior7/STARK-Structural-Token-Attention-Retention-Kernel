# Goodfire Analysis — Neuron Communities and the Neuron Atlas

Date: 2026-11-20; revised 2026-11-21 (Stage 5: `paper/review/S5_CHANGE_SPEC.md` §0–§3, §5, §7, §8 and
the lead resolutions in §10, §10.1, §10.2 and §10.3; `configs/gates.yaml` version 2.4.1;
`configs/data_pools.yaml` version 1.4.1). Both works are days old (Atlas
and its companion post: 10 Nov 2026; Neuron Communities paper: arXiv v1, 17 Nov 2026). The Neuron
Communities paper is this project's anchor paper; it is also the ICLR 2027 submission eU753ZhN5y
on OpenReview (arXiv:2611.23112). No independent replication is known to us [N]; no search for one
is recorded (S1 §1, §6).

Evidence labels: **[P]** published by the source; **[V]** I opened the primary source and confirmed
it; **[A]** reported by the research agent, not re-opened by me; **[I]** our inference;
**[N]** not found; **[H]** hypothesis: proposed, not yet tested. Labels quoted from the Stage 1
report: **[full]** / **[abs]** are Stage 1's access labels for its agents' readings (the relevant
passage read in full text / abstract or landing page only); agent-read, not re-opened by me unless
also marked [V]. The Stage 1–4 reports in `paper/review/` (cited as S1–S4), including the
Stage 4 council and its judge, are in-project AI readings, not peer review; S5 is the Stage 5
change specification.

Sources:

| Key | Source |
|---|---|
| NC-paper | Shilov, Fel, Haklay, Bushnaq, Lewis. *Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models.* arXiv:2611.23112, v1, 17 Nov 2026. https://arxiv.org/abs/2611.23112 · https://arxiv.org/html/2611.23112v1 · ICLR 2027 submission eU753ZhN5y (OpenReview: abstract and metadata [abs]; PDF blocked, S1 §6; the forum was blocked for one S1 checker and read by another, agent-read, `paper/review/raw/S1_gapfill_full.json`, S5 §10 R17; see §1 item 7) |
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
   needs its own cheap test (see `RESEARCH_HYPOTHESES.md`, H6): gate G7 (`G7_writer_side` in
   `configs/gates.yaml`), out of Phase 0; pass = added AUROC ≥ 0.02; its named null
   (`G7_writer_side.named_null`) is unset (set by the owner in a flagged commit before G7 runs)
   (S5 §3.2, §10 R4, §10.1 R37); if that null passes, G7 is void (global void rule, §4.4 Axis 1;
   S5 §10.3 R55).
3. **The released artefacts are enough to start on Llama-3.1-8B without rerunning discovery** —
   on the base model, where they were found. The public data holds 1,941 communities with full
   neuron membership, class labels, hub neurons and causal test statistics. [V: NC-data] Three
   limits: the dictionary is mostly local (§2.2); its example prompts are truncated (item 8); and it
   is not known whether any community is a valid unit on Llama-3.1-8B-Instruct at answer
   positions, which the G2 coverage screen decides (§4.5).
4. **The most directly reusable item is code.** `tail.py` caches context K/V, replays only the
   target position, and takes a per-position validity mask. [V: NC-code] It is a starting point,
   not a ready instrument: replaying only the target row while the question, template and answer
   rows keep their full-prefill K/V would carry evicted content to the answer. That failure is what
   G1b's planted faults F1 (question / template / answer-prefix rows read full-prefill K/V) and F2
   (single-row replays with earlier tail rows frozen) build in, and both must fail; if either is
   not caught, G1b is void (global void rule, §4.4 Axis 1; S5 §10.3 R55). The project's
   oracle (B3) recomputes those rows under the mask as one causal block and labels nothing until
   G1b (oracle ≡ harness; `G1b_oracle_equals_harness` in `configs/gates.yaml`) passes. Even after
   G1b passes, B3 labels only counterfactual masks, and only for presses that keep a subset of
   full-prefill entries at their original positions, prefill in one pass and never compress during
   decoding; method keep-set labels come from the harness's own physically pruned, teacher-forced
   pass (B1-TF) (`paper/review/S5_CHANGE_SPEC.md` §2.1–2.2; S2 M01).
5. **The statistical recipe is reusable for other entities:** attribution top-k incidence →
   popularity-preserving null z-score → CPM-Leiden at several resolutions → hub removal →
   necessity / sufficiency / layer-necessity tests. [V]
6. **Models differ and must not be mixed:** Communities = Llama-3.1-8B (base, dense; §2.1 [V:
   `config.py`]; `index.json` field `model`: "Llama-3.1-8B" [A: S3 agent,
   `paper/review/raw/S3_verification_partial.json`; recorded in `configs/data_pools.yaml`]); the audit
   runs on Llama-3.1-8B-Instruct. Atlas = Qwen3.6-35B-A3B (mixture-of-experts). The "≈90% of
   poles have one main job" figure is from "preliminary audits of Qwen3-32B". [A]
7. **The OpenReview abstract still carries pre-correction coverage figures.** The abstract of
   ICLR 2027 submission eU753ZhN5y reports coverage of 13.9 / 11.8 / 4.2% [abs: OpenReview search
   API, S1 §4]; arXiv v1 of 2611.23112 reports 10.3 / 8.7 / 3.3% [V: NC-paper; also confirmed by
   the council judge, S4 App. D]. One S1 checker read the OpenReview forum and quotes a signed
   author response (Official_Comment mbE9j8ija6, 2026-11-16): the 13.9% came from "a bug in our
   data processing pipeline" and the corrected headline is 10.3%; the abstract field was not
   updated. Another checker found the forum blocked; the lead has not re-read it [A: agent-read,
   `paper/review/raw/S1_gapfill_full.json`; S5 §10 R17]. This file uses 10.3 / 8.7 / 3.3% (arXiv v1)
   and names the version wherever coverage appears (§7).
8. **The released example prompts are truncated.** About 95% of the released community prompts are
   cut to their last ≈ 44 tokens [S3 §2, from the released data], and 1,842 of the 1,941 example
   prompts in `index.json` are cut and capped at 200 characters [council judge, S4 App. D]. The
   source's discovery and tests used full prefixes of up to 4,096 tokens (§2.1). A re-test on the
   released prompts therefore speaks only for contexts of ≤ 121 tokens: that test is now
   G2-precision, a precision check only (pass rule, null and on-fail action in §4.5), and the
   community gate is the G2 coverage screen (§4.5).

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

- **Coverage [V: arXiv v1]:** 10.3% of held-out prompts have at least one layer's contribution
  explained by a community of ≤128 neurons; 8.7% for ≥4 layers; 3.3% for ≥12 layers. Shuffled
  baseline ≈3%. The OpenReview abstract (eU753ZhN5y) gives 13.9 / 11.8 / 4.2% [abs]: pre-correction
  figures per the authors' forum response (agent-read; §1 item 7).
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
  alone raises mean KL from 0.05 to 7.37. (Not re-checked by the council judge; §7.)
- **Function classes in the released set [V: NC-data]:** 786 token suppression, 661 common phrases,
  211 formatting, 201 grammar, 48 topic, **34 retrieval and computation**. Resolutions 64 / 256 /
  1024 hold 716 / 944 / 281 communities.
- **Copy units [V: NC-data; layers and sizes re-checked by the lead from `index.json`, release
  2026-11-12-4c7e9dd, on 2026-11-21]:** the released dictionary is mostly local. 34 of the 1,941
  communities are "retrieval and computation", and only two communities are named copy units:
  180900, "Copy the title term from earlier in the document" (L23–27, 7 neurons, 135 prompts), and
  224555 (main span L17–23, 24 neurons, 43 prompts; the whole community has 44 neurons over
  L15–29).
- **Depth [A]:** token suppression concentrates in the last layers; grammar from L18 on; retrieval
  and computation peak around L17–L22; in-context copy sits in L23–L27 (7 neurons; the same layers
  and size as released community 180900, see Copy units).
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
| What it adds (our reading [I]; not checked by a priority search) | Unsupervised, corpus-scale discovery (not per-task circuits). Edges from **attribution co-occurrence** rather than activation correlation or weights. Degree-preserving null. Multi-resolution CPM-Leiden aimed at very small groups. Layer-necessity control and sub-span certification. |
| What makes it work? | The gradient term in the selection score (Table above), the null model that removes popularity effects, and hub removal. |
| Assumptions | First-order act×grad ranks causal importance well enough; 5 neurons per layer is a sufficient budget; the final-position MLP neuron is the right unit; zero-ablation is a meaningful counterfactual; co-attribution implies co-operation. |
| Demonstrated | Small neuron sets pass all three causal tests on held-out prompts at ≈3.5× a shuffled control; redundancy structure in example communities. |
| Suggested, not shown | That communities are reusable units with understood mechanisms; the taxonomy; the Qwen replication (a footnote, no data). |
| Unexplored | Cross-position communities; attention heads as nodes; overlapping communities; whether member firing alone signals that a community is active; steering; instruct models; the ≈90% of prompts not covered. |
| Released dictionary | Mostly local: 34 of 1,941 communities are "retrieval and computation", and only two are named copy units (180900, 224555; §2.2). Found on the base model; example prompts truncated (§1 items 6, 8). |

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
| What it adds (our reading [I]; not checked by a priority search) | Poles as the unit; four-part gate/up input profiles; firing-level clustering into subcircuits; causal scoring of descriptions by substituting simulated activations. |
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
  layers — a limitation that must be quantified, not assumed away. G3b (relay share;
  `G3b_relay` in `configs/gates.yaml`; S5 §2.3) measures the part that runs through question /
  template positions: on half B of pool G, eviction masks on answer positions only (D_ans), on
  question / template positions only (D_q) and on both (D_both) give a two-player Shapley split
  φ_dir / φ_rel. Claims about read paths at the answer are allowed only where the lower 95% bound
  of φ_dir/D_both ≥ 0.5; where φ_rel/D_both ≥ 0.2, the analysis must also run at those positions.
  G3b is void, and no answer-read-path claim is made until it is fixed, if any hand-wired 2-layer
  validation circuit (relay, direct, redundant, synergistic) is misclassified. G3b does not split
  the answer-position share into the direct path above and indirect paths through later attention
  layers at the same positions [I]. The decomposition itself is published (Arora et al.; *Every
  Component Is a Lookup*; §4.4, §6): here it is a tool, cited, not claimed (S1 §3, C1b_i).
- **Communities as a filter on which read directions matter. [H]** *Fork B (C4): optional,
  deferred; not in Phase 0. S1 rates it a minor variation of Behavior-Preserving KV.* Most existing
  scores weight an entry's payload by $\lVert W_O v\rVert$ or $\lVert\Delta o\rVert$, treating
  every residual direction alike. One does not: *Behavior-Preserving KV Cache Compression*
  (arXiv:2610.06479) reads the removed term through the unembedding rows along the direct residual
  path, and explicitly leaves the MLP-mediated path as approximation error. Communities supply a causally
  validated set of MLP neurons whose read directions could cover that omitted path. Whether a
  neuron-reader term adds to the unembedding read, and whether *community* neurons beat
  attribution-selected or size-matched random neurons, is gate G6 (`G6_mlp_path` in
  `configs/gates.yaml`; only if fork B runs), on the reader ladder of `RESEARCH_HYPOTHESES.md` H4
  (R1 = unembedding readers, direct path; R2 = R1 + all MLP neurons; R3 = R1 + size-matched
  random neurons; R4 = R1 + attribution-selected neurons; R5 = R1 + community neurons). Its single
  primary endpoint is overall R2 − R1 Spearman ≥ 0.05 (no "or": layers 0–15 are secondary). A
  community claim needs the 95% CI lower bounds of R5 − R3 ≥ 0.03 and of R5 − R4 > 0. Null: R3
  drawn with a different random seed per rung must not pass R5's criterion in any of 20 draws
  (S5 §3.2, §10 R2; S2 M27; `G6_mlp_path`); if it does, G6 is void (global void rule, §4.4 Axis 1;
  S5 §10.3 R55). One adverse neighbour: *Learning What Matters: Causal Evidence Sets*
  (arXiv:2607.21692) reports that a first-order estimate of the kind C4 extends tracks exact KL
  (rank 0.50–0.67) but not the gold-answer drop (−0.29 to 0.14) [full]; these numbers are
  agent-reported from the full text, are absent from the v5 abstract and were not re-checked by
  the council judge (S1 §3 row C4; S4 App. D). See `NOVELTY_AUDIT.md`.
- **Which communities read from context at all is unknown. [H]** Most released communities are
  local (token suppression, common phrases, formatting, grammar: 1,859 of 1,941). Only 34 are
  labelled retrieval/computation, and only two are named copy units (§2.2). Whether any community
  covers context-necessary answer positions on the Instruct model is decided first, by the G2
  coverage screen (§4.5); the community arm may be untestable. If long-range dependence
  concentrates in few communities, eviction damage should run through them [I], which arm (c) of
  the G3 two-sided test would show if G2 passes (§4.4); if it is spread evenly, communities add
  nothing over all neurons. That concentration check is now secondary
  (G3-concentration, `G3_concentration_secondary`); the decision is the two-sided mediation test
  (§4.4). Measuring this extends the source work exactly where its authors say it stops (final
  position only).

### 4.3 Transferable pieces, ranked by readiness

| # | Piece | Use for KV eviction | Status |
|---|---|---|---|
| 1 | `tail.py` cached-prefix replay with `context_valid` mask | Causal ground truth: KL(clean ‖ context entries removed) at a target position, cheap per variant | Code exists [V]; one mask for all tail layers, single next-token step — needs per-layer/head masks and multi-step targets. Not reusable as a single-row tail (G1b's planted faults F1, F2): question, template and answer rows are recomputed under the mask as one causal block, and G1b must pass before the oracle labels anything; even then it labels only counterfactual masks, for presses that keep a subset of full-prefill entries at their original positions, prefill in one pass and never compress during decoding, while method keep-set labels come from B1-TF (§1 item 4; S5 §2.1–2.2; S2 M01) |
| 2 | Necessity / sufficiency / layer-necessity protocol with KL thresholds | Evaluate *sets of KV entries* the same way: necessary (evicting hurts), sufficient (keeping only these preserves), plus "context necessity" (evicting everything hurts, so the step needs context) | Protocol transfers [I]; set-level necessity / sufficiency already exists and is cited, not claimed: ERASER (arXiv:1911.03429) [full]; *Learning What Matters: Causal Evidence Sets* (arXiv:2607.21692; block-level, by attention masking, for KV pruning) [full] (S1 §3 row C2) |
| 3 | Released community dictionary for Llama-3.1-8B | Read directions and class labels for a pilot | Available [V]; base model, 1,941 communities, mostly local, example prompts truncated; enters an analysis as a unit arm (arm (c)) or in a claim only through the G2 coverage screen (§4.5); single communities are still used as controls (180900 in G2; the in-context-copy community in the G3 pilot and in G3-concentration) |
| 4 | Exact pre-activation decomposition (Atlas) | KV-entry → neuron path attribution (§4.2) | Method described [A]; the extension across positions is published (Arora et al.; *Every Component Is a Lookup*; §6) — cited, not claimed (S1 §3, C1b_i) |
| 5 | Null-model z-score, CPM-Leiden, hub removal | Any co-attribution graph we build (e.g. over heads × communities) | Code exists [V] |
| 6 | act×grad attribution | Offline labels on KV entries; too costly at inference | Transfers as an oracle only |
| 7 | Community activity as a "read is happening" detector | Dynamic budgets during decoding | Untested by the authors; second-order priority (H8 in `RESEARCH_HYPOTHESES.md`; gate G8, `G8_decode_state`, out of Phase 0) |

### 4.4 Honest answer to the central question

As published, **no**: neuron communities carry no information about past positions, and the cheap
forward signal one would want has no support: activation magnitude did not find the neurons that
matter at the same position (NC-paper App. B; §1 item 2). That is absence of support for a
writer-side score, not evidence against it. What they do provide is (i) a validated list
of *which downstream units are causally responsible for predictions* — at the final position, on
web text, in the base model — and (ii) the tools to test causal claims at scale. The defensible
bridge runs from a KV entry forward to those units, not from a token's own neuron activity to its
importance.

The central claim therefore no longer asks whether communities improve eviction; that question
survives only as fork B (below). The thesis is *a two-axis audit of question-hidden KV-eviction
damage on Llama-3.1-8B-Instruct* (`paper/review/S5_CHANGE_SPEC.md` §1; council decision adopted as
default, owner sign-off pending):

- **Axis 1 — why selection fails** (G4-residual and Step 0; `G4_residual` in `configs/gates.yaml`).
  After the strongest training-free repairs (token-level span propagation, Afterglow, w2RJU9nP89
  [abs], which runs in the query-aware regime only; head-level offline budgets, LU-KV,
  arXiv:2602.08585; KVzip+ scoring normalisation), is the remaining damage (a) not recovered by an
  answer-aware subset keep-set search at that budget, (b) recoverable only by a selection that
  knows the question, or (c) recoverable and missed for other reasons? A search gives a lower
  bound on recoverability: it can show that damage is recoverable, never that no subset recovers
  it. Branch (b) vs (c) is read from a 2×2 on the QA cells (question used for scoring, yes / no ×
  question K/V computed before or after compression) with a pre-declared margin; the margin is
  unset (set by the owner in a flagged commit before pool P opens) (S5 §2.3b, §10 R11;
  `G4_residual.axis1_b_vs_c_margin`). The (b)/(c) split is for QA cells only; non-QA cells report
  "recovered by the search" vs "not recovered by the search" (S5 §10.1 R33;
  `G4_residual.step0.split_b_vs_c`). Step 0, run before Axis 2, is that answer-aware subset
  keep-set search at the same budget. Its search procedure is unset (set by the owner in a flagged
  commit before Phase 0 week 3). The share of an item's damage the search must recover for that
  damage to count as recoverable is unset (set by the owner in a flagged commit before Phase 0
  week 3, together with the search procedure) (S5 §10.1 R24; `G4_residual.step0.recoverable_share`).
  Positive control (must pass): on the same pool-G items, the search recovers at least as much as
  LU-KV + Expected Attention's keep-set at the same budget; a search that loses to it is broken and
  is fixed before Axis 2 (S5 §2.3b; `G4_residual.step0` and `on_fail.step0_positive_control`).
  Re-run rule: a repair after a failed control (this positive control, a void G2 screen, a void G3
  pilot, or a failed G1b) is a new flagged commit that records the failed run; the deciding reading
  is then taken on pool-G items not used in any earlier run of that control, from a reserved slice
  of half B: `B_reserve_1` for a first repair, then `B_reserve_2` for a second (two hashed slices,
  `G_gates_and_design.halves` in `configs/data_pools.yaml` version 1.4.1). At most two repairs are
  allowed per control (lead proposal, fixed at the pool freeze); when the reserved slices are used
  up, the last failure stands (S5 §10.2 R49, §10.3 R54; `global_rules.rerun_rule`). Void rule
  (global): a gate whose named null passes, or whose planted fault is not caught, cannot pass; it
  is void and this re-run rule applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (S5 §10.3 R55; `global_rules.void_rule`).
- **Axis 2 — where the recoverable remainder is mediated** (G3, the two-sided mediation test;
  `G3_mediation` in `configs/gates.yaml`). By head-output directions; by MLP neurons beyond heads
  **and** beyond a learned same-space subspace (PLS / PCA) at matched rank; or by none (diffuse).
  The primary unit arm is unclustered attribution-selected MLP neurons. Communities are secondary:
  they enter as arm (c) only if the G2 coverage screen passes (§4.5), and the word "community"
  appears only if it passes. G3 depends on G1b, G3b and G4-residual. Phase 0 runs only the G3
  pilot (organisms, instrument validation, power pilot) on pool G; the decisive held-out test runs
  in Phase 1 on pool P, after the freeze commit. That test is one of the named exceptions to the
  pool rule: every gate decision, in any phase, uses pool G only, never P, except the G0
  carve-out, and this decisive test (`G3_mediation.phase1_decisive`) and the G4-residual residual
  table, which run on pool P after the freeze commit (S5 §10.2 R47; `global_rules.pool`). The
  table's confirmatory 4k residual cells come from pool P's reserved-seed RULER-4k items, which G0
  never runs, and this is disclosed (S5 §10.3 R59; `P_report.contents` in `configs/data_pools.yaml`).
- A pre-registered two-sided test with planted organisms and nulls decides, at one rank r*. Rec of
  an arm is the share of an item's teacher-forced answer-token ΔNLL removed by restoring the arm's
  units to their full-cache values. *Neurons beyond heads and beyond PLS*: the Holm-adjusted 95% CI
  lower bounds of Rec(neuron) − Rec(head) and Rec(neuron) − Rec(PLS) are both > 0, the point
  estimate of Rec(neuron) − Rec(head) is ≥ δ, and the 95% CI lower bound of Rec(neuron) is ≥ the
  recovery floor. *Heads suffice*: the 95% CI upper bound of Rec(neuron) − Rec(head) is below δ (neurons do not exceed heads by δ; this covers heads beating neurons) and the head arm's 95% CI lower bound is ≥ the floor (erratum E3, S5 §10.4). *Diffuse*: every arm's 95% CI upper bound is below the
  floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3). Anything else is *inconclusive*. The four verdicts are mutually exclusive by construction:
  the neuron verdict needs a point estimate ≥ δ, which a 95% CI upper bound below δ does not allow (intervals contain their point estimates; erratum E3), and *diffuse*
  needs every arm's upper bound below the floor (S5 §10.3 R53; `G3_mediation.phase1_decisive.decision`).
  The headline verdict is read in one primary band, declared with the band-placement rule (below);
  the other bands are secondary (S5 §10.3 R53; `G3_mediation.phase1_decisive.decision.primary_band`).
  The decisive test runs on pool P, and pool P is analysed once, at the pre-declared n, with no
  interim looks; adding data up to n_max applies only to gates on pool G, with at most two looks
  (the initial n and n_max) and a Bonferroni correction over looks (α/2 each; lead proposal; S5
  §10.3 R57; `global_rules.look_schedule`); venue-trigger items have one look, at the signed n. An
  inconclusive result on P therefore
  means no claim in either direction: the results are reported descriptively, as declared in
  advance, and no data are added on P (S5 §10 R3, §10.1 R22 and §10.2 R39, which override the
  "add data up to n_max" wording of S5 §2.4 and §3.1 for pool P; `global_rules.pool_P_single_look`,
  `G3_mediation.phase1_decisive.decision.inconclusive`). If O1–O3 or the
  planted rank-1 / rank-16 / neuron-sparse cases are misclassified in the Phase 0 pilot, the test
  is void and no Axis-2 reading is reported (report Axis 1 only, or fix and re-run the pilot under
  the re-run rule in the Axis 1 bullet, S5 §10.2 R49, §10.3 R54); if
  n_max is unreachable, Axis 2 is descriptive only (S5 §2.4, §3.2;
  `G3_mediation.phase0_pilot.outcomes`). Every non-void outcome is reportable. The pilot's
  organism check uses δ, the recovery floor, r* and the bands, so the margin δ (erratum E3), the
  recovery floor, the rule that selects r* from the pool-G band-ceiling curves and the rule that
  places the bands are unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0
  week 4; explicit pilot values allowed); any later change to them is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (S5 §10.2 R41; `G3_mediation.phase0_pilot.decision_values_signed_before`).
  The primary band, in which the headline verdict is read, is declared with the band-placement
  rule: unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4)
  (S5 §10.3 R53; `G3_mediation.phase1_decisive.decision.primary_band`).
  The power rule (target power, α, effect size) and the per-item ΔNLL margin over the fp16 floor
  are trigger rules, unset (set by the owner in a flagged commit before the G4-residual pilot runs,
  Phase 0 week 3) (S5 §10.2 R40, which supersedes the week-4 event of §10.1 R21;
  `G3_mediation.phase0_pilot.power_rule`, `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`).
  The form of that margin relative to the floor is fixed earlier, with the floor's definition:
  unset (set by the owner in a flagged commit before the floor is measured in Phase 0 week 2: the
  week-1 gates commit) (S5 §10.3 R51; `G4_residual.venue_trigger.residual_endpoint_and_floor`). Two
  further trigger rules, the Axis-2 item set (which items count toward n) and the rule for cells
  whose best rival B3 cannot label, are unset (set by the owner in a flagged commit before the
  G4-residual pilot runs, Phase 0 week 3) (S5 §10.3 R52; `G4_residual.venue_trigger.axis2_item_set`,
  `G4_residual.venue_trigger.unlabellable_best_rival_cells`).
  n_max is the same quantity as the venue trigger's "reachable n" (S5 §1;
  `G4_residual.venue_trigger.reachable_n`): the value computed from the pilots under these trigger
  rules. It is unset (set by the owner in a flagged commit before the Phase 0 decision meeting,
  week 5), and pool P's n_max is that signed value (S5 §10.2 R40, §10.3 R52;
  `G3_mediation.phase1_decisive.n_max`). Strata
  and the source of n (4k QA with fresh seeds, 0.9375 removal, or 16k fresh-seed RULER / LooGLE on
  pool G; LongBench is pool-P reporting only, S5 §10.2 R46) are unset (set by the owner in a flagged
  commit before pool P opens) (`G3_mediation.unset_values_signed_before`). Until every value the
  gate uses is set, the harness refuses to evaluate it (S5 §2.4; `G3_mediation.phase1_decisive`).
- Stated prior (a judgement from public cells verified by the council judge, S4 App. D; those of
  them listed in S5 §10.1 R36 were also lead-recomputed (2026-11-21, Space commit e81fc403a5;
  `paper/review/checks/recompute_leaderboard_cells.py`); not V100 fp16): the most likely 4k answer is
  "rival accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench.
  Separately, published head-level evidence makes the head-level account strong: single-head
  approximation damage is predictable from a forward-only per-head score (*Beyond Attention
  Entropy*, Zenodo, not peer reviewed; three models, not Llama-3.1-8B) [full], and multi-key
  retrieval loss in sparse-attention models traces to a few heads (*Lost in a Few Heads*,
  arXiv:2611.21917) [full] (S1 §4; S4 App. B, D).
- **A prior, not a verdict** (S5 §10.1 R18–R20, R23; §10.2 R40, R42–R44, R46; §10.3 R51, R52,
  R56, R59, R60). At 4k alone, "no best-rival residual above the measured fp16 floor" triggers the
  pre-declared move, not a "rivals suffice" verdict. The move goes to 0.9375 removal or to 16k
  fresh-seed RULER / LooGLE on pool G:
  pool G holds fresh-seed RULER at 4k, 8k and 16k, and LooGLE, so the 16k branch reads pool-G 16k
  items, while LongBench stays in pool P and is used only for pool-P reporting (S5 §10.2 R46;
  `G4_residual.pre_declared_move`; `G_gates_and_design.contents` in `configs/data_pools.yaml`
  version 1.4.1). "Rivals suffice" is declared only after the move, and only if at least one task
  family has reachable n: in every such family, the 95% CI upper bound of the best-rival residual
  must be ≤ the floor + the trigger margin, at 4k and after the move. Families without reachable n
  are reported as inconclusive; if no family has reachable n, the verdict is "inconclusive", never
  "rivals suffice" (S5 §10.2 R43, amending §10.1 R18; `G4_residual.rivals_suffice_rule`). The best
  rival b* is selected on half A of pool G; the trigger residual and any "rivals suffice" interval
  at the decision meeting are read on half B, outside the reserved slices; the confirmatory
  residual is the pool-P residual table, whose 4k cells come from reserved-seed RULER-4k items that
  G0 never runs, and this is disclosed (S5 §10.3 R56, R59; `G4_residual.best_rival_halves`). The
  verdict is worded conditionally on which model and data built LU-KV's shipped curves (unknown;
  the owner asks the authors; S5 §2.3b, §8). Three parts of the trigger's rules come first,
  because the floor is measured in Phase 0 week 2: the residual's endpoint and unit (per-sub-task
  task-score points or per-item answer-token ΔNLL), the floor's definition and measurement
  procedure, and the form of the per-item margin relative to the floor are unset (set by the owner
  in a flagged commit before the floor is measured: the week-1 gates commit) (S5 §10.3 R51, which
  supersedes the week-3 event of §10.2 R44 for these;
  `G4_residual.venue_trigger.residual_endpoint_and_floor`). The other trigger rules this uses are
  unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3):
  the margin over the noise floor (the trigger margin above); what counts as a task family; whether
  a residual that appears only after the move counts toward the trigger's first item (a best-rival
  residual above the measured noise floor in ≥ 2 task families with reachable n; S5 §1) (S5 §10.2
  R42; `G4_residual.venue_trigger.post_move_residual_counts`); the Axis-2 item set (which items
  count toward n) and the rule for cells whose best rival B3 cannot label (S5 §10.3 R52;
  `G4_residual.venue_trigger.axis2_item_set`, `G4_residual.venue_trigger.unlabellable_best_rival_cells`);
  and the power rule and the per-item ΔNLL margin (decision bullet above; S5 §10.2 R40). Reachable
  n is computed from the pilots under the Axis-2 item set, the rule for unlabellable cells, the
  power rule and the per-item margin (S5 §10.2 R40, §10.3 R52). The venue trigger's other rules are
  in `G4_residual.venue_trigger`. Declared with the week-3 trigger rules, and unset until the same
  event, is the order of the move (`G4_residual.move_order`; lead proposal: 0.9375 removal first,
  with no new data, then 16k only if still empty). The best rival's selection
  rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule) is unset (set by the
  owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3;
  `G4_residual.best_rival_selection_rule`). The pilots supply the values; reachable n is signed in
  a flagged commit before the Phase 0 decision meeting (week 5), and the meeting only applies the
  rules (S5 §10.1 R19, §10.2 R40). A trigger that cannot be evaluated has not held (S5 §10.3 R60;
  `G4_residual.venue_trigger.evaluability`).

Method uses of communities sit outside the audit: fork A is withdrawn as specified (S2 M14); fork B
(a neuron-reader term in output-aware scoring, §4.2; stated in falsifiable form as H4 in
`RESEARCH_HYPOTHESES.md`; gate G6, `G6_mlp_path`) is optional, deferred; not in Phase 0.

Limits on what can be claimed:

- **C1a and C1b_i are cited, not claimed.** Scoring an evicted entry by its downstream effect,
  rather than by an isotropic norm, is already published (unembedding readers, gradient norms).
  Neurons linked across positions through specific heads are shown qualitatively in Cammarata's
  essay (Clean: Qwen3-32B, hand-picked examples, head-ablation and attention-blocking tests)
  [full]. Neo et al. (arXiv:2402.15055) link neurons to their responsible upstream heads in context
  look-ups [full]. *From Embeddings to Attention Heads* (ICLR 2027 submission 4aYh43qOZi) traces
  how input embeddings influence later attention heads through individual MLP neurons [abs].
  Tigges et al. (Atlas-post) give exact same-position input decompositions with community grouping
  and name attention mediation as their next step [full]; this is a live race with the Goodfire
  team (S1 §3, C1a).
- **The decompositions are established technique:** neuron circuits across token positions through
  frozen attention (Arora et al., arXiv:2601.22594 [V]); recursive credit through Q, K and V
  branches to upstream writers, including MLP neurons' pre-activations (*Every Component Is a
  Lookup*, arXiv:2605.23393 [full]); exact softmax decomposition with live restoration for raw MLP
  neurons acting through later queries and keys (*Few Neurons, Many Roles*, withdrawn ICLR 2027
  submission lsAebgJ9sd [abs]); attribution graphs and QK attribution over features (Ameisen et al.
  2025; Kamath et al. 2025 [full]). A tool, not a contribution (S1 §3, C1b_i).
- **The one distinctive element** is a restoration-based decomposition of KV-eviction damage over
  neuron units vs heads vs same-space subspaces (S5 §1). Searches of arXiv, OpenReview (search
  API), ACL Anthology, Semantic Scholar / OpenAlex and transformer-circuits found no earlier
  decomposition of KV-eviction damage over causally validated neuron groups (S1 §5). Blocked
  sources (one list for every file, S5 §10.1 R35): the OpenReview note endpoints (403) for four
  close submissions (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) and for Afterglow
  (w2RJU9nP89), whose full texts are unread; Google Scholar (403); DBLP (bot check); Semantic
  Scholar (429 on most calls); one arXiv export-API batch (S1 §6; S4 App. B, D; S5 §1, §8). The
  search statement's wording (causally validated neuron groups) predates the current one (neuron
  units, with unclustered neurons as the primary arm, vs heads vs same-space subspaces); the
  current wording's status rests on that search and on the S4 judge's reading of verified
  abstracts (S4 App. B). Not found within reach, moderate confidence
  (S1 §3, row C1b_ii; S5 §1). Neighbours narrow it: *Few Neurons, Many Roles: Sparse MLP Neurons
  That Control Attention Sinks* (lsAebgJ9sd) is a restore-and-measure precedent on the sink
  pathway [abs]; *Pinpoint Quantization* (ICLR 2027 submission mcts2oO1Og) compares heads and MLP
  neurons as loci of quantization damage, with sparse restoration [abs; abstract checked by the
  council judge]; 4X3mMoAJwr (NeurIPS 2026 poster) poses the unit-vs-subspace modularity question
  in general [abs; abstract checked by the council judge]; LU-KV (arXiv:2602.08585) [full] and the
  two head-level papers cited after the stated prior above make the head-level account strong
  (S1 §3 rows C1b_i, C1b_ii; S4 App. B–D; S5 §7). Novelty 4/10 (judgement of the S4 council, an
  in-project AI reading, not peer review; not data).
- The second interface also runs through weights: community neurons at the querying position write
  into the residual stream that forms later heads' queries, so a head's attention score to a key
  decomposes exactly over upstream neuron writes, just as a neuron's input decomposes over head
  outputs. A community's full interface with the cache is therefore *which keys its neurons ask
  for* and *which values its neurons consume*. Neither the Neuron Communities paper nor the Atlas
  studies either half; Cammarata's essay shows head-mediated links qualitatively, and the
  query-side decomposition is itself published (items above, including *Few Neurons, Many Roles*
  [abs]).

### 4.5 The deciding test for the community arm: the G2 coverage screen

The released communities were found on the base model (§2.1 [V: `config.py`]; `index.json` field
`model`: "Llama-3.1-8B" [A: S3 agent, `paper/review/raw/S3_verification_partial.json`; recorded in
`configs/data_pools.yaml`]), at the final position of web-text prompts. The audit's damage sits at
the answer positions of long-context tasks on Llama-3.1-8B-Instruct. Whether any released community
is a valid unit there is decided by the G2 coverage screen (`G2_coverage` in `configs/gates.yaml`
version 2.4.1; `paper/review/S5_CHANGE_SPEC.md` §2.4b, §10.1 R25, §10.3 R55) before any community enters an analysis as a
unit (single communities still serve as controls; §4.3 row 3):

| Element | Rule |
|---|---|
| Coverage | A unit covers an item only if it passes necessity AND sufficiency AND layer necessity at the context-necessary first content token of the gold answer (located by teacher-forcing the clean answer and skipping any preamble), on the Instruct model |
| Calibration | KL thresholds recalibrated on an Instruct slice of pool G (the 0.7 / 0.2 in §2.1 are the source's thresholds, set on the base model); a resample-ablation donor rule fixed on pool G; the hub list asserted for the Instruct model id (§7) |
| Reporting | Coverage split by Goodfire class, and reported as a share of damaged items |
| Nulls (must fail) | Goodfire's shuffled dictionary; matched random neurons |
| Positive control (must pass) | Community 180900 ("Copy the title term from earlier in the document") on planted title-term copies, in chat format, at increasing distance. Needle answer tokens are a coverage test, not a control |
| Coverage floor, primary statistic and null-failure criterion | All three unset (set by the owner in a flagged commit before any G2 result; the null-failure criterion says when a null counts as failing, erratum E4): the primary coverage statistic (overall, by Goodfire class, or as a share of damaged items) is named with the floor, and the other splits are secondary (S5 §10.1 R25; `G2_coverage.pass.coverage_floor`, `G2_coverage.pass.primary_statistic`). Under the global rules of `configs/gates.yaml` the gate has exactly one primary endpoint, decided on its 95% CI lower bound, with Holm correction within the gate |
| Branches (drafted in `configs/gates.yaml`, `G2_coverage.branches`; signed with the floor, with owner sign-off, before any G2 result; S5 §10.2 R50) | Pass (as defined in the next row) → certified communities enter the G3 two-sided mediation test as arm (c), secondary. Fail → "drop community, keep neurons": the unclustered attribution-selected neuron arm stays primary, the word "community" leaves the title and abstract, and the failed screen is a reportable finding under the void rule (next row) |
| Pass, fail and void | *Pass*: coverage clears the floor AND the positive control (180900) passes AND both nulls fail (S5 §10.3 R55; `G2_coverage.pass_requires`). *Fail*, a reportable finding: coverage does not clear the floor, while the positive control passes and both nulls fail (S5 §10.1 R25; `G2_coverage.void_rule`). *Void*: the positive control fails or a null passes, whatever the coverage; the screen cannot pass, the instrument is fixed and the re-run rule applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (the global void rule, §4.4 Axis 1; S5 §10.1 R25, §10.3 R55; `G2_coverage.void_rule`, `global_rules.void_rule`). The repair is a new flagged commit that records the failed run, and the deciding reading is taken on pool-G items not used in any earlier run of the screen, from a reserved slice of half B (`B_reserve_1`, then `B_reserve_2`), under the repair limit and the last-failure rule of §4.4 Axis 1 (S5 §10.2 R49, §10.3 R54; `global_rules.rerun_rule`) |

Not specified in S5 or `configs/gates.yaml` (flagged to the lead):

- Which half of pool G holds the Instruct recalibration slice and the donor-rule fitting, and which
  holds the coverage items: unset (set by the owner in a flagged commit before any G2 result).
  `configs/data_pools.yaml` (version 1.4.1) assigns half A to fitting and design choices and half B
  to held-out checks inside Phase 0, and holds back two hashed slices of half B (`B_reserve_1`,
  `B_reserve_2`) for the deciding readings after repaired controls (S5 §10.2 R49, §10.3 R54),
  which suggests A, and B outside the reserved slices, respectively [I].
- What counts as a pass of the positive control (which tests, at which distances): unset (set by
  the owner in a flagged commit before any G2 result). What follows if it fails or if a null
  passes is now set by the void rule in the table (S5 §10.1 R25, §10.3 R55).
- Whether G3-concentration (secondary) still runs after a G2 fail (S5 §5 schedules it in week 4
  without a condition), and what a failed G3-concentration positive control (the in-context-copy
  community; §4.3 row 3) means: both unset (set by the owner in a flagged commit before
  G3-concentration runs, Phase 0 week 4) (S5 §10.2 R48).

Any other open choice without a stated event is unset (set by the owner in a flagged commit before
the run it governs, and before pool P opens if it affects pool P) (S5 §10.2 R48;
`global_rules.default_event`).

A G2 pass is necessary, not sufficient, for a community-level claim: arm (c) must also meet the G3
"beyond heads and beyond PLS" rule, and G3-concentration (secondary) must pass with every null
failing, on the dictionary later phases load (`community_word_in_claim` in `configs/gates.yaml`).
The screen needs no oracle and runs in Phase 0 weeks 1–2 (est. 3–13 V100-h; seat estimates,
unmeasured). Dose-response (planted sources plus source-mask and source-swap; L ∈ {128, 1k, 4k} ×
d ∈ {16, 1k, 4k}, Instruct vs base) runs only on units that pass; moving the first part of a
released prompt to distance d is exploratory only. Full-prefix re-certification (P3) is a CPU-only
manifest-match pilot; it gets GPU time only if the match rate is ≥ 0.99, there are ≥ ≈ 200
re-certified context-necessary pairs, and coverage fails on Instruct but passes on base (S5 §2.4b).
G2-precision (`G2_precision`: paired fp16 vs fp32 on the same released, truncated prompts, base
model; ≤ 121 tokens) stays as a precision test only: pass = share reproducing source necessity
≥ 0.80 (unchanged); null: Goodfire's shuffled dictionary must fail the necessity test in both
precisions (lead addition, `configs/gates.yaml` v2.4, added in v2.1; S5 §10 R4), and if it passes
the gate is void (global void rule, §4.4 Axis 1; S5 §10.3 R55); on fail, fp16 is unsafe for
attribution and tests, and the target-position tail runs in fp32.

The community arm may be untestable (judgement, S4 council): the dictionary is mostly local and
has two named copy units (§2.2), and its example prompts are truncated (§1 item 8). If the screen
fails, the neuron question is still asked, with unclustered neurons (§4.4).

Rename note: G2a → G2-precision; G2b (transfer) → retired, replaced by the G2 coverage screen.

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
  (arXiv:2601.22594) [V; S1: full]: MLP neurons + relevance patching give circuits as sparse and
  faithful as SAE circuits on Llama-3.1-8B-**Instruct**, with neuron nodes across token positions
  through frozen attention. Direct precursor, and evidence that the neuron basis is usable on the
  instruct model. Cited, not claimed (S1 §3, C1b_i).
- *Every Component Is a Lookup: One Linear Graph for Interaction, Composition and Attribution*
  (arXiv:2605.23393) [full]: recursive credit through Q, K and V branches to upstream writers,
  including MLP neurons' pre-activations. The value- and query-side attributions §4.2 and §4.4
  describe are therefore a tool, cited, not claimed (S1 §3, C1b_i).
- RelP (arXiv:2508.21258); Universal Neurons (arXiv:2401.12181); transcoders (arXiv:2406.11944);
  sparse feature circuits (arXiv:2403.19647).
- Earlier co-activation graphs with community detection: arXiv:2106.04693, arXiv:2501.17077.
  Related, but not a community-detection pipeline: arXiv:2509.04479 (*No Clustering, No Routing:
  How Transformers Actually Process Rare Tokens*), which reports neuron-influence and graph-based
  clustering analyses (GPT-2 XL, Pythia) [abs; S1 citation check]. Goodfire's additions over these
  are attribution-based edges, the null model, scale, and held-out causal certification [I].
- Goodfire's own closest neighbours are Tigges et al. (§3; S1: full) and Cammarata's essay (S1:
  full); both are placed against this project's claims in §4.4.

## 7. Not found or not checked

- Whether a full community dictionary (beyond the 1,941 in the explorer) is downloadable.
- How the 17 hub neurons were computed for a new model (hard-coded for Llama; `configure()` clears
  them for other models). The G2 coverage screen asserts the hub list for the Instruct model id
  (§4.5).
- Method or data for the Qwen community replication.
- The Atlas's modifications to RelP; any code or dataset release for the Atlas beyond static JSON.
- Figure-only numbers in both works.
- I did not independently re-open the Atlas post; its content above rests on the agent's reading.
- The OpenReview coverage figures (13.9 / 11.8 / 4.2%) rest on S1's reading of the OpenReview
  search-API abstract [abs]; the council judge did not re-check them (S4 App. D). The authors' bug
  explanation (§1 item 7) rests on one S1 checker's reading of Official_Comment mbE9j8ija6; another
  checker found the forum blocked (S1 §6), and the lead has not re-read it (agent-read,
  `paper/review/raw/S1_gapfill_full.json`; S5 §10 R17). The OpenReview PDF could not be opened (S1 §6).
- The single-neuron result for `L23:6134` (mean KL 0.05 → 7.37, §2.2) was not re-checked by the
  council judge (S4 App. D).
- Tigges et al.'s "≈15% of top exemplars stop firing" (§3) was not re-checked by the council judge
  (S4 App. D).
- Coverage of the released communities at gold-answer positions on the Instruct model: open until
  the G2 coverage screen runs (§4.5; S4 App. D).
