# Research Hypotheses

Date: 2026-11-20. Nine hypotheses. Each is labelled **[H]** (untested) throughout: none has been
tested by us. "Closest work" entries come from `NOVELTY_AUDIT.md`; where a field depends on a
search still in progress it says so.

Verdict key: **Pursue** (in the main plan), **Test cheaply first** (one experiment decides),
**Use as control/baseline**, **Do not pursue**.

| # | Hypothesis | Maps to brief | Verdict |
|---|---|---|---|
| H1 | Functional payload: score an entry by what it feeds to causally validated neurons | C, G | **Pursue — primary**, gated by Phase 0 |
| H2 | Functional redundancy and coverage | B | **Pursue** as the set-selection layer on H1 |
| H3 | Writer-side community signatures of tokens | A | **Test cheaply first**; low prior |
| H4 | One functional currency for global layer/head budgets | D, F | **Pursue** as an ablation-level component |
| H5 | Causal knockout oracle and community-mediated damage decomposition | E | **Pursue — instrument and analysis contribution** |
| H6 | Context-reading communities and a head → community map | D | **Pursue — analysis contribution** |
| H7 | Demand-conditioned eviction during decoding | new | **Test cheaply first**; high risk |
| H8 | Oracle-distilled learned predictor | E | **Use as control** (ceiling) |
| H9 | Attention-chunk communities (the existing SubKV) | existing | **Use as baseline**; do not lead with it |

---

## 0. Notation

- Model: $L$ layers, residual width $d$, MLP width $m$. Llama-3.1-8B: $L{=}32, d{=}4096,
  m{=}14336$, 32 query heads, **8 key/value heads**, head dim 128. Qwen2.5-7B-Instruct:
  $L{=}28, d{=}3584, m{=}18944$, 28 query heads, **4 key/value heads**, head dim 128.
  (Verified from the Hugging Face `config.json` files; Llama via a public mirror of the gated repo.)
- **Grouped-query attention.** A cache entry is $e=(i,\ell,g)$: position $i$, layer $\ell$, KV
  group $g$, holding $k_i^{\ell g},v_i^{\ell g}\in\mathbb R^{128}$. Each group serves several query
  heads $h\in\mathcal H(g)$ (4 in Llama-3.1-8B, 7 in Qwen2.5-7B), each with its own attention
  weights $\alpha^{\ell h}_{t i}$ and its own output map $W_O^{\ell h}\in\mathbb R^{d\times128}$.
- Head mean $\bar v^{\ell h}_t=\sum_j\alpha^{\ell h}_{tj}v_j^{\ell g(h)}$; layer attention output
  $o_t^\ell=\sum_h W_O^{\ell h}\bar v^{\ell h}_t$.
- **Exact effect of evicting one entry** (attention renormalises over what remains):
  $$\Delta o^\ell_t(e)=\sum_{h\in\mathcal H(g)}\frac{\alpha^{\ell h}_{ti}}{1-\alpha^{\ell h}_{ti}}\;W_O^{\ell h}\big(\bar v^{\ell h}_t-v_i^{\ell g}\big).\tag{0.1}$$
- Neuron $n=(\ell',j)$ with read vectors $w^{g}_n,w^{u}_n\in\mathbb R^d$ (rows of `gate_proj`,
  `up_proj`), RMSNorm gain $\gamma^{\ell'}$ and scale $r_t$:
  $z^{g}_n=w^{g}_n\!\cdot\!(\gamma\odot x_t/r_t)$, likewise $z^u_n$; activation
  $a_n=\mathrm{SiLU}(z^g_n)\,z^u_n$.
- Community dictionary $\mathscr C$ (sets of neurons), hubs $\mathcal N_{\text{hub}}$.
- Keep-mask $M\in\{0,1\}^{N\times L\times G}$; budget $b$ = fraction of entries **kept**.
- **Causal damage** over target positions $T$:
  $$D_T(M)=\frac1{|T|}\sum_{t\in T}\mathrm{KL}\big(p(\cdot\mid x_{<t};\text{full})\,\big\|\,p(\cdot\mid x_{<t};M)\big).\tag{0.2}$$
  Context K/V are computed with the full context and then masked, which is exactly the standard
  post-prefill eviction setting.

---

## H1 — Functional payload

**Core question.** Does measuring an evicted entry's output change along the read directions of
causally validated neurons predict causal damage better than the isotropic norm used today?

**Motivation.** Current output-aware scores multiply attention by $\lVert W_Ov\rVert$ or
$\lVert\Delta o\rVert$, which treats every residual direction as equally important. A perturbation
only matters if some downstream component reads it. Neuron communities are, by construction, sets
of downstream readers shown to be necessary and sufficient for predictions.

**Method.** For neuron set $\mathcal N$ with non-negative weights $\pi_n$, define per query head a
positive semi-definite matrix
$$Q^{\ell h}_{\mathcal N}=W_O^{\ell h\top}\Big[\sum_{n\in\mathcal N,\ \ell'(n)\ge\ell}\pi_n\big(c^g_n\,\tilde w^g_n\tilde w^{g\top}_n+c^u_n\,\tilde w^u_n\tilde w^{u\top}_n\big)\Big]W_O^{\ell h}\in\mathbb R^{128\times128},\tag{1.1}$$
with $\tilde w=w\odot\gamma^{\ell'}/\bar r^{\ell'}$ (gain and a corpus-mean scale folded in) and
$c^g_n=\mathbb E[(\mathrm{SiLU}'(z^g_n)z^u_n)^2]$, $c^u_n=\mathbb E[\mathrm{SiLU}(z^g_n)^2]$ estimated
once on a calibration corpus. The functional size of a value-space displacement $\delta$ at head
$h$ is $\lVert\delta\rVert^2_{Q}=\delta^\top Q^{\ell h}_{\mathcal N}\delta$.

Entry score, in two forms:
$$s_{\text{exact}}(e;t)=\sum_{h\in\mathcal H(g)}\Big(\tfrac{\alpha^{\ell h}_{ti}}{1-\alpha^{\ell h}_{ti}}\Big)^{2}\big\lVert\bar v^{\ell h}_t-v_i^{\ell g}\big\rVert^2_{Q^{\ell h}_{\mathcal N}}\tag{1.2}$$
$$s_{\text{write}}(e)=\sum_{h\in\mathcal H(g)}\hat\alpha^{\ell h}_{i}{}^{2}\,\big\lVert v_i^{\ell g}-\mu^{\ell g}\big\rVert^2_{Q^{\ell h}_{\mathcal N}}\tag{1.3}$$
(1.2) is the first-order change in the selected neurons' activations caused by the exact
single-entry eviction (0.1); it needs the query at $t$ and is used for analysis. (1.3) is the
deployable score: $\hat\alpha$ is whatever attention estimate the host method already has
(observation window, reconstruction pass, accumulated, or analytic expectation) and $\mu^{\ell g}$
is the running mean value of the group, standing in for $\bar v_t$.

**Metric ladder** (the experiment is the comparison between rungs):

| Rung | $\mathcal N$, weights | Tests |
|---|---|---|
| R0 | none: $Q=W_O^\top W_O$ | isotropic baseline (what existing scores use) |
| R1 | all neurons in layers ≥ ℓ, uniform | does any reader weighting help? |
| R2 | size-matched random neuron sets | is selection doing anything? |
| R3 | attribution-selected neurons (top-k act×grad incidence), not clustered | is *causal* selection the active ingredient? |
| R4 | community neurons, uniform over communities | does clustering add to R3? |
| R5 | community neurons, class-weighted (retrieval/computation up) | does function type matter? |
| R6 | empirical Fisher on the residual stream: $Q=W_O^\top\mathbb E[gg^\top]W_O$, $g=\partial\log p/\partial x^\ell$ | gradient-based reference |
| R7 | $Q$ fitted per head to the oracle (ridge, held-out contexts) | ceiling for any static quadratic form |

**Required signals.** Model weights (`o_proj`, `gate_proj`, `up_proj`, RMSNorm gains); value vectors
(already in the cache); an attention estimate from the host method; community membership
(released for Llama-3.1-8B). No gradient at inference.

**Implementation.** Offline: build $Q$ per (layer, head) — 32 × 32 matrices of 128 × 128 floats
(≈ 2 MB at fp32 for Llama-3.1-8B). Online: one quadratic form per entry per query head, as a
KVPress-style scorer.

**Expected advantage.** Better agreement with causal damage at equal budget, largest where value
norms mislead (high-norm entries nobody reads; low-norm entries feeding a retrieval function).
Also yields per-community terms, so every eviction decision is attributable to named functions.

**Compute.** Offline $Q$ construction: minutes on one GPU. Online overhead: ≈ $|\mathcal H(g)|\cdot128^2$
multiply-adds per entry ≈ 0.5 M per (position, layer) — about 0.1% of a forward pass (estimate).

**Closest work.** KVzip+/KVzap, LU-KV, PRKV, AvoKV-E (attention × value-output norm); DropKV and
CAOTE (closed-form output perturbation, eq. 0.1 in isotropic norm); OBCache (second-order
saliency); KVgrad (gradient of a hidden-norm objective). Exact formulas under verification — a
targeted search is running; see `NOVELTY_AUDIT.md`.

**Novelty risk.** Medium-high. If any output-perturbation method already uses a Hessian/Fisher
metric, H1's contribution narrows to "an interpretable, training-free basis for that metric". R6
is included so the paper states this relationship itself.

**Failure modes.**
1. The direct path into MLPs explains little of the damage (most effect travels through later
   attention). Measured in Phase 0 as the fraction of knockout damage explained.
2. R4 does not beat R2/R3 — community structure is irrelevant; selection alone, or nothing, matters.
3. The released dictionary (≈10% prompt coverage, base model) is too sparse or does not transfer to
   the Instruct model.
4. $\mu$ is a poor stand-in for $\bar v_t$, so (1.3) loses what (1.2) gains.
5. Fixed $c_n$ ignores gate state; neurons that are closed at $t$ are counted.

**Experiments.** Phase 0 (go/no-go): Spearman and top-k overlap between each rung and oracle
single-entry damage on Llama-3.1-8B; then set-level $D_T$ at budgets 10/20/50%. Phase 2: end-task
scores with H1 as the payload term inside SnapKV, Ada-KV, KVzip and Expected Attention.

---

## H2 — Functional redundancy and coverage

**Core question.** Are entries that look different in key or value space redundant in what they
feed downstream, and does selecting for functional coverage beat independent top-k?

**Motivation.** Redundancy-aware methods (R-KV, KeyDiff, GraphKV, MixKV) use cosine similarity of
keys. Two entries are truly redundant only if removing one leaves the downstream readers' inputs
unchanged. Equation (0.1) already contains this: the effect depends on $\bar v_t-v_i$, not on
$v_i$ alone.

**Method.** Per community $C$, entry signature $\phi_C(e)=\sum_{h}\hat\alpha^{\ell h}_i\,R^{\ell h}_C\,(v_i^{\ell g}-\mu^{\ell g})$,
where $Q^{\ell h}_C=R^{\ell h\top}_CR^{\ell h}_C$. Select the keep-set by greedy maximisation of the
monotone submodular objective
$$F(S)=\sum_{C\in\mathscr C}\pi_C\;\psi\Big(\sum_{e\in S}\lVert\phi_C(e)\rVert\Big),\qquad \psi\ \text{concave and increasing, e.g. }\sqrt{\cdot}\tag{2.1}$$
under the budget. (A sum of non-negative terms inside a concave function keeps $F$ monotone
submodular, so greedy selection has the usual $1-1/e$ guarantee. A variant that sums the vectors
$\phi_C(e)$ before taking the norm also captures directional cancellation but loses that guarantee;
it is an ablation, not the default.) Diminishing returns within a community penalise entries that feed the same
function in the same direction; the sum over communities rewards coverage.

**Signals / implementation.** Same as H1 plus a low-rank factor $R_C$ per community (rank ≤ number
of member neurons × 2). Greedy selection with lazy evaluation, per layer.

**Expected advantage.** At tight budgets (10–20%) on aggregation and multi-hop tasks, where top-k
keeps many copies of one salient fact.

**Compute.** $O(N\cdot|\mathscr C_{\text{active}}|\cdot \text{rank})$ per layer; must be benchmarked.
Risk of non-trivial overhead at long contexts.

**Closest work.** R-KV ($\lambda I-(1-\lambda)R$ with key cosine redundancy); KeyDiff; GraphKV;
"Beyond Mean Attention" (MMR on keys); MixKV; CapKV (leverage scores); in vision, SCTS (greedy
maximum SAE-concept coverage, ACL 2026).

**Novelty risk.** High in form (MMR/coverage selection is well trodden; SCTS is the same template
in another modality). The new element is only the space in which redundancy is measured.

**Failure modes.** Key-space and function-space redundancy coincide (then R-KV suffices); greedy
overhead outweighs gains; coverage over mostly-local communities wastes budget.

**Experiments.** (i) Rate of disagreement: pairs with high key cosine but low functional similarity
and the reverse; knock out one of each pair and measure $D_T$ — which notion predicts the damage?
(ii) Top-k vs. (2.1) at fixed budget on RULER aggregation and LongBench multi-doc tasks.

---

## H3 — Writer-side community signatures

**Core question.** Does the pattern of communities whose neurons fire *at* a context token predict
how much later positions will need that token's entries?

**Motivation.** This is the most direct reading of "neuron-community-aware eviction" and the
cheapest signal: it exists the moment the token is processed.

**Method.** $\sigma_C(i)=\frac1{|C|}\sum_{n\in C}\mathbb 1[\,|a_n(i)|>\theta_n]$ (per-neuron tail
threshold), signature $\sigma(i)\in[0,1]^{|\mathscr C|}$. (a) Regress oracle damage on $\sigma(i)$;
(b) coverage selection over $\sigma$.

**Signals.** MLP activations at context positions (one hook per layer on `down_proj` input).

**Implementation.** Small; reuses the repo's hook pattern.

**Expected advantage.** None claimed in advance.

**Compute.** Negligible.

**Closest work.** SCTS (SAE-concept coverage for visual tokens); S3-Attention (context tokens as
SAE feature IDs for retrieval); NeuFS (FFN-neuron-set signatures for demonstration selection).

**Novelty risk.** Medium (template exists in vision; basis differs).

**Failure modes.** The source paper's Appendix B found activation-only scores no better than a
shuffled control for identifying important neurons at the same position. A community firing at $i$
explains the prediction at $i$, which is a different event from $i$ being read later. Most
communities are local functions (grammar, formatting, token suppression).

**Experiments — one decisive test.** Predict oracle position-level damage from (1) $\sigma(i)$,
(2) attention × value norm, (3) both. If $\sigma$ adds < 0.02 AUROC over (2), stop.

**Verdict.** Test in Phase 0; expect rejection. Reported either way.

---

## H4 — One functional currency for global budgets

**Core question.** If damage is measured as change in the same downstream neurons for every layer
and head, are scores comparable across the whole cache, so that one global top-k replaces
hand-designed layer/head budgets?

**Motivation.** Per-layer budgets are hand-shaped (PyramidKV), heuristic (CAKE, Ada-KV), profiled
(HeadKV, LU-KV) or learned (Make Each Token Count). H1's score is already in common units:
activation change of a fixed neuron set.

**Method.** Compute $s_{\text{write}}(e)$ for all entries; keep the global top $bNLG$ subject to a
per-layer floor. Compare the induced layer/head profile with PyramidKV, Ada-KV and HeadKV profiles.

**Cross-layer dependency.** Because $Q^{\ell h}_{\mathcal N}$ sums over neurons in layers
$\ell'\ge\ell$, an early-layer entry is credited for every later function it feeds directly. Paths
through intermediate attention are not captured; their size is measured in H5.

**Signals / implementation / compute.** As H1; adds a global sort.

**Expected advantage.** Removes a tuned component; gives an interpretable budget profile ("these
heads get budget because they feed retrieval communities").

**Closest work.** LaProx (model-wide comparable output-aware scores, NeurIPS 2026); Make Each Token
Count and the gating paper (learned global competition); Ada-KV; HeadKV; LU-KV; DuoAttention.

**Novelty risk.** High as a standalone claim. Present as a consequence of H1, not a contribution.

**Failure modes.** Scale mismatch between layers despite common units (norm growth with depth);
global top-k starves early layers.

**Experiments.** Global vs. per-layer-uniform vs. published allocation rules at fixed total memory.

---

## H5 — Causal knockout oracle and community-mediated decomposition

**Core question.** (a) Which existing eviction scores track causal damage, and where do they fail?
(b) When eviction hurts, which functional units lose their inputs?

**Motivation.** Scores are validated almost only by end-task metrics. Recent papers argue attention
mass is descriptive rather than causal (arXiv:2607.20524) and that uniform random eviction can
match strong baselines on reasoning (arXiv:2609.03430). The one leave-one-out oracle found
(AvoKV-E) covers at most a few thousand entries on math traces and is diagnostic only. A dense
oracle is the missing instrument — and it is also the ground truth every other hypothesis needs.

**Method.**
1. *Oracle.* Cache the full-context K/V; replay target tokens under a mask (Goodfire's
   `CachedTail`, extended to per-layer/per-group masks and multi-token targets). Record $D_T(M)$
   for (i) single entries, sampled stratified by each baseline's score quantile, (ii) whole
   positions, (iii) each method's keep-set at each budget.
2. *First-order estimate for all entries at once.* Attach a scalar gate $\beta_e\in[0,1]$ to each
   entry's attention probability and take $\partial\,\mathrm{NLL}/\partial\beta_e$ at $\beta=1$: one
   backward pass over the target tokens gives a dense map, validated against (i).
3. *Set-level tests, after Goodfire.* For a keep-set $S$: **sufficiency** $D_T(S)\le0.2$;
   **necessity** $D_T(\bar S)\ge0.7$ (evicting $S$ alone hurts); **context necessity**
   $D_T(\varnothing)\ge0.7$ (the step needs context at all — otherwise it is excluded, so that steps
   answerable from recency do not inflate scores).
4. *Decomposition.* For an eviction with damage, compute for each community $C$ the activation
   change of its neurons at $t$ and the share of logit change mediated by $C$ (ablate-to-clean
   patching of $C$'s activations).

**Signals.** Logits; cache masks; MLP activations at target positions; gradients offline only.

**Implementation.** Largest engineering item: mask-aware replay on Hugging Face caches, verified
against naive re-computation.

**Expected advantage.** A reusable benchmark ("causal fidelity of eviction scores") and mechanistic
findings independent of whether our score wins.

**Compute (estimates, to be measured in a pilot).** One 8k-token context: prefill once; each mask
variant replays ≈16 target tokens. At ≈100 variants/s on one 80 GB GPU, 1 M single-entry knockouts
≈ 3 GPU-hours; a 5 M-entry oracle ≈ 15–30 GPU-hours. Storage: dense first-order maps at fp16 ≈
4 MB per context (8k × 32 × 8); 2,000 contexts ≈ 8 GB.

**Closest work.** AvoKV-E (leave-one-out replay oracle, small, diagnostic); AT2 and ContextCite
(ablation-supervised source attribution); "What Survives Eviction?" (TMLR) and "The risk of KV
cache compression" (NeurIPS 2026) — to be read; Goodfire's protocol itself (for neurons).

**Novelty risk.** Medium. The oracle idea exists in small form; scale, set-level protocol and the
functional decomposition are the additions. Depends on what the two analysis papers above did.

**Failure modes.** Single-entry damage is ≈0 almost everywhere (redundancy), making rank
correlations noisy — mitigated by set-level and position-level tests. Next-token KL on a few target
tokens may not reflect long-generation quality — mitigated by multi-token targets and by checking
that oracle-optimal keep-sets do score well end-to-end.

**Experiments.** Rank correlation and precision@k of ≥12 published scores against the oracle, by
layer, head, task type and budget; decomposition tables by community class.

---

## H6 — Context-reading communities and a head → community map

**Core question.** Which neuron communities depend on distant context, through which heads?

**Motivation.** The source work stops at the final position and says so. Of 1,941 released
communities only 34 are labelled retrieval/computation; the rest look local. If long-range
dependence concentrates in a small subset, that subset defines what a cache must preserve, and the
heads feeding it are the "retrieval heads" of earlier work — now with a functional explanation.

**Method.** For community $C$ active at $t$ (passes necessity), decompose its members'
pre-activations exactly into: same-position MLP outputs, embeddings, and attention-head outputs,
the last split by source position via (0.1)'s summand. Define the **context-dependence** of $C$ as
the share of input attribution arriving from positions more than $\Delta$ tokens back, and the
**head → community weight** $B_{(\ell h),C}$ as the mean absolute attribution through head
$(\ell,h)$. Validate causally: mask distant context and check that the community's activation and
its necessity collapse. Optionally cluster the bipartite head–community graph with the same
null-model + CPM-Leiden recipe.

**Signals.** Attention weights and values at target positions (available in replay), MLP weights.

**Implementation.** Builds on H5's replay harness; attribution is linear algebra on cached tensors.

**Expected advantage.** (i) Class weights $\pi_C$ for H1/H2 grounded in measurement instead of
labels. (ii) A mechanistic account of head-level budgets. (iii) An extension of Neuron Communities
across positions — a contribution to interpretability in its own right.

**Compute.** One replay per (context, target) with attention outputs retained for the target
positions only: memory $O(H\cdot N)$ per layer per target, not $O(N^2)$.

**Closest work.** Retrieval heads (Wu et al., ICLR 2025 oral); QRHead; DuoAttention; HeadKV;
CompressKV ("semantic retrieval heads"); Goodfire's Atlas input attribution (same position only);
Geva et al., *Dissecting Recall*.

**Novelty risk.** Low-medium for the neuron-community side (source paper is three days old);
medium for the head-importance side.

**Failure modes.** Context dependence is diffuse across communities; important context use is
carried by neurons outside the released dictionary (it covers ≈10% of prompts); labels are noisy.

**Experiments.** Distribution of context-dependence by class and depth; overlap between top heads
by $B$ and published retrieval-head lists; causal check by distant-context masking.

---

## H7 — Demand-conditioned eviction during decoding

**Core question.** Does the set of currently active communities predict which entries will be
needed in the next steps, enabling a state-dependent score?

**Motivation.** Static metrics average over functions. During long generation (reasoning traces,
the setting of R-KV, AvoKV-E, Random Attention) the model alternates between reading context and
producing local continuations. Communities are discrete and reusable, so their activity could act
as a cheap state variable that a static Fisher-type metric cannot provide.

**Method.** Demand $d_C(t)=\mathrm{EMA}_\tau\big[\text{act}_C(t)\big]$ with
$\text{act}_C(t)$ a forward-only detector (members' activations above their tail thresholds).
Score $s_t(e)=\sum_C d_C(t)\,\hat\alpha^2\lVert v-\mu\rVert^2_{Q_C}$. Evict periodically during
decoding with the current $d(t)$.

**Signals.** MLP activations at the current position (already computed in the forward pass).

**Prerequisites — two cheap tests.** (1) *Detectability:* does forward member activity predict
certified community activity (necessity test) — AUROC ≥ 0.8? The source paper lists this as
unexplored. (2) *Persistence:* autocorrelation of $d_C$ over 16–256 steps well above shuffled.

**Expected advantage.** Largest on long generations at tight budgets.

**Compute.** Detector is a gather + threshold over ≈10⁴ neurons per step; negligible.

**Closest work.** Decode-time eviction: R-KV, AvoKV-E, SCOPE, LazyLLM, Random Attention; dynamic
budgets: CAKE, DynamicKV. None uses a functional state variable (per current search).

**Novelty risk.** Low. **Scientific risk: high.**

**Failure modes.** Either prerequisite fails; active communities are local functions that say
nothing about context needs; added complexity for small gain.

**Verdict.** Run the two prerequisite tests in Phase 0. Build only if both pass and H1 holds.

---

## H8 — Oracle-distilled learned predictor

**Core question.** How well can a small learned model predict oracle damage from write-time
features, and do interpretable features (functional payload per community) match raw hidden states?

**Motivation.** Establishes the ceiling for any write-time score and tests whether the
interpretable features are sufficient statistics.

**Method.** Per-layer MLP on (a) hidden state (as KVzap), (b) $\{\lVert v-\mu\rVert_{Q_C}\}_C$,
(c) both; target = log oracle damage; or end-to-end KL distillation as in the gating papers.

**Closest work.** KVzap (surrogate of KVzip+), KVgrad (surrogate of gradient scores), the gating
paper (arXiv:2611.07605, argues against label regression), TRIM-KV, Make Each Token Count,
ForesightKV, Locret, LookaheadKV.

**Novelty risk.** Very high — this space is densely occupied.

**Verdict.** Not a contribution. Use (a) as the ceiling control and (b) vs (a) as evidence about
how much of the learnable signal the interpretable features carry.

---

## H9 — Attention-chunk communities (existing SubKV)

**Core question.** Does keeping or dropping whole attention-graph communities beat token-level
selection once evaluated with real eviction and generation?

**Status.** Implemented; never validated (see `REPOSITORY_AUDIT.md`).

**Closest work.** CommunityKV (Leiden on a token attention graph, 30 Sep 2026); PRKV (PageRank on
attention graphs, 16 Nov 2026); ChunkKV (chunk-atomic eviction, NeurIPS 2025); EpiCache; ClusterKV;
SentenceKV; PagedEviction.

**Novelty risk.** Very high. Each ingredient is published. Reported adverse evidence: a
program-evolution study attributing nearly all gain to the scorer rather than chunk structure
(arXiv:2608.14555, figure being verified), and phase sensitivity of fixed chunking
(arXiv:2609.36322).

**Method needs.** $O(HN^2)$ attention memory, which is the opposite of the goal.

**Verdict.** Do not lead with it. Re-evaluate once in the new harness as an internal baseline
("structure from attention" vs. "structure from neuron function"), and report honestly.

---

## Coverage of the brief's directions

| Brief | Where | Outcome |
|---|---|---|
| A. Community-aware eviction | H3 (writer side), H1/H2 (reader side) | Writer side: test, likely reject. Reader side: pursue. |
| B. Functional redundancy | H2 | Pursue as selection layer. |
| C. Interpretability-guided importance | H1 | Primary. |
| D. Cross-layer functional dependency | H4, H6 | Pursue as analysis and ablation. |
| E. Causal attribution | H5, H8 | Oracle and decomposition: pursue. Learned predictor: control only. |
| F. Adaptive allocation | H4 | Consequence of H1, not a claim. |
| G. Hybrid SOTA | H1 delivered inside SnapKV / Ada-KV / KVzip / Expected Attention | Primary delivery route. |
| (new) | H7 | Conditional on two prerequisite tests. |
| (existing) | H9 | Baseline. |

## What would falsify the programme

- Phase 0 shows the direct MLP path explains a negligible share of knockout damage → H1/H2/H4 lose
  their basis; the project becomes the H5/H6 analysis paper.
- R4 (communities) does not beat R2 (random) and R3 (unclustered) on oracle agreement → the word
  "community" cannot appear in the method's claim; fall back to "causally selected neuron readers"
  or to the Fisher metric with communities used only for explanation.
- R6/R7 beat every neuron-based rung by a wide margin → the method contribution is the gradient
  metric; communities serve interpretation only.
- No rung beats R0 end-to-end at any budget → no method claim; analysis paper only.
