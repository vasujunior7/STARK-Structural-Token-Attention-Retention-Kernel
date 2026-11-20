# Research Hypotheses

Date: 2026-11-20 (revised after three novelty searches; see `NOVELTY_AUDIT.md`).

Ten hypotheses. **None has been tested by us; every statement of expected benefit is a
hypothesis.** "Closest work" and "novelty risk" reflect the searches recorded in `NOTES.md`.

Verdicts: **Pursue** · **Test cheaply first** (one experiment decides) · **Control / baseline** ·
**Do not lead with**.

| # | Hypothesis | Brief | Verdict |
|---|---|---|---|
| H1 | Functional read paths: which neuron communities read the cache, through which heads, and which of them eviction breaks | D, E | **Pursue — lead contribution** (analysis) |
| H2 | Causal knockout oracle with set-level tests | E | **Pursue — instrument** for everything else |
| H3 | Function-conditioned demand: estimate future attention per context-reading function, not as one average | C, G | **Pursue, gated** — method fork A (question hidden / unseen queries) |
| H4 | Neuron-mediated path term added to output-aware scoring | C, G | **Pursue, gated** — method fork B (question visible) |
| H5 | Functional redundancy and coverage | B | Test cheaply first |
| H6 | Writer-side community signatures of tokens | A | Test cheaply first; low prior |
| H7 | One functional currency for global layer/head budgets | F | Consequence of H3/H4; ablation only |
| H8 | Demand state during decoding | new | Test cheaply first; strong headwinds |
| H9 | Oracle-distilled learned predictor | E | Control (ceiling) |
| H10 | Attention-chunk communities (existing SubKV) | existing | Baseline; do not lead with |

---

## 0. Notation

- Llama-3.1-8B (base and Instruct): $L{=}32$ layers, width $d{=}4096$, MLP width $m{=}14336$,
  32 query heads, **8 key/value groups**, head dim $d_h{=}128$. Qwen3-8B: $L{=}36$, $d{=}4096$,
  $m{=}12288$, 32 query heads, 8 groups. Qwen2.5-7B-Instruct: $L{=}28$, $d{=}3584$, $m{=}18944$,
  28 query heads, **4 groups**. (Read from the Hugging Face `config.json` files; Llama via a public
  mirror of the gated repo.)
- A cache entry is $e=(i,\ell,g)$: position, layer, key/value group. Group $g$ serves query heads
  $h\in\mathcal H(g)$ (4 per group in Llama-3.1-8B, 7 in Qwen2.5-7B).
- Normalised residual $\tilde x=\gamma\odot x/r$, $r=\mathrm{rms}(x)$. With RoPE rotation $R$:
  $q^{\ell h}_t=R_tW_Q^{\ell h}\tilde x_t$, $k^{\ell g}_i=R_iW_K^{\ell g}\tilde x_i$,
  $v^{\ell g}_i=W_V^{\ell g}\tilde x_i$; attention $\alpha^{\ell h}_{ti}=\mathrm{softmax}_i(q_t\!\cdot\!k_i/\sqrt{d_h})$;
  head mean $\bar v^{\ell h}_t=\sum_j\alpha_{tj}v_j$; layer output $o^\ell_t=\sum_hW_O^{\ell h}\bar v^{\ell h}_t$.
- **Exact effect of evicting one entry** (attention renormalises over what remains):
  $$\Delta o^\ell_t(e)=\sum_{h\in\mathcal H(g)}\frac{\alpha^{\ell h}_{ti}}{1-\alpha^{\ell h}_{ti}}\,W_O^{\ell h}\big(\bar v^{\ell h}_t-v^{\ell g}_i\big).\tag{0.1}$$
- MLP neuron $n=(\ell',j)$: read vectors $w^g_n,w^u_n$ (rows of `gate_proj`, `up_proj`), write
  vector $w^{out}_n$ (column of `down_proj`); $a_n=\mathrm{SiLU}(z^g_n)\,z^u_n$ with
  $z^{g/u}_n=w^{g/u}_n\!\cdot\!\tilde x$. Local sensitivities $\kappa^g_n=\mathrm{SiLU}'(z^g_n)z^u_n$,
  $\kappa^u_n=\mathrm{SiLU}(z^g_n)$.
- Community dictionary $\mathscr C$ (sets of neurons); hubs $\mathcal N_{hub}$.
- Keep-mask $M$; budget stated as fraction **removed** $R$ (kept = $1-R$).
- **Causal damage** on target positions $T$, with context K/V computed under the full context and
  then masked (the standard post-prefill setting):
  $$D_T(M)=\frac1{|T|}\sum_{t\in T}\mathrm{KL}\big(p(\cdot\mid x_{<t};\text{full})\,\|\,p(\cdot\mid x_{<t};M)\big).\tag{0.2}$$

---

## H1 — Functional read paths (lead contribution)

**Core question.** Which functional units of the model consume cached context, through which
attention heads, and which of them lose their inputs under each eviction method?

**Motivation.** Eviction research scores entries; it does not ask what the entries are *for*. The
published record shows method-specific failure signatures with no explanation: reconstruction
scorers lose aggregation, cheap attention estimators lose needle retrieval (`KV_CACHE_SOTA.md`
§3), binding is reported to degrade before item access, some instructions get ignored. Goodfire's
neuron communities give causally validated functional units, but only at the predicting position;
its authors name the cross-position case as missing.

**Method.** Two exact linear decompositions connect a community to the cache (exact given the
attention pattern and normalisation scales of the full-cache run):

*Value side — what a community's neurons consume.* For $\ell'(n)\ge\ell$,
$$c_{e\to n}(t)=\sum_{h\in\mathcal H(g)}\alpha^{\ell h}_{ti}\,\big(\kappa^g_n\tilde w^{g}_n+\kappa^u_n\tilde w^{u}_n\big)^{\!\top}W_O^{\ell h}v^{\ell g}_i\tag{1.1}$$
is the first-order contribution of entry $e$ to neuron $n$'s activation at $t$
($\tilde w=\gamma^{\ell'}\!\odot w/r_t$).

*Query side — what a community's neurons ask for.* For $\ell'(n)<\ell$,
$$b_{n\to(\ell h,i)}(t)=a_n(t)\,\big(R_tW_Q^{\ell h}(\gamma^{\ell}\!\odot w^{out}_n)/r_t\big)^{\!\top}k^{\ell g(h)}_i/\sqrt{d_h}\tag{1.2}$$
is neuron $n$'s exact contribution to the attention logit on key $i$.

From these:
- **Context dependence** of community $C$ at $t$: the share of its members' input attribution that
  arrives through (1.1) from positions more than $\Delta$ tokens back.
- **Head → community map** $B_{(\ell h),C}$: mean absolute attribution through each head.
- **Function-level damage** of a keep-mask $M$: restore $C$'s activations to their full-cache
  values while running under $M$ and measure the recovered share
  $\mathrm{Rec}_C(M;t)=\big[\mathrm{KL}(M)-\mathrm{KL}(M,\ C\text{ restored})\big]/\mathrm{KL}(M)$.
- **Causal validation**, after Goodfire: a community is *context-reading* if masking distant
  context makes it fail its own necessity test and collapses its activation.

Where the released dictionary is too sparse (it covers ≈10% of prompts, on the base model), run
Goodfire's discovery pipeline on **context-necessary** predictions only — positions where removing
distant context changes the next-token distribution by KL ≥ 0.7 — on the Instruct model.

**Mathematical formulation.** (1.1), (1.2), $\mathrm{Rec}_C$ above; community tests as in
`GOODFIRE_ANALYSIS.md` §2.1.

**Required signals.** Attention weights and values at target positions; MLP activations and
weights; logits. Gradients offline only (for discovery and first-order checks).

**Implementation.** Mask-aware cached-prefix replay (from H2); linear-algebra attribution on cached
tensors; Goodfire's open-source pipeline for discovery, with our prompt filter.

**Expected advantage.** A functional explanation of why each method family fails where it does; a
measured list of context-reading functions and their heads; the weights that H3 and H4 need.
Publishable whether or not a method wins.

**Compute (estimates).** Attribution: one replay per (context, target) keeping only the target
positions' attention rows — memory $O(H\!\cdot\!N)$ per layer, not $O(N^2)$. Discovery on
context-necessary prompts on the available V100 32 GB cards: a *targeted* variant (200k–500k
prompts; causal tests only on communities flagged as context-reading), ≈50–200 V100-hours per
model. A full replication of the source pipeline is out of reach on this hardware; the causal-test
stage dominates and was not costed by the source paper (`EXPERIMENTAL_PLAN.md` §9.4). Whether the
attribution backward pass fits in 32 GB in fp16 is checked in the smoke test.

**Closest work.**
- *The attribution technique is established.* Arora et al., *Language Model Circuits Are Sparse in
  the Neuron Basis* (arXiv:2601.22594, verified): neuron circuits on Llama-3.1-8B-Instruct in which
  "the same unit at different token positions" are distinct nodes and the attention pattern is
  treated "as a constant elementwise multiplier … on the value activations" — i.e. cross-position
  neuron-to-neuron attribution through frozen attention. Anthropic's attribution graphs do the
  same for transcoder features, and *Tracing Attention Computation Through Feature Interactions*
  adds QK attribution. Neither mentions caches.
- *The units and the question are not.* Goodfire Neuron Communities are final-position only.
  Retrieval heads (Wu et al.), DuoAttention, HeadKV study head roles without functional units.
  "Binding Breaks First", "Pitfalls", KVDiagnosis, "How Active Readout Paths Shape KV-Cache
  Sensitivity" analyse eviction failures without functional decomposition (last three: abstracts
  only).

**Novelty risk.** Medium. What is new is the *application*: treating cache entries as the source
nodes, communities as the functional units, and eviction damage as the quantity decomposed. The
path-attribution machinery itself is prior work and must be credited as such. Within KV-cache
work nothing similar was found; the interpretability literature was searched only narrowly, so a
community-across-positions result there cannot be excluded. The source paper is days old and
others may be doing the same.

**Failure modes.** Context reading is carried by neurons outside any discoverable community;
attribution is diffuse (no concentration by function); direct-path attribution misses most of the
effect; base-model communities do not transfer to the Instruct model.

**Experiments.** Distribution of context dependence by class and depth; head → community map
versus published retrieval-head lists; $\mathrm{Rec}_C$ tables for ≥10 eviction methods at 75% and
87.5% removed, by RULER sub-task; causal checks by distant-context masking.

---

## H2 — Causal knockout oracle with set-level tests (instrument)

**Core question.** Which eviction scores track true causal damage, at what granularity, and where
do they diverge?

**Motivation.** Scores are validated by end-task metrics. Small knockout oracles exist (AvoKV-E:
892 and 5,440 token-level candidates, one model; Behavior-Preserving: mask-level KL for
validation), but none at per-(layer, group, position) granularity across many published scores.
Every other hypothesis needs this ground truth.

**Method.** Cache full-context K/V; replay target tokens under a mask (Goodfire's `CachedTail`,
extended to per-layer/per-group masks and multi-token targets). Measure (0.2) for: single entries
(sampled, stratified by each baseline's score quantile); whole positions; each method's keep-set.
A dense first-order map for all entries from one backward pass: gate $\beta_e\in[0,1]$ on each
entry's attention probability, take $\partial\,\mathrm{NLL}/\partial\beta_e$ at $\beta{=}1$,
validated against the sampled exact knockouts.

Set-level tests adapted from Goodfire: **sufficiency** $D_T(S)\le0.2$; **necessity**
$D_T(\bar S)\ge0.7$; **context necessity** $D_T(\varnothing)\ge0.7$ — steps that do not need the
context are excluded, so answers recoverable from recency do not inflate scores.

**Required signals.** Logits, cache masks; gradients offline.

**Implementation.** Mask-aware replay on Hugging Face caches, tested against naive recomputation.
Largest single engineering item.

**Expected advantage.** A reusable causal-fidelity benchmark; the labels for H3–H9.

**Compute (estimates).** One 8k-token context: prefill once, then each variant replays ≈16 target
tokens. At ≈25–50 variants/s on one V100 32 GB in fp16 (to be measured), 1M single-entry
knockouts ≈ 6–12 V100-hours; contexts are capped at 8k for the oracle. Dense
first-order maps at fp16 ≈ 4 MB per context (8k × 32 × 8); 2,000 contexts ≈ 8 GB.

**Closest work.** AvoKV-E; Behavior-Preserving KV (validation appendix); SWIFT (ICLR 2027
submission, abstract only: 1,792 interventions); AT2 / ContextCite (source-level ablation
attribution); ForesightKV "Golden Eviction".

**Novelty risk.** Medium-high as an idea; the additions are scale, granularity, the set-level
protocol and public release. Position as an instrument.

**Failure modes.** Single-entry damage ≈ 0 almost everywhere (redundancy) → use position- and
set-level tests; next-token KL on a few tokens may not reflect long-generation quality → validate
that oracle-optimal keep-sets also score well end-to-end.

**Experiments.** Rank correlation and precision@k of ≥12 published scores against the oracle, by
layer, group, task type and budget. The **routing ceiling**: how much damage is explained by
*realised* future attention (× value norm) versus each method's *predicted* attention.

---

## H3 — Function-conditioned demand (method fork A)

**Core question.** When the future query is unseen, does estimating expected attention separately
for each context-reading function predict which keys will be needed better than one average over
all positions?

**Motivation.** Theory locates the hard limit in not knowing future queries (arXiv:2607.01520).
Expected Attention fits one Gaussian per head to the prompt's own queries; most positions perform
local computation, so the average may be dominated by queries that never read distant context.
KVzip instead simulates one particular function — verbatim reconstruction — everywhere, and loses
aggregation first. BeaconKV makes the dilution argument for reasoning traces and fixes it with
query clusters at decode time. No method defines the components by what the model is computing.

*A confound in the motivating evidence.* On the leaderboard, Expected Attention collapses on two
needle sub-tasks at 75% removed (`niah_single_3` 11.4, `niah_multikey_3` 28.2) while other needle
tasks hold. But SnapKV **with the question visible** collapses on the same two (5.2 and 27.8),
and KVzip does not (99.8, 100.0). So "one Gaussian is diluted by local queries" is not the only
reading, and cannot be the whole story: prompt-end queries, even from the real question, do not
predict these reads either. The reading that fits all three rows is that the reads happen at
*decode steps* — while the answer is being written — and reconstruction is the only estimator
that exercises them. Fork A must therefore model decode-step queries of context-reading
functions, not prompt-end queries, and Phase 0 must separate the two (gate G4).

**Method.** For each context-reading function $f$ from H1 and each head, estimate offline the
mean and covariance $(\mu^{\ell h}_f,\Sigma^{\ell h}_f)$ of pre-RoPE queries at positions where
$f$ is active — collected at *generation* positions of context-dependent continuations, not at
prompt-end positions — and a prior $\pi_f$. With $\bar R$ the RoPE matrix averaged over the next $T$
positions (as in Expected Attention):
$$\hat z^{f}_i=\exp\!\Big(\frac{(\bar R\mu_f)^{\!\top}k_i}{\sqrt{d_h}}+\frac{k_i^{\top}\bar R\Sigma_f\bar R^{\top}k_i}{2d_h}\Big),\qquad \hat\alpha^{f}_i=\frac{\hat z^f_i}{\sum_j\hat z^f_j}\tag{3.1}$$
$$s(e)=\max\Big(s_{\text{host}}(e),\ \lambda\max_{f}\ \pi_f\,B_{(\ell h),f}\ \hat\alpha^{f,\ell h}_i\ \rho_f(v_i)\Big)\tag{3.2}$$
where $s_{\text{host}}$ is an existing score (Expected Attention, EchoPress or KVzip), $B$ the
head → function weight, and $\rho_f$ a payload ($\lVert W_Ov\rVert$ by default; the functional
payload of H4 as an ablation). Document adaptation:
$\mu_{f\mid doc}=\mu_{doc}+(\mu_f-\mu_0)$ with $\mu_0$ the offline marginal mean.

**Required signals.** Keys and values (already cached); offline statistics per function and head
(with the top 8 heads per function and full covariance: ≈ 0.5 MB per function at fp32).

**Implementation.** A KVPress `ScorerPress`, following `ExpectedAttentionStatsPress`, which already
loads precomputed query statistics.

**Expected advantage.** Restore the retrieval/binding/aggregation reads that the host under-protects
at 75–90% removed, at single-pass cost, with each kept entry attributable to a named function.

**Compute.** Offline statistics: one pass over a calibration corpus with community detection.
Online: $|F|$ quadratic forms per key per selected head — a small multiple of Expected Attention's
cost.

**Closest work.** Expected Attention (one Gaussian); GVote (one diagonal Gaussian, sampled);
BeaconKV (query clusters, decode-time); AgentKV (phase mixture from a chat-template parser);
LORE-KV (Monte-Carlo rollouts); KVzip / EchoPress (reconstruction as implicit demand); Q-Filters
(one principal query direction); HeadKV / DuoAttention (head roles).

**Novelty risk.** Medium-high for "mixture of future queries" (done at decode time, empirically);
low for conditioning on interpretable functional units (not found). The closed form is trivial; the
contribution must come from the conditioning variable and from evidence that it beats cheap
proxies.

**Failure modes.**
1. Retrieval queries are content-specific, so function-level statistics pick heads but do not
   discriminate keys within a head → collapses to head-role methods.
2. A cheap proxy does as well: Gaussian fitted only to positions with high distant-attention mass;
   unsupervised query clusters; offline-calibrated single Gaussian.
3. Realised future attention already leaves little to gain (routing ceiling is low).
4. EchoPress already closes the gap, leaving only the failure-specific slices.

**Experiments (Phase 0, decisive).** (a) Routing ceiling from H2, computed separately for
realised *prompt-end* attention and realised *decode-step* attention. (b) Does (3.1) predict
realised decode-step attention better than Expected Attention, per head? (c) Controls: the three
proxies in failure mode 2, size-matched. (d) Key discrimination within head versus head selection
only. Then end-task: RULER sub-tasks and LongBench at 75 / 87.5 / 90% removed with the question
hidden, against KVzip, EchoPress and Expected Attention.

---

## H4 — Neuron-mediated path term (method fork B)

**Core question.** Does adding the path through downstream MLP neurons to an output-aware score
improve agreement with causal damage, especially for early and middle layers?

**Motivation.** The strongest question-visible score (Behavior-Preserving KV) propagates the
removed term along the direct residual path to the unembedding and states that it "treats the
responses of later attention, MLP, and normalization layers as approximation error". Its singleton
score alone is ≈9 RULER points above the isotropic version of the same term, so the metric
matters. For early layers the direct path to the output is weak; their effect is mediated.

**Method.** *Query-time form.* With $J_t$ the final-norm Jacobian and $W$ the unembedding,
Behavior-Preserving uses $\Delta z\approx WJ_t\sum_\ell\Delta u_\ell$. Add a single hop through a
sparse neuron set $\mathcal N_t$ (community neurons active at $t$, or top-attributed neurons):
$$\widehat{\Delta x}^L_t=\sum_{\ell}\Big[\Delta u_\ell+\!\!\sum_{n\in\mathcal N_t,\ \ell'(n)\ge\ell}\!\!w^{out}_n\big(\kappa^g_n\tilde w^{g}_n+\kappa^u_n\tilde w^{u}_n\big)^{\!\top}\Delta u_\ell\Big].\tag{4.1}$$
*Write-time form.* A precomputed positive semi-definite matrix per query head,
$$Q^{\ell h}_{\mathcal N}=W_O^{\ell h\top}\Big[\sum_{n\in\mathcal N,\ \ell'(n)\ge\ell}\pi_n\big(c^g_n\tilde w^g_n\tilde w^{g\top}_n+c^u_n\tilde w^u_n\tilde w^{u\top}_n\big)\Big]W_O^{\ell h},\tag{4.2}$$
with $c^{g}_n=\mathbb E[(\kappa^g_n)^2]$, $c^u_n=\mathbb E[(\kappa^u_n)^2]$ from a calibration corpus,
giving the payload $\lVert v_i-\mu\rVert^2_{Q}$ for use inside (3.2) or any attention-based host.

**Reader ladder** (the experiment is the comparison between rungs):

| Rung | Readers | Tests |
|---|---|---|
| R0 | none: $\lVert W_Ov\rVert$, $\lVert\bar v-v\rVert$ | isotropic baselines (CAOTE, DropKV, Expected Attention's payload) |
| R1 | unembedding rows, direct path | Behavior-Preserving KV — the published bar |
| R2 | R1 + all MLP neurons (full local Jacobian) | does the MLP path add anything? |
| R3 | R1 + size-matched random neurons | is neuron selection doing work? |
| R4 | R1 + attribution-selected neurons, not clustered | is causal selection the ingredient? |
| R5 | R1 + community neurons | does community structure add to R4? |
| R6 | empirical Fisher on the residual stream | gradient-based reference |
| R7 | metric fitted per head to the oracle | ceiling for static quadratic forms |

**Required signals.** Weights; values; attention rows at scoring positions (query-time form);
neuron activations at $t$ for $\kappa$. No backward pass at inference.

**Implementation.** Re-implement Behavior-Preserving KV (no official code found) as a KVPress
press; (4.1) as an extension; (4.2) as a `ScorerPress` payload. $Q$ storage for Llama-3.1-8B:
32 × 32 matrices of 128 × 128 ≈ 2 MB at fp32.

**Expected advantage.** Better causal fidelity for early/middle layers; possibly equal quality at
lower cost than mask refinement. Per-community terms make each decision attributable.

**Compute.** (4.1): $|\mathcal N_t|$ dot products per candidate on top of Behavior-Preserving
(itself ≈7× SnapKV's scoring time). (4.2): one 128-dim quadratic form per entry per query head —
of order 0.1% of a forward pass (estimate).

**Closest work.** Behavior-Preserving KV (unembedding readers, direct path); KVgrad (gradient
norm, scalar); SWIFT (second-order, abstract only); CALFA-KV (diagonal Fisher, for quantisation);
CAOTE appendix (writes the MLP path, does not use it); OBCache, LaProx, ReST-KV, DropKV
(isotropic).

**Novelty risk.** High for "downstream-aware payload" in general (done). Medium for the
MLP-neuron reader term (not found). Honest positioning: an extension of Behavior-Preserving KV
along the path it omits, with an interpretable basis.

**Failure modes.** The MLP hop explains little beyond the direct path; R5 does not beat R3/R4;
R6/R7 dominate (then the method is the gradient metric and communities only interpret it); the
static form loses what the query-time form gains; adverse reports that the payload metric barely
changes retention sets (LORE-KV ablation; arXiv:2609.03515).

**Experiments.** Oracle agreement by rung and by layer band; share of single-entry damage
explained by direct path, + MLP hop; end-task at 75 / 90% removed with the question visible against
Behavior-Preserving, DropKV, CAOTE, Ada-KV.

---

## H5 — Functional redundancy and coverage

**Core question.** Are entries that differ in key space redundant in what they feed downstream,
and does selecting for functional coverage beat independent top-k?

**Motivation.** Redundancy is widely asserted and never measured (`KV_CACHE_SOTA.md` §5). Existing
redundancy terms use key cosine similarity. Equation (0.1) says an entry is redundant when the
remaining attended values produce the same output: the effect depends on $\bar v_t-v_i$.

**Method.** Signature $\phi_f(e)=\sum_h\hat\alpha^{\ell h}_i\,R^{\ell h}_f(v_i-\mu)$ with
$Q_f=R_f^\top R_f$ from (4.2). Greedy maximisation of the monotone submodular objective
$$F(S)=\sum_f\pi_f\,\psi\Big(\sum_{e\in S}\lVert\phi_f(e)\rVert\Big),\quad\psi\text{ concave increasing},\tag{5.1}$$
under the budget (greedy has the usual $1-1/e$ guarantee).

**Required signals / implementation.** As H4 plus a low-rank factor per function; lazy greedy per
layer.

**Expected advantage.** Tight budgets on aggregation and multi-document tasks.

**Compute.** $O(N\cdot|F|\cdot\text{rank})$ per layer; overhead must be measured.

**Closest work.** R-KV, KeyDiff, GraphKV, MixKV, "Beyond Mean Attention" (key-space); CapKV
(leverage scores); FidKV (per-query coverage, abstract only); SCTS (greedy SAE-concept coverage for
visual tokens, ACL 2026); mask refinement in Behavior-Preserving KV (≈+1.9 points over singleton).

**Novelty risk.** High in form; only the space in which redundancy is measured is new.

**Failure modes.** Key-space and function-space redundancy coincide; greedy overhead outweighs
gains; set effects are small (the +1.9 above suggests a modest ceiling).

**Experiments — measure first.** (i) Near-duplicate rate and functional coverage of top-k kept
sets for five methods (a measurement nobody has published). (ii) Pairs where the two notions
disagree: knock out one of each pair; which notion predicts damage? Only if (ii) favours function
space: (iii) top-k vs (5.1) at fixed budget.

---

## H6 — Writer-side community signatures

**Core question.** Does the pattern of communities whose neurons fire *at* a context token predict
how much later positions will need it?

**Motivation.** The most literal reading of "neuron-community-aware eviction", and the cheapest
signal.

**Method.** $\sigma_C(i)=\frac1{|C|}\sum_{n\in C}\mathbb 1[|a_n(i)|>\theta_n]$; regress oracle
position-level damage on $\sigma(i)$; coverage selection over $\sigma$.

**Required signals.** MLP activations at context positions. **Implementation:** small.
**Compute:** negligible. **Expected advantage:** none claimed.

**Closest work.** SCTS; S3-Attention (context tokens as SAE feature IDs); NeuFS.

**Novelty risk.** Medium (template published in vision).

**Failure modes.** A community firing at $i$ explains the prediction at $i$, not whether $i$ is
read later. The source paper found activation-only scores no better than a shuffled control for
finding important neurons at the same position — a neighbouring negative result, not a test of
this hypothesis.

**Experiment — one decisive test.** Predict oracle position-level damage from $\sigma(i)$, from
attention × value norm, and from both. If $\sigma$ adds < 0.02 AUROC, stop. Reported either way.

---

## H7 — One functional currency for global budgets

**Core question.** If damage is expressed as change in the same downstream units for every layer
and head, can one global top-k replace hand-designed layer/head budgets?

**Motivation.** Budgets are hand-shaped (PyramidKV), heuristic (CAKE, Ada-KV), profiled (HeadKV,
LU-KV) or learned. H3/H4 scores are in common units.

**Method.** Global top-k on $s(e)$ with a per-layer floor; compare the induced profile with
published allocation rules. Report under both a non-uniform budget and a physically enforced
uniform per-head budget.

**Required signals / implementation / compute.** As H3/H4 plus a global sort.

**Expected advantage.** Removes a tuned component; gives an interpretable budget profile.

**Closest work.** LaProx (model-wide comparable scores); LU-KV; Ada-KV; HeadKV; DuoAttention;
"Make Each Token Count"; DefensiveKV (joint across layers).

**Novelty risk.** High as a standalone claim. **Failure modes:** scale mismatch across depth;
starving early layers; gains vanish under physical uniform budgets (reported to cost 14–62 points,
arXiv:2608.25230).

**Experiments.** Allocation ablation at fixed total memory. Not a headline.

---

## H8 — Demand state during decoding

**Core question.** Do currently active functions predict which entries the next steps will need?

**Motivation.** Long generations alternate between reading context and local continuation.
Existing state variables are attention-sparsity regime (ThinKV), parsed phase (AgentKV), query
clusters (BeaconKV). A functional state would be more specific.

**Method.** Demand $d_f(t)=\mathrm{EMA}_\tau[\mathrm{act}_f(t)]$ from a forward-only detector;
$\pi_f\leftarrow d_f(t)$ in (3.2); evict periodically.

**Required signals.** MLP activations at the current position. **Compute:** negligible.

**Prerequisites.** (1) Forward detectability of certified community activity, AUROC ≥ 0.8 (listed
as unexplored by the source paper). (2) Persistence: autocorrelation of $d_f$ over 16–256 steps
well above a shuffled control.

**Expected advantage.** Long reasoning traces at tight budgets — if anything.

**Closest work.** ThinKV, AgentKV, BeaconKV, WakeKV, EpiKV, R-KV, AvoKV-E.

**Novelty risk.** Low for the state variable. **Scientific risk: high.** Reported headwinds: with
the prompt protected, uniform random eviction matches the strongest baseline on reasoning
(arXiv:2609.03430, abstract); adaptive triggers failed in arXiv:2609.03515.

**Failure modes.** Either prerequisite fails; the regime rewards no scorer.

**Verdict.** Run the two prerequisite tests in Phase 0 because they are nearly free. Build only if
both pass and fork A holds.

---

## H9 — Oracle-distilled learned predictor (control)

**Core question.** How well can a small model predict oracle damage from write-time features, and
do interpretable features carry as much as raw hidden states?

**Motivation.** Gives the ceiling for any score computable when an entry is written, and tests
whether the interpretable features of H3/H4 are sufficient statistics for it.

**Method.** Per-layer MLP on (a) the hidden state at the entry's position, (b) per-function
features from H3/H4, (c) both.

**Mathematical formulation.** $\hat y_e=g_\theta(\phi(e))$, minimising
$\sum_e(\hat y_e-\log(D_T(e)+\epsilon))^2$ over oracle-labelled entries, with contexts split into
train and test; report rank correlation and keep-set sufficiency on held-out contexts.

**Required signals.** Hidden states and values at write time; oracle labels from H2.

**Implementation.** Small supervised probes; no change to the model.

**Expected advantage.** None as a method. Diagnostic value only.

**Compute.** A few GPU-hours on H2's labels (estimate).

**Closest work.** KVzap, Fast KVzip, KVgrad's distilled predictor, TRIM-KV, "Make Each Token
Count", IndexMem++, ForesightKV, LookaheadKV, Locret; the gating paper (arXiv:2611.07605) argues
against regressing per-key labels.

**Novelty risk.** Very high.

**Failure modes.** Labels dominated by near-zero damage; probes overfit to task type; the
hidden-state probe far exceeds the feature probe, meaning the interpretable features miss most of
the learnable signal — itself a result to report.

**Experiments.** (a) vs (b) vs (c) on held-out contexts and held-out task types.

**Verdict.** Not a contribution. (a) is the ceiling; (b) versus (a) measures how much learnable
signal the interpretable features hold.

---

## H10 — Attention-chunk communities (existing SubKV)

**Core question.** Does keeping or dropping whole attention-graph communities beat token-level
selection under real eviction and generation?

**Status.** Implemented; never validated (`REPOSITORY_AUDIT.md`).

**Motivation (original).** Tokens that attend to each other form "reasoning episodes"; keeping an
episode whole avoids misleading partial context.

**Method.** Chunk the sequence, average one layer's head-mean attention between chunks, threshold,
run Louvain, keep whole communities by summed attention until the budget is exhausted.

**Mathematical formulation.** `REPOSITORY_AUDIT.md` §4.

**Required signals.** A full $N\times N$ attention matrix from one layer.

**Implementation.** Exists (`subkv/`); must be ported to act on real caches per layer.

**Expected advantage.** Claimed for multi-hop QA; unsupported by any generation-based result.

**Compute.** $O(HN^2)$ memory for the attention matrix — more than the cache it compresses — plus
Louvain on $N/c$ nodes.

**Closest work.** CommunityKV (Leiden on a token attention graph, 30 Sep 2026); PRKV (PageRank on
attention graphs, 16 Nov 2026); ChunkKV (chunk-atomic eviction, NeurIPS 2025); EpiCache; ClusterKV;
SentenceKV; PagedEviction.

**Novelty risk.** Very high; each ingredient is published. A program-evolution study attributes
+67.2 RULER points to the scorer and ≈0.1 to chunk structure (arXiv:2608.14555, one cell, authors'
own baseline); fixed chunking shows phase sensitivity (arXiv:2609.36322, abstract).

**Failure modes.** Causal attention makes the chunk graph mostly local, so communities may be
contiguous position bands; score is a sum, biased to large communities; unstable under Louvain
seed; single layer, head-averaged.

**Experiments.** One run in the new harness: atomic versus token-level top-k with the *same*
scorer, question hidden and visible, $R$ = 0.5 / 0.75; and versus CommunityKV if its code is
available.

**Verdict.** Internal baseline ("structure from attention" versus "structure from neuron
function"). Report the result honestly, whichever way it goes.

---

## Coverage of the brief's directions

| Brief | Where | Outcome |
|---|---|---|
| A. Community-aware eviction | H6 (writer side); H1/H3 (reader side) | Writer side: test, expect rejection. Reader side: pursue. |
| B. Functional redundancy | H5 | Measure first; build only if function space predicts damage better than key space. |
| C. Interpretability-guided importance | H3, H4 | Two gated method forks. |
| D. Cross-layer functional dependency | H1, H4, H7 | Analysis (head → community map; early-layer mediation). |
| E. Causal attribution | H2, H1, H9 | Oracle and decomposition: pursue. Learned predictor: control. |
| F. Adaptive allocation | H7 | Consequence, not a claim. |
| G. Hybrid SOTA | H3 on Expected Attention / EchoPress / KVzip; H4 on Behavior-Preserving KV | The delivery route for both forks. |

## What would falsify the programme

- **No concentration.** Context dependence is spread evenly over communities and neurons → no
  functional story; the project reduces to the H2 benchmark.
- **Routing ceiling is low.** Realised future attention explains little more damage than Expected
  Attention already predicts → drop fork A.
- **Cheap proxies match.** Long-range-conditioned or clustered query statistics equal the
  function-conditioned ones → fork A's method is the proxy; communities only explain it.
- **No MLP-path gain.** R2–R5 do not improve on R1 against the oracle → drop fork B.
- **Structure adds nothing.** R5 does not beat R3 and R4 → the word "community" cannot appear in a
  method claim.
- **No end-task gain** for either fork over its host at any budget → no method claim; the paper is
  the analysis (H1 + H2).
