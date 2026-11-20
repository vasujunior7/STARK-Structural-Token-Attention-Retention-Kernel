# Recommended Direction

Date: 2026-11-20. Notation follows `RESEARCH_HYPOTHESES.md` §0. Everything here is a plan; no
experiment has been run. Statements about benefit are hypotheses.

---

## 1. Recommendation

**Build the paper around a functional account of how cached context is consumed, and let that
account choose the method.**

> **Thesis.** A cache entry matters to the extent that some future computation reads it. Those
> computations are a small number of identifiable functions — neuron communities that read distant
> context through specific heads. Eviction methods differ in which functions they protect. Measuring
> this explains their failures and yields a score whose terms are named functions.

The work has a fixed core and a gated method:

| | Contribution | Depends on |
|---|---|---|
| **C1** (lead) | *Functional read paths.* Extend neuron communities across positions: find the communities that read the cache, the heads they read through, and how much of each eviction method's damage falls on each. | nothing — publishable alone |
| **C2** (instrument) | *Causal knockout benchmark* of eviction scores at entry granularity, with set-level necessity/sufficiency tests. | nothing |
| **C3** (method, fork A) | *Function-conditioned demand.* When the query is unseen, estimate future attention per context-reading function. Extends Expected Attention; hosted on Expected Attention, EchoPress or KVzip. | Phase 0 gates G3–G5 |
| **C4** (method, fork B) | *Neuron-mediated path.* Add the MLP-neuron hop that Behavior-Preserving KV leaves as approximation error. | Phase 0 gates G3, G6 |

A go/no-go pilot (Phase 0, §6) decides which fork, if either, becomes the paper's method. If both
fail, C1 + C2 are an analysis paper.

**Why not the alternatives.**
- *The existing SubKV (attention-graph communities).* Concurrent work covers each ingredient
  (CommunityKV, PRKV, ChunkKV), a published decomposition credits the scorer and not chunk
  structure, and it needs more memory than the cache it compresses. Keep as a baseline.
- *"Tokens activate communities → keep for coverage."* A community firing at a token explains that
  token's own prediction, not whether it will be read later. No supporting evidence; a published
  template exists in vision. Tested once in Phase 0, expected to be rejected.
- *A new payload metric as the headline.* Already done (unembedding readers, gradient norms).
- *A learned eviction policy.* Densely occupied; adds nothing interpretable.

---

## 2. The bridge between interpretability and eviction

Five different things must be kept apart:

| Object | Indexed by | What it says |
|---|---|---|
| Neuron importance | (layer, index) at a position | this unit matters for the prediction made *here* |
| Community importance | set of neurons | these units are jointly necessary and sufficient *here* |
| Head importance | (layer, head) | this head's output matters on some task |
| Token importance | position | aggregate over that position's entries |
| KV-entry importance | (position, layer, group) | removing this entry changes future outputs |

The first two live at the position doing the predicting. The last lives at a past position. They
are connected by two interfaces, both exact linear decompositions given the full-cache run:

```mermaid
flowchart LR
  subgraph past["context position i (cached)"]
    K["key k_i"]
    V["value v_i"]
  end
  subgraph now["predicting position t"]
    E["early community neurons<br/>(layers below the head)"]
    Q["query q_t of head (l,h)"]
    A["attention weight a_ti"]
    O["head output"]
    Lt["later community neurons<br/>(layers at or above the head)"]
    P["next-token distribution"]
  end
  E -- "write into residual<br/>eq. (1.2): what the function ASKS for" --> Q
  Q --> A
  K --> A
  A --> O
  V --> O
  O -- "read by neuron inputs<br/>eq. (1.1): what the function CONSUMES" --> Lt
  Lt --> P
  O -. "direct path to unembedding<br/>(Behavior-Preserving KV)" .-> P
```

- **Query side (1.2).** Neurons below a head write into the residual stream that forms the head's
  query. Their contribution to the attention logit on any key is a dot product of weights,
  activations and that key.
- **Value side (1.1).** A head's output is a weighted sum of value vectors, one per cached entry.
  Each entry's contribution to a downstream neuron's input is again a dot product.

So "function $f$ reads entry $e$ at step $t$" is a measurable quantity with two factors: how much
of the attention to $e$ is requested by $f$'s neurons, and how much of $e$'s value $f$'s neurons
consume.

**This machinery is prior work.** Cross-position attribution through frozen attention exists for
raw MLP neurons (Arora et al., arXiv:2601.22594, on Llama-3.1-8B-Instruct) and for transcoder
features (Anthropic's attribution graphs); attention-score attribution exists for features. What
is proposed here is its application: cache entries as the sources, causally validated communities
as the units, and eviction damage as the thing explained.

**What is exact and what is approximate.**
- Exact: the decomposition of an attention *logit* over upstream writes, and of a neuron
  *pre-activation* over upstream sources, given the normalisation scales and attention pattern of
  the full-cache run.
- First-order: through the softmax, through SiLU, and through the renormalisation in (0.1).
- Ignored: paths through later attention layers, and chains of more than one MLP hop.
- Therefore every use is checked against the knockout oracle (C2), and the share of true damage
  explained by these paths is itself reported, by layer.

**Correlational and causal versions.**

| Question | Correlational estimate | Causal test |
|---|---|---|
| Which neurons does a token activate? | activations at $i$ | — (not used for scoring; tested once as H6) |
| Which communities are active at $t$? | member activations above threshold | necessity / sufficiency ablation at $t$ |
| Does community $C$ read distant context? | share of (1.1) attribution from positions > Δ back | mask distant context → $C$ fails necessity, activation collapses |
| Does evicting $e$ change $C$? | (1.1) with (0.1) | replay with $e$ masked; measure $\Delta a_n(t)$ |
| Does that change the output? | first-order $g_n\Delta a_n$ | restore $C$ under the evicted cache; recovered KL |
| Can this guide retention? | scores (3.2), (4.1), (4.2) | keep-set sufficiency $D_T(S)$; end-task accuracy |

**Expected-damage factorisation** (organising equation, an approximation):
$$\mathbb E_t\big[D_t(e)\big]\ \approx\ \sum_{f}\underbrace{P(f)}_{\text{demand}}\cdot\underbrace{\mathbb E[\alpha_{t,e}\mid f]}_{\text{routing}}\cdot\underbrace{\rho_f(e)}_{\text{payload}} .$$
Published methods fill the three slots with marginal quantities: one implicit function, attention
observed or averaged over all positions, an isotropic norm. Each fork replaces one slot with a
function-aware estimate and keeps a published method in the others.

---

## 3. Problem statement

Given a prompt of $N$ tokens with cache $\{(k^{\ell g}_i,v^{\ell g}_i)\}$ and a fraction $R$ to
remove, choose a keep-mask $M\in\{0,1\}^{N\times L\times G}$ to
$$\min_M\ \mathbb E_{t\sim\text{future}}\ \mathrm{KL}\big(p(\cdot\mid x_{<t};\text{full})\,\|\,p(\cdot\mid x_{<t};M)\big)$$
subject to one of two budgets, both reported:
- **uniform physical:** $\sum_iM_{i\ell g}\le(1-R)N$ for every $(\ell,g)$ — what a dense cache
  tensor can actually store;
- **global:** $\sum_{i,\ell,g}M_{i\ell g}\le(1-R)NLG$ — needs per-head variable-length storage.

Two regimes, never mixed in one table:
- **question hidden** (default): the future is unknown at compression time;
- **question visible:** scoring may use the question's own queries.

---

## 4. Method

### 4.1 Instrument: knockout oracle (C2)

1. Prefill the full context once; keep K/V.
2. Replay target tokens under mask $M$ with frozen context K/V (cached-prefix replay, extending
   Goodfire's `CachedTail` to per-layer, per-group masks and multi-token targets).
3. Record $D_T(M)$ for sampled single entries, whole positions, and every method's keep-set.
4. Dense first-order map from one backward pass: $\partial\,\mathrm{NLL}/\partial\beta_e$ at
   $\beta=1$ for gates $\beta_e$ on attention probabilities; validated against step 3.
5. Set-level tests: sufficiency $D_T(S)\le0.2$; necessity $D_T(\bar S)\ge0.7$; context necessity
   $D_T(\varnothing)\ge0.7$.

### 4.2 Functional read-path analysis (C1)

1. **Units.** Start from the 1,941 released communities for Llama-3.1-8B. Test them in fp16 on the
   base model, then on the Instruct model. Run *targeted* discovery on context-necessary prompts to
   enrich for context readers, certifying only communities that attribution flags as
   context-reading.
2. **Activity.** Community $C$ is active at $t$ if it passes necessity there.
3. **Attribution.** Compute (1.1) and (1.2) for active communities on replayed target positions.
4. **Context-reading set** $F$: communities whose long-range share of input attribution is high
   *and* which fail necessity when distant context is masked. Merge near-duplicates across
   resolutions.
5. **Head map** $B_{(\ell h),f}$ and **query statistics** $(\mu^{\ell h}_f,\Sigma^{\ell h}_f)$ for
   $f\in F$.
6. **Damage decomposition.** For each eviction method and budget, $\mathrm{Rec}_f(M;t)$: restore
   $f$'s activations under the evicted cache, measure recovered KL. Tabulate by method, budget,
   RULER sub-task.

Output: which functions exist, where they read, and which each method starves.

### 4.3 Fork A — function-conditioned demand (C3)

Score for entry $e=(i,\ell,g)$, question hidden:
$$\hat z^{f}_i=\exp\!\Big(\tfrac{(\bar R\mu_{f})^{\!\top}k_i}{\sqrt{d_h}}+\tfrac{k_i^{\top}\bar R\Sigma_f\bar R^{\top}k_i}{2d_h}\Big),\quad
\hat\alpha^{f}_i=\frac{\hat z^{f}_i}{\sum_j\hat z^{f}_j},\quad
s_A(e)=\max_{h\in\mathcal H(g)}\max_{f\in F}\ \pi_f\,B_{(\ell h),f}\,\hat\alpha^{f,\ell h}_i\,\rho_f(v_i),$$
$$s(e)=\max\big(\tilde s_{\text{host}}(e),\ \lambda\,\tilde s_A(e)\big),$$
with tildes denoting per-layer rank normalisation, host ∈ {Expected Attention, EchoPress, KVzip},
$\rho_f(v)=\lVert W_Ov\rVert$ by default, and document adaptation
$\mu_{f\mid doc}=\mu_{doc}+(\mu_f-\mu_0)$.

Which queries the statistics come from: on the public leaderboard, SnapKV fails two needle
sub-tasks at 75% removed even with the question visible (5.2 and 27.8), while KVzip does not
(`KV_CACHE_SOTA.md` §3). Prompt-end queries therefore do not predict those reads. The statistics
are estimated from queries at *generation* positions of context-dependent continuations. That this
is the cause is a hypothesis; gate G4 tests it.

Design choices and their reasons:
- *max over functions and heads* — a key needed by one function must survive even if every other
  function ignores it (the same reason KVzip and DefensiveKV use max over queries).
- *max with the host* — the function terms are meant to add reads the host misses, not to replace
  what it already gets right.
- *offline statistics* — context-reading positions are rare inside any one prompt.
- $\pi_f$ — prior from how often $f$ is active on context-necessary steps; uniform as an ablation.

Hyperparameters: $\lambda$, number of functions $|F|$, heads per function $m$, RoPE horizon $T$.
All fixed on a held-out split disjoint from every reported benchmark.

### 4.4 Fork B — neuron-mediated path (C4)

Question visible — the regime inferred for Behavior-Preserving KV, which scores at prompt-end
positions. That method estimates the logit change of the top-$K$ tokens as
$\Delta z\approx W_KJ_t\sum_\ell\Delta u_\ell$. Because the neuron hop is linear in $\Delta u_\ell$,
it folds into the per-head readout matrix at no extra per-candidate cost:
$$\Gamma^{\ell h}_t=W_KJ_t\Big[I+\!\!\sum_{n\in\mathcal N_t,\ \ell'(n)\ge\ell}\!\!w^{out}_n\big(\kappa^g_n\tilde w^g_n+\kappa^u_n\tilde w^u_n\big)^{\!\top}\Big]W_O^{\ell h}\in\mathbb R^{K\times d_h},$$
$$\widehat{\Delta z}_t(e)=\sum_{h\in\mathcal H(g)}\frac{\alpha^{\ell h}_{ti}}{1-\alpha^{\ell h}_{ti}}\,\Gamma^{\ell h}_t\big(\bar v^{\ell h}_t-v^{\ell g}_i\big),\qquad
s_B(e)=\frac1{|T|}\sum_{t\in T}\mathrm{KL}\big(p_t\,\|\,\mathrm{softmax}(z_t+\widehat{\Delta z}_t(e))\big).$$
$\mathcal N_t$ is chosen by the reader ladder (H4): none (= Behavior-Preserving), all neurons,
random, attribution-selected, community neurons active at $t$.

A write-time variant uses the static matrix (4.2) as the payload $\rho_f$ in fork A.

Per-community terms of the sum give, for every evicted entry, the functions it was feeding.

### 4.5 Selection and allocation

Top-k on $s(e)$ under the stated budget. Optional functional-coverage selection (H5) only if its
measurement step favours it. Global allocation (H7) is an ablation. A recent window and sink tokens
are protected and counted inside the budget for every method, including baselines.

### 4.6 Complexity

| Step | Cost | When |
|---|---|---|
| Community discovery (new model) | targeted variant on context-necessary prompts, causal tests only on flagged context readers: ≈50–200 V100-hours per model. A full replication of the source pipeline is out of reach on this hardware (`EXPERIMENTAL_PLAN.md` §9.4) | offline, once per model |
| Function statistics $(\mu_f,\Sigma_f)$, $B$, $\pi$ | one pass over a calibration corpus | offline, once per model |
| Storage for fork A | $|F|\cdot m$ pairs × (128 + 128²) floats: 32 functions × 8 heads ≈ 17 MB at fp32 | — |
| Fork A scoring | $|F|\cdot m$ quadratic forms per key vs. $LH$ for Expected Attention: ≈ +25% of Expected Attention's scoring cost at $|F|{=}32,m{=}8$ | per prompt, single pass |
| Fork B scoring | same per-candidate cost as Behavior-Preserving KV; building $\Gamma$ adds $O(|\mathcal N_t|\cdot K)$ per scoring position | per prompt |
| Static matrices (4.2) | $LH$ matrices of 128×128 ≈ 2 MB (Llama-3.1-8B) | offline |
| Extra inference memory | tens of MB | — |
| Training | none | — |

---

## 5. Model choice — a departure from the brief

The brief names Qwen2.5 7B/14B first. Available hardware is 3–4 V100 32 GB cards (fp16 only, no
FlashAttention; `EXPERIMENTAL_PLAN.md` §0). I recommend this order instead:

1. **Llama-3.1-8B-Instruct** — primary for everything. The only model with released communities
   (base variant), so it needs no discovery run; one of the two KVPress leaderboard models, so
   baselines can be checked cell by cell; fits on one card.
2. **One second model** for end-task results and a reduced C1 replication with targeted discovery:
   **Qwen3-8B** if the smoke test shows fp16 is safe for it (it is the other leaderboard model and
   appears in the Expected Attention, KVzap and Behavior-Preserving tables), otherwise
   **Qwen2.5-7B-Instruct** (already run in fp16 on these cards by the old repo; cheapest cache).
3. **Optional:** Qwen2.5-14B-Instruct on two cards, end-task only, three methods, if capacity
   remains. 70B models and 128k contexts are out of reach on this hardware.

Reason: starting on Qwen2.5-7B would put a discovery run ahead of the go/no-go pilot, and method
rankings are known to flip between Llama and Qwen, so two families are needed anyway. With V100s
the cost argument is stronger: discovery is the most expensive single item in the plan. This is a
recommendation, not a decision already taken.

**Consequence for the paper.** Main-track KV-cache papers usually evaluate 3–5 models, often one
at 70B, and contexts of 32k–128k (`PUBLICATION_STRATEGY.md` §4). This plan reaches two families at
7–8B, contexts up to 16k (32k if the smoke test allows), and possibly a 14B model. That is enough
for the analysis contribution and comparable to some accepted papers (HeadKV, ICLR 2025, used two
7–8B models), but a reviewer can fairly ask for scale on a method claim. The decision about venue
in light of this belongs to the project owner (`MASTER_RESEARCH_PLAN.md` §6).

---

## 6. Phase 0: go/no-go gates

Run on Llama-3.1-8B-Instruct with ≈300 contexts (RULER-4k/16k subsets stratified by sub-task,
LongBench subset, plain documents). Thresholds are proposals to be fixed before any gated result
is seen.

| Gate | Test | Pass | If it fails |
|---|---|---|---|
| **G0** harness | First an fp16-vs-fp32 check on 50 samples (V100 has no bf16). Then reproduce six KVPress leaderboard cells (full cache; SnapKV 0.5 hidden and visible; Expected Attention 0.75; KVzip 0.875; KeyDiff 0.75) | each within ±1.0 point, or within the fp16-vs-fp32 difference plus 1.0 if that is larger | fix the harness; nothing else proceeds |
| **G1** oracle | Mask-aware replay vs. naive recomputation; first-order map vs. sampled exact knockouts; KL in fp32 | KL difference < 1e-3; Spearman ≥ 0.7 | use sampled exact knockouts only |
| **G2a** precision | Released communities re-tested on the **base** model in fp16 with their own example prompts | ≥ 80% reproduce the source's necessity result | fp16 is unsafe for the attribution and test passes: use fp32 for the target-position tail |
| **G2b** transfer | Same tests on the **Instruct** model | ≥ 60% pass necessity on ≥ half their prompts | < 30%: targeted discovery on Instruct before any community claim |
| **G3** concentration | Share of long-range input attribution carried by the top 10% of communities; KL recovered by restoring context-reading communities on a baseline's failures | ≥ 50%; ≥ 30% recovered on average | **programme falsified** → C2 only |
| **G4** routing ceiling | Keep-sets built from (a) *realised prompt-end* attention and (b) *realised decode-step* attention, each vs. Expected Attention's keep-set, question hidden, 75% removed, reported per RULER sub-task | (b) gives oracle damage ≤ half of Expected Attention's and closes ≥ 50% of the gap to KVzip on the subset | (b) fails: drop fork A. If (a) alone already closes the gap, the effect is question visibility, not decode-step reads, and fork A's premise is wrong |
| **G5** function conditioning | Predicted vs. realised attention per head; precision@k on needle keys within a head | ≥ +0.10 Spearman over Expected Attention on context-reading heads; ≥ +0.03 over each proxy control; ≥ +10 points precision@k | proxies match → the proxy is the method, communities only explain it; head-selection only → collapses to head-role methods, drop |
| **G6** MLP path | Oracle agreement along the reader ladder | R2 − R1 ≥ 0.05 Spearman overall or ≥ 0.10 in layers 0–15; for a *community* claim R5 − R3 ≥ 0.03 and R5 ≥ R4 − 0.01 | drop fork B, or keep the term without the word "community" |
| **G7** writer side (H6) | Added AUROC of community signatures for position-level damage | ≥ 0.02 | stop H6, report the negative |
| **G8** decode state (H8) | Forward detectability of certified activity; persistence | AUROC ≥ 0.8; lag-64 autocorrelation ≥ 0.3 and ≥ 2× shuffled | do not build H8 |

Proxy controls for G5, all size-matched: (i) one Gaussian fitted offline; (ii) one Gaussian fitted
only to positions with high distant-attention mass; (iii) k-means / farthest-point query clusters;
(iv) head weights only, no query statistics.

**Outcome map.**

| G3 | Fork A (G4, G5) | Fork B (G6) | Paper |
|---|---|---|---|
| pass | pass | any | Functional analysis + function-conditioned score, question hidden. Fork B as a second result if it also passes. Main-track target. |
| pass | fail | pass | Functional analysis + neuron-mediated extension of output-aware scoring, question visible. Main-track target, narrower claim. |
| pass | fail | fail | Analysis paper (C1 + C2): what eviction breaks. TMLR / interpretability track / workshop. |
| fail | — | — | Benchmark (C2) only, or stop and reconsider. |

---

## 7. Implementation strategy

Nothing below is to be built until this plan is accepted. Order matters: the harness precedes any
method.

| Module | Purpose | Reuse |
|---|---|---|
| `harness/` | KVPress at a pinned commit; question-hidden and question-visible runners; uniform-physical and global budgets; per-sample logging | KVPress; repo's `data/*.jsonl` |
| `baselines/` | Behavior-Preserving KV re-implementation; the repo's SubKV and GraphEviction as presses | `subkv/`, `eviction/graph_evict.py` (fix weight-as-distance) |
| `oracle/` | mask-aware cached-prefix replay; exact and first-order knockouts; set-level tests | Goodfire `tail.py` (MIT) |
| `communities/` | loader for released dictionary; transfer tests; discovery on context-necessary prompts | Goodfire pipeline; `leidenalg` |
| `paths/` | (1.1), (1.2), context dependence, head map, $\mathrm{Rec}_f$ | repo's hook pattern, moved to MLP `down_proj` input |
| `scores/` | fork A and fork B as KVPress presses; static matrices | `ExpectedAttentionStatsPress` as template |
| `results/` | every run writes config, seed, git commit, per-sample outputs | — (the old runs kept none) |

Not reused: `benchmarks/*_runner.py`, `benchmarks/perplexity.py`, `kv_cache/`.

---

## 8. What is and is not claimed

Claimed only if supported: the statements in `NOVELTY_AUDIT.md` §7.

Not claimed: first downstream-aware score; first mixture of future queries; first knockout oracle;
any benefit of interpretability before the controls; anything from the old manuscript.

Stated openly in the paper: that fork A extends Expected Attention and resembles BeaconKV/AgentKV
in form; that fork B extends Behavior-Preserving KV; that communities come from Goodfire's method;
which gates failed.
