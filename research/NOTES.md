# Research notes — running log

Working log for the investigation. Deliverables draw from this file. Entries are dated; each records
what was done, what was found, and how it was checked.

Conventions used in all `research/` documents:

- **[P]** published fact, with source. **[O]** our own observation from this repo.
  **[H]** hypothesis, untested. **[R]** recommendation.
- "Verified" means I opened the primary source myself. "Agent-reported" means a research subagent
  read it and I have not re-opened that specific passage.

---

## 2026-11-20 — Stage 1: repository audit

Done. See `REPOSITORY_AUDIT.md`.

- Read all source under `subkv/`, `eviction/`, `memory/`, `engine/`, `kv_cache/`, `benchmarks/`,
  plus `paper.tex` (abstract, intro, method, experiments), results file, eval scripts.
- `pytest tests` → 22 passed.
- Branch check: `v2_arch`, `v3` are ancestors of `main`.
- Owner confirmed: GPU-server run logs are not recoverable.

Findings that constrain everything after:
1. No real KV eviction and no generation-based scoring exist. Metric = answer substring in kept text.
2. No neuron-level code. Goodfire direction starts from zero.
3. Baselines are simplified; differences are within noise.
4. Paper text contains claims with no backing code (decoding metric, SubKV-score formula, latency table).

## 2026-11-20 — Stage 2a: Goodfire

Agent report received; written up in `GOODFIRE_ANALYSIS.md`.

Spot-checks I ran myself (curl of primary sources):

| Claim | Source opened | Result |
|---|---|---|
| Paper exists: "Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models", Shilov, Fel, Haklay, Bushnaq, Lewis, 2026-11-17 | https://arxiv.org/abs/2611.23112 | Confirmed (title, authors, date metadata) |
| Attribution "only at the final token position" | https://arxiv.org/html/2611.23112v1 | Confirmed verbatim |
| Ablation: act×grad 9.94%; gradient-only 6.31%; activation-only 2.72 / 2.74 / 2.53%; shuffled 2.91% | same, App. B | Confirmed verbatim |
| Coverage 10.3% / 8.7% / 3.3% | same, abstract | Confirmed |
| Leiden + Constant Potts Model; count ≥ 5, z ≥ 8; layers 0–29 | same | Confirmed |
| "Always on" neurons: top-k for > 20% of prompts | same | Confirmed |
| Limitations: final position only; sensitive to data and resolution | same, §7 | Confirmed verbatim |
| In-context copy: removing L23:6134 raises mean KL 0.05 → 7.37 | same, §6 | Confirmed |
| Repo has `tail.py` with `CachedTail`, `context_valid` mask, `step_logits` | https://github.com/goodfire-ai/neuron-communities (`neuron_communities/tail.py`) | Confirmed (lines 135–256) |
| `MODEL_ID = "meta-llama/Llama-3.1-8B"`, `D_MLP = 14336`, `TOP_K = 5`, `Z_STORE = 6`, `CPM_EDGE_Z = 8` | `config.py` | Confirmed |
| Score is `topk(h.abs() * grad.abs())` at `mlp.down_proj` input | `harvest/attribution.py:201` | Confirmed |
| `leidenalg.CPMVertexPartition`, seed 0 | `graph/leiden.py:67` | Confirmed |

Not re-checked by me (agent-reported): everything about the Neuron Atlas / "Neurons as an
Interpretable Basis" (Qwen3.6-35B-A3B), the explorer JSON, and the list of other Goodfire work.

Three facts from this stage that shape the method:

1. **No per-past-position signal exists in either work.** Communities are defined and tested at the
   prediction position only. Any mapping to KV entries is ours to build and prove.
2. **Forward-only neuron activation did not identify important neurons** (≈ shuffled baseline). The
   working signal needs a gradient. A naive "which communities does this token activate" score has
   no support from the source work.
3. **The repo's `tail.py` freezes context K/V and replays the target position under a per-position
   validity mask.** That is a near-ready harness for measuring KL(clean ‖ evicted) — the causal
   definition of KV-entry importance.

Open items from this stage:
- Is the full community dictionary released, or only the 1,941-community explorer subset? (Agent
  found the explorer index; did not find a full dump.) Affects whether we must rerun discovery.
- Communities were discovered on Llama-3.1-8B **base**. Transfer to the Instruct model, which KV
  benchmarks use, is untested.
- Qwen replication is a footnote only; no method or data.

Later the same day, resolved: the released data **does** include neuron membership. I downloaded
`index.json` and one `communities/<id>.json` (gzip-encoded; use `curl --compressed`). Index: model
Llama-3.1-8B, 1,941 communities, γ ∈ {64, 256, 1024} = 716 / 944 / 281; classes: calibration 786,
lexical 661, formatting 211, grammar 201, topic 48, retrieval 34. Each community file has
`neurons: [{layer, idx}]`, `always_on` (hubs), `main_span`, `tests`, `tokens`, `prompts`.
A pilot on Llama-3.1-8B needs no discovery rerun.

## 2026-11-20 — Stage 2c: closest prior work

Agent report received (141 tool uses). Used in `NOVELTY_AUDIT.md`.

Existence check I ran (arXiv abs pages; title, first authors, date all matched):
2610.00418 CommunityKV · 2611.24969 Global Importance Estimation for KV Cache Eviction (PRKV) ·
2610.03007 AvoKV-E · 2611.07605 The Gating Mechanism of KV Cache Eviction · 2601.07891 KVzap ·
2505.23416 KVzip · 2608.14555 Discovering KV Cache Eviction Policies via LLM-Guided Program
Evolution · 2609.03430 Random Attention · 2505.24133 R-KV · 2602.08585 LU-KV · 2601.17702
S3-Attention · 2410.19258 HeadKV · 2605.09649 Make Each Token Count · 2607.20524 Attention
Degradation… · 2609.36322 Periodic Weak Spots · 2502.00299 ChunkKV · ACL Anthology
2026.acl-long.1282 (SCTS).

What changed because of this report:
- **The existing prototype is no longer novel.** CommunityKV (30 Sep 2026) runs Leiden on a token
  attention graph for KV management; PRKV (16 Nov 2026) runs PageRank on attention graphs;
  ChunkKV (NeurIPS 2025) already evicts whole chunks.
- **Adverse evidence for structure-first methods:** the program-evolution paper reportedly
  attributes almost all gain to the scorer and ≈0.1 point to chunk structure (to be verified from
  the paper).
- **Original ideas (2), (3), (4) are largely anticipated** (R-KV/KeyDiff; KVgrad/KVzap/gating
  papers; HeadKV/DuoAttention/Ada-KV). Idea (1) has a published template in vision (SCTS).
- Unchecked by the agent: OpenReview (ICLR 2027 submissions), Semantic Scholar forward citations.

## 2026-11-20 — Stage 2d: venues

Agent report received. Written up in `PUBLICATION_STRATEGY.md`.
Verified by me: ICML 2027 (abstract 14 Jan, paper 22 Jan 2027, final decisions 3 May 2027);
ACL 2027 (ARR 4 Jan 2027, commitment TBA, Kyoto 17–22 Aug 2027).

## 2026-11-20 — Direction check (advisor review)

Leading candidate after Stages 2a/2c: a **reader-side bridge** — score a KV entry by projecting
its attention-output contribution onto the read directions of causally validated downstream
neurons (communities), instead of the isotropic value norm used by current scores.

Review outcome — do not finalise yet:
1. The novelty search targeted the *original* ideas, not this one. Targeted search launched on the
   output-perturbation family (OBCache, LaProx, CriticalKV, CAOTE, DropKV, KVgrad, LAVa, ReST-KV,
   KVzap, LU-KV) and ICLR 2027 submissions.
2. Formulation must handle grouped-query attention (one cached K/V head serves several query
   heads), must state whether it scores the removed contribution or the renormalised output change,
   and must say what stands in for query-time quantities at write time.
3. The recommendation must be conditional on a Phase 0 gate with kill criteria and controls
   (isotropic norm, all neurons, size-matched random neurons, attribution-selected unclustered
   neurons, gradient/Fisher metric, per-head fitted ceiling, fraction of knockout KL explained by
   the direct path, base → Instruct transfer).
4. Appendix B of the communities paper is absence of support for writer-side signatures, not
   evidence against. Wording corrected in `GOODFIRE_ANALYSIS.md`.

## 2026-11-20 — Stage 2e: targeted novelty check on the reader-side metric

Agent report received (83 tool uses; read 14 method sections in full text).

Verified by me:
- Existence (arXiv abs pages): 2610.06479 Behavior-Preserving KV Cache Compression (Hwang, Jang, …;
  5 Oct 2026) · 2510.00636 Expected Attention (Devoto, Jeblick, Jégou; 1 Oct 2025) · 2610.07643
  Monte Carlo Estimation for KV Cache Eviction (LORE-KV) · 2611.10511 CALFA-KV · 2607.01520 The
  risk of KV cache compression · 2609.03515 What Matters for Aggressive Decoding-Time KV Eviction?
  · 2510.00231 The Pitfalls of KV Cache Compression · 2510.07651 OBCache · 2605.07234 LaProx ·
  2610.22130 DropKV.
- **Behavior-Preserving, from its LaTeX source** (`LATEX/Methods_ver2.tex`): deletion with
  attention renormalisation → residual perturbation per layer → *direct residual path* to logits
  through the LM head and final-norm Jacobian → KL to the full-cache distribution. Quote: "treats
  the responses of later attention, MLP, and normalization layers as approximation error". Mask is
  "shared across KV heads within each layer". Scoring positions are prompt-end (prefill) or recent
  generated positions. Appendix validates against true masked-cache KL on Llama-3.1-8B/LongBench
  (Spearman 0.45 / 0.53 / … for SnapKV / CAOTE / its own scores). Its results table covers
  Qwen3-8B, Llama-3.1-8B, Gemma-3-12B on LongBench avg and RULER 8K/16K against SnapKV, KVzip,
  CAOTE at five budgets.
- **Expected Attention, from arXiv HTML:** hidden states modelled as one Gaussian
  $h\sim\mathcal N(\mu,\Sigma)$; queries inherit it; closed form via the Gaussian
  moment-generating function; score $(\hat a_i+\epsilon)\lVert W_ov_i\rVert$. One component per
  head — no mixture, no conditioning on what the future position is doing.
- Model geometry from `config.json` (see `RESEARCH_HYPOTHESES.md` §0).

**Consequence: the direction is revised.**

1. "Measure the evicted term in a downstream-aware metric" is **already done** in general
   (Behavior-Preserving: unembedding rows; KVgrad: downstream gradient norm; SWIFT: second-order,
   abstract only; CALFA-KV: diagonal Fisher for quantisation). My H1 as drafted is a variation of
   Behavior-Preserving with a different reader set, made static.
2. **Adverse evidence that the value-side metric matters little end-to-end:** LORE-KV reports that
   swapping its error metric changes the LongBench average by ≤ 0.09; *What Matters for Aggressive
   Decoding-Time KV Eviction?* reports value-norm variants give nearly unchanged retention sets; a
   withdrawn ICLR 2027 analysis reports static vector magnitude has ≈ 0 rank correlation with
   damage while reader routing reaches ≈ 0.75 (abstract only).
3. **Where room remains:** (a) no work decomposes eviction damage over functional neuron groups or
   extends neuron communities across positions (agent: ≈80% confident unexplored); (b) the theory
   paper (2607.01520) locates the hard limit in *not knowing future queries*, and the cheap
   future-query models are single-Gaussian (Expected Attention) or Monte-Carlo (LORE-KV) — none
   conditions on what function the future position performs.
4. A causal knockout oracle exists in small form in several papers; ours would add scale,
   per-(layer, head-group, position) granularity, and the functional decomposition — not the idea.

Revised organising thesis (to be pressure-tested, then written into
`RECOMMENDED_DIRECTION.md`): expected damage of an entry factorises as
**demand × routing × payload** over context-reading functions.

**Correction after reading Behavior-Preserving's tables myself (same day).** Point 2 above is
one-sided. The payload metric is *crowded*, not *ineffective*:

- Budget columns are ρ = fraction **evicted** ∈ {0.10, 0.25, 0.50, 0.75, 0.90}
  (`Experiments_ver2.tex`: "ρ denotes the fraction of evicted KV entries").
- RULER 8K, Llama-3.1-8B, full cache 80.2 (their efficiency table):
  ρ=0.75 → SnapKV 56.8, CAOTE 63.1, theirs 73.8; ρ=0.90 → SnapKV 41.2, CAOTE 51.0, theirs 61.2.
- Their ablation (RULER 8K, ρ=0.75): singleton top-B 71.9, pool-refine 73.8, all-candidate 74.1.
  So the logit-space *singleton* score alone is ≈ +8.8 over CAOTE, which uses the same removal
  term in an isotropic norm; mask-level refinement adds ≈ +1.9. (Caveat: the two also differ in
  mask granularity and scoring positions, so this is not a clean single-factor comparison.)
- Cost: 1.2–2.0 s per example compression time vs. 0.24–0.29 s for SnapKV in that table.

So a directional, downstream-aware payload can matter a great deal at tight budgets. The payload
factor is demoted **for novelty, not for effect**. Consequences:

- Behavior-Preserving is a mandatory baseline, and a rung in the metric ladder
  (unembedding readers → MLP-neuron readers → community readers).
- Its stated approximation — "treats the responses of later attention, MLP, and normalization
  layers as approximation error" — is the specific opening for a neuron-based term: the
  MLP-mediated path, which should matter most for early and middle layers where the direct path
  to the unembedding is weak. CAOTE's appendix writes this path down and does not use it
  (agent-reported).
- Regime matters. On query-aware prefill benchmarks (LongBench, RULER as usually run), the query is
  visible and Behavior-Preserving is the bar. A future-query model can only add value where the
  query is unseen: query-agnostic reuse, multi-query, decode-time.

## 2026-11-20 — Stage 2b: KV-eviction SOTA

Agent report received (two deliveries; the second only added context lengths and citations — I
diffed them). Written up in `KV_CACHE_SOTA.md`.

Verified by me:
- KVPress leaderboard, recomputed from raw `metrics.json` as the mean of 13 sub-task
  `string_match` values, Llama-3.1-8B-Instruct, RULER-4k: no press 95.69; Expected Attention 0.75
  → 75.94 and 0.875 → 45.13; KVzip 0.875 → 92.80; SnapKV 0.50 question hidden → 69.66, question
  visible → 88.90. Sub-task values matched too (Expected Attention at 0.75: niah_single_3 11.4,
  niah_multikey_3 28.2, cwe 95.86).
- KVPress README: ≈45 presses, including Expected Attention, KVzip, KVzap, Fast KVzip, KVgrad,
  DropKV, CriticalKV, AdaKV, LU-KV, ChunkKV, DuoAttention, decoding presses. Behavior-Preserving
  KV, HeadKV, CAKE and DefensiveKV are not in it.
- EchoPress abstract (arXiv:2610.00412): approximates KVzip's reconstruction attention from
  prefill queries and keys, reconstructs only the first chunk, claims parity with KVzip at 50–90%
  removed on LongBench and RULER with Qwen3-8B and Llama-3.1-8B-Instruct.

What it changed:
- The standard comparison models are Llama-3.1-8B-Instruct and Qwen3-8B, not Qwen2.5-7B.
- Method families have opposite failure profiles (reconstruction loses aggregation; attention
  estimators lose needle retrieval). Nobody explains this — it is the hook for the functional
  analysis.
- "A cheap training-free method that matches KVzip" is contested by EchoPress, so that cannot be
  the pitch.

## 2026-11-20 — Stage 2f: novelty check on future-query models

Agent report received (41 tool uses; method sections read in full text for 18 papers).
Existence verified by me (arXiv abs pages): 2609.04971 BeaconKV · 2609.14872 AgentKV ·
2510.01290 ThinKV · 2509.03136 GVote · 2610.00412 EchoPress · 2608.25230 Trust the Mass ·
2608.09412 KVDiagnosis · 2602.03203 ForesightKV.

Findings:
- Mixture / clustered future-query models already exist at decode time (BeaconKV: clusters of
  distant-reading queries; AgentKV: parser-defined phase mixture). BeaconKV makes the same
  "rare distant-reading queries are diluted by averaging" argument.
- Not found: conditioning on interpretable functional units; a prefill / question-hidden mixture;
  attribution of attention scores to raw MLP neurons (Anthropic does it for transcoder features).
- Headwinds for decode-time ideas: random eviction with the prompt kept matches the strongest
  baseline on reasoning (arXiv:2609.03430, abstract); adaptive triggers failed in arXiv:2609.03515.
- Partial evidence on the routing ceiling: ForesightKV's future-attention "Golden Eviction" raises
  loss to 1.02–1.07× versus 1.09–1.48× for R-KV / SnapKV / H2O.

## 2026-11-20 — Final direction

Second advisor review: demote the payload metric for novelty, not for effect; search the
replacement bet before writing the audit; lead with what survived both searches; make the method a
Phase 0 fork with decision rules. All four done.

Final structure (see `RECOMMENDED_DIRECTION.md`):
- C1 lead: functional read paths (context-reading communities, head interfaces, damage by
  function). C2 instrument: knockout benchmark.
- C3 fork A: function-conditioned demand for unseen queries. C4 fork B: neuron-mediated path
  added to output-aware scoring.
- Gates G0–G8 with thresholds; outcome map; proxy and ladder controls.

Deliverables written: all nine, plus this log. Open items are listed in
`MASTER_RESEARCH_PLAN.md` §7.

## 2026-11-20 — Final review and corrections

A final independent review found three claims that outran the evidence. Each was checked against
a primary source and the documents were corrected.

1. **C1 novelty was tested against the wrong literature.** Opened arXiv:2601.22594 (Arora et al.,
   *Language Model Circuits Are Sparse in the Neuron Basis*): its circuits treat "the same unit at
   different token positions" as distinct nodes and treat the attention pattern "as a constant
   elementwise multiplier … on the value activations". So cross-position neuron attribution
   through frozen attention is prior work; the paper has no mention of caches. C1 is now described
   as a new application of existing machinery, with its confidence scoped to KV-cache work.
2. **Fork A's motivation had a confound.** Recomputed from leaderboard `metrics.json`
   (Llama-3.1-8B-Instruct, RULER-4k, 0.75 removed): SnapKV *question visible* scores 5.2 on
   `niah_single_3` and 27.8 on `niah_multikey_3`; AdaKV + SnapKV visible 5.8 / 47.0; Expected
   Attention (hidden) 11.4 / 28.2; KVzip 99.8 / 100.0; SnapKV visible at 0.875: 2.4 / 2.2. Seeing
   the question does not fix these sub-tasks. Hypothesis now stated as decode-step reads; gate G4
   split into prompt-end and decode-step realised attention.
3. **Behavior-Preserving KV's regime is inferred.** Its source says scoring uses "prompt-end
   positions for prefill-time compression" and "protected entries always count toward the retained
   budget"; nothing states question visibility. Its KVzip rows are far below the leaderboard's.
   Labelled as inferred and not comparable.

Also fixed: line-number citations in the repository audit (re-derived with `grep -n`); README and
the manuscript's related work read and added; list of unread repo files added; per-venue accepted
papers restored; Atlas layer-wise gap stated; discovery compute broken out by stage and widened to
50–2,000 GPU-hours; H9 and H10 given all twelve fields.

Side observation: the always-on neurons that Arora et al. filter on the Instruct model overlap
Goodfire's hub list for the base model (L23/N306, L20/N3972, L18/N7417, L16/N1241, L13/N4208).

Not done: a dedicated search of the mechanistic-interpretability literature for prior
community-across-positions work. Listed as the first item to do before any "first" claim.

## 2026-11-20 — Hardware: 3–4 × V100 32 GB

The project owner clarified that the available compute is 3–4 NVIDIA V100 32 GB cards (the brief's
"good GPU infrastructure" referred to these). Plans were re-scoped.

Checked against primary sources:
- FlashAttention-2 README: supports "Ampere, Ada, or Hopper GPUs"; bf16 "requires Ampere, Ada, or
  Hopper". V100 (compute capability 7.0) is neither.
- PyTorch `torch/cuda/__init__.py`: `is_bf16_supported` returns true natively only for major ≥ 8;
  otherwise via emulation.
- KVPress source (main branch): no custom CUDA kernels; non-uniform budgets via an attention patch;
  presses assert `!= "eager"` and run under `sdpa`; only `ObservedAttentionPress` requires `eager`
  (full N×N), `KVComposePress` switches to `eager` temporarily; the attention patch guards an fp16
  overflow case.
- Official KVzip README installs `flash-attn==2.7.4.post1` and adapts an AdaKV CUDA kernel → use
  the KVPress port instead.

Changes made:
- `EXPERIMENTAL_PLAN.md`: new §0 (hardware, consequences, step 0.0 smoke test); compute priority
  list; models table with cards needed; second model conditional on an fp16 check; benchmarks
  capped at 16k (InfiniteBench dropped); 1,300-sample sweeps; §9 rewritten in V100-hours
  (≈ 1,650–3,700 planned vs. ≈ 4,500 available on 3 dedicated cards at 50%); targeted community
  discovery (≈ 50–200 V100-h per model); new hardware risks.
- `RECOMMENDED_DIRECTION.md`: model order adjusted (one second model; optional 14B on two cards; no
  70B); consequence for the paper stated; G0 tolerance tied to fp16-vs-fp32; G2 split into G2a
  (precision, base) and G2b (transfer, Instruct).
- `MASTER_RESEARCH_PLAN.md`, `RESEARCH_HYPOTHESES.md`, `NOVELTY_AUDIT.md`,
  `PUBLICATION_STRATEGY.md`: matching edits; two new owner decisions (are the cards dedicated;
  venue given the hardware).

The V100/A100 speed ratio (2.5–3.5×) and all unit costs are estimates; none has been measured.
