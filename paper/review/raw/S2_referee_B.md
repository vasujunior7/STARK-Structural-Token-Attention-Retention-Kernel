**In-project AI reading by a separate Claude session (Opus 5.5), acting as a hostile NeurIPS 2027 referee with a mechanistic-interpretability background. It is not peer review and not an outside review.**

# S2 — Referee B (mechanistic interpretability): review of the STARK v2 research plan

The object is a research plan. No experiment has been run, so every verdict below asks one thing: could the planned evidence support the planned claim?

**What was read, and how far**
- Read in full: `MASTER_RESEARCH_PLAN.md`, `GOODFIRE_ANALYSIS.md`, `RECOMMENDED_DIRECTION.md`, `RESEARCH_HYPOTHESES.md`, `ARCHITECTURE.md`, `NOVELTY_AUDIT.md`, `EXPERIMENTAL_PLAN.md`.
- Read in part: `NOTES.md`, lines 30–109 only.
- Not read: `KV_CACHE_SOTA.md`, `PUBLICATION_STRATEGY.md`, `REPOSITORY_AUDIT.md`.

**Sources and their limits**
- I opened no primary source. Every statement here about Goodfire's paper, code or data is *as reported in* `GOODFIRE_ANALYSIS.md` / `NOTES.md`.
- The reference-lookup connector failed to connect. I did no web browsing.
- One local check was run: a grep of the installed Hugging Face `transformers` source, v5.8.1, for the Llama, Qwen2 and Qwen3 attention code (access: repository).
- Prior work marked *from memory, unverified* is my recollection of the interpretability literature. None of it was checked.

**Scope**
- Time-box about 25 minutes. Stopped: yes (time budget) for anything outside the files above.
- "Never states", "does not say" and similar phrases below mean *not stated in the files read* (listed above). The three unread files could contain the missing detail.
- Labels used below: *reasoning* = my own inference, with no source; *from memory, unverified* = my recollection, not checked.

Where this review cites a location, it uses the plan's own section labels. "RD" = `RECOMMENDED_DIRECTION.md`, "RH" = `RESEARCH_HYPOTHESES.md`, "ARCH" = `ARCHITECTURE.md`, "EP" = `EXPERIMENTAL_PLAN.md`, "NA" = `NOVELTY_AUDIT.md`, "GA" = `GOODFIRE_ANALYSIS.md`, "MP" = `MASTER_RESEARCH_PLAN.md`.

---

## 1. How it reads

This is a careful, self-critical plan that has located its own novelty limits correctly, and it rests a KV-eviction programme on one interpretability bet: that context reading at the answer position is concentrated in a few neuron communities whose read paths can be traced to cache entries. The test of that bet does not yet work: the deciding gate (G3) has no null, so its power is unknown and by my reasoning it is likely to pass by construction; it runs on a dictionary the paper will not use; it has no head-level adversary; and the oracle under every gate has not been shown to match the evaluation harness in the question-hidden regime. As an interpretability referee I currently read C1 as "direct-path attribution at the final position, relabelled by community membership", and nothing in the plan rules that out, because it measures neither how much damage is relayed nor whether communities explain anything that attention heads do not.

---

## 2. Claims against evidence

| # | Claim | Where | Evidence offered | Verdict | Fix |
|---|---|---|---|---|---|
| 1 | "Two exact linear decompositions connect a community at the predicting position to a cached entry" | MP §3; RD §2; RH H1 | Equations (1.1) and (1.2) | **Overstated** | (1.1) uses κ (SiLU′), so it is first-order for activations. It is exact only for pre-activations, and only with RMSNorm frozen. (1.2) is exact for *logits* but uncentred, and softmax is shift-invariant. On the second model, Qwen3 adds per-head `q_norm`/`k_norm` and Qwen2.5 adds q/k/v biases (local source, W12). Say "exact identity of the clean pass for pre-activations and logits; first-order for removal effects". |
| 2 | "Those computations are a small number of identifiable functions — neuron communities that read distant context through specific heads" | MP §3 thesis; RD §1 | None yet. G3 is meant to test it | **Unsupported** (a hypothesis written as a thesis) | Rephrase as H1. Make G3 able to fail (K1). |
| 3 | C1 is "publishable alone" | MP §3; RD §1 | None | **Overstated** | It is not publishable without a head-level baseline and null dictionaries (K3), and without a measured relay share (K4). |
| 4 | "a decomposition of every method's damage by function" | MP §3 (C1) | Definition of Rec_C (RH H1) | **Overstated** | Rec_f is clean-restoration mediation. It is not additive, and its coverage is unknown (W1). Report the joint Rec_F, the sum of Rec_f, and the unexplained residual. Call it a "mediation profile". |
| 5 | "The released artefacts are enough to start" | GA §1.3; RD §5 | 1,941 communities with membership (NOTES ll. 73–78) | **Partly** | Enough to *start*, not to *decide* G3. Only 34 are retrieval/computation, and all are from the base model (K2). |
| 6 | `tail.py` is "close to a ready instrument for measuring the causal effect of removing context entries" | GA §1.4, §4.3 row 1 | Code read by the plan author | **Partly** | It replays one target with the prefix cached. RH H2 plans "multi-token targets", but no file read says the question tokens are replayed under the mask. If the question sits in the prefix, its K/V carry the evicted content (K5). |
| 7 | G1 shows "replay correct" | RD §6 G1; ARCH §7 | Replay compared with "naive recomputation" | **Partly** | G1 compares two implementations of the same masked setting. It never compares replay with the pruned-cache logits of B1 (K5). |
| 8 | "Every use is checked against the knockout oracle … the share of true damage explained … is itself reported" | RD §2; ARCH B5 | A promise to report | **Partly** | The share is reported but never gated. ARCH B5 points it to G6, which is fork B's Spearman ladder. It needs its own gate (K4). |
| 9 | A community is context-reading "if masking distant context makes it fail its own necessity test and collapses its activation" | RH H1; RD §4.2 step 4 | Definition | **Unsupported as a test** | The test cannot separate a reader from a unit downstream of a reader (W2). Use path-specific masking. |
| 10 | Thresholds are "pre-declared" | MP §3 | RD §6: "Thresholds are proposals"; MP §6 item 4 is still open | **Unsupported today** | Commit `configs/gates.yaml` with n and confidence-interval rules before Phase 0 (W8). |
| 11 | Function statistics need "one pass over a calibration corpus" | RD §4.6 | Cost table | **Understated** | "Active" is defined as passing a necessity ablation at t (RD §4.2 step 2). Neither the cost of finding activity nor a forward detector for it is budgeted (W9). |
| 12 | Hyperparameters are fixed on a split "disjoint from every reported benchmark" | RD §4.3; EP §1.7, §4.3 | Calibration corpus "disjoint from all benchmarks" (EP §4.2) | **Partly** | F, B and `top_heads` come from B5 on the oracle set, which contains RULER and LongBench. The dev split is regenerated RULER (W6). |
| 13 | "Community" appears in a claim only if community neurons *beat* random and unclustered neurons | EP §10; RH falsifiers | — | **Contradicted** by G6's "R5 ≥ R4 − 0.01" (RD §6) | Require R5 − R4 > 0, judged on the confidence-interval lower bound (W8). |
| 14 | Base → Instruct transfer is tested | RD §6 G2b | Necessity only, on the communities' own (base-model) prompts | **Partly** | Run all three tests on chat-format answer positions, with a random-neuron control (W4). |
| 15 | The analysis "distinguishes at least two method families by the functions they starve" | EP §10 | No test named | **Untestable as stated** | Name a permutation test with multiplicity control. Require a shuffled dictionary to fail it (W15). |
| 16 | Taking "max with the host" adds the reads the host misses | RD §4.3 | Design argument | **Unsupported** | A max of rank-normalised scores is a union of two rankers. Add generic-ensemble and random controls (W7). |
| 17 | C1's novelty is "the application" | NA §1, §4; MP §7 | KV-cache searches | **Partly** | The interpretability literature was not searched (NA §8 says so). Attention knockout and information-flow work are close (W14). |
| 18 | "No claim depends on label text" | NA §5 obj. 14 | Classes re-derived from measured dependence | **Supported (in design)** | — |

---

## 3. Issues

### 3.0 The owner's six risks and the six interpretability items: verdicts

Each item below gives a verdict and points to the full issue in §3.1–3.3.

**Owner risk 1 — Multi-hop paths. Verdict: KILLS unless measured and gated (K4).**

*Where damage can flow.* Under (0.2) the context K/V are frozen at their full-context values. Evicting (i, ℓ, g) therefore changes nothing at other context positions. Damage can enter only through the attention of *tail* positions, which are the question tokens, the template tokens, earlier answer tokens and t itself. It then reaches t in one of three ways:
- **(a) Direct.** Head (ℓ, h) at t feeds neuron inputs at t. B5 linearises exactly this path.
- **(b) Through t's own later layers.** The residual at t changes, which changes q_t and the attention pattern in layers above ℓ. RD §2 lists this as "Ignored".
- **(c) Relayed through another tail position.** The residual of a question token j changes, then j's K/V in later layers change, then t reads j.

*How much of C1 survives if most damage is relayed (paths b and c)?*
- **C2 survives**, but only if the question is replayed under the mask (owner risk 2).
- **The Rec_f tables partly survive.** Restoration at t does not care which path the damage took to reach f's neurons. Relayed damage that passes through f at t is still counted. Rec_f therefore remains a valid mediation measure at the answer position. It cannot see damage that bypasses f at t, nor communities that act at question positions, because "active" is defined at t only (RD §4.2 step 2).
- **The set F does not survive.** F needs a high direct-path *long-range* share (RD §4.2 step 4). A community fed by a relay reads question tokens, which lie within Δ of t. It therefore looks local and is excluded. F becomes the minority of direct readers.
- **The head map B does not survive.** On relayed reads it names the heads at t that read question tokens. The heads that actually read the context, at the question positions, are absent.
- **The query-side story at t does not survive.** If the reads happen at question tokens, "what the function asks for" at t is the wrong question.
- **Fork A inherits the error.** Its μ_f and Σ_f are collected at generation positions (RH H3), which are the wrong positions in this case. G4(a), "prompt-end", is the only probe of this, and it is indirect.
- **Net.** C1 reduces to "community mediation of damage at the answer position" plus C2. Both the title "functional read paths" and the thesis clause "through specific heads" would be unsupported.

*The measurement.* Use masks that depend on the query position:
1. D_t: mask only the attention edges into t.
2. D_tail: mask only the edges into tail positions other than t.
3. D_both: mask both.

Gate: D_t / D_both ≥ a pre-declared share (for example 0.5) on held-out contexts, per sub-task. Otherwise B5 moves to a multi-position attribution graph over the tail before F or B is built.

*Checks that can fail.*
- **Relay positive control.** In a synthetic two-hop task, the needle can reach t only through a question token (for example, a question naming an alias defined in the context). It must show D_tail ≫ D_t.
- **Direct positive control.** In a synthetic one-hop copy task, the answer can be read directly at t. It must show D_t ≈ D_both.
- If either control fails, the masks do not do what they claim.
- **Plumbing check only.** Under D_tail the B5 direct-path estimate at t is zero by construction, because nothing is masked at t. A non-zero value catches a mask-wiring bug. It is not a scientific test.

**Owner risk 2 — Oracle-to-harness equivalence. Verdict: not shown equivalent, and the default reuse leaks. KILLS unless fixed (K5).**

The two pipelines differ:
- B1, question hidden, does "compress context, then append question" (ARCH B1). The question's K/V are computed under the *pruned* cache.
- B3 prefills "context + target tokens" and keeps the "full-context K, V" (ARCH B3). Goodfire's `CachedTail` "replays only the target position" (GA §1.4). Reused as is, it puts the question in the cached prefix, so the question's K/V carry the evicted content.
- RH H2 extends `CachedTail` "to per-layer/per-group masks and multi-token targets". No file read says the question tokens are part of that replayed tail.

That leaked channel is exactly the relay path of risk 1. G1 compares replay with "naive recomputation" of the same masked setting, never with B1. The plan also never states which tokens may be masked in the question-visible regime, which target tokens are used, or whether any press compresses during chunked prefill. If one does, "context K/V computed under the full context" is false for that press.

**Owner risk 3 — FunctionSet leakage. Verdict: WEAKENS, and is fatal to the fork A claim if left (W6).**
- Only μ, Σ, π and c_n are promised to come from data "disjoint from all benchmarks" (EP §4.2).
- F, B and `top_heads` come from B5 on the oracle set, which holds "RULER sub-tasks, LongBench tasks" (EP §4.2).
- The dev split is "RULER regenerated with different seeds and templates" (EP §4.3).
- The fork A success criterion uses "the sub-tasks the host fails" (EP §10), which are chosen after seeing results.
- From memory, unverified: LongBench's multi-hop QA contexts are Wikipedia paragraphs, and the discovery corpus is 25% Wikipedia (GA §2.1).

**Owner risk 4 — Fork A's max(host, λ·function) after rank normalisation. Verdict: WEAKENS (W7).** With per-layer ranks, the max keeps the union of the top lists of two rankers, and λ sets the split. Gains may come from ensembling or diversification rather than from function conditioning. There are also internal inconsistencies:
- π_f is a prior probability, yet it sits inside a max.
- The organising equation sums over f (RD §2), but the score takes a max.
- Rank normalisation throws away calibration. Layers where no function reads anything still give their top-ranked "function" entries full weight.

**Owner risk 5 — Do communities beat a plain head-level account? Verdict: KILLS C1 as the lead contribution unless tested (K3).**

Under frozen context K/V, the head outputs at tail positions form a *complete* mediation basis by construction: restoring all of them recovers 100% of the damage. Communities have no such property. Head-level restoration is therefore the natural baseline, and it is cheap (1,024 query heads, or 256 KV groups).

The plan has no such baseline for C1:
- EP §8.6 tests "functions, not just heads" only through G5, which is fork A. If fork A drops, C1 has no head control at all.
- RH H1 compares the head map with retrieval-head lists only descriptively ("versus published retrieval-head lists").

Communities need not beat heads outright. Heads are complete, and one head restores a 128-dimensional vector per position, against a few scalars for a small community. What communities must show is explanatory power *beyond* heads.

If they add nothing beyond heads, the interpretability adds a relabelling. Communities become the downstream readout of retrieval or induction heads, and C1 collapses into the retrieval-head analysis of the cited head-role work. The gate (incremental R² given heads) and the null controls are in K3.

**Owner risk 6 — Gates G0–G8. Verdict: G3 KILLS (K1, K2) because it has no null and runs on the wrong dictionary; the others WEAKEN (W8).** Every loophole the owner listed is confirmed against the text:
- G3 selects context-reading communities and tests them on the same contexts.
- G6's "R5 ≥ R4 − 0.01" allows communities to score below unclustered attribution-selected neurons.
- G2b has no rule between 30% and 60%.
- No gate states n, or whether its threshold applies to the point estimate or a CI bound.

Additional holes:
- G0's tolerance grows without limit with the fp16 difference.
- G4 has no rule for the case where both (a) and (b) close the gap.
- G6's "or" gives two chances to pass.
- G5 evaluates on heads that the method itself selected.
- It is not stated whether G3's two criteria are joined by "and" or "or".

**Interpretability (a) — Is first-order attribution through softmax and SiLU valid at the scale claimed? Verdict: no for the entries that matter (W3).**
- Removing a high-α entry (a needle at a retrieval head) is a large perturbation. That is exactly where linear attribution through softmax fails. AtP* (Kramár et al., 2024; from memory, unverified) reports attention saturation as a false-negative mode of attribution patching.
- G1's "Spearman ≥ 0.7" over all entries is dominated by the near-zero knockouts that RH H2 itself predicts.
- Set-level eviction at 75% renormalises by 1/(1 − Σα removed). Attributions linearised at the clean point describe the clean computation, not the damaged one.

**Interpretability (b) — Zero-ablation versus mean-ablation. Verdict: WEAKENS (W5).**
- "Active" means passing a zero-ablation necessity test (RD §4.2 step 2), as in the source.
- Mean or resample ablation is only promised in reply to an objection (NA §5 obj. 12). No gate uses it.
- Necessity on single communities cannot see redundant backup circuits.
- In Rec_f the counterfactual is the evicted-cache activation, which is a good choice (§5).

**Interpretability (c) — Base-model communities on the Instruct model. Verdict: WEAKENS (W4).**
- G2b runs necessity only, on base-model web prompts.
- The KL thresholds of 0.7 and 0.2 were set on base-model web text. Instruct answer distributions on RULER are peaked.
- The hub list is "hard-coded for Llama; `configure()` clears them for other models" (GA §7). An Instruct model id may silently drop the hubs from the sufficiency tests.

**Interpretability (d) — Does "restore a community's activations under the evicted cache" measure what C1 says? Verdict: no (W1).**
- It is denoising (clean-into-corrupted) patching. It measures how much damage f *mediates*, not whether f is "starved" or whether f "reads".
- It is not additive across communities.
- Late-layer units recover KL whatever they read.

**Interpretability (e) — Is "context-reading community" well defined and testable? Verdict: not as written (W2).**
- Δ is never fixed.
- The causal criterion cannot separate readers from units downstream of readers.
- The attribution criterion is uncentred, and it is dominated by the sink token, because position 0 is the most distant position.

**Interpretability (f) — Selection bias in targeted discovery. Verdict: part of K1, and W10.** The pipeline selects four times before it reports concentration:
1. It discovers communities only on context-necessary positions.
2. It flags them by long-range share.
3. It certifies only the flagged ones.
4. It defines F on the oracle contexts.

Concentration is then reported on those same contexts, with no null pipeline. At 200k–500k prompts, against the source's 10M, the z ≥ 8 edge threshold also loses power, roughly as √n (reasoning).

---

### 3.1 KILLS THE PAPER

#### K1. G3, the gate that decides the programme, has no null, so its power is unknown; by my reasoning it is likely to pass by construction

**Where.** RD §6 G3: "Share of long-range input attribution carried by the top 10% of communities; KL recovered by restoring context-reading communities on a baseline's failures | ≥ 50%; ≥ 30% recovered on average | **programme falsified** → C2 only".

**Why it matters.** Six independent faults:
1. **Selection on the test set.** F is built from attribution and distant-context masking at "replayed target positions" (RD §4.2 steps 3–4) of the oracle set. G3 then measures concentration and recovery on the same contexts.
2. **Wrong denominator.** The share is computed among *communities*. Community sizes are heavy-tailed (2–128 neurons, median 4; GA §2.1) and three resolutions are pooled, so the top 10% can carry most of the attribution through size alone (reasoning; not measured). The question that matters is the share of *all* neurons' long-range input attribution.
3. **No null for recovery.** Late-layer neuron sets recover output KL whatever they read, because they sit close to the output. No size- or layer-matched random set, and no shuffled dictionary, is restored for comparison.
4. **"Failures" is undefined.** "A baseline's failures" has no definition, so the 30% average can be driven by a few cases.
5. **The two criteria are not joined.** The text does not say whether they combine with "and" or "or".
6. **No statistics.** No n and no CI rule.

**Fix.**
- Split the oracle set into halves A and B, stratified by sub-task, before anything is computed. Define F, B and Δ on A only, and evaluate G3 on B only.
- Use as denominator the long-range direct-path attribution to *all* neurons at t, with sink positions excluded (see W2).
- G3 passes only if both of the following hold, with the CI lower bound above a pre-declared margin:
  - On both criteria, communities beat:
    - Goodfire's shuffled dictionary, with size and layer span preserved;
    - size- and layer-matched random neuron sets;
    - attribution-selected unclustered neurons.
  - Communities add explanatory power beyond heads: incremental R² given heads (the K3 gate).
- State "and".

**Checks that can fail.**
- (i) The shuffled dictionary run through the same G3 code must fail. If it passes, G3 has no power.
- (ii) Known-answer positive control: the in-context-copy community (L23–L27, about 7 neurons; removing L23:6134 raises KL from 0.05 to 7.37, GA §2.2) must be flagged as context-reading on half A and must contribute recovery on half B. If it is not flagged, the flagging pipeline is broken.
- (iii) Run the targeted pipeline end to end on curveball-shuffled incidence. The "communities" it produces must fail flagging or G3.

#### K2. The deciding gate is sequenced on the wrong dictionary

**Where.**
- ARCH §7: Phase 0 builds "B4 (released only), B5 (pilot)" and decides G0–G8.
- MP §4 step 1.1: targeted Instruct discovery happens in Phase 1, weeks 5–10, *after* the decision meeting (0.13).
- GA §4.2: "1,859 of 1,941" released communities are local, and "Only 34 are labelled retrieval/computation", all on the base model.
- RD §6 G2b's failure route, "targeted discovery on Instruct before any community claim", needs a step that is scheduled after the decision it is meant to feed.

**Why it matters.** G3 decides "programme falsified" from at most a few dozen base-model units, discovered on web text at the final position. Either outcome misleads:
- A G3 failure "falsifies" the programme on units the paper would never use.
- A G3 pass licenses nothing about the targeted Instruct dictionary that Phase 2 actually loads into the FunctionSet.

Fork A's gates (G4, G5) have the same mismatch.

**Fix.** Move a minimal targeted discovery into Phase 0 (the low end of EP §9.4, about 50 V100-hours), or split the gate in two:
- G3-released: diagnostic only, with no falsification power.
- G3-targeted: decisive, run before Phase 2.

The forks must be re-gated on the dictionary they actually load.

**Check that can fail.** The Phase 2 FunctionSet must be the same artefact, by hash, as the one evaluated in the decisive gate. `gates.json` records the dictionary hash, and the evaluator refuses to emit a pass for a mismatched hash. Plant a fault by swapping in the released dictionary: the evaluator must refuse.

#### K3. C1 has no head-level baseline, and heads are a complete basis by construction

**Where.**
- EP §8.6: "Functions, not just heads, determine what is read | G5 key discrimination; head-weights-only control". This is fork A only.
- RH H1 Experiments: "head → community map versus published retrieval-head lists". This is descriptive.
- MP §3: "What the interpretability does … the explanation of baseline failures in C1".

**Why it matters.** Under (0.2), restoring the outputs of every head at every tail position recovers all of the damage. A head-level account is complete, cheap and already published as a concept (retrieval heads, DuoAttention, HeadKV; RH H1 "Closest work"). Unless communities explain variance that heads do not, the interpretability adds a renaming.

The concrete risk: context-reading communities may turn out to be the MLP readout of induction or retrieval heads (Olsson et al. 2022, from memory, unverified). The "functional account" would then be the head-role account plus labels.

**Fix.** Add a C1-level comparison that is gated independently of fork A. The **gate** is the incremental R² in item 1. Items 1 (matched-K part) to 3 are descriptive, because a head restores a 128-dimensional vector per position against a few scalars for a small community, so outright "beat at matched K" comparisons are unfair in dimension.
1. **Variance explained.** For each held-out (context, method, budget), compute the recovered share from the top-K heads (or KV groups) and from the top-K communities, for K ∈ {1, 4, 16}, as description. Report the cross-validated R² of predicting D_T(M) from each profile. **Gate:** the incremental R² of communities *given* heads, in a nested model.
2. **Method discrimination.** Accuracy of classifying the method family from the damage profile: heads versus communities versus random neuron sets, at equal dimensionality.
3. **Key discrimination within a head.** The conditional mutual information I(key attended; active community | head) from query-side attribution. If B is close to one-hot per head, communities are relabelled heads.
4. **Null dictionaries.** The shuffled dictionary, size- and layer-matched random sets, and attribution-selected unclustered neurons, in every C1 table.

**Check that can fail.** Pre-declare: incremental R² of communities given heads > 0, with the CI lower bound above a stated margin, on held-out contexts. The shuffled dictionary must *fail* the same test. If both pass, the test measures dimensionality, not structure. Record the shuffled-dictionary result as the control run.

#### K4. Multi-hop relays are neither measured before F and B are built nor gated (owner risk 1)

**Where.** RD §2: "Ignored: paths through later attention layers, and chains of more than one MLP hop … the share of true damage explained by these paths is itself reported, by layer." ARCH B5: "Share of true damage explained is reported per layer (G6)." G6 is the fork B reader ladder, not a C1 gate.

**Why it matters.** See §3.0, risk 1. F, B and the query-side analysis at t are blind to relays through question tokens, and fork A's statistics sit at the wrong positions. The quantity that decides whether the lead contribution's main objects are valid is only "reported", after the objects have been built.

**Fix.** Make the relay measurement the first B5 deliverable:
1. Use the query-position-specific masks D_t, D_tail and D_both from §3.0, per sub-task and layer band, on held-out contexts.
2. Compare B5's linearised direct-path estimate with the exact D_t. The gap measures path (b) plus non-linearity.
3. If D_t / D_both falls below the pre-declared share, extend B5 to a cross-position attribution graph over all tail positions. Context entries are the source nodes and communities are evaluated at every tail position, as in neuron-circuit and attribution-graph work (RH H1 "Closest work"). Only then build F and B.

**Checks that can fail.**
- **Relay positive control.** A synthetic two-hop task, where the needle can only reach t through a question token (for example, a question that names an alias defined in the context), must show D_tail ≫ D_t.
- **Direct positive control.** A synthetic one-hop copy task must show D_t ≈ D_both.
- If either fails, the masks are not doing what they claim.
- **Plumbing check only.** Under D_tail the direct-path estimate at t is zero by construction, because nothing is masked at t. A non-zero value only reveals a wiring bug.

#### K5. The oracle is not shown equivalent to the harness, and the default reuse leaks (owner risk 2)

**Where.** RH (0.2): "context K/V computed under the full context and then masked (the standard post-prefill setting)". ARCH B1: question hidden means "compress context, then append question". ARCH B3: "context + target tokens" → "prefill once, keep full-context K, V". GA §1.4: `tail.py` "replays only the target position". RD §6 G1: "Mask-aware replay vs. naive recomputation".

**Pre-empting the rebuttal.** RH H2 does plan to extend `CachedTail` "to per-layer/per-group masks and multi-token targets". No file read says the question and template tokens belong to that replayed tail and are recomputed under M. No gate checks it.

**Why it matters.** In the question-hidden regime, B1 computes the question tokens' K/V under the pruned cache. A naive B3 freezes them at full-context values, which leaks the evicted content to t through exactly the relay channel of K4. The oracle then under-measures damage, most of all on retrieval and multi-hop sub-tasks, and every gate (G3–G6) and every C2 ranking inherits the bias.

Further mismatches the plan never pins down:
- Which tokens are maskable in the question-visible regime.
- Teacher-forced 16-token targets versus free-running greedy generation (W13).
- Position-id handling after pruning.
- Whether any press compresses during chunked prefill. If one does, the context K/V for that press are not "computed under the full context".

**Fix.**
- Specify that the replayed tail is the question, the template and the target tokens, recomputed under M at every layer, for each regime.
- Add an equivalence gate, G1b. For the same keep-mask, B3's logits at every target position must match B1's pruned-cache, teacher-forced logits to KL < 1e-3 (fp32 accumulation). Run it on 50 contexts × 3 presses (one of them chunked, if any is) × 2 regimes.

**Checks that can fail.**
- Planted fault 1: freeze the question's K/V at full-context values in B3. G1b must fail on the needle sub-tasks.
- Planted fault 2: re-index position ids after pruning in one pipeline only. G1b must fail.
- The clean implementation must pass. Record both outcomes.

---

### 3.2 WEAKENS IT

#### W1. Rec_f is clean-restoration mediation, not "starvation"; "decomposition" overstates it

**Where.** RH H1: "restore C's activations to their full-cache values while running under M and measure the recovered share". MP §3: "a decomposition of every method's damage by function". RD §4.2 step 6: "which functions each method starves".

**Why it matters.**
- Denoising patching measures whether restoring a component is *sufficient* to undo damage. It does not show that the component is the one that lost its input (Heimersheim & Nanda / Zhang & Nanda on activation-patching practice, from memory, unverified).
- Rec_f is not additive. Redundant backups each recover everything, so the sum exceeds 1. Components in series double-count.
- Output-proximal neurons recover KL whatever they read.
- With 16 target tokens, the plan does not say whether restoration happens per position or jointly.
- Communities cover about 10% of prompts on the base model (GA §2.2). Coverage of RULER answer positions is unknown, so "every method's damage" may be mostly residual.

**Fix.**
- Report, per cell: the joint Rec_F, Σ_f Rec_f, the residual 1 − Rec_F, and the coverage, meaning the share of D_T that falls at positions with at least one active member of F.
- Report the activation change Δa_f under M alongside Rec_f, to measure starvation directly.
- Use "mediation profile", not "decomposition", unless a Shapley-style attribution with a completeness check is computed.

**Checks that can fail.**
- (i) Wrong-context restoration. Restore f's activations from a *different* context's full-cache run. Rec must drop to about 0 or below. If it stays high, restoration is injecting generic activation statistics rather than undoing damage specific to this context.
- (ii) Layer-matched random neuron sets restored at the same layers must recover less than f by a pre-declared margin.

#### W2. "Context-reading community" is not well defined or testable as written

**Where.** RH H1: "a community is context-reading if masking distant context makes it fail its own necessity test and collapses its activation". "Context dependence … share of its members' input attribution that arrives through (1.1) from positions more than Δ back". Δ is never fixed. RH H1: B = "mean absolute attribution through each head".

**Why it matters.**
1. **Downstream units pass the test.** Context-necessary positions change their prediction when distant context is masked (KL ≥ 0.7, by construction). So any community whose job depends on the predicted token fails "its own necessity test" under masking, and its activation collapses. A lexical unit firing after a retrieved vowel-initial entity is an example (the "an"+vowel community, GA §2.2). The test cannot tell a reader from a unit downstream of one.
2. **(1.1) measures presence, not removal.** It attributes α·W_O·v, but the removal effect is α/(1−α)·W_O(v̄ − v) (RH (0.1)). An entry whose value matches the attended mean scores high on (1.1) and yet costs nothing to remove.
3. **The sink may dominate.** Position 0 is the most distant position. Attention sinks carry large attention mass (Xiao et al. 2023, from memory, unverified). The plan itself protects sinks in eviction (RD §4.5), which suggests it expects them to matter. Any "share from positions more than Δ back" may therefore be largely a sink metric unless sinks are excluded (reasoning).
4. **Absolute values inflate.** Mean *absolute* attribution inflates heads whose large contributions cancel.

**Fix.**
- Use path-specific masking (path patching; Goldowsky-Dill et al. 2023 and Wang et al. 2022, from memory, unverified). Mask distant context only on the attention edges into f's direct-path heads at t, keeping every other edge clean. A *reader* fails under path-specific masking. A unit that is *downstream only* fails under global masking but not under path-specific masking.
- Use attributions centred at the (0.1) baseline.
- Exclude sinks. Pre-declare Δ. Use signed aggregates, with absolute values only as a secondary statistic.

**Checks that can fail.**
- (i) Replace distant values with their attention-weighted mean. The centred long-range share must drop to about 0. An uncentred (1.1) will not drop, which demonstrates the bias.
- (ii) Recompute the share with the first 4 positions excluded. A change above a pre-declared bound means the metric is measuring the sink.
- (iii) A known downstream-only unit must *not* be classified as context-reading under path-specific masking.

#### W3. First-order attribution fails exactly on the entries that matter

**Where.** RD §4.1 step 4: a dense map from "∂NLL/∂β_e at β = 1 for gates β_e on attention probabilities". RD §6 G1: "Spearman ≥ 0.7". RD §2: "First-order: through the softmax, through SiLU, and through the renormalisation".

**Why it matters.**
- Removing a high-α entry (β from 1 to 0) is a large perturbation. Linear estimates through saturated softmax give false negatives (AtP*, Kramár et al. 2024, from memory, unverified).
- A gate on post-softmax probabilities without renormalisation does not model eviction, which renormalises.
- Spearman over all entries is dominated by the near-zero mass that RH H2 itself expects ("Single-entry damage ≈ 0 almost everywhere").
- The attributions behind F and B are linearised at the clean point. At 75% removal the network sits at a different operating point.

**Fix.**
- Report agreement separately on the top 1% of entries by exact damage: precision@k and Spearman within that stratum.
- Use gates consistent with (0.1), or a logit-space gate.
- For set-level attributions, integrate gradients along β from 1 to M, with a completeness check.

**Checks that can fail.**
- (i) Completeness. The IG attributions must sum to the exact change in D within a pre-declared tolerance.
- (ii) Plant the renormalisation-free gate, or a sign flip. Top-1% agreement must fall below the threshold. If it does not, the stratified test has no power.

#### W4. Base-to-Instruct transfer is under-tested

**Where.** RD §6 G2b: "≥ 60% pass necessity on ≥ half their prompts". GA §7 on hubs: "hard-coded for Llama; `configure()` clears them for other models". MP §7: "How hub neurons are computed for a new model in the released code" is not covered.

**Why it matters.**
- Necessity alone is weak: any set of high-attribution neurons passes it. The source certifies with three tests (GA §2.1).
- The prompts are base-model web text, not chat-format answer positions.
- The KL thresholds were not recalibrated for peaked Instruct distributions.
- If the Instruct model id triggers `configure()`, the hubs vanish from sufficiency tests without warning.
- Prior evidence that base features transfer to chat models exists (Kissane et al. 2024, from memory, unverified), but it concerns SAEs, not neuron communities.

**Fix.**
- Run necessity, sufficiency and layer-necessity on chat-format RULER and LongBench answer positions.
- Pin the hub list explicitly.
- Set the KL thresholds by matching null distributions (random sets) between the base and Instruct models.
- Add a coverage gate: the share of context-necessary answer positions with at least one certified active community.
- Fill the 30–60% hole (W8).

**Check that can fail.** Size- and layer-matched random sets of high-attribution neurons must pass necessity at a rate lower than communities by a pre-declared margin. If they pass at the same rate, "transfer" only means "important neurons matter".

#### W5. Zero-ablation defines "active", and the activity criterion cannot see redundancy

**Where.** RD §4.2 step 2: "Community C is active at t if it passes necessity there". GA §2.1: zero-ablation. NA §5 obj. 12: "add mean-ablation". No gate uses mean-ablation.

**Why it matters.**
- Zeroing many SwiGLU neurons at once is off-distribution (Zhang & Nanda 2023 on ablation choice, from memory, unverified).
- Redundant backup circuits (the backup name movers of IOI, from memory, unverified) each fail necessity individually, so both drop out of "active" and C1 under-counts retrieval mechanisms.

**Fix.**
- Make resample-ablation the primary activity criterion, with zero-ablation as secondary.
- Run joint ablations for community pairs that share heads in B.

**Check that can fail.** Pre-declare that the Jaccard similarity between the active sets under zero and resample ablation must be ≥ 0.5. If it is lower, "activity" is an artefact of the ablation choice and C1 tables must be reported under both.

#### W6. FunctionSet leakage (owner risk 3)

**Where.** EP §4.2: the oracle set contains "RULER sub-tasks, LongBench tasks". Only the calibration corpus is "disjoint from all benchmarks". EP §4.3: "RULER regenerated with different seeds and templates". EP §10: fork A must improve "on the sub-tasks the host fails". GA §2.1: the discovery mix is 25% Wikipedia.

**Why it matters.** F (which functions), B and `top_heads` are chosen where they will be evaluated, so the C1 tables and the fork A gains are both optimistic. Sub-tasks chosen after seeing the results invite selective reporting.

**Fix.**
- Write a data-flow table: every object (F, B, `top_heads`, π, μ, Σ, c_n, λ, |F|, m, T) mapped to the pool it is estimated on.
- Use three disjoint pools: estimation (web text plus a synthetic retrieval generator that is *not* RULER), dev, and evaluation.
- Name the target sub-tasks in `gates.yaml` before any fork A run.
- Run a 13-gram deduplication of the discovery and calibration corpora against LongBench contexts.

**Check that can fail.** Build a leave-one-benchmark-family-out FunctionSet, estimated with no RULER-generator data, and evaluate on RULER. Claim only that number. As a sensitivity check, plant RULER test items into the estimation pool. If the reported gain rises materially, the headline was leakage-sensitive, and this must be reported.

#### W7. Fork A's combination rule is ad hoc and confounded with ensembling (owner risk 4)

**Where.** RD §4.3: $s(e)=\max(\tilde s_{\text{host}}(e),\ \lambda\,\tilde s_A(e))$ with "per-layer rank normalisation". Also "*max with the host* — the function terms are meant to add reads the host misses". RD §2's organising equation sums over f.

**Why it matters.**
- A union of two rankers can gain at high compression through diversification alone, which may rescue needles (reasoning). The plan cites a related result: with the prompt protected, random eviction matches the strongest baseline on reasoning (arXiv:2609.03430, abstract only, per RH H8).
- π_f, a prior probability, inside a max is neither an expectation nor a worst case.
- The organising equation and the score disagree.
- Per-layer ranks force equal per-layer influence and discard calibration.
- A max over |F|·m terms biases upwards for high-variance keys, so |F| interacts with λ.
- EP §8.5 lists "max over functions vs. sum; max with host vs. additive" as ablations, which is good. None of them separates function conditioning from ensembling.

**Fix.** Choose one of two principled forms:
- An expectation: a sum weighted by π, with calibrated magnitudes.
- A worst case: a max without π.

Alternatively, calibrate both scores to P(exact damage > τ) on the dev pool with isotonic regression, and combine them as a probabilistic OR.

**Check that can fail.** Two generic controls, each with λ tuned by the same procedure:
- max(host, λ·*random*);
- max(host, λ·*a second published scorer*, for example KeyDiff or SnapKV).

Neither may match fork A's gain on the pre-declared sub-tasks. If either does, the gain is diversification, and the "function-conditioned" claim fails.

#### W8. Gate loopholes, contradictions and missing statistics (owner risk 6)

**Where, and what is wrong.**
- **G6** (RD §6): "for a *community* claim R5 − R3 ≥ 0.03 and R5 ≥ R4 − 0.01". This contradicts EP §10 ("only if community neurons beat random and unclustered controls") and the RH falsifier ("R5 does not beat R3 and R4 → the word 'community' cannot appear"). G6's "R2 − R1 ≥ 0.05 overall *or* ≥ 0.10 in layers 0–15" gives two chances to pass.
- **G2b**: no rule between 30% and 60%.
- **G0**: "or within the fp16-vs-fp32 difference plus 1.0 if that is larger". A broken fp16 run, say 10 points off, widens the tolerance to 11 points and G0 passes.
- **G4**: there is a rule when only (a) closes the gap, but none when both (a) and (b) do.
- **G5**: "on context-reading heads", which are selected by the method under test.
- **G2a**: its failure action only switches to an fp32 tail. Nothing stops.
- **All gates**: ARCH §8 fixes three seeds for stochastic parts, and B7 computes paired bootstrap CIs, but no gate says whether its threshold applies to the point estimate or a CI bound. None states its n beyond "≈300 contexts". There is no multiplicity control across about 20 sub-criteria.
- **"Interpretability consistency"** (EP §7), the stability of F across data halves, has no threshold.

**Fix.**
- Decide every gate on the CI lower bound (or upper bound, for "≤" criteria), with n set by a power calculation for the stated margin, and with Holm correction within a gate.
- Fix G6 to R5 − R4 > 0 (lower bound) and drop the "or".
- G2b: between 30% and 60%, the community claim waits for targeted discovery.
- Cap G0's tolerance at an absolute value (for example 2 points). Make fp16 safety a separate pass/fail.
- G4: if both close the gap, the decode-step premise is undetermined and fork A is not motivated by it.
- Add a stability gate: Jaccard similarity of F across halves ≥ a pre-declared value.

**Check that can fail.** Run the gate evaluator on a planted null bundle: shuffled dictionary, random scorer, randomly permuted oracle labels. *Every* gate must fail. Record the run. A gate that passes the null has no power.

#### W9. Fork A's activity labels are uncosted, and Σ_f has no sample-size floor

**Where.** RD §4.6: function statistics need "one pass over a calibration corpus". RD §4.2 step 2: activity means "passes necessity there". RD §4.3: "context-reading positions are rare inside any one prompt". EP §4.2: the calibration corpus is about 5M tokens. RH H3: "full covariance".

**Why it matters.** The cost is either large or the method rests on an untested component:
- **Labelling activity by necessity.** 5M positions × 32 functions is about 160M ablation replays. That is about 900–1,800 V100-hours (my estimate, reasoning). That cost is absent from EP §9.3.
  - Inputs borrowed: RH H2's estimated throughput for single-entry knockouts at 8k with 16 target tokens (25–50/s, itself unmeasured), and the top of |F| ≈ 8–32 (ARCH B5).
  - A single-position necessity replay may run faster, so read this as an upper-range estimate.
  - It is large in any case, and unbudgeted.
- **Labelling activity with a forward detector.** Forward detectability is G8's untested prerequisite, and G8 is not a prerequisite for fork A.
- **Σ_f is under-sampled.** Each Σ_f (128×128, about 8.3k free parameters per function and head) is estimated from rare positions. Noise in the quadratic term inside an exponent is amplified.

**Fix.** Either budget necessity-labelled activity on context-necessary positions only, or make G8 (detector AUROC ≥ 0.8) a prerequisite for fork A. Use shrinkage covariance (for example Ledoit–Wolf) and a minimum n per (f, head).

**Check that can fail.** The held-out log-likelihood of queries under full Σ_f must beat diagonal and shrunk Σ. If it does not, drop the full Σ.

#### W10. Targeted discovery: loss of power and stacked selection

**Where.** EP §9.4: 200k–500k prompts versus the source's 10M (GA §2.1). Thresholds "count ≥ 5 and z ≥ 8" (GA §2.1). The pipeline is: discover on context-necessary positions, flag by long-range share, certify flagged only (ARCH B4).

**Why it matters.**
- With 20–50× fewer prompts, a fixed effect size yields z-scores roughly √20–√50 ≈ 4.5–7× smaller (reasoning). Either far fewer communities survive z ≥ 8, or the thresholds are retuned, which is a researcher degree of freedom.
- Selecting at every stage on context reading, then reporting "concentration", is circular without a null pipeline. GA §2.3 already records "sensitive to the data used to construct the graph, as well as to the resolution threshold".

**Fix.**
- Pre-declare the thresholds.
- Calibrate power by running the targeted pipeline on the *base* model at the same n, and report the fraction of released communities recovered.
- Report the flagged rate on non-context-necessary positions as a comparison.

**Check that can fail.** The full pipeline on curveball-shuffled incidence must yield no certified, flagged communities (K1-iii). The flagged rate on non-context-necessary positions must be lower by a pre-declared margin.

#### W11. Oracle length cap versus the claims it explains

**Where.** RD §6 runs Phase 0 on "RULER-4k/16k subsets". EP §4.2 and ARCH B3 cap the oracle at "contexts ≤ 8k". EP §8.4 makes method claims at 16k.

**Why it matters.** RULER-16k contexts cannot enter the oracle. C1's explanation of failures at 16k is extrapolated from at most 8k.

**Fix.** State the 8k scope in C1. Run the key C1 tables at 4k and at 8k.

**Check that can fail.** If the per-function damage profile changes between 4k and 8k by more than a pre-declared distance, no 16k explanation may be claimed.

#### W12. The second model breaks the "exact linear" query side (local source, transformers v5.8.1)

**Where.** RD §2: "Exact: the decomposition of an attention *logit* over upstream writes". EP §8.3 step 5: C1 replication on Qwen3-8B or Qwen2.5-7B-Instruct.

**Why it matters.**
- `modeling_qwen3.py`, lines 248–264, applies `q_norm`/`k_norm` (per-head RMSNorm) to the query and key before RoPE. Exactness therefore needs a second set of frozen per-head scales.
- `modeling_qwen2.py`, lines 200–202, sets `bias=True` on `q_proj`, `k_proj` and `v_proj`. A constant term in q and k is attributable to no upstream unit.
- Llama uses `bias=config.attention_bias`. Its value in the Llama-3.1 config was not checked here.
- This affects the second model only.

**Fix.** State exactness per architecture. For Qwen2.5, report the share of each logit carried by the bias.

**Check that can fail.** Per head, the upstream contributions plus the bias must reproduce the logit to fp32 tolerance. The check must fail if `q_norm` is left unfrozen (plant this fault).

#### W13. Teacher-forced 16-token KL is not task damage

**Where.** EP §4.2 ("16 target tokens each"). RH H2 failure mode: "validate that oracle-optimal keep-sets also score well end-to-end". This is listed as a failure mode, not gated.

**Why it matters.** C2's "causal fidelity" may not track accuracy under free-running generation.

**Fix.** Make it a gate.

**Check that can fail.** Across methods and budgets on held-out contexts, the rank correlation between D_T(M) and end-task score must be ≥ a pre-declared ρ. If it is not, C2 rankings may not be presented as task-relevant.

#### W14. Novelty has not been checked against the interpretability literature

**Where.** NA §8: "The mechanistic-interpretability literature was not surveyed". MP §7 says the same.

**Why it matters.** The following are close to the plan's oracle and to C1 (all from memory, unverified):
- **Attention knockout** (Geva et al., "Dissecting Recall of Factual Associations", 2023) blocks attention edges from chosen positions at chosen layers to trace information flow. That is the oracle's intervention at (position, layer) granularity, and its findings include relays through the subject's last token, which is directly relevant to K4.
- **Information-flow routes** (Ferrando & Voita, 2024).
- **Path patching.**
- **Induction and retrieval heads.**

**Fix.** Run a logged search of these before any "first" (NA §7). Record Blocked and Stopped rows, as NOTES does for the KV-cache searches.

**Check that can fail.** This is a search, not a test. The search log must list the queries, the sources opened and the sources blocked. A "first" sentence must stay within what was opened.

#### W15. C1's success criterion cannot be tested as stated

**Where.** EP §10: "the damage decomposition distinguishes at least two method families by the functions they starve, with causal restoration confirming it".

**Why it matters.** The table has |F| × 13 sub-tasks × ≥12 methods × 2 budgets cells. Some pair of families will "differ" by chance.

**Fix.** Use a pre-declared permutation test on method-family labels over Rec_f profiles, with FWER control, an effect-size floor and the families named in advance.

**Check that can fail.** The shuffled dictionary must *fail* the same criterion. If it passes, the criterion measures noise.

---

### 3.3 COSMETIC

- **C1. Inconsistent definition of B.** RH H1 defines B as "mean absolute attribution through each head" without naming the side. ARCH B5's diagram derives it from the query side ("QS → HM"), while context dependence uses the value side. Pick one and justify it for fork A's use of B.
- **C2. Thresholds called "pre-declared" before they are.** MP §3 says "pre-declared thresholds", but RD §6 says "Thresholds are proposals" and MP §6 item 4 is open. Do not use "pre-declared" until `gates.yaml` is committed.
- **C3. "Exact" is overused.**
  - (1.1) carries κ, so it is first-order for activations.
  - RH calls (0.1) "Exact effect of evicting one entry", which is true only with q, k and v frozen at that layer.
  - RD §2 lists the renormalisation in (0.1) under "First-order".

  Make these three statements agree.
- **C4. The thesis opens with a tautology.** In the post-prefill setting, being read is the only channel by which an entry can matter, so the first sentence of the thesis cannot be false. Lead with the falsifiable clause.
- **C5. Numbering.** NA §5 lists objection 18 before objection 17.
- **C6. G3's failure label overstates.** "Programme falsified" on the released base-model dictionary falsifies only that dictionary (K2).

### 3.4 Further issues beyond the owner's list (index)

| Issue | Severity |
|---|---|
| K2: deciding gate sequenced on the released base dictionary | KILLS |
| W9: activity labels for μ_f/Σ_f uncosted; no sample-size floor for Σ_f | WEAKENS |
| W10: power loss at 200k–500k prompts | WEAKENS |
| W11: oracle capped at 8k, claims at 16k | WEAKENS |
| W12: Qwen3 `q_norm`/`k_norm` and Qwen2.5 q/k/v bias break the "exact" query side | WEAKENS |
| W13: teacher-forced KL not gated against task score | WEAKENS |
| W14: interpretability prior art (attention knockout, information-flow routes, path patching) not searched | WEAKENS |
| W15: C1 success criterion untestable | WEAKENS |
| C1–C6 | COSMETIC |

---

## 4. Five questions a real reviewer will ask

1. What fraction of the exact oracle damage does your direct-path decomposition at the answer position explain, and how much is relayed through question tokens? Answer per sub-task and layer band, on held-out contexts.
2. Given head-level restoration, which is complete by construction, how much eviction damage do communities explain *beyond* heads and retrieval-head lists, on held-out contexts? What does a shuffled dictionary score on the same test?
3. Is your context-reading set defined on the same contexts on which you report concentration and recovery? What is the null distribution of "top-10% share" under size-preserving shuffles?
4. With question tokens recomputed under the mask, does your masked-replay oracle reproduce the pruned-cache logits of your end-to-end harness?
5. Why should final-position communities, discovered on base-model web text, be the functional units of the Instruct model on chat-format RULER prompts? Do your conclusions survive resample-ablation and redundancy-aware joint ablations?

---

## 5. What is strong

- **The novelty audit is honest.** NA §3–§7 separates the attribution technique (credited to Arora et al. and to attribution graphs) from its application. It also lists "Claims we must not make". Few plans do this.
- **The method is gated and framed for failure.** Thresholds are to be committed to `configs/gates.yaml` before results (ARCH B7). The outcome map sets fallback papers in advance, and negative results are promised in the paper (EP §10).
- **The reader ladder R0–R7** (RH H4) is a well-designed ablation that isolates each ingredient, once G6 is fixed.
- **Fork A's proxy controls** (RD §6: an offline Gaussian, a long-range-only Gaussian, query clusters, head weights only) are the right adversaries for "function conditioning".
- **G4's split** into realised prompt-end versus decode-step attention is a sharp diagnostic. It already partly probes the relay question.
- **The restoration counterfactual is the evicted-cache activation, not zero.** That is a more natural baseline than the zero-ablation in the source.
- **Keep-set damage is measured by exact replay** rather than a first-order proxy, and G1 at least checks the first-order map.
- **Writer-side signatures (H6) are tested once with a pre-declared stop.** Nothing is built on an unsupported story.
- **Logging and reproducibility discipline** (ARCH B1, §3) reflects real lessons from the lost v1 logs.

---

## 6. If you change three things

1. **Make the oracle match the harness, and measure relays before building F or B.**
   - Replay the question, template and target tokens under M in B3.
   - Add the B1-versus-B3 equivalence gate, G1b. It must fail on two planted faults: clean question K/V, and shifted position ids.
   - Run the query-position-specific masks (D_t, D_tail, D_both). Use two positive controls that can fail: a synthetic two-hop task must show D_tail ≫ D_t, and a one-hop copy task must show D_t ≈ D_both.
   - If D_t / D_both is below the pre-declared share, extend B5 to a cross-position attribution graph over the tail before anything is called a "read path". (K4, K5)
2. **Give C1 its own adversaries and make G3 able to fail.**
   - Define F, B and Δ on oracle half A, and test on half B.
   - Use as denominator all neurons' long-range attribution, with sinks excluded and attributions centred.
   - Gate a community claim on two conditions, each with the CI lower bound above a margin:
     - Incremental explanatory power beyond heads (cross-validated incremental R² given head-level restoration, which is a complete basis by construction). Matched-K head comparisons are reported as description only.
     - Communities beat every null: Goodfire's shuffled dictionary, size- and layer-matched random neuron sets, attribution-selected unclustered neurons, and wrong-context restoration.
   - Include the in-context-copy community as a known positive.
   - Align G6 with EP §10. (K1, K3, W1, W2, W8)
3. **Fix the data flow, the statistics and the sequencing.**
   - Write one data-flow table. No RULER or LongBench item may be used for F, B, `top_heads`, π, μ, Σ or λ. Evaluate fork A with a leave-one-benchmark-family-out FunctionSet. Name the target sub-tasks in advance.
   - Give every gate an n, a CI-bound rule and multiplicity control. Close the G2b, G0 and G4 holes. Require the gate evaluator to fail a planted null bundle.
   - Run a minimal targeted Instruct discovery inside Phase 0, or demote G3-released to a diagnostic, so that the deciding gate runs on the dictionary the paper loads, checked by hash. (K2, W6, W8)
