# Recommended Direction

Date: 2026-11-20; revised 2026-11-21 (Stage 5) from `paper/review/S5_CHANGE_SPEC.md` (S5). Notation
follows `RESEARCH_HYPOTHESES.md` §0. Everything here is a plan; no experiment has been run.
Statements about benefit are hypotheses. The Stage 1–4 reviews cited here (`paper/review/S1_*` to
`paper/review/S4_*`; issue ids such as "S2 M14") are in-project AI readings, not peer review.

---

## 1. Recommendation

**Build the paper as an audit of question-hidden eviction damage: first why selection still fails
after the strongest rival repairs, then where the remaining damage is mediated. No method fork
decides the paper.**

> **Thesis.** *A two-axis audit of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct.*
> - **Axis 1 — why selection fails.** After the strongest training-free repairs (token-level span
>   propagation; head-level offline budgets, LU-KV; KVzip+ scoring normalisation), is the
>   remaining damage (a) not recovered by an answer-aware subset keep-set search at that budget,
>   (b) recoverable only by a selection that knows the question, or (c) recoverable and missed for
>   other reasons? A search gives a lower bound on recoverability: it can show that damage is
>   recoverable, never that no subset recovers it.
> - **Axis 2 — where the recoverable remainder is mediated.** By head-output directions; by MLP
>   neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
>   (diffuse).
> - A pre-registered two-sided test with planted organisms and nulls decides; every outcome is
>   reportable. The word "community" appears only if the coverage screen (G2) passes.
> - Stated prior (from verified public cells, not V100 fp16): the most likely 4k answer is "rival
>   accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench.

This thesis is the Stage 4 council's decision (an in-project AI reading, not peer review), adopted
as the default; owner sign-off is pending (`MASTER_RESEARCH_PLAN.md` §6). Axis 1(a) carries the
lead's correction to the council's wording: a search can only show recoverability, so (a) is
stated as "not recovered by the search", not as a property of every subset. The stated prior is
not the verdict: "rival accounts suffice" is declared only after the pre-declared move (§4.2a), and
only if at least one task family has reachable n and, in every such family, the 95% CI upper bound
of the best-rival residual is ≤ floor + trigger margin, at 4k and after the move; if no family has
reachable n, the verdict is "inconclusive" (S5 §10.1 R18, amended by §10.2 R43; the interval is
read on half B of pool G, §4.2a; §10.3 R56). At 4k alone "no
residual above the floor" triggers the move, not the verdict (S5 §10.1 R18).

| | Contribution | Status |
|---|---|---|
| **C1** (lead) | The two-axis audit above: rival-repair residual (Axis 1, §4.2a) and the two-sided, dimension-matched mediation test (Axis 2, §4.2b) | analysis; publishable on every branch |
| **C2** (instrument) | Segment-aware oracle certified equal to the physical-pruning harness (G1b), and entry-granular causal labels with set-level tests (§4.1), over the score set of §7 | instrument; no "largest" |
| **Rival-repair table** | Strongest training-free repairs of question-hidden eviction on one model family, with per-sub-task residuals | result; candidate for an early workshop paper |
| C3 (fork A) | **Withdrawn as specified** (S2 M14; §4.3). A successor only if it beats LU-KV + EA under both budget modes | withdrawn |
| C4 (fork B) | Neuron-mediated path in output-aware scoring (§4.4) | optional, deprioritised; deferred, not in Phase 0 |

A go/no-go pilot (Phase 0, §6) decides which readings each axis may report and which venue is
targeted. Every branch of C1 is reportable; none depends on a method fork.

**Venue.** NeurIPS 2027 main track only if the Phase 0 trigger holds: on fresh-seed pool G under
V100 fp16 (the best rival selected on half A, the trigger residual read on half B, outside the
reserved slices; S5 §10.3 R56), (i) the best-rival residual exceeds the measured noise floor in
≥ 2 task families with reachable n, (ii) Step 0 shows the residual is recoverable by a subset
keep-set, (iii) a testable neuron arm remains. Otherwise TMLR (best fit), ICLR 2028 (late Sept
2027, estimated) with 16k / LongBench and a second model family, and an ICML 2027 workshop paper
from the rival-repair table plus the coverage measurement. The residual's endpoint and unit
(per-sub-task task-score points or per-item answer-token ΔNLL), the noise floor's definition and
measurement procedure, and the form of the per-item ΔNLL margin relative to the floor are unset
(set by the owner in a flagged commit before the floor is measured, Phase 0 week 2: the week-1
gates commit; S5 §10.2 R44, §10.3 R51). The other trigger rules — the margin above the noise
floor; how "reachable n" (= n_max from the pool-G power pilot, §4.2b) is computed from the power
pilot, including the power rule (target power, α, effect size) and the per-item ΔNLL margin that
decides which items count toward n; the Axis-2 item set and the rule for cells whose best rival B3
cannot label (S5 §10.3 R52); what counts as a "testable neuron arm"; what counts as a task family
(lead proposal: RULER's own task categories, from memory, to be checked against the RULER paper);
how cells are aggregated for item (ii); whether a residual that appears only after the
pre-declared move counts for item (i) — and, declared with them, the order of the pre-declared
move (§4.2a) are unset (set by the owner in a flagged commit before the G4-residual pilot runs,
Phase 0 week 3). The pilots supply the values. Reachable n (= n_max) is the value computed under
these rules from the pilots: unset (set by the owner in a flagged commit before the decision
meeting, Phase 0 week 5); pool P's n_max is that signed value. The decision meeting only applies
the rules (S5 §10.1 R19, R20; §10.2 R40, R42, R44; §10.3 R51, R52), reading each trigger item once, at the signed
n (S5 §10.3 R57); a trigger that cannot be evaluated has not held (S5 §10.3 R60). Novelty 4/10;
main-track odds ≈ 10–20% overall (judgement of the Stage 4 council, not data).

**Novelty.** Two parts of the old C1 are cited, not claimed (labels from
`paper/review/S1_LITERATURE_REPORT.md` §3): C1a, context-reading neurons linked across positions to
heads (Cammarata's *Already Clean* essay; Tigges et al., *Neurons as an Interpretable Basis*; Neo
et al., arXiv:2402.15055), and C1b_i, exact neuron-level value- and query-side attributions (Arora
et al., arXiv:2601.22594; *Every Component Is a Lookup*, arXiv:2605.23393; Anthropic's attribution
graphs). The one distinctive element is a restoration-based decomposition of KV-eviction damage
over neuron units vs heads vs same-space subspaces — not found within reach (moderate confidence);
four close OpenReview papers and Afterglow's full text are unread (the blocked-source list is in
§8). The wording allowed in the paper is in §8.

**Why not the alternatives.**
- *The existing SubKV (attention-graph communities).* Concurrent work covers each ingredient
  (CommunityKV, PRKV, ChunkKV), a published decomposition credits the scorer and not chunk
  structure, and it needs more memory than the cache it compresses. Kept in the appendix only (v1,
  re-run once in the new harness; §7).
- *"Tokens activate communities → keep for coverage."* A community firing at a token explains that
  token's own prediction, not whether it will be read later. No supporting evidence; a published
  template exists in vision. Tested once (H6, gate G7, now outside Phase 0), expected to be
  rejected.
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

Community-level objects enter the audit only if the G2 coverage screen passes (§4.2b); otherwise
the neuron-level arm carries the analysis. The first two live at the position doing the
predicting. The last lives at a past position. They are connected by two interfaces, both exact
linear decompositions given the full-cache run:

```mermaid
flowchart LR
  subgraph past["context position i (cached)"]
    K["key k_i"]
    V["value v_i"]
  end
  subgraph now["predicting position t"]
    E["early MLP neurons<br/>(layers below the head)"]
    Q["query q_t of head (l,h)"]
    A["attention weight a_ti"]
    O["head output"]
    Lt["later MLP neurons<br/>(layers at or above the head)"]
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
is proposed here is its application: cache entries as the sources, MLP neurons as the units
(unclustered attribution-selected neurons as the primary arm; certified communities only if the G2
coverage screen passes, §4.2b), and the eviction damage left after the best rival repair as the
thing explained.

**Rival accounts come first.** Head- and token-level accounts are strong rivals for the damage that
motivated this plan. On the KVPress leaderboard (cells
lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`)
from the raw `metrics.json`), LU-KV's offline head budgets lift Expected Attention's `niah_single_3` from 11.4 to 100.0 at 0.75 removed
and from 0.0 to 92.6 at 0.875; the two rows also differ in scorer settings, so the lift mixes
allocation with scoring, and the pilot compares them at matched settings (§4.2a). Afterglow
(OpenReview w2RJU9nP89, abstract only) gives a span-by-head account of needle failures in the
query-aware regime. KVzip+'s output normalisation lifts cwe from 84.34 (KVzip) to 93.94 at 0.875
(lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`),
also verified by the council judge; the two cells are cross-run). With context K/V frozen, head
outputs at the tail positions are a complete mediation basis (S2 M13). The audit therefore runs the strongest training-free repairs first (Axis 1,
§4.2a), and neurons get only the residual left after the best rival, fixed on pool G; the head arm
competes with the neuron arm at matched rank (Axis 2, §4.2b).

**What is exact and what is approximate.**
- Exact: the decomposition of an attention *logit* over upstream writes, and of a neuron
  *pre-activation* over upstream sources, given the normalisation scales and attention pattern of
  the full-cache run.
- First-order: through the softmax, through SiLU, and through the renormalisation in (0.1).
- Ignored: paths through later attention layers, and chains of more than one MLP hop.
- Relayed, and gated: damage also reaches the answer through the question / template rows (segment
  Q, §4.1), which are recomputed under the mask. Gate G3b measures this on held-out half B of pool
  G before F, B or Δ (§4.2) exist: masks on answer positions only ($D_{ans}$), on Q positions only
  ($D_q$) and on both ($D_{both}$), with the two-player Shapley split
  $\varphi_{dir}=\tfrac12(D_{ans}+D_{both}-D_q)$, $\varphi_{rel}=\tfrac12(D_q+D_{both}-D_{ans})$ and
  the interaction, per sub-task × regime, with ≥ 50 context-necessary items per family. It is
  validated on hand-wired 2-layer CPU circuits (relay, direct, redundant, synergistic), each of
  which must be classified correctly. Rule: claims about read paths at the answer are allowed only
  where the lower 95% bound of $\varphi_{dir}/D_{both}$ is ≥ 0.5; where $\varphi_{rel}/D_{both}\ge0.2$
  the analysis must also run at Q positions.
- Therefore every use is checked against the knockout oracle (C2, certified by G1b), and the share
  of true damage explained by these paths is itself reported, by layer.

**Correlational and causal versions.** Here a unit $C$ is a set of MLP neurons: unclustered
attribution-selected neurons in the primary arm; a certified community only if the G2 coverage
screen passes (§4.2b).

| Question | Correlational estimate | Causal test |
|---|---|---|
| Which neurons does a token activate? | activations at $i$ | — (not used for scoring; tested once as H6) |
| Which units are active at $t$? | member activations above threshold | necessity / sufficiency ablation at $t$ |
| Does unit $C$ read distant context? | centred, sink-excluded share of (1.1) attribution from positions > Δ back | mask distant context → $C$ fails necessity, activation collapses |
| Does evicting $e$ change $C$? | (1.1) with (0.1) | replay with $e$ masked; measure $\Delta a_n(t)$ |
| Does that change the output? | first-order $g_n\Delta a_n$ | restore $C$ under the evicted cache; share of answer-token ΔNLL removed (Rec, §4.2b) |
| Can this guide retention? | scores (4.1), (4.2) (fork B; optional, deferred) | keep-set sufficiency $D_T(S)$; end-task accuracy |

**Expected-damage factorisation** (organising equation, an approximation):
$$\mathbb E_t\big[D_t(e)\big]\ \approx\ \sum_{f}\underbrace{P(f)}_{\text{demand}}\cdot\underbrace{\mathbb E[\alpha_{t,e}\mid f]}_{\text{routing}}\cdot\underbrace{\rho_f(e)}_{\text{payload}} .$$
Published methods fill the three slots with marginal quantities: one implicit function, attention
observed or averaged over all positions, an isotropic norm. Each method fork was to replace one
slot with a function-aware estimate and keep a published method in the others; fork A is withdrawn
(§4.3) and fork B is optional and deferred (§4.4).

---

## 3. Problem statement

The audit (§1) asks two questions about question-hidden eviction on Llama-3.1-8B-Instruct.

**Setting.** A prompt of $N$ tokens with cache $\{(k^{\ell g}_i,v^{\ell g}_i)\}$, a fraction $R$ to
remove, and a keep-mask $M\in\{0,1\}^{N\times L\times G}$ chosen by an eviction method, which
approximates
$$\min_M\ \mathbb E_{t\sim\text{future}}\ \mathrm{KL}\big(p(\cdot\mid x_{<t};\text{full})\,\|\,p(\cdot\mid x_{<t};M)\big)$$
subject to one of two budgets, both reported:
- **uniform physical:** $\sum_iM_{i\ell g}\le(1-R)N$ for every $(\ell,g)$ — what a dense cache
  tensor can actually store;
- **global:** $\sum_{i,\ell,g}M_{i\ell g}\le(1-R)NLG$ — needs per-head variable-length storage.

Two regimes, never mixed in one table (exception: the pre-declared QA 2×2 of §4.2a, which exists
to contrast them; each cell is labelled with its regime):
- **question hidden** (default): the future is unknown at compression time;
- **question visible:** scoring may use the question's own queries.

**Damage.** The targets are the full-cache greedy answer $A$, teacher-forced (§4.1).
$\Delta\mathrm{NLL}(M)$ is the increase of the answer-token NLL under $M$; $D_T(M)$
(`RESEARCH_HYPOTHESES.md` (0.2)) is the KL on the same rows. An item counts in Axis 2 only if its
$\Delta\mathrm{NLL}$ exceeds a margin above the measured fp16 floor; the margin is a trigger rule:
unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3;
S5 §10.2 R40). Its form relative to the floor, and the floor's definition and measurement
procedure: unset (set by the owner in a flagged commit before the floor is measured, Phase 0
week 2: the week-1 gates commit; S5 §10.3 R51). The Axis-2 item set (which items count toward n)
and the rule for cells whose best rival B3 cannot label are trigger rules too: unset (set by the
owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3; S5 §10.3 R52).

**Axis 1 — why selection fails.** Let $M^\star$ be the keep-set of the best rival repair for the
item's sub-task and budget, selected on half A of pool G (§4.2a; S5 §10.3 R56). Step 0 searches, with the answer known, for a
subset keep-set at the same budget, and splits the residual $\Delta\mathrm{NLL}(M^\star)$ into
(a) damage not recovered by the search, (b) damage recoverable only by a selection that knows the
question, and (c) damage recoverable and missed for other reasons. The search gives a lower bound
on recoverability: damage it recovers is recoverable; damage it does not recover may be
budget-limited or a search failure, and is not shown to be beyond every subset. The share of an
item's damage the search must recover for the item to count as recoverable: unset (set by the
owner in a flagged commit before Phase 0 week 3, with the search procedure, §4.2a; S5 §10.1 R24).
The 2×2 on the QA cells (§4.2a) separates (b) from (c) on those cells, by its contrasts against a
pre-declared margin: unset (set by the owner in a flagged commit before pool P opens). The (b)/(c) split is for
QA cells only; aggregation and needle cells report "recovered by the search" vs "not recovered by
the search" (S5 §10.1 R33).

**Axis 2 — where the recoverable remainder is mediated.** An arm is a set of units restored to
their full-cache values under $M^\star$ at the answer rows (and at Q rows where G3b requires it);
$\mathrm{Rec}(\text{arm})$ is the share of the item's $\Delta\mathrm{NLL}$ it removes. At matched
rank $k$, head-output directions, attribution-selected MLP neurons and same-space PLS / PCA
directions are compared, and the decision rule of §4.2b returns *heads suffice*, *neurons beyond
heads and beyond PLS*, *diffuse* or *inconclusive*.

---

## 4. Method

### 4.1 Instrument: segment-aware knockout oracle (C2)

1. **Segments**, per regime. **P** — BOS and sink tokens; never masked. **C** — maskable context;
   K/V from one full prefill at the harness's position ids; in the question-visible regime C also
   contains the question. **Q** — everything the harness feeds after compression and before
   generation (the question in the hidden regime, the chat-template suffix, the answer prefix);
   never masked, recomputed under the mask, never scored. **A** — the full-cache greedy answer,
   teacher-forced and recomputed under the mask. Targets $T=A$.
2. **Replay (B3).** Prefill the full context once; keep K/V. Replay Q and A as one causal block at
   every layer with the harness's position ids, starting at the lowest layer that has a removed
   entry (or from the embeddings if layer 0 is masked); this asserted invariant replaces
   `split_layer`. (This extends Goodfire's `CachedTail`, which replays a single row, to per-layer,
   per-group masks and a multi-row tail.)
3. **Labels.** Method keep-set labels (C2 sufficiency, G4-residual, Rec baselines) come from the
   harness's own physically pruned, teacher-forced pass (**B1-TF**). B3 is used for counterfactual
   masks at scale — single entries, positions, random sets, first-order maps, restoration — where
   G1b certifies it. B3 may label only presses that keep a subset of full-prefill entries at their
   original positions, prefill in one pass, and never compress during decoding.
4. Dense first-order map from one backward pass: $\partial\,\mathrm{NLL}/\partial\beta_e$ at
   $\beta=1$ for gates $\beta_e$ on attention probabilities; validated against sampled exact
   knockouts (G1, including the top-1% stratum, §6).
5. Set-level tests: sufficiency $D_T(S)\le0.2$; necessity $D_T(\bar S)\ge0.7$; context necessity
   $D_T(\varnothing)\ge0.7$.
6. **Certification: gate G1b (oracle ≡ harness).** Until it passes, B3 labels nothing. A repair
   after a failed G1b follows the re-run rule (§6, global rules; S5 §10.2 R49, §10.3 R54).
   - Tier 1: a small Llama-architecture model (≥ 10 layers, GQA) in fp64 through the real KVPress
     path; clean build max per-row KL(B3 ‖ B1-TF) ≤ 1e-10.
   - Tier 2: Llama-3.1-8B-Instruct in fp16 on both sides, KL in fp32;
     τ = max(1e-3, 10 × q99.9 of the per-row KL between two B1-TF computations of the same thing);
     ≥ 200 context-necessary items, both regimes, both budget modes, keep-sets {sinks-only,
     EA@0.75, EA@0.875, LU-KV+EA@0.875, KVzip@0.875, one uniform-physical press}; pass =
     99th-percentile answer-token KL ≤ τ.
   - Planted faults that must fail (every item in tier 1; ≥ 90% of needle-lost items in tier 2):
     F1 question/template/answer-prefix rows read full-prefill K/V; F2 single-row replays with
     earlier tail rows frozen; F3 tail starts at layer 1; F4 `split_layer` = 8 on a keep-set
     evicting only in layers 0–7; F5 position ids re-indexed in one pipeline only; F6 mask applied
     to the wrong query heads (h % 8 instead of h // 4).
   - Anchor: B1-TF fed B1's own greedy tokens reproduces B1's generation-time logits row by row,
     within a tolerance: unset (set by the owner in a flagged commit before the smoke test; for
     example a per-row KL bound plus argmax agreement; S5 §10.2 R45; `configs/gates.yaml` version
     2.4.1 `G1b_oracle_equals_harness.anchor.tolerance`); the anchor must fail the common-mode faults
     F7 (a helper shared by B3 and B1-TF puts the answer prefix into the compressed segment) and F8
     (scored rows shifted by one).
   - Power: the smallest F1 KL on needle-lost items must exceed τ by ≥ 10×, otherwise tier 2 is
     redone in fp32. Strata are chosen with the harness, never with the replay under test.
     Est. 5–10 V100-h.

### 4.2 The audit (C1)

Axis 1 (§4.2a) runs first: it fixes the best rival and the residual cells that Axis 2 (§4.2b)
analyses. Every estimated object and every design decision maps to exactly one pool of
`configs/data_pools.yaml` (version 1.4.1): $B$ (built only if G2 passes or fork B runs), `top_heads`, communities
(only if targeted discovery runs) and $c_n$ (the calibration constants of eq. (4.2),
`RESEARCH_HYPOTHESES.md` H4) on pool E; $F$ and Δ fixed on half A of pool G (S5 §2.5, §10 R8); the best rival (selected on half A, its trigger
residual read on half B outside the reserved slices; S5 §10.3 R56), the Step 0 settings, Axis-2 arm
membership, band placement, r*, strata, n and n_max on pool G (halves A / B where a Phase 0
held-out check needs them); reported results on pool P, only after its freeze commit, including the
confirmatory 4k residual cells on reserved-seed RULER-4k items that G0 did not run (S5 §10.3 R59).
Pool G holds fresh-seed RULER at 4k, 8k and 16k (8k for the oracle's 8k subset; 16k used only if
the pre-declared move goes to 16k) and LooGLE, not LongBench, which stays in pool P for reporting
only (S5 §10.2 R46); two hashed slices of half B (`B_reserve_1`, `B_reserve_2`) are held back for
the deciding readings after repaired controls, at most two repairs per control (lead proposal; S5
§10.2 R49, §10.3 R54). Any
ablation that picks a design runs on G or D. The FunctionSet statistics ($\mu_f,\Sigma_f,\pi_f$;
pool E) are used only if fork B or a fork-A successor revives them.

- $F$ — the context-reading set: units whose centred, sink-excluded long-range share of (1.1) input
  attribution is high and which fail necessity when distant context is masked (near-duplicates
  merged across resolutions); flagging and Δ are fixed on half A of pool G (S5 §2.5, §10 R8).
- $B$ — the head map $B_{(\ell h),f}$ (the heads each $f\in F$ reads through), with `top_heads`;
  estimated on pool E. $B$ is built only if G2 passes (community arm) or fork B runs; the Axis-2
  head arm (§4.2b) does not need it (S5 §10.1 R29; `configs/data_pools.yaml` pool E note).

#### 4.2a Axis 1 — rival repairs, residual and Step 0

- **Pilot (Phase 0; gate G4-residual).** Pool G, question hidden, 0.75 and 0.875 removed, per-item
  outputs, B1-TF labels; est. 3–8 V100-h. Arms: Expected Attention with uniform budgets as LU-KV's
  inner scorer (ε 0.02, sink 4, window 1), LU-KV + Expected Attention, KVzip, KVzip+. The
  leaderboard AdaKV-EA row is an anchor only (different scorer settings and allocation).
- **Residual table (Phase 1; ≈ 25–35 cells, est. 8–15 V100-h).** The best rival b* per sub-task ×
  budget is selected on half A of pool G; the trigger residual and any "rival accounts suffice"
  interval at the decision meeting are read on half B, outside the reserved slices (S5 §10.3 R56).
  The confirmatory residual is this table, measured once on pool P, after its freeze commit; its 4k
  cells come from reserved-seed RULER-4k items that G0 did not run, and this is disclosed (§8; S5
  §10.3 R59).
  Best-rival selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule):
  unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3;
  S5 §10.1 R23). Afterglow runs only in the query-aware regime, as a wrapper (§7). A 2×2 on the QA
  cells — question used for scoring (yes / no) × question K/V computed before or after compression
  — separates readings (b) and (c) of §3 by its contrasts against a pre-declared margin: unset (set by the owner in a flagged
  commit before pool P opens). The (b)/(c) split is for QA cells only; non-QA cells report
  "recovered by the search" vs "not recovered by the search" (S5 §10.1 R33).
- **Step 0 (before Axis 2).** An answer-aware subset keep-set search at the same budget splits the
  damage into "recovered by the search" (recoverable) and "not recovered by the search" (a lower
  bound on recoverability; possibly budget-limited). Search procedure: unset (set by the owner in a
  flagged commit before Phase 0 week 3). The share of an item's damage the search must recover for
  the item to count as recoverable: unset (set by the owner in a flagged commit before Phase 0
  week 3, with the search procedure; S5 §10.1 R24). Positive control (must pass): on the same
  pool-G items, the search recovers at least as much as LU-KV + Expected Attention's keep-set at
  the same budget; a search that loses to a fixed published keep-set is broken. A repaired search
  follows the re-run rule: a new flagged commit that records the failed run, with the deciding
  reading taken on pool-G items not used in any earlier run of that control (the reserved slices
  `B_reserve_1` / `B_reserve_2` of half B); at most two repairs (lead proposal); when the slices are
  used up, the last failure stands (§6, global rules; S5 §10.2 R49, §10.3 R54). LU-KV's public 92.6 on
  `niah_single_3` at 0.875 (leaderboard set, pool P) only motivates this control; it is not its
  target.
- **Comparability.** All arms at the same retained fraction (LU-KV's row for 0.875 actually removes
  0.880); DuoAttention (released gates and the on-the-fly-gates variant) reported by the fraction
  of entries removed, not of heads, with its nominal head fraction stated alongside; the kvpress
  commit pinned and the model-id keys patched so that one model load serves LU-KV and DuoAttention
  (they key on different id strings); Holm across the hypothesis hierarchy.
- **Known engineering limits** (verified by the council judge on KVPress main, not on the pinned
  commit): `LUKVPress` keys curves by press type, so `LUKVPress(AfterglowPress(...))` raises
  `KeyError`; `AfterglowPress` asserts 0 < γ < 1 and fails on negative scores (KeyDiff scores are
  negative).
- **Planted faults for the Afterglow wrapper.** At γ = 1e-3 the keep-sets must be near-identical to
  the unwrapped press within a pre-declared overlap tolerance. γ = 0 cannot run. A no-op wrapper
  would pass that check, so a second fault is planted: at the configured γ, the keep-sets must
  differ from the unwrapped press beyond the overlap tolerance on at least one needle sub-task, or
  the wrapper is treated as broken (S5 §10.1 R26). Tolerances: unset (set by the owner in a flagged
  commit before the Afterglow wrapper runs, in Phase 1).
- **Pre-declared move.** If no 4k residual exceeds the measured fp16 floor (the residual's
  endpoint and unit, and the floor's definition and measurement procedure: unset (set by the owner
  in a flagged commit before the floor is measured, Phase 0 week 2: the week-1 gates commit), §1;
  S5 §10.2 R44, §10.3 R51): 0.9375 removal
  (public cells
  lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`),
  also verified by the council judge, S4 App. D:
  KVzip 74.37, KVzip+ 74.16; both cells use the model-id string `Meta-Llama-3.1-8B-Instruct`,
  cross-run) or 16k fresh-seed RULER / LooGLE on pool G (the 16k branch reads pool-G 16k items;
  LongBench is pool-P reporting only; `configs/data_pools.yaml` version 1.4.1; S5 §10.2 R46). The
  order: unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0
  week 3, with the trigger rules); lead proposal: 0.9375 removal (no new data), then the 16k
  branch only if still empty (S5 §10.1 R20, §10.2 R46). Whether a residual that appears only after
  the move counts for venue-trigger item (i) is a trigger rule: unset (set by the owner in a
  flagged commit before the G4-residual pilot runs, Phase 0 week 3; S5 §10.2 R42;
  `G4_residual.venue_trigger.post_move_residual_counts`).
  "Rival accounts suffice" is declared only after the move, and only if at least one task family
  has reachable n: in every such family, the 95% CI upper bound of the best-rival residual is ≤
  floor + trigger margin, at 4k and after the move, read on half B of pool G outside the reserved
  slices (S5 §10.3 R56). Families without reachable n are reported as
  inconclusive; if no family has reachable n, the verdict is "inconclusive", never "rival accounts
  suffice" (S5 §10.1 R18, amended by §10.2 R43). At 4k alone, "no residual above the floor"
  triggers the move, not the verdict (S5 §10.1 R18). The value-length arm (1 / 8 / 32 tokens) runs
  only if the pilot leaves a needle residual above the floor.
- **Secondary only.** The retrieval-vs-readout taxonomy, with a retrieval-head set R whose primary
  definition is unset (set by the owner in a flagged commit before the Phase 1 residual table
  runs; S5 §10.1 R34); candidates: a DuoAttention gate threshold (gate = 1.0: 57 groups), the
  continuous LU-KV curve, or a set fixed on half A; classes named "R-repairable /
  non-R-repairable"; a size-matched random-complement null and a size-only null.
- **LU-KV curves.** Regeneration is deferred. Which model (base or Instruct) and data built the
  shipped curves is recorded (the owner asks the authors); until then any "rivals suffice" verdict
  is worded conditionally, and in any case it is declared only after the pre-declared move and
  only if at least one task family has reachable n (above; S5 §10.1 R18, §10.2 R43).

#### 4.2b Axis 2 — two-sided, dimension-matched mediation test

This is gate G3 (two-sided mediation test). Its primary cells are the residual after the best
rival (§4.2a), fixed on pool G. Plain Expected Attention / SnapKV failures are used only to
validate the instrument: it must classify LU-KV-repairable needle damage as head-sparse.

1. **Units.** The primary unit arm is unclustered attribution-selected MLP neurons, fixed on pool
   G; it does not depend on the released dictionary. The released dictionary (1,941 communities,
   found on the base model) is checked for fp16 precision on its own prompts (G2-precision) and
   screened for coverage at gold-answer positions on the Instruct model (G2 coverage screen, §6).
   Certified communities enter only as a secondary arm (c), and only if G2 passes; G2 passes only
   if coverage clears the floor and the positive control passes and both nulls fail (S5 §10.3
   R55). If it fails,
   "drop community, keep neurons" applies and the word "community" leaves the title and abstract.
   A failed screen is a reportable finding only if its positive control (community 180900) passes
   and its nulls fail; otherwise the screen is void and the instrument is fixed (S5 §10.1 R25),
   and the re-run follows the re-run rule (§6, global rules; S5 §10.2 R49, §10.3 R54).
   Targeted discovery on context-necessary prompts runs only if it becomes necessary (its graph
   build is CPU-only, on a ≥ 128 GB Linux host).
2. **Rows, space and bands.** Restoration at the answer rows (and at Q rows where G3b requires it),
   in three bands of four layers each within layers ≤ 25; the band-placement rule: unset (set by
   the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4; explicit pilot values
   allowed; any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5); S5 §10.2 R41).
   The primary band, in which the headline verdict is read (item 6), is declared with it: unset
   (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4; S5 §10.3 R53).
   The neuron arm restores $k$ scalars of the MLP hidden
   activation (the `down_proj` input) at the chosen rows, $k$ split equally over the band's layers.
   PCA / PLS directions are fitted per layer in that same space on pool G (components and ridge by
   cross-validation, whitening declared). The head arm restores head-output directions (rank-1
   principal directions of each head's clean-minus-evicted output, fitted on pool G), counted one
   rank each; it states its rank (a whole KV group is 4 × 128 = 512 directions per row) and is also
   run at matched rank. Hubs are excluded from every arm.
3. **Arms at matched rank** $k\in\{8,16,32,64,128\}$: (a) head-output directions; (b) **primary
   unit arm: unclustered attribution-selected MLP neurons, fixed on pool G**; (c) certified
   communities — secondary, only if G2 passes; (d) **same-space PLS / PCA directions** (non-neuron
   competitor; controls for fan-in). Nulls: random neurons at matched depth, random rotated
   directions, Goodfire's shuffled dictionary. Ceilings: per-item oracle top-$k$; all neurons in
   the band; per-item oracle head sets are an upper bound for the head arm. No maximum is taken
   over unit families. A residual-stream-direction arm is optional if the smoke test shows it is
   cheap.
4. **Endpoint.** Teacher-forced answer-token ΔNLL; $\mathrm{Rec}(\text{arm})$ = share of an item's
   ΔNLL removed by restoring the arm's units to their full-cache values. An item counts only if its
   ΔNLL exceeds a margin above the measured fp16 floor (council proposal: 3 × the floor at the
   m-row tail shape); the margin is a trigger rule: unset (set by the owner in a flagged commit
   before the G4-residual pilot runs, Phase 0 week 3; S5 §10.2 R40); its form relative to the
   floor, and the floor's definition and measurement procedure: unset (set by the owner in a
   flagged commit before the floor is measured, Phase 0 week 2: the week-1 gates commit; S5 §10.3
   R51). The primary endpoint is
   recovery at one rank r*, chosen by a selection rule applied to the pool-G band-ceiling curves
   (council default 32); the r*-selection rule: unset (set by the owner in a flagged commit before
   the G3 pilot runs, Phase 0 week 4). AUC is secondary; full curves are reported. Equivalence zone
   ±δ and recovery floor: unset (set by the owner in a flagged commit before the G3 pilot runs,
   Phase 0 week 4). Explicit pilot values are allowed for δ, the floor, the r*-selection rule and
   the band-placement rule; any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (S5 §10.2 R41).
5. **Organisms** (must be classified correctly before any real reading): O1 head-sparse damage →
   "heads suffice"; O2 cross-head integrator (neuron-aligned) → "neurons beyond heads"; O3 diffuse
   damage → "not sparse". Also: a rank-1 rotated-direction injection that PLS must recover; the
   in-context-copy community zeroed, which the neuron arms must recover; wrong-context restoration
   ≤ 0.05. **Void rule:** if O1–O3 or the planted rank-1 / rank-16 / neuron-sparse cases are
   misclassified, the test is void and no Axis-2 reading is reported. The organisms are classified
   with the δ, recovery floor, r*-selection rule and band-placement rule signed before the G3 pilot
   runs (items 2 and 4), so the void rule can fail in week 4 (S5 §10.2 R41). A repaired pilot is
   re-run under the re-run rule (§6, global rules; S5 §10.2 R49, §10.3 R54).
6. **Decision** (at r* only; Holm over bands × strata; the $k$-curves are secondary). The headline
   verdict is read in the primary band, declared with the band-placement rule (item 2): unset (set
   by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4); the other bands are
   secondary. The verdicts are mutually exclusive (S5 §10.3 R53;
   `G3_mediation.phase1_decisive.decision.exclusivity`):
   - *neurons beyond heads and beyond PLS*: the Holm-adjusted 95% CI lower bounds of both
     Rec(b) − Rec(a) and Rec(b) − Rec(d) are > 0, **and** the point estimate of Rec(b) − Rec(a) is
     ≥ δ, **and** the 95% CI lower bound of Rec(b) is ≥ the floor (so it cannot co-occur with
     *heads suffice*; S5 §10.3 R53);
   - *heads suffice*: the 95% CI upper bound of Rec(b) − Rec(a) is below δ (neurons do not exceed heads by δ; this covers heads beating neurons) **and** the head arm's 95% CI lower bound is ≥ the floor (erratum E3, S5 §10.4);
   - *diffuse*: every arm's 95% CI upper bound is below the floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3) (S5 §10.3 R53);
   - anything else is *inconclusive*. The decisive test runs on pool P, which is analysed once, at
     the pre-declared n, with no interim looks and no data added; adding data up to n_max applies
     only to gates on pool G, with at most two looks (the initial n and n_max) and Bonferroni over
     looks, α/2 each (lead proposal; S5 §10.3 R57). Inconclusive on P → the gate fails — no claim
     in either direction — and the results are reported descriptively, as declared in advance (S5
     §3.1, §10 R3, §10.1 R22, §10.2 R39; `configs/gates.yaml` version 2.4.1
     `global_rules.pool_P_single_look` and `G3_mediation.phase1_decisive.decision.inconclusive`).
7. **Strata and n.** Proposal: QA vs aggregation (cwe / fwe); needles only if non-empty after the
   best rival; the moderator is exploratory unless powered. n is set from per-item damage measured
   on pool G (oversampling damaged sub-tasks; powered on ΔNLL above the floor), whatever its
   source; LongBench is pool P, read only for reported results after its freeze commit
   (`configs/data_pools.yaml` version 1.4.1). Strata and the source of n (4k QA with fresh seeds,
   0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G; LongBench only as pool-P
   reporting; S5 §10.2 R46): unset (set by the owner in a flagged commit before pool P opens). The
   power rule (target power, α, effect size), the per-item ΔNLL margin (item 4, whose form relative
   to the floor has the earlier event given there; S5 §10.3 R51), the Axis-2 item
   set (which items count toward n) and the rule for cells whose best rival B3 cannot label are
   trigger rules: unset (set by the owner in a flagged commit before the G4-residual pilot runs,
   Phase 0 week 3; S5 §10.2 R40, which supersedes the week-4 event of §10.1 R21; §10.3 R52). n_max and the venue
   trigger's "reachable n" (§1) are the same quantity, computed under those rules from the pilots:
   unset (set by the owner in a flagged commit before the decision meeting, Phase 0 week 5); pool
   P's n_max is that signed value (S5 §10.2 R40).
   If n_max cannot be reached, the residual results are descriptive, as declared in advance.
8. **Head-level arm (Rec_h; feeds arm (a)).** Per KV group (256 groups) and per query head in the
   top-16 groups chosen on pool G: (i) *unmask* — the group gets the full cache under $M$;
   (ii) *out-patch* — clean outputs of the group's heads patched at every tail position. Same
   items, methods, budgets and sub-tasks as the neuron arm. External head sets: LU-KV's KVPress
   curve and the DuoAttention gates (external calibration data, recorded, not controlled:
   DuoAttention gates calibrated on BookSum plus passkeys, verified by the council judge; LU-KV
   curves: model and data unknown; S5 §2.6, `configs/data_pools.yaml`). The DuoAttention gates for
   Llama-3.1-8B-Instruct tie (57 KV groups exactly 1.0; 234 of 256 ≥ 0.5; verified by the council
   judge), so a small "retrieval head" set cannot be taken from them. DuoAttention (released gates
   and the on-the-fly-gates variant) is reported and compared by the fraction of entries removed,
   its nominal head fraction stated alongside (the released config's nominal 0.75 removes about
   0.68 of entries at L = 4,096; arithmetic verified by the council judge, S4 App. D); LU-KV's
   curve is the head-level rival (S5 §2.4a, §10 R1).
9. **Secondary checks.** G3-heads (secondary, descriptive): nested, cross-validated incremental R²
   of the neuron profile given the head profile, on held-out contexts of pool G, never P (S5 §10.1
   R38, §10.2 R47); the head-anchored readout dictionary and
   Goodfire's shuffled dictionary must fail it; reported, not decisive. G3-concentration
   (secondary): the old concentration criteria, now with halves, an all-neuron denominator and
   nulls (§6); its positive control, the in-context-copy community, must be flagged. What a failure
   of that control means, and whether G3-concentration runs after a G2 fail: unset (set by the
   owner in a flagged commit before G3-concentration runs, Phase 0 week 4; S5 §10.2 R48). A
   community-level claim additionally needs G2 to pass, arm (c) to meet the "beyond
   heads and beyond PLS" rule, and G3-concentration to pass with every null failing, on the
   dictionary later phases load (checked by hash).
10. **Phase placement and dependencies.** The organisms and the power pilot run in Phase 0 on pool
    G (the G3 pilot, §6); the decisive held-out test runs in Phase 1 on pool P. The test needs G1b
    (oracle ≡ harness), G3b (row set) and G4-residual (residual cells). The G3 pilot does not run
    until the power rule, the per-item ΔNLL margin, the Axis-2 item set and the rule for cells whose
    best rival B3 cannot label (trigger rules, before week 3; item 7) and δ, the recovery floor, the
    r*-selection rule, the band-placement rule and the primary band (before week 4; items 2 and 4)
    are signed (S5 §10.2 R40, R41; §10.3 R52, R53). Until the owner signs δ,
    the floor, r*, the bands, the primary band, the strata, the source of n and n_max in a flagged
    `configs/gates.yaml` commit, each by the event stated in items 2, 4 and 7, the harness refuses
    to evaluate the gate (`G3_mediation.unset_values_signed_before`).

Output: per stratum, one of the mutually exclusive verdicts *heads suffice*, *neurons beyond heads
and beyond PLS*, *diffuse* or *inconclusive*, the headline verdict being the one in the primary
band (item 6; S5 §10.3 R53); every branch is reportable.

### 4.3 Fork A — function-conditioned demand (C3) — withdrawn

Withdrawn (2026-11-21): LU-KV + EA almost entirely removes the needle failure that motivated fork A
on the public leaderboard (masked non-uniform budgets; `paper/review/S1_citation_check.md`; §2); a
successor must beat LU-KV + EA under both budget modes — S2 M14; S5 §1, §3.2. Idea: estimate future
attention per context-reading function from offline query statistics and combine it with a host
score when the question is hidden. Full text in git history before this commit.

### 4.4 Fork B — neuron-mediated path (C4)

*Optional, deferred; not in Phase 0.*

Question visible — the regime inferred for Behavior-Preserving KV, which scores at prompt-end
positions. That method estimates the logit change of the top-$K$ tokens as
$\Delta z\approx W_KJ_t\sum_\ell\Delta u_\ell$. Because the neuron hop is linear in $\Delta u_\ell$,
it folds into the per-head readout matrix at no extra per-candidate cost:
$$\Gamma^{\ell h}_t=W_KJ_t\Big[I+\!\!\sum_{n\in\mathcal N_t,\ \ell'(n)\ge\ell}\!\!w^{out}_n\big(\kappa^g_n\tilde w^g_n+\kappa^u_n\tilde w^u_n\big)^{\!\top}\Big]W_O^{\ell h}\in\mathbb R^{K\times d_h},$$
$$\widehat{\Delta z}_t(e)=\sum_{h\in\mathcal H(g)}\frac{\alpha^{\ell h}_{ti}}{1-\alpha^{\ell h}_{ti}}\,\Gamma^{\ell h}_t\big(\bar v^{\ell h}_t-v^{\ell g}_i\big),\qquad
s_B(e)=\frac1{|T|}\sum_{t\in T}\mathrm{KL}\big(p_t\,\|\,\mathrm{softmax}(z_t+\widehat{\Delta z}_t(e))\big).$$
$\mathcal N_t$ is chosen by the reader ladder (H4): none (= Behavior-Preserving), all neurons,
random, attribution-selected, community neurons active at $t$.

The write-time variant that used the static matrix (4.2) as fork A's payload is withdrawn with
fork A (§4.3).

Per-community terms of the sum give, for every evicted entry, the functions it was feeding; the
word "community" is used only if G6's community rule below holds and the global rule for the word
holds (G2 coverage pass, arm (c) beyond heads and beyond PLS, G3-concentration pass;
`configs/gates.yaml` `community_word_in_claim`).

If fork B runs:
- **G6 (§6).** The overall R2 − R1 ≥ 0.05 Spearman is the single primary endpoint (≥ 0.10 in layers
  0–15 is secondary, reported only). A community claim needs the 95% CI lower bounds of R5 − R3
  ≥ 0.03 and of R5 − R4 > 0 (the latter was a point estimate, R5 ≥ R4 − 0.01; S2 M27; S5 §10 R2;
  `configs/gates.yaml` `G6_mlp_path`). Null: R3 drawn with a different random seed per rung must
  not pass R5's criterion in any of 20 draws (`configs/gates.yaml` v2.4; added in v2.1). On fail: drop fork B, or
  keep the term without the word "community".
- **Success criterion.** The Behavior-Preserving re-implementation must reproduce ≥ 4 cells of the
  original table within ±1.0, including its full-cache anchor, or fork B's end-task claim is
  dropped; the required margin over it becomes the re-implementation error + 1.5 (was a flat 1.5).
- **Baseline.** Behavior-Preserving KV is in the main table only if fork B runs; otherwise it is in
  the question-visible appendix table (§7), where the re-implementation must reproduce at least two
  cells of the original table within 2 points, and a failure is reported, not hidden (the pre-edit
  `EXPERIMENTAL_PLAN.md` §5 rule; S5 §10.1 R28; `configs/gates.yaml`
  `behavior_preserving_appendix_check`). The ≥ 4-cell rule above applies only if fork B runs.
- **Data.** If fork B revives the FunctionSet, the format-prior holdout applies: FunctionSet from
  pool E vs E + G, each evaluated once on P on pre-registered target sub-tasks; the claimed gain
  must exceed the measured inflation.

### 4.5 Selection and allocation

Top-k on the method's score under the stated budget — for fork B, if it runs, $s_B(e)$ (§4.4);
fork A's combined score is withdrawn (§4.3). Optional functional-coverage selection (H5; it needs
the FunctionSet, so only if fork B or a fork-A successor revives it) only if its measurement step
favours it. Global allocation (H7) is an ablation. A recent window and sink tokens are protected
and counted inside the budget for every method, including baselines.

### 4.6 Complexity

| Step | Cost | When |
|---|---|---|
| Community discovery (new model; only if it becomes necessary) | targeted variant on context-necessary prompts, causal tests only on flagged context readers: ≈ 35–150 V100-h per model (S3 re-estimate, conditional on batched screening and a prefix-shared harvest, `paper/review/raw/S3_verification_final.md`), else ≈ 45–180 V100-h (the sum of `EXPERIMENTAL_PLAN.md` §9.4's GPU rows); the old ≈ 50–200 is retired: it priced the CPU-only graph build in V100-h, which S3 calls a category error (S5 §10.1 R31); plus the graph build (census), which is CPU-only: ≈ 45–540 CPU core-hours per run on a ≥ 128 GB Linux host (`paper/review/S3_FEASIBILITY_REPORT.md` §2); all estimates. A full replication of the source pipeline is out of reach on this hardware (`EXPERIMENTAL_PLAN.md` §9.4) | offline, once per model |
| $B$ (only if G2 passes or fork B runs; S5 §10.1 R29) and `top_heads` (pool E); FunctionSet statistics $(\mu_f,\Sigma_f,\pi_f)$ only if fork B or a fork-A successor revives them | one pass over a calibration corpus | offline, once per model |
| Fork B scoring (optional, deferred) | same per-candidate cost as Behavior-Preserving KV; building $\Gamma$ adds $O(|\mathcal N_t|\cdot K)$ per scoring position | per prompt |
| Static matrices (4.2) — fork B only (optional, deferred) | $LH$ = 1,024 matrices of 128×128 ≈ 64 MB at fp32 (≈ 2 MB per layer; Llama-3.1-8B; lead arithmetic: 1,024 × 128 × 128 × 4 bytes; S5 §10.2 R50) | offline |
| Training | none | — |

---

## 5. Model choice — a departure from the brief

The brief names Qwen2.5 7B/14B first. Available hardware is 3–4 V100 32 GB cards (fp16 only, no
FlashAttention; `EXPERIMENTAL_PLAN.md` §0). I recommend this order instead:

1. **Llama-3.1-8B-Instruct** — primary for everything, and the model of the audit (§1). The
   released community dictionary this plan uses is for its base variant, so no discovery run is
   needed to start; it is one of the two KVPress leaderboard models, so baselines can be checked
   cell by cell; it fits on one card.
2. **One second model family, only under the venue rule (§1)** — it belongs to the ICLR 2028
   route, together with 16k / LongBench — for end-task results and a reduced C1 replication with
   targeted discovery: **Qwen3-8B** if the smoke test shows fp16 is safe for it (it is the other
   leaderboard model and appears in the Expected Attention, KVzap and Behavior-Preserving tables),
   otherwise **Qwen2.5-7B-Instruct** (already run in fp16 on these cards by the old repo; cheapest
   cache).
3. **Optional:** Qwen2.5-14B-Instruct on two cards, end-task only, three methods, if capacity
   remains. 70B models and 128k contexts are out of reach on this hardware.

Reason: starting on Qwen2.5-7B would put a discovery run ahead of the go/no-go pilot, and method
rankings are known to flip between Llama and Qwen, so any cross-family claim needs a second family
(venue rule, §1). With V100s the cost argument is stronger: discovery is the most expensive single
item in the plan. This is a recommendation, not a decision already taken.

**Consequence for the paper.** Main-track KV-cache papers usually evaluate 3–5 models, often one
at 70B, and contexts of 32k–128k (`PUBLICATION_STRATEGY.md` §4). This plan reaches one family at
8B for the audit, a second 7–8B family only under the venue rule, contexts up to 16k (32k if the
smoke test allows), and possibly a 14B model. That is enough for the analysis contribution and
comparable to some accepted papers (HeadKV, ICLR 2025, used two 7–8B models), but a reviewer can
fairly ask for scale on a method claim. The venue follows the rule in §1; the owner confirms the
rule and fixes its unset trigger rules in a flagged commit before the G4-residual pilot runs
(Phase 0 week 3; the residual's endpoint and unit, the floor's definition and measurement
procedure and the form of the per-item margin earlier, before the floor is measured in week 2, in
the week-1 gates commit; S5 §10.3 R51); the pilots supply the values, reachable n (= n_max) computed under those rules
is signed in a flagged commit before the decision meeting (Phase 0 week 5), and the decision
meeting applies the rules (S5 §10.1 R19, §10.2 R40; `MASTER_RESEARCH_PLAN.md` §6).

---

## 6. Phase 0: go/no-go gates

Run on Llama-3.1-8B-Instruct with ≈300 oracle contexts drawn from pool G
(`configs/data_pools.yaml`), capped at 8k in Phase 0; a 16k oracle subset is built only if the
pre-declared move to 16k is taken, its cost re-estimated after the smoke test (S5 §6, §10 R10).
Gate names, keys and thresholds are those of `configs/gates.yaml` version 2.4.1 (draft; the owner
has not confirmed them, `MASTER_RESEARCH_PLAN.md` §6). Thresholds are fixed before any gated
result is computed; any later change is a separate, flagged commit.

**Global rules (every gate).** One endpoint; n from a power calculation on pool G; contexts as the
resampling unit; decision on the 95% CI bound (lower bound for "≥", upper for "≤"); Holm
correction within a gate; a named null that must fail, with its result recorded; planted faults
recorded; a gate whose named null passes, or whose planted fault is not caught, cannot pass: it is
void and the re-run rule applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (S5 §10.3 R55; `global_rules.void_rule`); every gate decision, in
any phase, uses pool G only, never P; exceptions: G0 under the
carve-out below, and the Phase 1 decisive test (`G3_mediation.phase1_decisive`) and the
G4-residual residual table (`G4_residual.best_rival`; its confirmatory 4k cells on reserved-seed
RULER-4k items that G0 did not run, S5 §10.3 R59), which run on pool P after its freeze commit;
G3-heads uses held-out contexts of pool G (S5 §10.1 R27, §10.2 R47; `global_rules.pool`); zones
pass / fail / inconclusive (inconclusive → add data up to n_max, then fail; adding data applies
only to gates on pool G, with at most two looks — the initial n and n_max — and Bonferroni over
looks, α/2 each (lead proposal); venue-trigger items: one look, at the signed n; S5 §10.3 R57;
`global_rules.look_schedule`); pool P is analysed once, at the pre-declared n, with no interim looks and
no data added, and on P inconclusive → no claim, reported descriptively (S5 §10.1 R22, §10.2 R39;
`global_rules.pool_P_single_look`); for G3_mediation "fail" means no claim in either direction,
and the results are reported descriptively, as declared in advance; a gate with an unset threshold
cannot be evaluated, and the harness refuses to evaluate it; an open choice without an event of
its own is unset (set by the owner in a flagged commit before the run it governs, and before pool P
opens if it affects pool P) (S5 §10.2 R48; `global_rules.default_event`). Gates without a natural
null get a planted fault instead (`configs/gates.yaml` v2.4; added in v2.1). Re-run rule: a repair after a failed
control (the Step 0 positive control, a void G2 screen, a void G3 pilot, G1b) is a new flagged
commit that records the failed run; the deciding reading is then taken on pool-G items not used in
any earlier run of that control, from two hashed reserved slices of half B (`configs/data_pools.yaml`
version 1.4.1 `G_gates_and_design.halves.B_reserve_1`, `B_reserve_2`); at most two repairs per
control (lead proposal, fixed at the pool freeze); when the slices are used up, the last failure
stands (S5 §10.2 R49, §10.3 R54; `global_rules.rerun_rule`).

**G0 carve-out.** G0 reproduces public cells, so it runs on the leaderboard RULER-4k set (pool P).
It runs published baselines only; it is read only for the harness verdict; its per-item outputs
are sealed (hash recorded) and no design choice may read them; the best rival is chosen on pool G
only (on half A; S5 §10.3 R56). The public leaderboard aggregates are already known to us; this is
stated wherever P results on those cells are reported. Because G0 runs the rival arms on the
leaderboard RULER-4k items, pool P also holds reserved-seed RULER-4k, and the confirmatory 4k
residual cells come from items G0 did not run; this is disclosed (S5 §10.3 R59).

Rename note (gates v1 → v2): G2a → `G2_precision`; G2b (transfer) → retired, replaced by `G2_coverage`; G3 (concentration) → `G3_concentration_secondary`, and G3 is now `G3_mediation`; G4 routing ceiling → retired, replaced by `G4_residual`; G5 → retired.

Withdrawn (2026-11-21): the two fork-A gates retired in the rename note go with fork A, whose
motivating needle failure LU-KV + EA almost entirely removes on the public leaderboard (masked
non-uniform budgets; §4.3) — S2 M12, M14, M26; `paper/review/S5_CHANGE_SPEC.md` §3.2. Idea: test whether
decode-step attention closes the gap to KVzip, and whether function-conditioned query statistics
beat Expected Attention and size-matched proxy controls. Full text in git history before this commit.

| Gate | What it tests | Pass rule | Null / planted fault that must fail | If it fails |
|---|---|---|---|---|
| `G0_harness` (G0) | fp16-vs-fp32 check on 50 samples (V100 has no bf16); then nine KVPress leaderboard cells (RULER-4k, fraction removed) reproduced on V100 in fp16 with SDPA, with sub-task scores (cells lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`) from the raw `metrics.json` (the script's `--assert` run exits 0 and catches a planted wrong value); KVzip+ 0.875 also verified by the council judge; SnapKV 0.50 question visible (88.90) is outside that script run: recomputed by the lead per `configs/gates.yaml`, and verified by the council judge, S4; the leaderboard's path label for 0.875 is "0.88"; `configs/gates.yaml`): full cache 95.69; SnapKV 0.50 question hidden 69.66, visible 88.90; Expected Attention as run on the leaderboard (AdaKV-EA, ε 0.01, alpha_safeguard 0.2; S4 App. C — an anchor, not baseline 3's settings) 0.75 75.94, 0.875 45.13; LU-KV + EA 0.75 95.06, 0.875 91.83; KVzip 0.875 (key `kvzip_0.875`) 92.80; KVzip+ 0.875 93.35 (cross-run vs KVzip). Pool P under the carve-out; every leaderboard cell ran with flash_attention_2 and dtype auto. KeyDiff 0.75 left G0 with KeyDiff's move to the appendix | each cell within ±1.0 point, or within the fp16-vs-fp32 difference plus 1.0 if that is larger, capped at 2.0 points; LU-KV + EA sub-task floors `niah_single_3` / `niah_multikey_3` ≥ 95 at 0.75 and ≥ 87 at 0.875. A full-set comparison with published scores, so the CI-bound rule does not apply | planted fault: one cell run with the question left visible must be flagged out of tolerance (S2 M22; `configs/gates.yaml` v2.4; added in v2.1) | fix the harness; nothing else proceeds |
| `G1_oracle` (G1) | mask-aware replay vs naive recomputation; first-order map vs sampled exact knockouts; KL in fp32 | replay KL difference ≤ 1e-3; Spearman ≥ 0.7; in the top 1% of entries by exact damage, precision@k and Spearman reported, and the first-order map beats attention × ‖W_O v‖ there by a margin: unset (set by the owner in a flagged commit before G1 runs) | a sign-flipped first-order map | use sampled exact knockouts only |
| `G1b_oracle_equals_harness` (G1b) | segment-aware replay B3 vs the harness's physically pruned, teacher-forced pass B1-TF (§4.1, item 6) | tier 1 (fp64 small model): clean max per-row KL ≤ 1e-10; tier 2 (8B, fp16): 99th-percentile answer-token KL ≤ τ on ≥ 200 context-necessary items, both regimes, both budget modes; anchor: B1-TF fed B1's own greedy tokens reproduces B1's generation-time logits row by row within a tolerance: unset (set by the owner in a flagged commit before the smoke test; S5 §10.2 R45; `G1b_oracle_equals_harness.anchor.tolerance`) | F1–F6 fail on every tier-1 item and on ≥ 90% of needle-lost tier-2 items; the anchor fails F7 and F8; the smallest F1 KL must exceed τ by ≥ 10×, else tier 2 is redone in fp32 | B3 may not label anything; fix the oracle, under the re-run rule above (S5 §10.2 R49, §10.3 R54) |
| `G2_precision` (G2-precision) | paired fp16 vs fp32 on the same released (truncated) community prompts, base model; prompts ≤ 121 tokens; a precision test only | ≥ 0.80 reproduce the source's necessity result | Goodfire's shuffled dictionary must fail the necessity test in both precisions (lead addition; `configs/gates.yaml` v2.4; added in v2.1) | fp16 unsafe for attribution and tests: use fp32 for the target-position tail |
| `G2_coverage` (G2, coverage screen) | a unit covers an item only if it passes necessity AND sufficiency AND layer necessity at the context-necessary first content token of the gold answer (clean answer teacher-forced, preamble skipped), on the Instruct model; KL thresholds recalibrated on an Instruct slice of pool G; resample-ablation donor rule fixed on pool G; hub list asserted for the Instruct model id; coverage by Goodfire class and as a share of damaged items; needs no oracle | coverage floor and the primary coverage statistic (overall, by Goodfire class, or share of damaged items), named together: unset (set by the owner in a flagged commit before any G2 result; S5 §10.1 R25). G2 passes only if coverage clears the floor AND the positive control passes AND both nulls fail (S5 §10.3 R55); a failed positive control or a passing null makes the screen void, not failed | nulls: Goodfire's shuffled dictionary; matched random neurons. Positive control (must pass): community 180900 on planted title-term copies, chat format, increasing distance | branches, drafted in `configs/gates.yaml` version 2.4.1 (`G2_coverage.branches`) and signed with the coverage floor before any G2 result (S5 §10.2 R50) — pass: certified communities enter G3 as arm (c), secondary; fail: drop community, keep neurons (arm (b) stays primary; "community" leaves the title and abstract; the failed screen is a reportable finding only if the positive control passes and the nulls fail); otherwise the screen is void: fix the instrument (S5 §10.1 R25), and the repaired screen is read under the re-run rule above (S5 §10.2 R49, §10.3 R54) |
| `G3b_relay` (G3b) | direct vs relayed damage on half B of pool G, before F, B or Δ exist: Shapley split of answer-only, Q-only and both masks, per sub-task × regime, ≥ 50 context-necessary items per family (§2) | a rule, not a pass mark: answer read-path claims only where the lower 95% bound of φ_dir/D_both ≥ 0.5; analysis also at Q positions where φ_rel/D_both ≥ 0.2 | hand-wired 2-layer CPU circuits (relay, direct, redundant, synergistic) must each be classified correctly | any validation circuit misclassified → G3b void: no answer-read-path claims until fixed; otherwise the rule limits the claims and the row set |
| `G3_mediation` (G3, two-sided mediation test) | Phase 0: the G3 pilot on pool G — organisms O1–O3, planted rank-1 / rank-16 / neuron-sparse cases, the rank-1 rotated-direction injection (PLS must recover), the in-context-copy community zeroed (neuron arms must recover), and the power pilot (n, n_max). Phase 1: the decisive held-out test on pool P (§4.2b). Depends on G1b, G3b and G4-residual | pilot: every organism and planted case classified correctly and wrong-context restoration ≤ 0.05; decisive test: the decision rule at r* (§4.2b), whose verdicts are mutually exclusive, the headline verdict read in the primary band (S5 §10.3 R53). Power rule (target power, α, effect size), the per-item ΔNLL margin, the Axis-2 item set and the rule for cells whose best rival B3 cannot label: trigger rules, unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3; S5 §10.2 R40, which supersedes the week-4 event of §10.1 R21; §10.3 R52); the margin's form relative to the floor: unset (set by the owner in a flagged commit before the floor is measured, Phase 0 week 2: the week-1 gates commit; S5 §10.3 R51). δ, recovery floor, the r*-selection rule and the band-placement rule: unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4; explicit pilot values allowed; any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5); S5 §10.2 R41). The primary band, declared with the band-placement rule: unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4; S5 §10.3 R53). n_max, the same quantity as the venue trigger's "reachable n" (§1), computed under the trigger rules from the pilots: unset (set by the owner in a flagged commit before the decision meeting, Phase 0 week 5; S5 §10.2 R40). Strata and the source of n: unset (set by the owner in a flagged commit before pool P opens) | random neurons at matched depth; random rotated directions; Goodfire's shuffled dictionary | the three pilot outcomes below. The decisive test is on pool P, analysed once at the pre-declared n (no interim looks, no data added): inconclusive → fail; for G3_mediation "fail" means no claim in either direction, and the results are reported descriptively, as declared in advance (S5 §3.1, §10 R3, §10.1 R22, §10.2 R39; `configs/gates.yaml` version 2.4.1 `global_rules` and `G3_mediation.phase1_decisive.decision.inconclusive`) |
| `G3_concentration_secondary` (G3-concentration, secondary) | G3-read: share of centred, sink-excluded long-range direct-path input attribution into all MLP neurons in layers 0–29 carried by the top 10% of communities; G3-matter: KL recovered by restoring context-reading communities on a baseline's failures. Fit on half A of pool G, evaluated on half B, paired bootstrap 95% CI | share ≥ 0.50 and mean KL recovered ≥ 0.30, each with its CI lower bound above the 95th percentile of each null | Goodfire's shuffled dictionary; size-, layer- and frequency-matched random neurons; the head-anchored readout dictionary; wrong-context controls. Positive control (must be flagged): the in-context-copy community (L23–L27, 7 neurons); what a failure of this control means, and whether G3-concentration runs after a G2 fail: unset (set by the owner in a flagged commit before G3-concentration runs, Phase 0 week 4; S5 §10.2 R48) | no community-level claim |
| `G3_heads_secondary` (G3-heads, secondary) | nested, cross-validated incremental R² of the neuron profile given the head profile, on held-out contexts of pool G, never P (S5 §10.1 R38, §10.2 R47) | margin 0.02 (flagged) | the head-anchored readout dictionary; Goodfire's shuffled dictionary | reported only; never decisive |
| `G4_residual` (G4-residual) | the rival-repair pilot and the Step 0 pilot (§4.2a): pool G, question hidden, 0.75 and 0.875 removed, four arms, B1-TF labels; also carries the venue trigger (§1) | Step 0 positive control: the search recovers at least as much as LU-KV + EA's keep-set on the same pool-G items. Step 0 search procedure and the share of an item's damage the search must recover to count as recoverable: unset (set by the owner in a flagged commit before Phase 0 week 3; S5 §10.1 R24). The residual's endpoint and unit, the noise floor's definition and measurement procedure, and the form of the per-item margin relative to the floor: unset (set by the owner in a flagged commit before the floor is measured, Phase 0 week 2: the week-1 gates commit; S5 §10.2 R44, §10.3 R51). The other trigger rules (the margin over the noise floor; how "reachable n" is computed from the power pilot, including the power rule and the per-item ΔNLL margin (S5 §10.2 R40); the Axis-2 item set and the rule for cells whose best rival B3 cannot label (S5 §10.3 R52); what counts as a "testable neuron arm"; what counts as a task family; how cells are aggregated for item (ii); whether a residual seen only after the move counts for item (i) (S5 §10.2 R42)), the order of the pre-declared move and the best-rival selection rule (endpoint, tie rule): unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3); the pilots supply the values; the best rival is selected on half A of pool G, and the trigger residual and any "rival accounts suffice" interval are read on half B, outside the reserved slices; the confirmatory residual is the pool-P table, its 4k cells on reserved-seed RULER-4k items that G0 did not run (S5 §10.3 R56, R59); reachable n (= n_max), computed under these rules from the pilots: unset (set by the owner in a flagged commit before the decision meeting, Phase 0 week 5; S5 §10.2 R40); the decision meeting applies the rules, reading each trigger item once, at the signed n (S5 §10.1 R19, R20, R23; §10.3 R57); a trigger that cannot be evaluated has not held (S5 §10.3 R60). Afterglow overlap tolerances: unset (set by the owner in a flagged commit before the Afterglow wrapper runs, Phase 1). Axis-1 (b)/(c) margin, QA cells only (S5 §10.1 R33): unset (set by the owner in a flagged commit before pool P opens) | the Afterglow wrapper at γ = 1e-3 must give keep-sets near-identical to the unwrapped press within that tolerance, and at the configured γ must differ from it beyond the tolerance on at least one needle sub-task, else the wrapper is broken (no-op fault, S5 §10.1 R26); a search that loses to LU-KV + EA's keep-set is broken | Step 0 positive control fails → search broken: fix it before Axis 2, under the re-run rule above (S5 §10.2 R49, §10.3 R54); venue trigger fails, or cannot be evaluated (it has then not held; S5 §10.3 R60) → TMLR; ICLR 2028 with 16k / LongBench and a second model family; ICML 2027 workshop (`configs/gates.yaml` version 2.4.1 `G4_residual.on_fail`, added in v2.1). Separately, pre-declared move: if no 4k residual exceeds the measured fp16 floor, 0.9375 removal or 16k fresh-seed RULER / LooGLE on pool G (LongBench only as pool-P reporting; S5 §10.2 R46), in the order declared with the trigger rules (lead proposal: 0.9375 removal, then the 16k branch only if still empty); "rival accounts suffice" is declared only after the move, and only if at least one task family has reachable n and, in every such family, the 95% CI upper bound of the best-rival residual, read on half B, is ≤ floor + trigger margin, at 4k and after the move; if no family has reachable n, the verdict is "inconclusive" (S5 §10.1 R18, R20; §10.2 R43; §10.3 R56) |
| `G6_mlp_path` (G6) | optional, deferred with fork B; not in Phase 0. Oracle agreement along the reader ladder R0–R7 (§4.4) | if run: overall R2 − R1 ≥ 0.05 Spearman (the single primary endpoint; ≥ 0.10 in layers 0–15 is secondary); community claim: CI lower bounds of R5 − R3 ≥ 0.03 and of R5 − R4 > 0 | R3 drawn with a different random seed per rung must not pass R5's criterion in any of 20 draws (S2 M27; `configs/gates.yaml` v2.4; added in v2.1) | drop fork B, or keep the term without the word "community" |
| `G7_writer_side` (G7) | moved out of Phase 0. Added AUROC of community signatures for position-level damage (H6) | ≥ 0.02 | unset (set by the owner in a flagged commit before G7 runs) | stop H6, report the negative |
| `G8_decode_state` (G8) | moved out of Phase 0. Forward detectability of certified activity; persistence (H8) | AUROC ≥ 0.8; lag-64 autocorrelation ≥ 0.3 and ≥ 2× shuffled | time-shuffled activity (the ≥ 2× ratio criterion; `configs/gates.yaml` v2.4; added in v2.1) | do not build H8 |

**G3 pilot outcomes (Phase 0).**
- *Proceed*: the instrument is valid (O1–O3 and the planted cases classified correctly;
  wrong-context restoration ≤ 0.05) and n_max is reachable → the decisive test runs in Phase 1 on
  pool P.
- *Void*: any organism or planted case misclassified → Axis 2 void: report Axis 1 only, or fix and
  re-run the pilot under the re-run rule (global rules above; S5 §10.2 R49, §10.3 R54).
- *Descriptive*: n_max unreachable → Axis 2 descriptive only, and venue-trigger item (iii) fails.

**Schedule (weeks 1–5).**

| Week | Card A | Card B | Card C | Decided |
|---|---|---|---|---|
| 1 | Smoke test; segment-aware oracle build | G2 coverage screen part 1 (Instruct recalibration slice; G2-precision paired fp16/fp32) | KVPress env; harness B1; G0 cells | gates commit (flagged) lands first; G2-precision |
| 2 | G1 (replay vs naive) and fp16 noise floor | G2 coverage screen part 2 (nulls; branches) | G0: nine cells incl. LU-KV + EA 0.75/0.875, EA 0.875, KVzip, KVzip+ | **G0, G1, G2** |
| 3 | G1b with planted faults F1–F8 | G3b relay split pilot (pool G) | G4-residual pilot (8 cells) + Step 0 pilot | **G1b, G3b** |
| 4 | G3 organisms O1–O3 and power pilot (pool G) | G3 secondary concentration checks with nulls (half B of pool G) | spare / reruns | **G3 (pilot), G4-residual** |
| 5 | Buffer; decision meeting with the venue trigger | | | decision |

Why G1b and G3b sit between G2 and G3: the G3 pilot depends on both (G1b certifies the oracle that
G3's restoration uses; G3b fixes the row set). G4-residual (week 3) defines the residual cells
that G3's primary test uses. Nothing else (no method work, no G6–G8) sits between G0/G1 and G2/G3.
**The decisive held-out G3 test is no longer in Phase 0**: Phase 0 runs only the G3 pilot
(organisms, instrument validation, power), with three outcomes (listed above); the decisive test
runs on pool P in Phase 1.
Out of Phase 0 (council): the full rival factorial, KeyDiff × Afterglow, LU-KV curve
regeneration, construction (b) of the old G2 (moving the first part of a released prompt to
distance d; exploratory only), P3 GPU work (full-prefix re-certification); G6 (fork B) deferred;
G7, G8 out.

**Outcome map** (Phase 0 decision meeting).

| Reading | Consequence |
|---|---|
| G0 fails | fix the harness; nothing else proceeds |
| G1 fails | use sampled exact knockouts only |
| G1b fails | B3 may not label anything; fix the oracle, under the re-run rule (global rules above; S5 §10.2 R49, §10.3 R54) |
| G2-precision fails | fp16 unsafe for attribution and tests: use fp32 for the target-position tail |
| G2 coverage screen fails (positive control passes, nulls fail) | drop community, keep neurons: arm (b) stays primary; "community" leaves the title and abstract; the failed screen is reported |
| G2 coverage screen void (positive control 180900 fails, or a null does not fail) | fix the instrument; the failed screen is not a reportable finding (S5 §10.1 R25, §10.3 R55); the repaired screen is read under the re-run rule (S5 §10.2 R49, §10.3 R54) |
| G3b void (a validation circuit misclassified) | no answer-read-path claims until fixed; G3 depends on G3b |
| Step 0 positive control fails | search broken: fix it before Axis 2, under the re-run rule (S5 §10.2 R49, §10.3 R54) |
| G3 pilot void | Axis 2 void: report Axis 1 only (rival-repair table, Step 0), or fix and re-run the pilot under the re-run rule (S5 §10.2 R49, §10.3 R54); the organisms are classified with δ, the recovery floor, the r*-selection rule and the band-placement rule signed before the pilot runs (§4.2b; S5 §10.2 R41) |
| G3 pilot descriptive | Axis 2 descriptive only; venue-trigger item (iii) fails |
| No 4k residual above the measured fp16 floor | pre-declared move: 0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G (LongBench only as pool-P reporting; S5 §10.2 R46), in the order declared with the trigger rules (lead proposal: 0.9375 removal, then the 16k branch only if still empty); this triggers the move, not the "rival accounts suffice" verdict (S5 §10.1 R18, R20) |
| At least one task family has reachable n and, in every such family, the 95% CI upper bound of the best-rival residual, read on half B of pool G, is ≤ floor + trigger margin, at 4k and after the move | "rival accounts suffice", worded conditionally while the model and data behind LU-KV's shipped curves are unknown; families without reachable n are reported as inconclusive (§4.2a; S5 §10.1 R18, §10.2 R43, §10.3 R56) |
| No task family has reachable n | "inconclusive", never "rival accounts suffice" (S5 §10.2 R43) |
| Venue trigger holds (§1) | NeurIPS 2027 main track |
| Venue trigger fails, or cannot be evaluated (a trigger that cannot be evaluated has not held; S5 §10.3 R60) | TMLR (best fit); ICLR 2028 (late Sept 2027, estimated) with 16k / LongBench and a second model family; an ICML 2027 workshop paper from the rival-repair table plus the coverage measurement |

Every branch of C1 is reportable, including "rival accounts suffice".

---

## 7. Implementation strategy

Nothing below is to be built until this plan is accepted. Order matters: the harness precedes any
method. The build order follows the Phase 0 schedule (§6): the smoke test, the segment-aware oracle
and harness B1 in week 1; the G2 screen in weeks 1–2; G0 and G1 in week 2; G1b, G3b, the
G4-residual pilot and the Step 0 pilot in week 3; the G3 pilot in week 4. No method work sits
between G0/G1 and G2/G3.

| Module | Purpose | Reuse |
|---|---|---|
| `harness/` | KVPress at a pinned commit, with the model-id keys patched so one model load serves LU-KV and DuoAttention; question-hidden and question-visible runners; uniform-physical and global budgets; the physically pruned, teacher-forced pass B1-TF; a pool loader that refuses a pool with a null hash, and pool P before its freeze commit (`configs/data_pools.yaml`); a pool-overlap check (no item, by normalised-text hash, in two pools) that must fail on a planted duplicate (`configs/data_pools.yaml` `checks`; a lead addition in S5); per-sample logging | KVPress; repo's `data/*.jsonl` (LongBench v1, `ARCHITECTURE.md` §3, i.e. pool P: loaded only through the pool loader after P's freeze commit; never used for design) |
| `baselines/` | the eight baselines below as KVPress presses (Behavior-Preserving KV re-implemented; conditional); SubKV and GraphEviction (v1 project code) ported for the appendix; `rivals.py` — Axis 1 (§4.2a): G4-residual pilot, residual table, QA 2×2 and the Afterglow wrapper (query-aware regime only); `step0.py` — the Step 0 search (layout as in `ARCHITECTURE.md` §3) | KVPress (`LUKVPress`, `DuoAttentionPress`, `AfterglowPress`); `subkv/`, `eviction/graph_evict.py` (fix weight-as-distance) |
| `oracle/` | segment-aware replay B3 (P / C / Q / A); exact and first-order knockouts; set-level tests; G1b tiers with planted faults F1–F8 | Goodfire `tail.py` (MIT), extended to a multi-row tail |
| `communities/` | loader for the released dictionary; G2-precision; G2 coverage screen; discovery on context-necessary prompts only if it becomes necessary | Goodfire pipeline; `leidenalg` |
| `paths/` | (1.1), (1.2) and context dependence; head map $B$ (only if G2 passes or fork B runs); G3b relay masks; Axis-2 arms at matched rank (head-output directions, neurons, PLS / PCA); Rec(arm) and Rec_h | repo's hook pattern, moved to MLP `down_proj` input |
| `scores/` | fork B as a KVPress press, only if fork B runs (optional, deferred); static matrices | the Behavior-Preserving KV re-implementation |
| `results/` | every run writes config, seed, git commit, per-sample outputs; G0's per-item outputs are sealed (hash recorded) | — (the old runs kept none) |

**Baselines — 8 (+ references).** References (not counted): full cache; random.

| # | Method | Family | Regime | Source |
|---|---|---|---|---|
| 1 | StreamingLLM | structural (sinks + window) | both | KVPress |
| 2 | SnapKV | observation-window attention | question visible | KVPress |
| 3 | Expected Attention (uniform budgets, ε 0.02, sink 4, window 1) | analytic future query | question hidden | KVPress |
| 4 | **LU-KV + Expected Attention** | head-level allocation (mandatory rival) | question hidden | KVPress |
| 5 | **DuoAttention** (released gates, plus the on-the-fly-gates variant; reported by the fraction of entries removed, nominal head fraction stated) | head-level retrieval/streaming | both | KVPress |
| 6 | KVzip | reconstruction | question hidden | KVPress |
| 7 | **KVzip+** | reconstruction with output normalisation (rival repair for aggregation) | question hidden | KVPress |
| 8 | Behavior-Preserving KV (**conditional**: main table only if fork B runs; otherwise the question-visible appendix table) | output-aware (direct path) | question visible | re-implemented |

Rival-repair wrapper, not a standalone baseline: Afterglow, query-aware regime only, configured as
KVPress's registry entry `critical_adakv_snapkv_afterglow` (the leaderboard snapshot has no
Afterglow cell; S4 App. D).
**Owner decision (flagged):** KVzip+ replaces KeyDiff in the 8 on the council's recommendation
(KVzip+ cwe 93.94 vs KVzip 84.34 at 0.875; cross-run cells,
lead-recomputed (2026-11-21, Space commit e81fc403a5; `paper/review/checks/recompute_leaderboard_cells.py`),
also verified by the council judge, S4 App. D); KeyDiff moves to the appendix.
Appendix only: SubKV and GraphEviction (v1 project code, ported and run once in the new harness),
KeyDiff. Dropped from main tables: EchoPress, KVgrad, KVzap, Compactor, CriticalKV, DropKV,
PyramidKV, Ada-KV, HeadKV, CAKE, LaProx, TOVA, Knorm, ChunkKV, R-KV, BeaconKV, ThinKV, CommunityKV,
CAOTE, DefensiveKV, GVote, LookaheadKV / LAQ, AgentKV, TRIM-KV, and Expected Attention with offline
statistics (a fork-A proxy control, withdrawn with fork A). "Random with the prompt kept" is a
variant of the random reference. `ObservedAttentionPress` and `KVComposePress` are not used
(memory, `paper/review/S3_FEASIBILITY_REPORT.md`).
C2's score set (the causal-fidelity benchmark of eviction scores) is the scoring rules of these 8
plus the appendix entries; it replaces "≥ 12 published scores" (lead decision; the owner may widen
it).

Not reused: `benchmarks/*_runner.py`, `benchmarks/perplexity.py`, `kv_cache/`.

---

## 8. What is and is not claimed

Claimed only if supported, and only in this wording (from `paper/review/S1_LITERATURE_REPORT.md` §5;
`NOVELTY_AUDIT.md` §7 keeps the list of available claims):
- The readings of the two-axis audit on whichever branch the pre-registered tests return (§4.2),
  including "rival accounts suffice" (only after the pre-declared move, and only if at least one
  task family has reachable n and, in every such family, the 95% CI upper bound of the best-rival
  residual is ≤ floor + trigger margin, at 4k and after the move, read on half B of pool G, §4.2a;
  S5 §10.1 R18, §10.2 R43, §10.3 R56)
  and a failed coverage screen (only if its positive control passes and its nulls fail, §6; S5
  §10.1 R25).
- The rival-repair table: the strongest training-free repairs of question-hidden eviction on one
  model family, with per-sub-task residuals.
- "An entry-granular causal benchmark of eviction scores with set-level tests, certified against
  the physical-pruning harness" (C2; its score set is fixed in §7).
- "A systematic, null-calibrated identification of context-reading neuron communities, resolved
  to KV groups" — only if the G2 coverage screen passes, arm (c) meets the G3 "beyond heads and
  beyond PLS" rule, and G3-concentration (secondary) passes with every null failing on the
  dictionary later phases load (`configs/gates.yaml` `community_word_in_claim`; S5 §2.5); and then
  as an extension of cited work (C1a), not a contribution claim (`NOVELTY_AUDIT.md` §7).
- The restoration-based decomposition of KV-eviction damage over neuron units vs heads vs
  same-space subspaces, only with the search statement: "Searches of arXiv, OpenReview (search
  API), ACL Anthology, Semantic Scholar/OpenAlex and transformer-circuits found no earlier
  decomposition of KV-eviction damage over causally validated neuron groups; four close OpenReview
  submissions could not be opened (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev)." Blocked or
  partial, and therefore not evidence of absence (one list in every plan file, S5 §10.1 R35;
  `paper/review/S1_LITERATURE_REPORT.md` §6): OpenReview note endpoints (403) for t8K5QVa4lU,
  IhsolEaSIb, eAMLpW74rV, mzHYHjcJev and Afterglow w2RJU9nP89 (full texts unread); Google Scholar
  (403); DBLP (bot check); Semantic Scholar (429 on most calls); one arXiv export-API batch.
  Confidence: moderate. Scope: the quoted
  statement covers decompositions over causally validated neuron groups (S1 §2, §5) and says
  nothing about same-space subspaces; S1 §7 also records none found within reach over MLP neurons
  or features. Neighbours narrow the claim (`NOVELTY_AUDIT.md` §4): head-level localisation and
  restoration of retrieval loss in sparse-attention models (*Lost in a Few Heads*,
  arXiv:2611.21917, full text; S1 §4); a retrieval-vs-readout account built on frozen retrieval
  heads (KI4Zhu4F05, abstract only; S4 App. C–D); heads vs MLP neurons restored for quantization
  damage (Pinpoint Quantization, mcts2oO1Og, abstract only; S1 §3); the unit-vs-subspace question
  in general (4X3mMoAJwr, abstract only).

Withdrawn priority sentences (S1 §5): the priority claim for identifying context-reading
communities and their head interfaces (shown qualitatively in Goodfire's essay; neuron-to-head
links in arXiv:2402.15055 and 4aYh43qOZi, abstract only); the size claim for the causal benchmark
(≈1.5M head-level interventions already exist — *Beyond Attention Entropy*, Zenodo, not peer
reviewed, S1 §3; no count of entry-level studies was made); the single-pass interpretable score
(fork A is withdrawn).

Not claimed: any priority or size statement outside the search-statement form above — none for
downstream-aware scores, mixtures of future queries or knockout oracles; C1a and C1b_i, which are
cited, not claimed (§1); any benefit of interpretability before the controls; anything from the
old manuscript; an unconditional "rival accounts suffice" while the model and data behind LU-KV's
shipped curves are unknown; "rival accounts suffice" at 4k alone, before the pre-declared move (S5
§10.1 R18), or when no task family has reachable n (S5 §10.2 R43). Novelty 4/10 and the venue odds in §1 are judgements of the Stage 4
council (an in-project AI reading, not peer review), not data.

Stated openly in the paper: that fork A was withdrawn as specified (§4.3); that fork B, if run,
extends Behavior-Preserving KV; that the released communities come from Goodfire's method, found
on the base model; the head- and span-level accounts of needle failures (LU-KV; Afterglow, abstract
only; §2); that the public leaderboard aggregates on pool P were known to us (G0 carve-out, §6);
that the confirmatory 4k residual cells come from reserved-seed RULER-4k items that G0 did not run
(§4.2a; S5 §10.3 R59); which gates failed.
