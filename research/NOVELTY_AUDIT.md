# Novelty Audit

Date: 2026-11-20; updated 2026-11-21 (Stage 5). Three literature searches fed the first version:
a broad threat search on the original ideas, a targeted search on downstream-aware payload
metrics, and a targeted search on future-query models. Search logs, including queries that
returned nothing, are in `NOTES.md`. The 2026-11-21 update applies `paper/review/S5_CHANGE_SPEC.md` §0–§9
where they bear on this file, and the lead resolutions of its §10 (R1–R17), §10.1 (R18–R38),
§10.2 (R39–R50) and §10.3 (R51–R61), all pending owner sign-off. It adds the Stage 1 literature passes (interpretability, head-level
work, 2026 KV-eviction papers, and a gap-fill workflow with adversarial skeptics;
`paper/review/S1_LITERATURE_REPORT.md` §1, §6) and the Stage 4 council's novelty re-score
(`paper/review/S4_COUNCIL_REPORT.md`). The Stage 1–4 reports (S1–S4) are in-project AI readings, not
peer review; their issue ids (e.g. S2 M14) are cited as sources.

Evidence labels: **[V]** I opened the primary source; **[FT]** an agent read the full text;
**[ABS]** abstract only; **[SRC]** source code read. Entries added on 2026-11-21 carry the access
label that S1 or the S4 council judge gives: S1's [full] is written [FT], its [abs] [ABS], and its
[repository] V. The KVPress leaderboard cells quoted here are lead-recomputed (2026-11-21, Space
commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py) from the Space's raw
`metrics.json`; the script's `--assert` run checks the means of 13 cells (each the mean of 13
sub-task scores) against the values stated in the plan and exits 0, and a planted wrong mean is
caught; the sub-task values it prints are not asserted (S5 §10.1 R36;
`paper/review/checks/recompute_leaderboard_cells.out.txt`).
Gate names follow configs/gates.yaml version 2.4.1 (short forms as in S5, e.g. G4-residual for
`G4_residual`, G1b for `G1b_oracle_equals_harness`); pool names follow configs/data_pools.yaml version 1.4.
Rename note: G2a → G2-precision; G2b (transfer) retired, replaced by the G2 coverage screen; the G4 routing ceiling retired with fork A, replaced by G4-residual; G5 retired.

---

## 1. Verdict

Rewritten 2026-11-21 from the Stage 1 novelty table (`paper/review/S1_LITERATURE_REPORT.md` §3, §5) and
the Stage 4 council (`paper/review/S4_COUNCIL_REPORT.md`); S1, S2 and S4 are in-project AI readings, not
peer review.
"Within reach" means within the searches listed in §4 (and S1 §1, §6), with the blocked sources
of §8; it is never evidence of absence.

| Proposed contribution | Status (within reach) | Confidence and access |
|---|---|---|
| **C1a.** Context-reading neuron communities linked across positions to heads and cache entries (H1) | **Cited, not claimed.** Minor-to-moderate extension: shown qualitatively in Cammarata's essay; neurons traced to upstream heads by Neo et al.; same-position input decomposition plus community grouping by Tigges et al. Not "first" | Closest sources read in full [FT] (4aYh43qOZi [ABS]). Live race: the Goodfire team names this as its next step |
| **C1b_i.** Exact value-side and query-side attributions at raw-neuron level (H1) | **Cited, not claimed.** Already done (Arora et al.; *Every Component Is a Lookup*; *Few Neurons, Many Roles*; Anthropic's attribution graphs and QK attribution): a tool, not a contribution | Closest sources read in full [FT], except *Few Neurons, Many Roles* [ABS] |
| **C1b_ii.** Restoration-based decomposition of KV-eviction damage over neuron units vs heads vs same-space subspaces — the one distinctive element of the new C1 (H1) | **Not found within reach** | Moderate. The full texts of four close OpenReview papers (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) and of Afterglow are unread; the closest precedents (*Few Neurons, Many Roles*, Pinpoint Quantization, *Binding Breaks First*, *Active Readout Paths*) were read as abstracts only |
| **C2.** Entry-granular causal knockout benchmark with set-level tests; oracle certified equal to the physical-pruning harness, G1b (H2) | **Minor variation** in protocol: ERASER (2019) is the ancestor of the set-level tests; *Causal Evidence Sets* builds block-level sets for KV pruning. Only entry granularity, scale and the G1b certification remain. Never "largest" | ERASER and *Causal Evidence Sets* read in full [FT]; SWIFT [ABS] |
| **Rival-repair table** (Axis 1) | Each repair already exists (LU-KV head budgets; Afterglow span propagation; KVzip+ in KVPress), so the table is an audit, not a new method; the retrieval-vs-readout frame of its secondary taxonomy is already publicly posted (PZDTTxXJ36, ICLR 2027 submission; KI4Zhu4F05, desk-rejected ICLR 2027 submission; abstracts only) | judgement (S4 council seat; S4 App. C); Afterglow and both framing papers [ABS] |
| **C3.** Future-attention estimate conditioned on interpretable functional units (fork A, H3) | **Withdrawn (2026-11-21):** LU-KV head budgets on Expected Attention remove its motivating failure — S2 M14; S5 §1 (stub in §4). The query-aware needle failure has a span-by-head account in Afterglow (abstract only; S5 §9) | — |
| **C4.** MLP-neuron-mediated path term in output-aware scoring (fork B, H4: optional, deferred; not in Phase 0) | **Minor variation** of Behavior-Preserving KV | Behavior-Preserving KV [V] and *Causal Evidence Sets* [FT] read in full; KVgrad [ABS + code], SWIFT [ABS] |
| Functional redundancy / coverage (H5) | **Minor variation** of R-KV / KeyDiff / SCTS | high (judgement, 2026-11-20 audit; not re-assessed in S1) |
| Per-layer/head budgets from functional importance (H7) | **Already done** in several forms | high (judgement, 2026-11-20 audit; not re-assessed in S1) |
| Oracle-distilled predictor (H9) | **Already done** | high (judgement, 2026-11-20 audit; not re-assessed in S1) |
| Attention-chunk communities — the existing SubKV (H10) | **Minor variation and combination**; concurrent near-neighbours exist | high (judgement, 2026-11-20 audit; not re-assessed in S1) |

The 2026-11-20 percentage confidences (and the old C4 verdict "MLP-neuron reader term: not found")
are replaced by S1's qualitative verdicts; S1 §3 gives no percentages. Full text in git history
before this commit.

**Novelty: 4/10** — the council judge's judgement, not data (the seats gave 4, 5 and 4; an
in-project AI reading, not peer review). Conditional scores, also judgement: ≈ 6/10 if a held-out,
band-matched neuron effect survives both the head arm and the PLS arm on a non-needle residual and
replicates on a second model family; ≈ 3/10 for a "rivals suffice" result.

**Could not be opened** (not evidence of absence; the list S5 §10.1 R35 fixes for every plan
file; details in §8): OpenReview note endpoints (403) for four close submissions — t8K5QVa4lU
(*How Active Readout Paths Shape KV-Cache Sensitivity*), IhsolEaSIb (*Binding Breaks First*),
eAMLpW74rV (*What Survives Eviction?*) and mzHYHjcJev (SWIFT) — and for Afterglow (w2RJU9nP89),
so these five full texts are unread; Google Scholar (403); DBLP (bot check); Semantic Scholar (429
on most calls); one arXiv export-API batch. Further OpenReview full texts that were not opened are
listed in §8.

**Consequence.** The paper cannot be sold as "a better eviction score" or as "graph communities
for eviction". Its central claim (`paper/review/S5_CHANGE_SPEC.md` §1; the council's decision, adopted as
default, owner sign-off pending) is *a two-axis audit of question-hidden KV-eviction damage on
Llama-3.1-8B-Instruct*:
- **Axis 1 — why selection fails.** After the strongest training-free repairs (token-level span
  propagation; head-level offline budgets, LU-KV; KVzip+ scoring normalisation), is the remaining
  damage (a) not recovered by an answer-aware subset keep-set search at that budget, (b)
  recoverable only by a selection that knows the question, or (c) recoverable and missed for
  other reasons? A search gives a lower bound on recoverability: it can show that damage is
  recoverable, never that no subset recovers it.
- **Axis 2 — where the recoverable remainder is mediated.** By head-output directions; by MLP
  neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
  (diffuse).
- A pre-registered two-sided test with planted organisms and nulls decides; every outcome is
  reportable. The word "community" appears only if the coverage screen (G2) passes.
- Stated prior (from verified public cells, not V100 fp16): the most likely 4k answer is "rival
  accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench.

| | Contribution | Status |
|---|---|---|
| **C1** (lead) | The two-axis audit above: rival-repair residual (Axis 1) and the two-sided, dimension-matched mediation test (Axis 2) | analysis; publishable on every branch |
| **C2** (instrument) | Segment-aware oracle certified equal to the physical-pruning harness (G1b), and entry-granular causal labels with set-level tests | instrument; no "largest" |
| **Rival-repair table** | Strongest training-free repairs of question-hidden eviction on one model family, with per-sub-task residuals | result; candidate for an early workshop paper |
| C3 (fork A) | **Withdrawn as specified** (M14). A successor only if it beats LU-KV + EA under both budget modes | withdrawn |
| C4 (fork B) | Neuron-mediated path in output-aware scoring | optional, deprioritised |

C1a, C1b_i and C1b_ii are the parts of the old C1 that S1 assessed. The new C1 keeps C1b_ii as its
distinctive element and cites C1a and C1b_i.

---

## 2. The closest prior works

Updated 2026-11-21 so that the closest work for the two-axis audit (§1) is covered
(`paper/review/S5_CHANGE_SPEC.md` §7, §9). Access labels follow S1 and the S4 council judge; S1, S2 and
S4 are in-project AI readings, not peer review. The 2026-11-20 entries that were closest to the withdrawn
C3 (Expected Attention; BeaconKV and AgentKV; KVzip and EchoPress) now sit under "Also close".

### 2.1 LU-KV — arXiv:2602.08585 [FT; leaderboard cells V], and Afterglow — OpenReview w2RJU9nP89 [ABS]
LU-KV allocates the cache budget per head from an offline-profiled importance curve (the maximum
over future steps of attention × ‖vW_O‖, per head and token); KVPress registers one LU-KV curve,
for Expected Attention, under the Llama-3.1-8B-Instruct model id (kvpress main, fetched
2026-11-21, not the project's pinned commit; council-judge-verified, S4 App. D). On the KVPress
leaderboard (RULER-4k, question hidden), LU-KV budgets lift Expected Attention's `niah_single_3`
from 11.4 to 100.0 at 0.75 removed and from 0.0 to 92.6 at 0.875 (means 95.06 and 91.83; full
cache 95.69). These cells are lead-recomputed (2026-11-21, Space commit e81fc403a5;
paper/review/checks/recompute_leaderboard_cells.py) from `metrics.json`; the means are asserted, the
`niah_single_3` values are printed by the same run (S5 §10.1 R36); the council judge also verified
both (S4 App. D). It is the closest prior work to fork A's head weights and removes the needle
failure that motivated fork A (S2 M14). Limits: these are masked,
non-uniform budgets on the leaderboard set, and LU-KV's 0.875 row removes 0.880. The leaderboard's
Expected Attention row is AdaKV-wrapped, with scorer settings other than those of LU-KV's inner
scorer, so these lifts mix allocation with scorer settings (S4 App. C; S5 §2.3b: that row is an
anchor only); the Phase 0 pilot's uniform-budget EA arm with LU-KV's inner-scorer settings is there
to separate the two. Every leaderboard cell ran with flash_attention_2 and dtype auto, not V100
fp16 (`configs/gates.yaml` G0_harness.provenance_note). Which model (base or Instruct) and which
data built the shipped curves is unknown (S4 App. D), so any "rivals suffice" verdict is worded
conditionally, and none is stated before the pre-declared move has been run under trigger rules
fixed in advance, or when no task family has reachable n (§7; S5 §10.1 R18, R19; §10.2 R43).
Afterglow (ACL ARR October 2026 submission) analyses query-aware eviction: attention scores locate
where an answer span starts but fade over the rest of it, so later span tokens survive in only a
few KV heads. Its fix sets each token's score to the maximum of its own and its predecessors'
decayed scores. Abstract, as checked by the council judge: needle sub-tasks 49–74 → 98–100 at
87.5% removed; +17–30 points over 13 RULER-4K tasks. It already gives a span-by-head account of
query-aware needle failures and is cited next to LU-KV wherever needle failures are explained.
The full text is unread; whether it contains a value-length or question-hidden analysis is open.

### 2.2 *Lost in a Few Heads* — arXiv:2611.21917 [FT], and *Beyond Attention Entropy* — Zenodo 10.5281/zenodo.23687858 [FT; not peer reviewed]
*Lost in a Few Heads* traces multi-key retrieval loss in trained sparse-attention models to 3–4
"blind" KV heads whose block selector misses the needle; full attention in those heads alone
recovers most of the loss, without training. The setting is block selection in trained sparse
attention, not post-hoc eviction, and the unit is the head.
*Beyond Attention Entropy* (a preprint) runs about 1.5M single-head interventions on Qwen2.5-1.5B,
SmolLM2-1.7B and Mistral-7B-v0.3 (not Llama-3.1-8B), 137 prompts: a forward-only per-head score
predicts single-head approximation damage at AUROC 0.93–0.96, attention entropy at 0.58–0.81. Each
intervention approximates one head (top-k or sink + window) at the final query position; none is
multi-entry KV eviction.
Bearing: head-level damage is localised and predictable, and the needle failures already have
head- and span-level repairs (LU-KV; Afterglow, abstract only), so Axis 2 must show what neurons
add beyond heads and beyond a same-space subspace.

### 2.3 Pinpoint Quantization — OpenReview mcts2oO1Og [ABS], *Few Neurons, Many Roles* — OpenReview lsAebgJ9sd [ABS], and *Neural networks are more modular than single neurons suggest* — OpenReview 4X3mMoAJwr [ABS]
Pinpoint Quantization (ICLR 2027 submission) traces sub-4-bit weight-quantization damage to a
sparse set of modules — attention heads show direction shifts, MLP neurons magnitude suppression —
and restoring a sparse set of modules recovers most of the loss. It compares heads and MLP neurons
as loci of compression damage, with restoration, but for weight quantization rather than KV
eviction, and over modules rather than certified neuron groups.
*Few Neurons, Many Roles* (ICLR 2027, withdrawn) finds sparse MLP neurons that control the BOS
attention sink; exact softmax decomposition and live restoration show that they act through later
queries and keys, and restoring the sink alone does not restore the behavioural effect. A
restore-and-measure precedent, on the sink pathway only.
4X3mMoAJwr (NeurIPS 2026 poster) studies vision models, language models and RNNs and reports that
"networks which lack unit-level modularity nonetheless often exhibit clear functional modularity at
the subspace level" (abstract; `raw/S1_gapfill_full.json`); it does not study eviction. It poses the
unit-vs-subspace question in general; its finding is the outcome the same-space PLS / PCA arm of
Axis 2 is there to detect (S4 App. C).
Bearing: these are the closest precedents for C1b_ii; §4 gives the search statement and what could
not be opened.

### 2.4 Neuron Communities — arXiv:2611.23112 [V], and the closest work on neurons, heads and positions (C1a)
Shilov et al. (Goodfire), 17 Nov 2026. Source of the functional units. Attribution and causal tests
"only at the final token position"; states this "will inevitably miss communities that operate
across multiple positions"; interaction with attention heads untested. No application to caches,
pruning or compression. Semantic Scholar listed 0 citing papers on 2026-11-20, three days after the
arXiv release (likely indexing lag, not evidence of zero citers; `raw/S1_interp_literature.md`,
`raw/S1_recent_2026.md`).
- **Cammarata, *Neural Networks Are Already Clean*** (Goodfire essay, Oct 2026) [FT; an informal
  essay]: in Qwen3-32B, specific heads read neurons at source tokens and write onto a destination
  neuron, checked by head ablation and attention blocking, on hand-picked examples. This shows the
  C1a idea qualitatively.
- **Tigges et al., *Neurons as an Interpretable Basis*** (Goodfire, Nov 2026) [FT]: exact
  same-position input decomposition of neurons plus community grouping; names attention mediation
  as next work — a live race for C1a.
- **Neo, Cohen, Barez, *Interpreting Context Look-ups in Transformers: Investigating Attention-MLP
  Interactions*** — arXiv:2402.15055, EMNLP 2024 [FT]: traces neurons to the upstream attention
  heads responsible for them.

### 2.5 Arora et al. — arXiv:2601.22594 [V], and *Every Component Is a Lookup* — arXiv:2605.23393 [FT]
Arora, Wu, Steinhardt, Schwettmann, *Language Model Circuits Are Sparse in the Neuron Basis*:
gradient-based circuit tracing on raw MLP neurons of Llama-3.1-8B-Instruct; "the same unit at
different token positions" are distinct nodes, and the attention pattern is treated "as a constant
elementwise multiplier … on the value activations". This is cross-position neuron-to-neuron
attribution through frozen attention — the machinery behind our value-side decomposition. No
mention of caches. Its list of always-on neurons overlaps Goodfire's hub list (e.g. L23/N306,
L20/N3972, L18/N7417, L16/N1241, L13/N4208), a small sign that such units carry over between the
base and Instruct models.
*Every Component Is a Lookup* holds attention and MLP selections at their forward-pass values and
passes credit recursively, first to entries (source positions for a head, neurons for an MLP) and
then to the upstream writers of each entry's score or value — split into Q, K and V branches at
heads, and over the writers of each neuron's pre-activation at MLPs. It measures contribution, not
intervention effect, on GPT-2 and Pythia only, with no KV cache and no eviction. With Arora et al.
and *Few Neurons, Many Roles* (§2.3) it makes C1b_i a tool: cited, not claimed.

### 2.6 ERASER — arXiv:1911.03429 [FT], and *Learning What Matters: Causal Evidence Sets* — arXiv:2607.21692 [FT]
ERASER (2019) defines comprehensiveness (the drop when the top-k set is removed — a necessity test)
and sufficiency (the prediction with only the top-k set kept), over binned budgets against random
orderings: the set-level tests that C2 moves to cache entries. *Causal Evidence Sets* builds block-
and record-level necessity and sufficiency sets for context pruning by masking attention into a
block at every layer, including pre-query and physical eviction, on several models including
Llama-3.1-8B. What C2 keeps: entry (position, layer, KV-group) granularity, scale, and an oracle
certified equal to the physical-pruning harness (G1b).

### 2.7 Behavior-Preserving KV Cache Compression — arXiv:2610.06479 [V, from LaTeX source] (C4, fork B: optional, deferred; not in Phase 0)
Hwang, Jang, et al., 5 Oct 2026. Scores an eviction by the estimated KL between full-cache and
compressed-cache next-token distributions. The removed term (with attention renormalisation) is
propagated along the **direct residual path** through the final-norm Jacobian and unembedding;
quote: "treats the responses of later attention, MLP, and normalization layers as approximation
error". Mask is shared across KV heads within a layer; scoring positions are prompt-end or recent
generated tokens; greedy pool refinement. Validated against true masked-cache KL on Llama-3.1-8B.
RULER 8K at 75% evicted: 73.8 vs CAOTE 63.1 vs SnapKV 56.8 (full 80.2).

### Also close (cited, not in §2.1–§2.7)
- **Retrieval vs readout** [ABS, checked by the council judge]: *Restoring Evidence Routing Does
  Not Restore Exact Matching* (OpenReview PZDTTxXJ36, ICLR 2027 submission) reports a
  recovery-decision gap in 45/144 queries under question-agnostic compression, tested with
  equal-byte restoration and a sham. *Extrapolation Collapse Is a Readout Failure* (OpenReview
  KI4Zhu4F05, ICLR 2027, desk rejected) finds, under YaRN context extension rather than eviction,
  that a vote by 20 frozen retrieval heads recovers 71–96% of failures. Both frame the
  retrieval-vs-readout question of Axis 1's secondary taxonomy.
- **Expected Attention — arXiv:2510.00636** [V, arXiv HTML; code details FT/SRC]: Devoto, Jeblick,
  Jégou. Models future queries in a head as **one Gaussian** fitted to the prompt's own pre-RoPE
  queries (a variant loads offline statistics), closed-form expected attention, score
  $(\hat a_i+\epsilon)\lVert W_ov_i\rVert$. Appendix states activations are "predominantly
  unimodal" and that explaining this "is not our goal"; multimodality is not listed as a
  limitation. In the audit it is a baseline with uniform budgets and LU-KV's inner-scorer settings
  (ε 0.02, sink 4, window 1), and the inner scorer of the LU-KV + Expected Attention rival, whose
  head budgets are non-uniform (S5 §2.3b, §4).
- **BeaconKV — arXiv:2609.04971** [V abstract; method FT] **and AgentKV — arXiv:2609.14872** [FT]:
  BeaconKV (ICML 2026): most decode-time queries attend locally; rare "thought revisiting" queries
  read distant context and "cluster into a small number of similarity groups"; keeps 16–32 beacon
  queries by farthest-point sampling and max-pools their attention. AgentKV: "future queries form a
  mixture over think, act, tool, and others phases", components from a chat-template parser, equal
  static weights. Both are decode-time and non-parametric. Closest to the withdrawn C3.
- **KVzip — arXiv:2505.23416, and EchoPress — arXiv:2610.00412** [V abstracts; leaderboard V]:
  KVzip scores entries by the attention they receive while the model reconstructs its own context
  (≈2× prefill). EchoPress approximates that from prefill queries and keys, reconstructing only the
  first chunk, and claims parity from 50% to 90% removed. In our framing these simulate one
  function — verbatim reconstruction — applied everywhere. KVzip+ (KVPress) divides by ‖h‖ and
  multiplies by ‖W_O v‖; at 0.875 removed it scores cwe 93.94 vs KVzip's 84.34 (lead-recomputed
  (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py): the cwe
  values are printed by the run, the means 93.35 and 92.80 asserted; also verified by the council
  judge, S4 App. D; cross-run: the KVzip+ cells use the model-id string
  `Meta-Llama-3.1-8B-Instruct`; S5 §10.1 R36). KVzip and KVzip+ are baselines and Axis-1 rivals
  (KVzip+ replacing KeyDiff in the 8: owner decision pending, S5 §4, §8; `configs/gates.yaml`
  retired.G0_keydiff_cell); EchoPress is out of the main tables (S5 §4).
- **Binding Breaks First** (OpenReview IhsolEaSIb, ICLR 2027 submission) [ABS]: separates
  item-access from binding failures under KV compression, at the level of KV heads and token roles.
  The restoration on selected KV heads vs matched random heads (110 KV heads, 3 contexts) comes
  from the authors' public rebuttal, not the abstract (S4 App. D). Close to C1b_ii; one of the four
  blocked papers (§8).
- **What Survives Eviction?** (OpenReview eAMLpW74rV, TMLR) [ABS]: a behavioural study of span
  eviction. The detail that evicted information is detectable in a later residual comes from
  revision notes, not the abstract (S4 App. D). One of the four blocked papers (§8).
- ***From Embeddings to Attention Heads*** (OpenReview 4aYh43qOZi, ICLR 2027 submission) [ABS]:
  neuron→head links in input-agnostic embedding–MLP–attention circuits (C1a).
- **Anthropic, *Tracing Attention Computation Through Feature Interactions* (2025)** [FT]: attention
  scores as a bilinear function of transcoder-feature activations at query and key positions — the
  precedent for our query-side attribution, at feature rather than raw-neuron level.
- **KVgrad** [SRC + ABS]: $\max_p A\cdot\lVert vW_O\rVert\cdot\lVert\nabla\Phi\rVert$; a downstream
  gradient enters as a scalar norm.
- **SWIFT** (OpenReview mzHYHjcJev, ICLR 2027 submission) [ABS]: second-order output damage,
  reports ≈0.995 correlation with measured damage over 1,792 interventions. One of the four blocked
  papers (§8).
- **"How Active Readout Paths Shape KV-Cache Sensitivity"** (OpenReview t8K5QVa4lU, ICLR 2027,
  withdrawn) [ABS]: asks what a score must observe; static vector magnitude ≈ 0 rank correlation,
  reader routing ≈ 0.75. One of the four blocked papers (§8).
- **AvoKV-E** — arXiv:2610.03007 [FT]: leave-one-out replay oracle, 8-step KL, 892 and 5,440
  token-level candidates, one model, diagnostic only.
- **CommunityKV** — arXiv:2610.00418 [FT], **PRKV** — arXiv:2611.24969 [FT], **ChunkKV** —
  arXiv:2502.00299: the neighbours of the existing SubKV prototype.
- **SCTS** — ACL 2026 [FT]: greedy maximum SAE-concept coverage for visual-token pruning.
- **HeadKV, DuoAttention, retrieval heads**: functional roles at head level.
- **CALFA-KV** — arXiv:2611.10511 [FT]: precomputed diagonal Fisher weighting per KV head, for
  quantisation anchors.

---

## 3. Direct comparison

Rows changed on 2026-11-21 where the claim changed (`paper/review/S5_CHANGE_SPEC.md` §1, §2.3b, §2.4,
§4, §10 R7, R11, R13, §10.1 R23, R24, R25, R33, §10.2 R40, R41, R44, R49 and §10.3 R51–R56,
R59): C1a and C1b_i are
cited, not claimed; Axis 1 and Axis 2 have their own rows; C2 is narrowed; C3 is withdrawn; C4 is
optional. Sources and access labels as in §2; S1, S2 and S4 are in-project AI readings, not peer
review.

| Research aspect | Closest prior work | Our proposed approach | Actual difference |
|---|---|---|---|
| Unit of functional analysis (C1a: cited, not claimed) | Head roles (retrieval heads, DuoAttention, HeadKV); neuron communities at the final position only (Goodfire); heads that read neurons at source tokens and write onto a destination neuron, on hand-picked examples (Cammarata's essay); neurons traced to upstream heads (Neo et al.); same-position neuron input decomposition with community grouping (Tigges et al.) | Neuron units linked across positions to cache entries: attribution-selected neurons as the primary unit arm; communities only if the G2 coverage screen passes | The linking itself is shown qualitatively outside KV work (S1 §3). What remains is a systematic, null-calibrated identification resolved to KV groups — an extension of cited work, not a contribution claim. |
| How a unit is tied to the cache (C1b_i: cited, not claimed) | Goodfire: not studied ("we have not tested that interaction"). Arora et al.: neuron circuits across token positions through frozen attention. *Every Component Is a Lookup*: recursive Q/K/V-branch credit to upstream writers, including MLP neurons' pre-activations. *Few Neurons, Many Roles* (ABS): exact softmax decomposition with live restoration for MLP neurons acting through later queries and keys. Anthropic: attribution graphs across positions, and QK attribution over transcoder features | The same decompositions, with **cache entries** as the source nodes: attention logits over upstream neuron writes (query side), neuron inputs over cached values (value side) | **The technique is not new and is not claimed** (S1: a tool, not a contribution). Using cache entries as the sources is an application of the tool. |
| Explaining eviction failures — Axis 1, why selection fails | Behavioural (Pitfalls), probing (Binding Breaks First, ABS), sensitivity analysis (Active Readout Paths, ABS), diagnostic benchmark (KVDiagnosis, ABS); head-budget repair of the question-hidden needle failure (LU-KV); span-by-head account of query-aware needle failures (Afterglow, ABS); retrieval vs readout (PZDTTxXJ36, ABS; KI4Zhu4F05, ABS, context extension) | Residual damage after the strongest training-free repairs (LU-KV + Expected Attention, KVzip+, Afterglow in the query-aware regime), with the best rival fixed on pool G and the residual measured once on pool P: the best rival is selected on half A of pool G; the trigger residual and any "rivals suffice" interval at the decision meeting are read on half B (outside the reserved slices); the confirmatory residual is the pool-P table, whose 4k cells come from reserved-seed RULER-4k items that G0 did not run (S5 §10.3 R56, R59; `G4_residual.best_rival_halves`). The rule that selects the best rival (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule) is unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; S5 §10.1 R23; `G4_residual.best_rival_selection_rule`). The residual's endpoint and unit (per-sub-task task-score points or per-item answer-token ΔNLL), the definition and measurement procedure of the noise floor it is compared with, and the form of the per-item margin relative to that floor are trigger rules fixed earlier than the others: unset (set by the owner in a flagged commit before the floor is measured in week 2, i.e. in the week-1 gates commit; S5 §10.3 R51, which supersedes the week-3 event of §10.2 R44 for these; `G4_residual.venue_trigger.residual_endpoint_and_floor`). Branch (b) "needs the question" vs (c) "missed for other reasons" is read from a 2×2 on the QA cells (question used for scoring, yes / no × question K/V computed before or after compression) with a pre-declared margin: unset (set by the owner in a flagged commit before pool P opens; S5 §2.3b, §10 R11; `G4_residual.axis1_b_vs_c_margin`). The (b)/(c) split is for QA cells only; non-QA cells report "recovered by the search" vs "not recovered by the search" (Step 0; S5 §10.1 R33; `G4_residual.step0.split_b_vs_c`). Step 0 splits the residual into damage recovered by an answer-aware subset keep-set search and damage not recovered (a lower bound, possibly budget-limited). The search procedure, and with it the share of an item's damage the search must recover for the item to count as recoverable, are unset (set by the owner in a flagged commit before Phase 0 week 3; S5 §10.1 R24; `G4_residual.step0.recoverable_share`). Positive control (must pass): on the same pool-G items the search recovers at least as much as LU-KV + EA's keep-set at the same budget; a search that loses to a fixed published keep-set is broken (S5 §2.3b; `G4_residual.step0`). A repaired search is a new flagged commit that records the failed run; the deciding reading is then taken on pool-G items not used in any earlier run of that control (two reserved, hashed slices of half B, `G_gates_and_design.halves.B_reserve_1` and `B_reserve_2` in configs/data_pools.yaml version 1.4.1); at most two repairs per control (lead proposal, fixed at the pool freeze); when the slices are used up, the last failure stands (S5 §10.2 R49, §10.3 R54; `global_rules.rerun_rule`) | An audit of existing repairs, not a new method; head- and span-level accounts of the needle failures exist. What is added: per-sub-task residuals after the best rival on one model family, and the Step 0 split (judgement: a council seat and S4 App. C, `raw/S4_council_full.json`; not a search result). Most of the close analyses were read as abstracts only — residual risk. |
| Where the remaining damage is mediated — Axis 2 (C1b_ii) | Heads localise compression damage (*Lost in a Few Heads*: 3–4 blind KV heads in trained sparse attention; *Beyond Attention Entropy*, not peer reviewed: single-head damage predicted at AUROC 0.93–0.96); heads vs MLP neurons as loci of weight-quantization damage, with restoration (Pinpoint Quantization, ABS); restoration under a compressed cache at KV-head × token-role level (Binding Breaks First, ABS; detail from the rebuttal); functional modularity often found at the subspace level in networks that lack it at the unit level (4X3mMoAJwr, ABS) | Restoration of head-output directions vs attribution-selected MLP neurons vs same-space PLS / PCA directions at matched rank, on the residual after the best rival; two-sided decision with a margin δ (erratum E3), a recovery floor, organisms O1–O3 and nulls (G3_mediation, two-sided mediation test). δ, the recovery floor, the rule that selects r* from the pool-G band-ceiling curves (council default 32) and the band-placement rule: unset (set by the owner in a flagged commit before the G3 pilot runs, week 4; explicit pilot values allowed; any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5); S5 §10.2 R41; `G3_mediation.phase0_pilot.decision_values_signed_before`). The primary band, in which the headline verdict is read (other bands are secondary), is unset (set by the owner in a flagged commit before the G3 pilot runs, week 4, declared with the band-placement rule; S5 §10.3 R53; `G3_mediation.phase1_decisive.decision.primary_band`). The per-item ΔNLL margin over the fp16 floor is a trigger rule: unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; S5 §10.2 R40; `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`); its form relative to the floor is unset (set by the owner in a flagged commit before the floor is measured in week 2, i.e. in the week-1 gates commit; S5 §10.3 R51; `G4_residual.venue_trigger.residual_endpoint_and_floor`). The Axis-2 item set (which items count toward n) and the rule for cells whose best rival B3 cannot label are trigger rules too: unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; S5 §10.3 R52; `G4_residual.venue_trigger.axis2_item_set`, `G4_residual.venue_trigger.unlabellable_best_rival_cells`); reachable n is computed under them. Nulls that must fail: random neurons at matched depth, random rotated directions, Goodfire's shuffled dictionary (S5 §2.4; `G3_mediation.phase1_decisive`) | Not found within reach (moderate confidence); four close OpenReview papers and Afterglow's full text unread (§4 gives the search statement). Restoration, equivalence testing and head-level localisation are each prior work; what remains is the comparison of neuron units, heads and same-space subspaces on KV-eviction damage. |
| Causal ground truth (C2) | ERASER (set-level comprehensiveness / sufficiency, 2019); *Causal Evidence Sets* (block-level necessity / sufficiency by attention masking, for KV pruning); *Beyond Attention Entropy* (≈1.5M single-head interventions); AvoKV-E (≤5,440 positions, one model); Behavior-Preserving (mask-level, for validation); SWIFT (1,792 interventions, ABS) | Per-(layer, group, position) knockouts at 10⁶ scale, set-level necessity / sufficiency / context-necessity tests, the scoring rules of the 8 baselines plus the appendix entries (SubKV, GraphEviction, KeyDiff), which replaces "≥ 12 published scores" (S5 §4, §10 R13; lead decision, owner confirmation pending, S5 §8); a segment-aware oracle certified equal to the physical-pruning harness (G1b) | Entry granularity, scale and the G1b certification only; the protocol is a minor variation. **Not a new idea**; never "largest". |
| Future-query model (C3, fork A) | LU-KV head budgets (closest to fork A's head weights); one Gaussian per head (Expected Attention, GVote); query clusters at decode time (BeaconKV); parser-defined phase mixture (AgentKV); Monte-Carlo rollouts (LORE-KV); reconstruction (KVzip, EchoPress) | Withdrawn (2026-11-21): LU-KV + Expected Attention removes the motivating failure — S2 M14; S5 §1; Afterglow (abstract only) gives a span-by-head account of the query-aware needle failure (S5 §9) | Stub in §4. |
| Payload metric (C4, fork B: optional, deferred; not in Phase 0) | Isotropic norms (CAOTE, DropKV, LaProx, OBCache, ReST-KV, Expected Attention); unembedding rows on the direct path (Behavior-Preserving); gradient norm (KVgrad) | Add a single hop through selected MLP neurons; static per-head matrix for write-time use | Extends Behavior-Preserving along the path it explicitly omits. The general idea of a downstream-aware payload is **not** new. |
| Role of community structure | Functional modularity often found at the subspace level in networks that lack it at the unit level (4X3mMoAJwr, ABS) | Communities enter G3_mediation only if the G2 coverage screen passes, as secondary arm (c) against the primary unclustered attribution-selected neuron arm, the head arm and the PLS arm; nulls: Goodfire's shuffled dictionary, matched random neurons | The paper states its own negative control. G2 passes only if coverage clears the coverage floor AND the positive control (community 180900) passes AND both nulls fail (S5 §10.3 R55; `G2_coverage.pass_requires`). If G2 fails, the word "community" leaves the title and abstract and the neuron arm stays primary; a failed screen is a reportable finding only if the positive control passes and the nulls fail — otherwise the screen is void (as is any gate whose named null passes or whose planted fault is not caught; S5 §10.3 R55; `global_rules.void_rule`) and the instrument is fixed in a new flagged commit that records the failed run, and the deciding reading is taken on pool-G items not used in any earlier run of that control (reserved slices `B_reserve_1`, `B_reserve_2` of half B; at most two repairs per control, a lead proposal; when the slices are used up, the last failure stands) (S5 §10.1 R25, §10.2 R49, §10.3 R54; `G2_coverage.void_rule`, `global_rules.rerun_rule`). |
| Redundancy | Key cosine (R-KV, KeyDiff, GraphKV, MixKV); SAE-concept coverage in vision (SCTS) | Redundancy in function space; measured before any method is built | Not found in the sources searched; it was not specifically searched (S1 §5). As a method it is a minor variation. |
| Budget allocation | PyramidKV, CAKE, Ada-KV, HeadKV, LU-KV, LaProx, learned gates | No allocation method is proposed; LU-KV + Expected Attention is the mandatory head-level rival | Not claimed as a contribution. |
| Graph communities on attention (existing SubKV) | CommunityKV, PRKV, ChunkKV, EpiCache | Appendix only: SubKV and GraphEviction (v1 project code, ported and run once in the new harness; S5 §4, §10 R7) | We no longer claim this. |

---

## 4. Is each contribution already implemented, a minor variation, a combination, or unexplored?

Verdicts follow S1 §3 and the S4 novelty re-score, updated 2026-11-21 (S1, S2 and S4 are in-project
AI readings, not peer review).

**C1a — context-reading neuron communities linked across positions.** *Minor-to-moderate
extension; cited, not claimed.* Cammarata's essay shows the idea qualitatively (heads that read
neurons at source tokens and write onto a destination neuron, on hand-picked examples); Neo et al.
trace neurons to the upstream heads responsible; Tigges et al. decompose neuron inputs at the same
position, group them into communities, and name attention mediation as next work. What remains is
a systematic, causally certified, null-calibrated identification at KV-group / cache-entry
resolution, compared with heads. Not "first".

**C1b_i — value-side and query-side attributions at raw-neuron level.** *Already done; a tool, not
a contribution.* Cite Arora et al., *Every Component Is a Lookup*, *Few Neurons, Many Roles* and
Anthropic's attribution graphs and QK attribution.

**C1b_ii — restoration-based decomposition of KV-eviction damage over neuron units vs heads vs
same-space subspaces.** *Not found within reach (moderate confidence).* The one distinctive
element left (S4). Search statement (S1 §5): "Searches of arXiv, OpenReview (search
API), ACL Anthology, Semantic Scholar/OpenAlex and transformer-circuits found no earlier
decomposition of KV-eviction damage over causally validated neuron groups; four close OpenReview
submissions could not be opened (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev)". Afterglow's full
text (w2RJU9nP89) was not read either; the OpenReview note endpoints of all five returned 403. S1's
searches targeted causally validated neuron groups vs heads; the extension to unclustered neuron
units and same-space subspaces is the S4 council judge's reading (S4 App. B; judgement), not a
separate search. Google Scholar (403) and DBLP (bot check) were blocked, Semantic Scholar returned
429 on most calls and one arXiv export-API batch did not run (S1 §6; S5 §10.1 R35; §8). The
searches: on 2026-11-20, 47 arXiv abstracts read under "KV cache" × interpretability terms and 690
ICLR 2027 submissions mentioning KV cache filtered to 20, none matching; in Stage 1, ≈1,180 arXiv
records and 461 OpenReview notes from Jun–Nov 2026 screened (≈55 read past the title),
interpretability and head-level passes, and a gap-fill workflow (226 candidates; 88 adversarially
verified: 45 overlaps confirmed, of which 44 shrink a claim and 1 is rated "none", and 43 refuted,
i.e. judged topical or wrongly described; no paper found kills a contribution; S1 §1, §2,
Appendix). Neighbours narrow the claim: Pinpoint Quantization does heads-vs-neurons restoration
for weight quantization; *Binding Breaks First* restores states under a compressed cache at
KV-head × token-role level (detail from its rebuttal); 4X3mMoAJwr poses the unit-vs-subspace question in general; LU-KV,
*Lost in a Few Heads* and *Beyond Attention Entropy* make the head-level account strong.

**C2 — knockout benchmark (the instrument).** *Minor variation in protocol; scale and granularity
only.* ERASER (2019) already defines set-level necessity and sufficiency tests; *Causal Evidence
Sets* builds block-level necessity / sufficiency sets for KV pruning; *Beyond Attention Entropy*
runs ≈1.5M head-level interventions. What remains: entry (position, layer, KV-group) granularity at
scale, and an oracle certified equal to the physical-pruning harness (G1b). Present it as an
instrument; cite ERASER, *Causal Evidence Sets*, AvoKV-E, Behavior-Preserving, SWIFT, ForesightKV's
Golden Eviction, AT2, ContextCite. Never "largest".

**C3 — function-conditioned demand (fork A).** Withdrawn (2026-11-21): LU-KV head budgets on
Expected Attention remove the needle failure that motivated it, and the area is crowded (EchoPress,
FAS-KV, LookaheadKV, BeaconKV, AgentKV) — S2 M14; S1 §3. The idea: future-attention components
conditioned on which interpretable functional unit is active (H3). A successor only if it beats
LU-KV + EA under both budget modes. Full text in git history before this commit.

**C4 — neuron-mediated path (fork B: optional, deferred; not in Phase 0).** *Minor variation of
Behavior-Preserving KV.* Worth doing because it targets that method's stated approximation error
and has a clean test (reader ladder), not because it is a new principle. SWIFT already
differentiates damage through the whole downstream network [ABS], and *Causal Evidence Sets*
reports that a first-order estimate of the kind C4 extends tracks exact KL but not the gold-answer
drop (agent-reported numbers from the full text, not re-checked by the council judge).

**Existing SubKV.** *Minor variation and combination.* Appendix only, with GraphEviction (v1
project code, ported and run once in the new harness; S5 §4, §10 R7). Do not submit it as the
contribution.

---

## 5. Likely reviewer objections

Updated 2026-11-21. Rows 1, 3–6, 8, 11–14 and 16–21 now follow `paper/review/S5_CHANGE_SPEC.md`,
including its §10, §10.1, §10.2 and §10.3 lead resolutions; rows 2, 6 and 7 carry the fork B label; row 17 now
precedes row 18 (S2 M46). Rows 19–21 are the strongest objections raised by the Stage 4 council
seats, one per adopted change (`paper/review/S4_COUNCIL_REPORT.md`, "Strongest objections"). S2 and S4
are in-project AI readings, not peer review.

| # | Objection | Answer available now | Evidence still needed |
|---|---|---|---|
| 1 | "Neuron communities describe the predicting position. Why would they say anything about which past entries matter?" | The primary unit is unclustered attribution-selected neurons; communities enter only as secondary arm (c), if G2 passes (S5 §2.4, §2.4b). Units are read at the answer rows (and Q rows where G3b requires), not at the context position; whether they carry eviction damage is measured by restoring them under the evicted cache. The decompositions to keys and values are a cited tool (C1b_i), exact only for one hop at one position with frozen attention and norms (S2 M45). | G3_mediation two-sided test (decisive, Phase 1) on G3b's row set; G3_concentration_secondary (secondary checks; S5 §2.4, §2.5). |
| 2 | "This is Behavior-Preserving KV with a different projection." | Yes for fork B (optional, deferred; not in Phase 0), and we say so. It adds the path that paper names as approximation error, and the ladder isolates each ingredient. | R2–R5 vs R1 on oracle agreement and end task. |
| 3 | "This is Expected Attention with a mixture; BeaconKV and AgentKV already cluster queries." | Withdrawn (2026-11-21) with fork A: LU-KV + Expected Attention removes the motivating failure — S2 M14; S5 §1; the query-aware needle failure has a span-by-head account in Afterglow (abstract only; S5 §9). Stub in §4. | — |
| 4 | "Do communities matter, or would any neuron subset do?" | That is now the design: the primary unit arm is unclustered attribution-selected neurons; communities enter only as secondary arm (c), only if the G2 coverage screen passes, and must meet the "beyond heads and beyond PLS" rule. Nulls: random neurons at matched depth, Goodfire's shuffled dictionary. | G2 coverage screen; G3_mediation (two-sided test) and G3_concentration_secondary. Unless G2_coverage passes, arm (c) meets the G3_mediation "beyond heads and beyond PLS" rule, and G3_concentration_secondary passes with every null failing, "community" appears in no claim, title or abstract (`configs/gates.yaml` `success_criteria.community_word_in_claim`; S5 §2.5). |
| 5 | "The dictionary covers ≈10% of prompts and comes from the base model on web text." | Known. The G2 coverage screen measures coverage at the context-necessary first content token of the gold answer on the Instruct model, with KL thresholds recalibrated on an Instruct slice of pool G. If it fails, the community arm is dropped, the unclustered neuron arm stays primary, and the failure is reported — as a finding only if the positive control passes and the nulls fail; otherwise the screen is void and the instrument is fixed in a new flagged commit that records the failed run, then re-read on pool-G items not used in any earlier run of that control (reserved slices `B_reserve_1`, `B_reserve_2` of half B; at most two repairs per control, a lead proposal; when the slices are used up, the last failure stands) (S5 §10.1 R25, §10.2 R49, §10.3 R54; `G2_coverage.void_rule`, `global_rules.rerun_rule`). G2 passes only if coverage clears the coverage floor AND the positive control passes AND both nulls fail (S5 §10.3 R55; `G2_coverage.pass_requires`). The coverage floor and the primary coverage statistic (overall, by Goodfire class, or as a share of damaged items) are unset (set by the owner, with sign-off, in a flagged commit before any G2 result; `G2_coverage.pass.primary_statistic`); positive control and nulls: row 21. | Coverage by Goodfire class and as a share of damaged items (G2). |
| 6 | "Direct-path attribution ignores most of the network." | It is exact only for one hop at one position, with frozen attention and norms (S2 M45); we measure the share of true knockout damage it explains, by layer. G3b splits eviction damage on half B of pool G into a direct share (answer rows) and a relayed share (Q rows): masks on answer rows only (D_ans), on Q rows only (D_q) and on both (D_both), with the Shapley split φ_dir, φ_rel. Claims about read paths at the answer are made only where the lower 95% bound of φ_dir/D_both ≥ 0.5; where φ_rel/D_both ≥ 0.2 the analysis also runs at Q positions; a misclassified validation circuit makes G3b void (S5 §2.3; `configs/gates.yaml` G3b_relay). | G3b (Phase 0, week 3); H2 + H4 measurement (H4 is fork B: optional, deferred; not in Phase 0). |
| 7 | "The value-side metric barely changes retention sets" (LORE-KV ablation; arXiv:2609.03515). | Behavior-Preserving's singleton score is ≈9 RULER points above the isotropic version of the same term at 75% evicted. The evidence conflicts; we measure it against an oracle. | Oracle agreement by rung (fork B: optional, deferred; not in Phase 0). |
| 8 | "EchoPress already gives KVzip quality cheaply." | EchoPress is out of the main tables (S5 §4). KVzip and KVzip+ are baselines and Axis-1 rivals (KVzip+ replacing KeyDiff in the 8: owner decision pending, S5 §4, §8); the audit asks what damage remains after them, not whether a new method beats them. | Per-sub-task residual after the best rival (G4-residual). |
| 9 | "Your non-uniform budgets are masks, not memory savings." | Report both non-uniform and physically enforced uniform per-head budgets, and measured peak memory. | Harness support. |
| 10 | "Question-visible results flatter attention methods." | Question hidden is the default; question visible reported separately. | — |
| 11 | "Only one model has communities." | The audit is on one model family (S5 §1), and its primary unit arm (unclustered attribution-selected neurons) needs no community dictionary (S5 §2.4). A second model family belongs to the ICLR 2028 fallback (S5 §1, venue). Targeted community discovery (pool E, "if run": S5 §2.6) has no trigger in the spec or configs; whether it runs is unset (set by the owner in a flagged commit before the run it governs, and before pool P opens if it affects pool P; S5 §10.2 R48; `global_rules.default_event`). It would need the ≥ 128 GB Linux host (S4, "What the judge says still needs a human", item 8); it cannot revive a community claim after a G2 failure, because the fail branch ("drop community, keep neurons") is fixed before any G2 result: the G2 branches are drafted in configs/gates.yaml version 2.4.1 and signed with the coverage floor (S5 §2.4b, §10.2 R50). A full second dictionary is out of reach on the available hardware, and this is stated. | G2 coverage screen on the Instruct model; a second family only under the venue rule. |
| 12 | "Zero-ablation and next-token KL are artificial." | Damage is teacher-forced answer-token ΔNLL on the full-cache greedy answer (targets T = A; S5 §2.1, §2.4), and G1b compares answer-token KL (S5 §2.2); the G2 coverage screen uses resample ablation with a donor rule fixed on pool G (S5 §2.4b), not zero-ablation. | H2 validation. |
| 13 | "Random eviction with the prompt kept matches everything on reasoning" (arXiv:2609.03430). | We do not claim the decode-time regime unless H8's prerequisites pass; that baseline is included as a variant of the random reference (not counted among the 8; S5 §4, §10 R7). | — |
| 14 | "Labels of communities come from an LLM and may be wrong." | No decisive claim depends on label text; the G2 positive control (community 180900) is chosen by its label and coverage is reported by Goodfire class, both stated as such (S5 §2.4b; S4 App. C). | H1. |
| 15 | "The earlier STARK/SubKV manuscript reports different results." | Those were a retention proxy and are withdrawn (`REPOSITORY_AUDIT.md`). | — |
| 16 | "Your path attribution is standard circuit tracing in the neuron basis." | Yes, and it is credited: the attribution (C1b_i) is cited, not claimed. The contribution is the two-axis audit of eviction damage (C1). | The C1 findings themselves. |
| 17 | "Attention methods fail the same needle sub-tasks even when they see the question, so your 'unseen query' story is wrong." | Agreed in part. On the leaderboard the question-hidden needle failure is a head-budget effect (LU-KV + Expected Attention: `niah_single_3` 0.0 → 92.6 at 0.875; lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py), sub-task values printed by the run, not asserted; also verified by the council judge, S4 App. D) and the query-aware one a span effect (Afterglow, abstract only). Suggestive only (S4 App. B): the leaderboard runs were not V100 fp16, and the contrast also changes the scorer settings (S4 App. C; §2.1). Fork A, which rested on the unseen-query story, is withdrawn; the audit measures what remains after these rivals. | G4-residual pilot and Step 0 (S5 §2.3b). |
| 18 | "One 8B model family and ≤ 16k contexts are not enough; where are 70B and 128k?" | Hardware limit (V100 32 GB). The audit is on one model family (S5 §1); a second 7–8B family is added only in the ICLR 2028 fallback (S5 §1, venue). Lead with the analysis, which needs depth more than scale; optional 14B on two cards. | Cannot be fully answered on this hardware. |
| 19 | "The 'residual after the best rival' is selected on outcome — a winner's curse — and the full ~100-cell factorial does not fit Phase 0." (Change 1) | The best rival is fixed per sub-task × budget on pool G and the residual is measured once on pool P. Selection and reading use different items: the best rival is selected on half A of pool G; the trigger residual and any "rivals suffice" interval at the decision meeting are read on half B (outside the reserved slices); the confirmatory residual is the pool-P table, whose 4k cells come from reserved-seed RULER-4k items that G0 did not run (S5 §10.3 R56, R59; `G4_residual.best_rival_halves`). The selection rule (endpoint: teacher-forced answer-token ΔNLL or task score; tie rule) is unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; S5 §10.1 R23; `G4_residual.best_rival_selection_rule`). Of the Axis-1 rival work, Phase 0 runs only the 8-cell G4-residual pilot and the Step 0 pilot (S5 §5, week 3). DuoAttention's released gates tie (57 KV groups exactly 1.0; 234 of 256 ≥ 0.5; verified by the council judge), so a small retrieval-head set cannot be taken from them and LU-KV's curve is the head-level rival. DuoAttention still runs as baseline 5, with the released gates and the on-the-fly-gates variant (cell at 0.75: mean 93.71, lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py), earlier recorded in `S1_citation_check.md`; the released-gates cells are a different configuration, S5 §7; S5 §10.1 R36). Both are reported by the fraction of entries removed, with the nominal head fraction stated alongside: head_compression_ratio is a head fraction, and the leaderboard's nominal-0.75 released-gates cell removes about 0.68 of entries at L = 4,096 (council judge's arithmetic, S4 App. D; S5 §4, §10 R1). | G4-residual pilot (pool G); the residual table in Phase 1. |
| 20 | "Restored rank is not a unit-neutral currency: neurons sit downstream of heads (fan-in), so a neuron win at matched rank can be convergence, not function; and power is thin after the best rival (LU-KV + EA is 3.86 points below full cache at 0.875)." (Change 2) | A same-space PLS / PCA arm at matched rank is required; "neurons beyond heads" needs the Holm-adjusted 95% CI lower bounds of Rec(neuron arm) − Rec(head arm) and Rec(neuron arm) − Rec(PLS arm) both > 0, the point estimate of Rec(neuron arm) − Rec(head arm) ≥ δ, and the 95% CI lower bound of Rec(neuron arm) ≥ the recovery floor, so it cannot co-occur with "heads suffice"; "diffuse" requires every arm's 95% CI upper bound below the recovery floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3); the four verdicts are mutually exclusive. The headline verdict is read in a primary band, unset (set by the owner in a flagged commit before the G3 pilot runs, week 4, declared with the band-placement rule); other bands are secondary (S5 §10.3 R53; `G3_mediation.phase1_decisive.decision`). n comes from per-item damage on pool G. The power rule (target power, α, effect size), the per-item ΔNLL margin over the fp16 floor that decides which items count toward n, the Axis-2 item set and the rule for cells whose best rival B3 cannot label are trigger rules: unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3; S5 §10.2 R40, which supersedes the week-4 event of §10.1 R21, and §10.3 R52; `G3_mediation.phase0_pilot.power_rule`, `G3_mediation.phase1_decisive.item_margin_over_fp16_floor`, `G4_residual.venue_trigger.axis2_item_set`, `G4_residual.venue_trigger.unlabellable_best_rival_cells`); the margin's form relative to the floor is unset (set by the owner in a flagged commit before the floor is measured in week 2, i.e. in the week-1 gates commit; S5 §10.3 R51; `G4_residual.venue_trigger.residual_endpoint_and_floor`). n_max is the same quantity as the venue trigger's "reachable n" (S5 §10.1 R21): the value computed under those rules from the pilots, unset (set by the owner in a flagged commit before the decision meeting, week 5); pool P's n_max is that signed value (S5 §10.2 R40; `G3_mediation.phase1_decisive.n_max`). If n_max cannot be reached the result is descriptive. | G3 pilot in Phase 0 (organisms O1–O3, power pilot on pool G); the decisive held-out test in Phase 1. |
| 21 | "The released dictionary is mostly local: 34 of 1,941 communities are 'retrieval and computation', only two are named copy units, and 1,842 of the 1,941 example prompts are cut — the community arm may be untestable." (Change 3) | The G2 coverage screen decides before any community claim; it passes only if coverage clears the coverage floor AND the positive control passes AND both nulls fail (S5 §10.3 R55; `G2_coverage.pass_requires`); if it fails, the community arm is dropped and the unclustered neuron arm stays primary; a failed screen is a reportable finding only if the positive control passes and the nulls fail, otherwise the screen is void and the instrument is fixed in a new flagged commit that records the failed run, then re-read on pool-G items not used in any earlier run of that control (reserved slices `B_reserve_1`, `B_reserve_2` of half B; at most two repairs per control, a lead proposal; when the slices are used up, the last failure stands) (S5 §10.1 R25, §10.2 R49, §10.3 R54; `G2_coverage.void_rule`, `global_rules.rerun_rule`). The coverage floor and the primary coverage statistic are unset (set by the owner, with sign-off, in a flagged commit before any G2 result). Positive control (must pass): community 180900 on planted title-term copies, chat format, increasing distance. Nulls that must fail: Goodfire's shuffled dictionary, matched random neurons (S5 §2.4b; `configs/gates.yaml` G2_coverage). | G2 coverage screen (Phase 0, weeks 1–2). |

---

## 6. Claims we must not make

- That this is the first downstream-aware or non-isotropic eviction score.
- That this is the first mixture or clustered model of future queries.
- That this is the first causal knockout oracle for KV entries.
- That graph or community structure over the attention matrix is new.
- That interpretability improves eviction — until the controls say so.
- That neuron communities encode token importance.
- Any number from the old manuscript.

Added 2026-11-21: priority sentences that S1 §5 withdraws, narrows or marks unverified (S1 is an
in-project AI reading, not peer review), and the wording rules of `paper/review/S5_CHANGE_SPEC.md` §1.
- "First identification of context-reading neuron communities and their head interfaces" —
  withdrawn: shown qualitatively in Goodfire's essay; neuron→head links in 2402.15055 and
  4aYh43qOZi.
- "The largest public causal-fidelity benchmark … at entry granularity" — "largest" withdrawn:
  ≈1.5M head-level interventions already exist; no count of entry-level studies was made.
- "A training-free, single-pass score whose components are interpretable functions" — withdrawn
  for now (fork A withdrawn as specified).
- "First decomposition of eviction damage over causally validated functional units" without the
  search statement; §7 gives the only allowed form.
- "Application apparently unexplored" (the old C1 row of §1), and "not found in KV-cache work: …
  linking communities to cache entries across positions" — narrowed to C1b_ii and the head
  comparison; the linking itself is shown qualitatively outside KV work.
- "A measurement nobody has published" (kept-set redundancy, H5) — unverified, not specifically
  searched; write "not found in the sources searched".
- "No paper tabulates this" (second-question accuracy on multi-query SQuAD) — unverified; write
  "We found no table of second-question accuracy in the papers read".
- "Bridge tokens are systematically evicted" with "no measurement of this was found" —
  contradicted: BridgeBench (BBTGt5IzyY, abstract only) is a counterfactual benchmark with known
  bridges.
- That C1a or C1b_i is a contribution of this paper: both are cited, not claimed.
- "First", "novel", "largest", "no prior work", "nobody has published" or "the only" as a priority
  claim. Allowed form only: "Searches of X found no earlier statement; Y could not be opened."
- That residual damage is "not recoverable by any subset": the Step 0 search gives a lower bound on
  recoverability; it can show that damage is recoverable, never that no subset recovers it.
- The word "community" in a claim, title or abstract unless the G2 coverage screen passes, arm (c)
  meets the G3_mediation "beyond heads and beyond PLS" rule, and G3_concentration_secondary passes
  with every null failing (`configs/gates.yaml`, `success_criteria.community_word_in_claim`).

## 7. Claims that are available if the experiments support them

Updated 2026-11-21: S1 §5's replacement wording is applied verbatim (S1 is an in-project AI
reading, not peer review), and the list follows the contribution table of §1
(`paper/review/S5_CHANGE_SPEC.md` §1).

- C1 (lead), the two-axis audit: the residual after the best rival (Axis 1) and the outcome of the
  two-sided, dimension-matched mediation test (Axis 2) — "heads suffice", "neurons beyond heads and
  beyond PLS", "diffuse", or "inconclusive" (no claim in either direction, results reported
  descriptively, as declared in advance; the decisive test analyses pool P once, at the
  pre-declared n, with no interim looks and no data added, so "add data up to n_max" applies only
  to gates on pool G; S5 §3.1, §10 R3, §10.1 R22, §10.2 R39; `global_rules.pool_P_single_look`,
  `G3_mediation.phase1_decisive.decision.inconclusive`). A pool-G gate that adds data takes at
  most two looks (the initial n and n_max), with a Bonferroni correction over looks (α/2 each);
  this look schedule is a lead proposal. Venue-trigger items get one look at the signed n (S5
  §10.3 R57; `global_rules.look_schedule`).
  The four verdicts are mutually exclusive: "neurons beyond heads and beyond PLS" requires, beyond
  the Holm-adjusted lower bounds of §5 row 20, the point estimate of Rec(neuron arm) − Rec(head
  arm) ≥ δ and the 95% CI lower bound of Rec(neuron arm) ≥ the recovery floor, so it cannot
  co-occur with "heads suffice"; "diffuse"
  requires every arm's 95% CI upper bound below the recovery floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3). The headline verdict is read
  in a primary band, unset (set by the owner in a flagged commit before the G3 pilot runs, week 4,
  declared with the band-placement rule); other bands are secondary (S5 §10.3 R53;
  `G3_mediation.phase1_decisive.decision`). If any of
  O1–O3 or the planted rank-1 / rank-16 / neuron-sparse cases is misclassified (judged with δ, the
  recovery floor, the r*-selection rule and the band-placement rule fixed before the G3 pilot runs,
  week 4; S5 §10.2 R41; §3), Axis 2 is void and no Axis-2 reading is reported (report Axis 1 only,
  or fix and re-run the pilot: the fix is a new flagged commit that records the failed run, and the
  deciding reading is taken on pool-G items not used in any earlier run of that control, the
  reserved slices of half B; at most two repairs per control (lead proposal, fixed at the pool
  freeze); when the slices are used up, the last failure stands; S5 §10.2 R49, §10.3 R54;
  `G_gates_and_design.halves.B_reserve_1`, `B_reserve_2`); if n_max is
  unreachable, Axis 2 is descriptive only (S5 §2.4, §3.2; `G3_mediation.phase0_pilot.outcomes`).
  Claims about read paths at the answer are made only where G3b allows them (lower 95% bound of
  φ_dir/D_both ≥ 0.5; Q-position analysis where φ_rel/D_both ≥ 0.2; S5 §2.3). Every branch is
  reportable. Its distinctive element (C1b_ii) is stated only with the search statement: "Searches
  of arXiv, OpenReview (search API), ACL Anthology, Semantic Scholar/OpenAlex and
  transformer-circuits found no earlier decomposition of KV-eviction damage over causally
  validated neuron groups; four close OpenReview submissions could not be opened (t8K5QVa4lU,
  IhsolEaSIb, eAMLpW74rV, mzHYHjcJev)". Afterglow's full text (w2RJU9nP89) was not read either;
  the OpenReview note endpoints of all five returned 403. S1's searches targeted causally
  validated neuron groups vs heads; the extension to unclustered neuron units and same-space
  subspaces is the S4 council judge's reading (S4 App. B; judgement), not a separate search.
  Google Scholar (403) and DBLP (bot check) were blocked, Semantic Scholar returned 429 on most
  calls and one arXiv export-API batch did not run (S1 §6; S5 §10.1 R35; §8).
- C2 (instrument): "An entry-granular causal benchmark of eviction scores with set-level tests,
  certified against the physical-pruning harness". Available only if G1b passes (tier 1: clean
  max per-row KL ≤ 1e-10 in fp64; tier 2: 99th-percentile answer-token KL ≤ τ, with τ as defined
  in S5 §2.2) and the planted faults fail as required: F1–F6 on every item in tier 1 and on ≥ 90%
  of needle-lost items in tier 2, and the anchor's common-mode faults F7, F8 (S5 §2.2;
  `configs/gates.yaml` G1b_oracle_equals_harness). A planted fault that is not caught makes G1b
  void, not passed, and the re-run rule applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2) (S5 §10.3 R55; `global_rules.void_rule`).
  Whether the anchor (B1-TF fed B1's own greedy
  tokens reproduces B1's generation-time logits row by row) holds is judged against a tolerance
  that is unset (set by the owner in a flagged commit before the smoke test; e.g. a per-row KL
  bound plus argmax agreement; S5 §10.2 R45; `G1b_oracle_equals_harness.anchor.tolerance`). A G1b
  repair is a new flagged commit that records the failed run; the deciding reading is then taken
  on pool-G items not used in any earlier run of that control (reserved slices `B_reserve_1`,
  `B_reserve_2` of half B; at most two repairs per control, a lead proposal; when the slices are
  used up, the last failure stands; S5 §10.2 R49, §10.3 R54; `global_rules.rerun_rule`).
- Rival-repair table: strongest training-free repairs of question-hidden eviction on one model
  family, with per-sub-task residuals. Any "rivals suffice" verdict is worded conditionally on
  which model and data built LU-KV's shipped curves, and is declared only after the pre-declared
  move, and only if at least one task family has reachable n: in every such family the 95% CI
  upper bound of the best-rival residual must be ≤ the measured fp16 floor plus the trigger
  margin, at 4k and after the move. Families without reachable n are reported as inconclusive; if
  no family has reachable n, the verdict is "inconclusive", never "rivals suffice". At 4k alone,
  "no residual above the floor" triggers the move, not the verdict (lead resolutions, S5 §10.1
  R18 as amended by §10.2 R43; `G4_residual.rivals_suffice_rule`). At the decision meeting, the
  "rivals suffice" interval and the trigger residual are read on half B of pool G (outside the
  reserved slices), with the best rival selected on half A; the confirmatory residual is the
  pool-P table, whose 4k cells come from reserved-seed RULER-4k items that G0 did not run (S5
  §10.3 R56, R59; `G4_residual.best_rival_halves`). The move is to 0.9375 removal
  or to 16k fresh-seed RULER / LooGLE on pool G (pool G holds fresh-seed RULER at 4k, 8k and 16k,
  and LooGLE); LongBench stays in pool P, for reporting only (S5 §2.3b, §10.2 R46;
  `G4_residual.pre_declared_move`; `G_gates_and_design.contents` in configs/data_pools.yaml
  version 1.4.1); its order is unset (set by the owner in a flagged commit before the G4-residual
  pilot runs, week 3, with the trigger rules; S5 §10.1 R20; `G4_residual.move_order`). Lead
  proposal: 0.9375 removal, which needs no new data (public 0.9375 cells: KVzip 74.37, KVzip+
  74.16, lead-recomputed (2026-11-21, Space commit e81fc403a5;
  paper/review/checks/recompute_leaderboard_cells.py); also verified by the council judge, S4 App. D),
  then the 16k branch on pool-G items only if still empty (S5 §10.2 R46). The residual's endpoint
  and unit (per-sub-task task-score points or per-item answer-token ΔNLL), the definition and
  measurement procedure of the noise floor it is compared with, and the form of the per-item
  margin relative to that floor are trigger rules fixed earlier than the others: unset (set by the
  owner in a flagged commit before the floor is measured in week 2, i.e. in the week-1 gates
  commit; S5 §10.3 R51, which supersedes the week-3 event of §10.2 R44 for these;
  `G4_residual.venue_trigger.residual_endpoint_and_floor`). The other trigger rules — the margin
  over the noise floor; the power rule (target power, α, effect size) and the per-item ΔNLL margin
  over the fp16 floor (S5 §10.2 R40; keys under `G3_mediation`, §5 row 20); the Axis-2 item set
  (which items count toward n) and the rule for cells whose best rival B3 cannot label (S5 §10.3
  R52; `G4_residual.venue_trigger.axis2_item_set`,
  `G4_residual.venue_trigger.unlabellable_best_rival_cells`); how "reachable n" (= n_max; S5
  §10.1 R21) is computed from the power pilot; what counts as a "testable neuron arm"; what
  counts as a task family (lead proposal: RULER's own task categories, from memory, not yet
  checked against the RULER paper); how cells
  are aggregated for trigger item (ii) (Step 0 shows the residual is recoverable by a subset
  keep-set; S5 §1); and whether a residual that appears only after the move counts for trigger
  item (i) (the best-rival residual exceeds the measured noise floor in ≥ 2 task families with
  reachable n; S5 §1, §10.2 R42; `G4_residual.venue_trigger.post_move_residual_counts`) — are
  unset (set by the owner in a flagged commit before the G4-residual pilot runs, week 3); the
  pilots supply the values and the decision meeting only applies the rules (S5 §10.1 R19;
  `G4_residual.venue_trigger`). A trigger that cannot be evaluated has not held (S5 §10.3 R60;
  `G4_residual.venue_trigger.evaluability`). The value of reachable n (= n_max) computed under these rules
  from the pilots is unset (set by the owner in a flagged commit before the decision meeting,
  week 5); pool P's n_max is that signed value (S5 §10.2 R40;
  `G4_residual.venue_trigger.reachable_n`). No "rivals suffice" verdict is stated before these
  rules are set and the move has been run, and none unless the reachable-n and 95% CI conditions
  above hold (S5 §10.2 R43).
- Only if the G2 coverage screen passes, arm (c) meets the G3_mediation "beyond heads and beyond
  PLS" rule, and G3_concentration_secondary passes with every null failing (`configs/gates.yaml`,
  `success_criteria.community_word_in_claim`), and then as an extension of cited work (C1a), not a
  contribution claim: "A systematic, null-calibrated identification of context-reading neuron
  communities, resolved to KV groups".

Withdrawn from this list on 2026-11-21 (S1 §5; see §6): "First identification of context-reading
neuron communities and their head interfaces" (replaced by the last item); "The largest public
causal-fidelity benchmark of eviction scores, at entry granularity" (replaced by the C2 item); "A
training-free, single-pass score whose components are interpretable functions, evaluated against
proxy controls" (fork A withdrawn as specified). "First decomposition of eviction damage over
causally validated functional units, with an account of why each family of methods fails where it
does" survives only as the search statement in the C1 item.

---

## 8. Limits of this audit

**Status on 2026-11-21** (S1 §6; S4 App. D; both in-project AI readings, not peer review). Blocked
or partial sources are not evidence of absence.
- **Not opened:** the full texts of the four close OpenReview submissions t8K5QVa4lU (*How Active
  Readout Paths Shape KV-Cache Sensitivity*), IhsolEaSIb (*Binding Breaks First*), eAMLpW74rV
  (*What Survives Eviction?*) and mzHYHjcJev (SWIFT), and the full text of Afterglow (w2RJU9nP89).
  In Stage 1 (2026-11-20) every OpenReview PDF, attachment and note endpoint returned a 403
  challenge; on 2026-11-21 the council judge's attempt on the note endpoint returned the same 403.
  The OpenReview search API was not blocked (only rate-limited): public rebuttals, comments and
  revision notes came back through it, and are the source of the rebuttal and revision-note
  details in §2 (agent-read, `raw/S1_gapfill_full.json`); official reviews did not.
  Owner decision (S5 §8): a person with a browser fetches these five before the novelty claims are
  finalised.
- Other OpenReview full texts not opened: *Evicted Blind*, *Functional Attention Heads*, QueryLens,
  OCP, KVgrad, BridgeBench.
- The OpenReview discussion of the Neuron Communities paper (ICLR 2027 submission eU753ZhN5y): one
  S1 checker read it and quotes a signed author response (Official_Comment mbE9j8ija6, 2026-11-16)
  correcting the coverage headline from 13.9% to 10.3% (the abstract field was not updated);
  another checker found the forum blocked; the lead has not re-read it (agent-read,
  `raw/S1_gapfill_full.json`; S5 §10 R17). Coverage figures used here are arXiv v1: 10.3 / 8.7 /
  3.3%.
- Indexes blocked or partial in Stage 1: Google Scholar (403), DBLP (bot check on every call),
  Semantic Scholar (429 on most calls), the arXiv export API (429 on one batch, whose queries did
  not run). With the five OpenReview note endpoints of the "Not opened" bullet, these form the
  blocked-source list S5 §10.1 R35 fixes for every plan file; the other items in this section are
  further limits of this audit. The Research Desk local reference checker failed to start; the
  hosted checker was rate-limited.
- Stopped early by time-box: the attribution-machinery, binding/retrieval and alternative-index
  sweeps. Gaps the completeness critic left open: interpretability-side ICLR 2027 submissions that
  never mention caches were not listed systematically; most of the 87 works citing Expected
  Attention were not screened; C2 was not compared with the full context-attribution evaluation
  literature.
- Not re-checked by the council judge: the *Causal Evidence Sets* full-text numbers (§4, C4).

**Status on 2026-11-20 (first version).**
- OpenReview forum pages and PDFs returned a browser challenge; ICLR 2027 submissions were
  searched by API title/abstract only. SWIFT, Active Readout Paths, Binding Breaks First, KVgrad's
  paper text and several others rest on abstracts or code.
- Semantic Scholar forward citations were rate-limited in the first search and only partly
  available later.
- arXiv searches matched abstracts and, for broad queries, only the top results were read.
- Roughly half of the 2025–26 eviction literature was looked at.
- The mechanistic-interpretability literature was not surveyed beyond the Goodfire-related
  works, one neuron-circuits paper and Anthropic's attribution work. Stage 1 then searched it
  (pass L1 and the gap-fill workflow, S1 §1) and withdrew the "first identification" sentence; no
  "first" claim is made for C1 (§6).
- The field moves weekly: four of the papers cited here were less than seven weeks old on
  2026-11-20. **Repeat the searches (the three of 2026-11-20 and those of Stage 1) before
  submission.**
