# Repository Audit — STARK / SubKV

Audit date: 2026-11-20. Commit audited: `5448ca5` on `main`, plus the uncommitted working tree.
Branches `v2_arch` (`91567ee`) and `v3` (`b943aae`) are ancestors of `main` (0 commits ahead, 33 and
12 behind), so they contain nothing that `main` lacks.

Everything below is taken from files in the repo. Where the paper and the code disagree, the code is
treated as the truth about what was run.

---

## 1. Summary

1. **The repo implements a token-selection simulator, not KV-cache eviction.** Policies return a list
   of token indices to keep. Nothing ever removes entries from `past_key_values`, and no policy acts
   per layer or per head.
2. **The reported LongBench numbers are not model accuracy.** A sample counts as correct when the
   gold answer string is still present in the text of the kept tokens
   (`benchmarks/longbench_runner.py:98-103`). The model's only role is to supply one attention
   matrix. "Full Context" is the fraction of samples whose answer appears in the first 2,000 context
   tokens.
3. **No neuron-level or interpretability code exists.** The graph is over 32-token chunks with
   attention-weight edges. The words "neuron", "MLP" (as a hook target), "SAE" and "Goodfire" do not
   occur in any source, paper or planning file.
4. **The paper describes experiments and mechanisms that the code does not contain**
   (generation-based scoring, a SubKV scoring formula, latency measurements, proportional
   allocation). These are listed in §6.
5. **Reusable:** the policy interface, the hook pattern, the chunk-graph and Louvain code as a
   *baseline*, local LongBench data, and the Gradio visualiser. The evaluation harness must be
   replaced.

---

## 2. Actual end-to-end pipeline (as executed)

```
prompt text
  └─ ModelWrapper.forward()                         engine/model_wrapper.py:78
       ├─ tokenizer (truncation to max_position_embeddings)
       ├─ one full forward pass, output_attentions=True
       ├─ ONE forward hook on layer L//2 self_attn   engine/model_wrapper.py:44,56
       │     stores A ∈ R^{1×H×N×N}                  engine/attention_store.py:27
       └─ importance = column-sum of head-mean A     engine/attention_store.py:89-95
  └─ attn_matrix = A[0].mean(heads)  → N×N           benchmarks/longbench_runner.py:88-90
  └─ policy.select_tokens_to_keep(importance, budget, attn_matrix) → kept indices
  └─ kept_text = detokenize(tokens[kept])            benchmarks/longbench_runner.py:97-98
  └─ correct = any(answer.lower() in kept_text.lower())   :103
```

There is no second pass. The model never generates from, or attends over, the reduced set in the
LongBench/HotpotQA runners.

The one exception is the **uncommitted** change to `benchmarks/niah_runner.py:62-93`, which calls
`model.generate` on `input_ids[kept_indices]`. That is prompt-token deletion followed by a fresh
forward pass (new positions, recomputed KV), which is a different operation from KV eviction: in
real eviction the surviving K/V vectors were computed with the full context visible. It runs one
synthetic needle, prints pass/fail, and stores no results.

---

## 3. Implementation status

Legend — **Impl**: code exists and is exercised by a unit test or script. **Partial**: exists but
incomplete or disconnected. **Idea**: text only. **Validated**: supported by an experiment that
measures the claimed property.

| Component | Status | Evidence | Validated? |
|---|---|---|---|
| Attention capture (single middle layer, head-averaged) | Impl | `engine/model_wrapper.py:36-77`, `engine/attention_store.py`; `tests/test_attention_store.py` | Unit-tested only |
| Multi-layer / per-head attention use | Not present | Hook registered only where `i == target_layer` (`model_wrapper.py:50,56`) | — |
| MLP / neuron / residual activation extraction | **Not present** | No hooks other than `self_attn`; grep for `neuron`, `mlp`, `hidden_states` finds nothing relevant | — |
| Neuron graph, neuron communities | **Not present** | — | — |
| Chunk-level attention graph | Impl | `subkv/graph.py:41-92` (duplicate of `memory/token_graph.py:47-109`) | Unit-tested (`tests/test_subkv.py`, `tests/test_token_graph.py`) |
| Edge weighting | Impl | Mean attention between chunks, hard threshold τ (`subkv/graph.py:57-90`); τ=0.02, c=32 in evals (`longbench_runner.py:22`) | No ablation of τ or c |
| Louvain community detection | Impl | `nx.algorithms.community.louvain_communities`, undirected copy, seed 42 (`subkv/community.py:30-38`) | Unit-tested; no quality measurement |
| Leiden / SCAN / spectral alternatives | Idea | `MD_FILES/v2_arch.md`, `MD_FILES/stark_research_proposal.md` §4 | — |
| Episode scoring | Impl | Sum of chunk importance over community (`subkv/community.py:42-60`) | — |
| Episode-atomic selection | Impl | Greedy by score, skip if it doesn't fit, then top-k token fill (`subkv/evict.py:91-122`) | Not isolated by any ablation |
| "SubKV-Score" α-blend (paper §4.4) | **Idea** | Formula in `paper.tex:481`; no such code in `subkv/` | — |
| Proportional allocation across episodes (abstract, Fig. 2 caption) | **Idea / contradicted** | `paper.tex:131, 350`; code is all-or-nothing | — |
| GraphEviction (betweenness + attention hybrid) | Impl | `eviction/graph_evict.py`, `memory/centrality.py` | Unit-tested |
| H2O baseline | Partial | `eviction/h2o.py`: top-k of one-layer head-mean column sums + recent window. Not per-layer, not accumulated during decode | — |
| SnapKV baseline | Partial | `eviction/snapkv.py`: mean attention from last 32 rows, top-k. No per-head selection, no pooling/clustering kernel | — |
| PyramidKV baseline | Partial | `eviction/pyramidkv.py`: scales the budget by layer index around H2O. Never called by any runner; meaningless with a single hooked layer | No |
| Random baseline | Impl | `eviction/random_evict.py` | — |
| Real KV-cache eviction (editing `past_key_values`) | **Not present** | grep for `past_key_values` / `use_cache` returns nothing outside `venv` | — |
| Paged KV block manager | Partial, disconnected | `kv_cache/*`; imported only by `tests/test_block_manager.py`. Pure bookkeeping, holds no tensors | Unit-tested |
| LongBench runner | Impl (proxy metric) | `benchmarks/longbench_runner.py` | Measures answer-string retention only |
| HotpotQA runner | Impl (proxy metric) | `benchmarks/hotpotqa_runner.py:52` and `run_benchmark.py:56`, same substring test | Same |
| Perplexity benchmark | Impl but does not measure eviction | `benchmarks/perplexity.py:64-81` averages full-context token losses over kept positions | No |
| NIAH runner | Partial, uncommitted | One hard-coded needle, prompt re-feed, prints result | No stored results |
| Latency / overhead measurement | **Not present** | No `time.perf_counter`/timing in any benchmark; paper Table 2 (`paper.tex:691`) has no generating code | No |
| Memory profiler | Partial | `profiler/memory_profiler.py` exists; not used by runners | — |
| Gradio demo / visualisation | Impl | `app.py`, `visualize_graph.py`, `notebooks/visualize_graph.ipynb` | — |
| Ablations (chunk size, τ, resolution, atomic vs. non-atomic, layer choice) | **Not present** | No script or result file | — |
| Config files | Not present | Hyperparameters are hard-coded in runners; device hard-coded to `cuda:5` / `cuda:4` | — |
| Raw logs / per-sample outputs | Not present | Only `evaluation_results_200_samples.md` (hand-edited summary) | — |

Unit tests: `pytest tests` → **22 passed** (run during this audit). They test data structures and
selection logic on synthetic tensors; none tests model behaviour.

---

## 4. Current methodology, reconstructed from the code

**Input.** Token sequence $t_{1:N}$; one attention tensor $A^{(\ell^*)}\in[0,1]^{H\times N\times N}$
at $\ell^*=\lfloor L/2\rfloor$; budget $B=\lfloor\rho N\rfloor$.

**Head averaging.** $\bar A=\frac1H\sum_h A^{(\ell^*,h)}$ (lower-triangular, rows sum to 1).

**Token importance** (used by H2O and as the fill-in score):
$s_i=\sum_{p} \bar A_{p i}$.

**Chunk graph.** $n=\lfloor N/c\rfloor$ chunks $X_i=[(i-1)c,\,ic)$; the last $N-nc$ tokens are in no
chunk.
$$C_{ij}=\frac{1}{c^2}\sum_{p\in X_i}\sum_{q\in X_j}\bar A_{pq},\qquad
W_{ij}=C_{ij}\,\mathbb 1[C_{ij}>\tau],\ i\ne j .$$
Because $\bar A$ is causal, $C_{ij}=0$ for $j>i$: the directed graph is a DAG pointing backwards.

**Symmetrisation.** `to_undirected(reciprocal=False)` keeps an edge if either direction exists. With
a causal matrix only one direction is ever non-zero, so $W^{\text{sym}}_{ij}=W_{\max(i,j),\min(i,j)}$.
(The paper's "sum of both directions" is equivalent here, only because one term is always zero.)

**Communities.** Louvain maximises
$Q=\frac{1}{2m}\sum_{ij}\big[W^{\text{sym}}_{ij}-\gamma\frac{k_ik_j}{2m}\big]\delta(g_i,g_j)$ with
$\gamma=1$, giving a partition $\{E_1,\dots,E_K\}$ of chunks.

**Scoring.** $\mathrm{imp}(X_i)=\frac1n\sum_{j}C_{ji}$; $\mathrm{Score}(E_k)=\sum_{X_i\in E_k}\mathrm{imp}(X_i)$
— a *sum*, so larger communities score higher regardless of density.

**Selection.** Keep the last 32 tokens. Visit communities by descending score; add a community only
if all its not-yet-kept tokens fit in the remaining budget; otherwise skip it. Fill any leftover
budget with the highest-$s_i$ individual tokens.

**Output.** A sorted index set $\mathcal R$, $|\mathcal R|\le B$. Not a cache.

**Objective.** None is optimised with respect to model output. Modularity is optimised on the
attention graph; the link from modularity to answer quality is asserted, not measured.

**GraphEviction** differs only in scoring: chunk score
$=\alpha\,\mathrm{norm}(\mathrm{imp})+\beta\,\mathrm{norm}(\text{betweenness})$ with α=0.4, β=0.6,
broadcast to tokens, then top-$B$ tokens. Note `nx.betweenness_centrality(weight='weight')` treats
weight as *distance*, so high-attention edges are "long" — the opposite of the intended meaning
(`memory/centrality.py:31-36`).

---

## 5. What the existing numbers mean

Source: `evaluation_results_200_samples.md`, Qwen2.5-7B-Instruct, ρ=0.5.

| Policy | hotpotqa | 2wikimqa | narrativeqa |
|---|---|---|---|
| Full | 44.5 | 63.0 | 10.0 |
| H2O | 35.5 | 49.5 | 8.0 |
| SnapKV | 41.0 | 56.0 | 8.5 |
| GraphEvict | 42.0 | 56.5 | 9.5 |
| SubKV | 41.5 | 57.0 | 9.0 |

Reading these correctly:

- They are **answer-string retention rates**, with context truncated to 2,000 tokens
  (`longbench_runner.py:68-70`). "Full = 44.5%" means the answer string occurs in the truncated
  prompt for 44.5% of HotpotQA samples.
- A policy that keeps contiguous spans will score well on this metric whether or not a model could
  answer from the result. Chunk-level methods are structurally favoured over token-level ones
  because substring matching needs adjacent tokens to survive together.
- Differences between SnapKV, GraphEvict and SubKV are 0.5–1.0 points at n=200 (1–2 samples). The
  standard error of a proportion near 0.4 at n=200 is ≈3.5 points. **There is no evidence that
  SubKV or GraphEvict differ from the SnapKV stand-in.**
- The baselines are simplified re-implementations (see §3), so even this comparison is not against
  SnapKV or H2O as published.
- The file's header says "Samples per dataset: 0" and its "Key Takeaways" quote 51.0 / 47.5 / 50.5 /
  92.7. Git history (`3a5b2ba`) shows those belong to an earlier Qwen2.5-**0.5B**, 3,500-token run;
  they were not updated when the table was replaced by the 7B run.
- `gov_report` was removed (`3c58c43`) because substring matching is meaningless for summaries.

- H2O on HotpotQA is 35.5% in both the 0.5B run (`README.md:35-43`) and the 7B run. This may be
  coincidence or a carried-over value; only the run log can settle it.
- `gov_report` scored 0.0% for every policy including Full before removal — what a substring test
  gives on summarisation.

**Conclusion: no claim about downstream task quality under KV eviction is currently validated.**

### 5.1 Run logs are not recoverable

The runs were executed on a remote GPU server. The project owner confirmed on 2026-11-20 that those
logs cannot be recovered. The repo contains no `.log`, per-sample output, or
`final_comprehensive_results.md`; `tail.txt` is a fragment of `app.py`. Nothing recorded exists for
the 3B / 75% script (`eval_3b_75.ps1`), NIAH, perplexity, latency, or any budget other than 50%.

Consequences:

- The audit rests on the committed code, the paper, and the two summary tables. §5 and §6 stand as
  written.
- The existing numbers cannot be re-derived or checked per sample. They should be treated as
  **irreproducible preliminary observations** and must not be carried into a new submission.
- The unexplained items (H2O = 35.5% in both runs; the "<8 ms" and "7.91 ms" overhead figures) stay
  unexplained. They can only be settled by re-running.
- Every experiment in the new plan must write per-sample outputs, config, seed and git commit to
  disk inside the repo's results tree, so this cannot recur.

---

## 6. Paper-versus-code discrepancies

| Paper statement | Location | What the code does |
|---|---|---|
| Metric is "fraction of questions for which the model's greedy-decoded output contains the gold answer" | `paper.tex` §Setup (Metric) | No decoding. Substring test on kept prompt text. |
| "Full Context: the model processes all 3,500 tokens. Upper bound on accuracy" | §Setup | Answer-in-truncated-prompt rate; 2,000 tokens in the 7B run. |
| Eviction is "performed proportionally across all detected episodes … guaranteeing that no semantic concept is entirely erased" | Abstract; Fig. 2 caption | All-or-nothing per community; whole communities are dropped. Directly contradicts §4.3 of the same paper. |
| SubKV-Score = α·NormAttention + (1−α)·NormCommunity, α=0.5 | §4.4, eq. at line 480 | Not implemented. `SubKVEviction` is the plain atomic policy of §4.3. |
| "Symmetrized attention matrix" in notation | §3 | Symmetrisation happens at chunk level only. |
| Overhead table: <8 ms total, Louvain ≈5 ms, "takes <8 ms on GPU" | §Overhead, Table 2 | No timing code in the repo. Louvain runs on CPU in networkx. Figures are unsupported. |
| Setup says model is Qwen2.5-0.5B, 3,500 tokens; Table 1 caption says Qwen2.5-7B | §Setup vs. Table 1 | Two different runs mixed. |
| Findings 1–4 quote 51.0 / 47.5 / 50.5 / 92.7, z=3.13 | §Main Results | Do not match Table 1 (41.5 / 41.0 / 42.0). From the older 0.5B run. |
| "retaining up to 95% of the unconstrained full-context accuracy" | Abstract | 36.0/39.17 = 91.9% average on the proxy metric; 95% holds only for single columns. |
| "Theorem: partial eviction of an episode is strictly worse than full eviction" | `MD_FILES/v2_arch.md` | No proof, no experiment comparing atomic vs. partial. |
| "compatible with any Hugging Face causal language model", KV memory savings | Abstract, Intro | No memory is saved; the full forward pass with `output_attentions=True` is the peak-memory step and is the cause of the 2,000-token truncation. |

These must be corrected before any submission; several would be treated as misreporting by a reviewer.

---

## 7. Current contributions (honest statement)

- An **idea**: treat eviction units as attention-graph communities and keep or drop them whole.
- A **working prototype** of chunk-graph construction, Louvain partitioning, and two selection rules.
- A **visual demo**.
- **No validated empirical contribution.**

---

## 8. Weaknesses

**Method**
1. Needs the full $N\times N$ attention matrix from a complete forward pass. Memory is
   $O(HN^2)$ at the hooked layer (and `output_attentions=True` materialises all layers), which is
   worse than the cache being compressed. The method cannot currently run at the context lengths
   where eviction matters.
2. One global decision from one layer, head-averaged. Published methods differ per layer and often
   per head; head-averaging discards the retrieval-head signal.
3. Fixed 32-token chunks ignore sentence and document boundaries.
4. Episode score is a sum, biased toward large communities; the atomic rule then tends to skip them
   for not fitting, so behaviour depends on Louvain granularity in an uncontrolled way.
5. Query-awareness is incidental: the question is part of the prompt, but nothing weights
   question→context attention specifically (SnapKV's central idea).
6. Causal attention makes the chunk graph a DAG with strong locality; Louvain on it is likely to
   recover contiguous position bands rather than "reasoning episodes". Untested.
7. Betweenness uses attention weight as distance (inverted semantics).
8. Louvain is seed-dependent and unstable under small weight changes; no stability analysis.

**Evaluation**
9. Proxy metric; no generation; no real eviction (§5).
10. Truncation to 2,000 tokens; LongBench averages well above that, so most of each document is unseen.
11. Simplified baselines; no Ada-KV, PyramidKV, or any 2025–26 method; one budget (50%).
12. n=200, no confidence intervals, differences within noise.
13. No ablations, no latency or memory measurement, no per-sample logs.

**Interpretability**
14. "Reasoning episode" is a label attached to graph clusters. Nothing tests whether clusters align
    with reasoning steps, entities, or supporting facts.

---

## 9. Reusable components for the next direction

| Asset | Reuse | Change needed |
|---|---|---|
| `EvictionPolicy` interface (`eviction/base.py`) | Concept | Signature must become per-layer (and optionally per-head) and operate on cache tensors. Adopting NVIDIA KVPress's `BasePress` interface is cheaper than extending this one. |
| Hook pattern (`engine/model_wrapper.py`) | Yes | Add hooks on MLP activations (`mlp.act_fn` output / `down_proj` input) and residual stream; stop using `output_attentions=True` globally. |
| `subkv/graph.py`, `subkv/community.py` | As a **baseline** ("attention-chunk communities") and as scaffolding for community detection | Replace networkx Louvain with Leiden (`leidenalg`/`igraph`) for the neuron graph; networkx will not scale to 10^5–10^6 nodes. |
| `eviction/graph_evict.py` | Baseline only | Fix weight→distance inversion if kept. |
| `data/*.jsonl` (LongBench v1) | Yes | Use official LongBench prompts, max lengths and metrics (F1/ROUGE), not substring match. |
| `app.py` / visualisers | Yes, for qualitative figures | Point at real eviction masks. |
| `kv_cache/` block manager | No | Not connected to tensors; irrelevant to the research question. |
| `benchmarks/*_runner.py`, `perplexity.py` | No | Replace with a generation-based harness. |
| `tests/` | Pattern only | New tests for cache-editing correctness. |

---

## 10. What this means for the new direction

- The neuron-community work starts from zero; nothing here constrains its design.
- The first engineering deliverable is not the new method. It is a **faithful evaluation harness**:
  real per-layer KV eviction, generation-based metrics, published baselines at their published
  settings. Without it, no result — old or new — can be trusted.
- The existing chunk-graph method should be re-evaluated in that harness. It then serves as an
  honest internal baseline ("structure from attention") against which "structure from neuron
  function" can be compared.

---

## 11. README and the manuscript's related work

**`README.md`** (read in part: lines 1–70 and the section headings)
- Headline: "SubKV outperforms SnapKV (NeurIPS 2024) and H2O at 50% memory budget".
- Its results table is the older Qwen2.5-0.5B run (Full 55.0, SubKV 51.0, GraphEviction 50.5,
  SnapKV 47.5, H2O 35.5), described as accuracy. It is the same retention proxy (§5).
- Claims "< 8ms overhead" and "7.91ms eviction overhead on CPU (< 0.4% of total inference time)".
  No timing code exists in the repo (§3).
- Claims "works with any Hugging Face `AutoModelForCausalLM`". The hook logic handles GPT-2-style
  and Llama-style module layouts plus a name-based fallback (`engine/model_wrapper.py:46-68`).

The README is public-facing and repeats the claims that §5 and §6 show to be unsupported. It
should be corrected first.

**Related work in `paper.tex`** (lines 232–300, read in full)
- Covers H2O, Scissorhands, SnapKV, PyramidKV, StreamingLLM, KIVI, FastGen, MagicPIG, one
  graph-interpretability citation, GraphKV, Louvain. About 22 distinct citation keys in the paper.
- **Missing:** every method that now defines the state of the art or neighbours this idea —
  Ada-KV, CAKE, HeadKV, DuoAttention, KVzip, Expected Attention, KeyDiff, ChunkKV, CommunityKV,
  PRKV, EpiCache, the KVPress library, RULER.
- **GraphKV appears to be mis-described.** The manuscript says it uses "GNN-based token scoring"
  with "learned GNN message-passing". The paper as read by a research agent (arXiv:2509.00388,
  method section) builds a key-cosine-similarity graph and propagates a decay signal from
  high-importance tokens; no learned GNN was reported. Re-read the paper before citing it again.
- The claim that attention-as-graph has not been explored "for memory-efficient eviction policy
  design" is no longer true (`NOVELTY_AUDIT.md`).

## 12. What this audit did not read

Read in full: `subkv/*`, `eviction/*`, `memory/*`, `engine/*`, `kv_cache/block_manager.py`,
`benchmarks/*`, `run_benchmark.py` (first 65 lines), `evaluation_results_200_samples.md`, the eval
scripts, `requirements.txt`, `MD_FILES/v2_arch.md`, `MD_FILES/stark_research_proposal.md`, and
`paper.tex` abstract, introduction, problem statement, method, experiments, related work.

Not read, or headings only:
- `app.py` (706 lines, Gradio demo), `visualize_graph.py`, `patch_graphs.py`, `plot_results.py`,
  `eviction_demo.py`, `notebooks/visualize_graph.ipynb`.
- `tests/*` — executed (22 passed) but not read line by line.
- `testing/*`, `profiler/memory_profiler.py`, `kv_cache/block.py`, `kv_cache/block_table.py`.
- `MD_FILES/`: `building_plan.md`, `framewrok_plan.md`, `inference_backend_analysis.md` (headings
  only); `professor_meeting_guide.md`, `project_overview.md`, `stark_architecture_diagram.md`,
  `subkv_code_explanation.md`, `resume_section.md`, `social_media_post.md` (not read).
- `subkv_explained.md`, `subkv_research_blog.md`, `generate_paper_pdf.py`, `update_paper.py`,
  `reformat.py`; the paper's "Engineering Challenges", conclusion and appendix.
- `nanoGPT/` (third-party submodule), `venv/`, the PDFs and image files.

None of these is on the evaluation path, so the conclusions in §5–§8 do not depend on them. A
visualisation or planning file could still contain a claim this audit has not checked.

## 13. Cleanup after this audit (2026-11-20)

At the owner's request, files with no relevance to the project were moved into `trash/` at the
repo root. `trash/` is listed in `.gitignore`: its contents stay on the local disk but are no
longer tracked, and remain recoverable from git history (commit `5448ca5` and earlier).

| Moved | To | Why |
|---|---|---|
| `kv_cache/` and `tests/test_block_manager.py` | `trash/kv_cache/` | block manager never connected to inference (§3) |
| `profiler/` | `trash/profiler/` | not used by any runner |
| `testing/` | `trash/testing/` | day-by-day learning scripts (TinyLlama, KV-size calculator) |
| `eviction_demo.py`, `patch_graphs.py`, `tail.txt` | `trash/scripts/` | demo of the old wrapper; one-off rewrite of `app.py`; a fragment of `app.py` |
| `update_paper.py`, `reformat.py` (untracked) | `trash/scripts/` | one-off regex rewrites of `paper.tex`, already applied |
| `eval_3b_75.ps1`, `eval_all.ps1`, `eval_next_10.ps1`, `run_comprehensive_eval.ps1` | `trash/legacy_eval/` | launchers for the retention-proxy evaluation (§5) |
| `notebooks/visualize_graph.ipynb` | `trash/notebooks/` | empty file (0 bytes) |
| `attn_pattern_day1.png`, an untracked AI-generated pipeline diagram (`77d8c9f6-….jpg`) | `trash/images/` | not referenced by the paper or README |
| `MD_FILES/resume_section.md`, `MD_FILES/social_media_post.md`, two personal PDFs | `trash/personal/` | unrelated to the research |
| `data.zip` | `trash/` | duplicate of the extracted `data/` |
| `.gitmodules` | `trash/gitmodules_stale` | declared a `nanogpt` submodule that was never registered in the index |

Also: the tracked `subkv/__pycache__/*.pyc` files were untracked (they were already covered by
`*.pyc` in `.gitignore`), and regenerable `__pycache__/` and `.pytest_cache/` folders were
deleted.

Kept: everything on the evaluation path (`engine/`, `eviction/`, `memory/`, `subkv/`,
`benchmarks/`, `run_benchmark.py`), the remaining tests, `app.py`, the manuscript and its figure
scripts (`paper.tex`, `generate_paper_pdf.py`, `plot_results.py`, `visualize_graph.py`,
`images/`), `data/`, `MD_FILES/` planning notes, `venv/`, and the SnapKV paper PDF.

Not moved: `nanoGPT/` (git-ignored learning copy of Karpathy's repo). Windows refused the move
("insufficient access rights"), most likely because a program holds a handle inside it. It does
not affect the repository.

Effect: `pytest tests` → 17 passed (the 5 block-manager tests left with `kv_cache/`); all
remaining modules import and all remaining scripts compile. `README.md` still links to
`eval_all.ps1`, `eval_next_10.ps1`, `profiler/` and `kv_cache/`; it needs rewriting anyway
(§11). File:line citations in §2–§9 refer to files that were kept, except those for `kv_cache/`
and `eval_3b_75.ps1`, now under `trash/`.

### Second cleanup (2026-11-21, at the owner's request)

| Item | Moved to | Reason |
|---|---|---|
| `nanoGPT/` contents (a duplicate of `trash/nanoGPT/`, which already held every file plus its `.git`) | `trash/nanoGPT_leftover_dup/` | learning copy of Karpathy's repo, no use in the project. Two empty folders (`nanoGPT/` and its hidden `.git/`) could not be removed by the assistant; delete them by hand |
| `plot_results.py`, `visualize_graph.py` | `trash/legacy_eval/` (untracked from git; still in history) | v1 plotting scripts; nothing imports them; the paper's figures already exist in `images/`. Reverses the "kept" decision above |
| `2404.14469v2.pdf` (the SnapKV paper) | `trash/references/` | reference PDF, not project material (git-ignored) |

Kept on purpose: `evaluation_results_200_samples.md` (cited as evidence in §5), `app.py` with
`requirements_app.txt` (v1 Gradio demo), and the manuscript files you are editing (`paper.tex`,
the PDF, `generate_paper_pdf.py`, `images/`, `MD_FILES/`, `subkv_explained.md`,
`subkv_research_blog.md`).
