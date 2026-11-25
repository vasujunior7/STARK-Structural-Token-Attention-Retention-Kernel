# Real KV-cache evaluation for the v1 policies

This adds a harness that actually prunes `past_key_values` and scores the model's answers, runs the
v1 policies (SubKV, GraphEviction) through it next to H2O, SnapKV and ChunkKV-style controls, and
records what we learned about the chunk graph. It complements `research/REPOSITORY_AUDIT.md` on
`research/interp-kv-eviction`, which noted that the v1 runners measure answer-string retention
rather than model accuracy (its sections 5 and 9); this is the generation-based harness that audit
calls for, and it also answers the audit's open item "no ablation of tau or c". The results feed
directly into handbook item E3.8 (SubKV and GraphEviction as appendix baselines).

All numbers here were produced on one local RTX 3050 (4 GB) with `Qwen/Qwen3-4B-Thinking-2507` in
4-bit NF4, so treat them as a small-scale first look rather than final results.

## 1. The harness (`benchmarks/kv_eval.py`)

Per sample: prefill the prompt once (without its last token) with the hook on the middle layer,
choose kept indices per policy from that layer's attention (the same signals the v1 policies always
used), `index_select` every layer's keys and values, keep the original position ids for everything
that follows, then run the last prompt token and the answer through the pruned cache. Every answer
token therefore sees only the retained context.

Metrics:
- **NLL**: teacher-forced mean negative log-likelihood of the first gold answer (lower is better).
  Cheap and low-variance, so it is the primary metric.
- **F1 / contains**: greedy generation (12 tokens) scored with LongBench `qa_f1` and the
  "output contains a gold answer" rule.

Correctness check: on a tiny random-weight Qwen3, the NLL through a pruned cache equals the NLL of
one full forward pass with the evicted keys masked out (`tests/test_kv_eval.py`).

Setup: LongBench prompt template; the question and chat-template tail after the context are
protected for every policy and count against the budget; only samples whose gold answer survives
the 2,000-token context truncation are used (92 of the first 152 randomly ordered HotpotQA items
lose their answer to truncation, which no policy can recover); 60 samples, seed 0.

The original `longbench_runner.py` is kept for comparability, with its metric now labelled
"answer retention", failed samples counted, seeded random sampling and JSON output.

## 2. The chunk graph at the published threshold

SubKV's edge weight from chunk i to chunk j is the mean of a 32x32 block of attention
probabilities, which equals (fraction of chunk i's attention landing on chunk j) / 32. At the
published tau = 0.02 an edge needs 64% of a chunk's attention on one other chunk, which in practice
only happens in the first few chunks of a prompt. On ~2k-token prompts the graph is therefore empty
and every chunk is its own community, so SubKV behaves exactly like "keep the chunks with the most
received attention" (`chunk_global` below), and GraphEviction's betweenness term is zero.

Measured on 30 random HotpotQA prompts (~2,090 tokens; `benchmarks/community_diag.py`):

| tau | mean edges | isolated chunks (of ~65) | communities | SubKV kept set == chunk top-k |
|---|---:|---:|---:|---:|
| 0.02 (published) | 0.0 | 64.8 | 64.8 | 30 / 30 |
| 0.005 | 57.4 | 12.5 | 26.0 | 0 / 30 |
| 0.002 | 202.5 | 0.0 | 7.5 | 0 / 30 |
| 0.001 | 352.7 | 0.0 | 5.8 | 0 / 30 |

Median chunk-to-chunk weights: p50 0.00017, p90 0.00195, p99 0.0068. This follows from how
attention probabilities scale with prompt length, so it should hold for other models too; a unit
test pins it down. Lower thresholds (0.001 to 0.002) give a real graph with 6 to 8 communities, so
the tau = 0.001 variants below are the ones that exercise the episode idea.

## 3. Results (60 HotpotQA samples per budget, 0 errors)

dNLL is the paired mean difference in gold-answer NLL against `chunk_global` (contiguous chunks,
no graph); negative is better. Full tables: `results/summary_kv_hotpotqa_b0.5.md` and
`results/summary_kv_hotpotqa_b0.2.md`.

| policy | F1 @ 50% | F1 @ 20% | dNLL vs chunk_global @ 50% [95% CI] | dNLL vs chunk_global @ 20% [95% CI] |
|---|---:|---:|---:|---:|
| full (no eviction) | 0.597 | 0.597 | -0.010 [-0.135, +0.101] | -0.270 [-0.577, -0.003] |
| h2o | 0.590 | 0.502 | +0.339 [+0.105, +0.632] | +0.098 [-0.217, +0.417] |
| snapkv (as in v1, no pooling) | 0.597 | 0.610 | +0.094 [-0.089, +0.319] | -0.117 [-0.468, +0.226] |
| snapkv_pool (with SnapKV's pooling) | 0.597 | 0.615 | -0.019 [-0.130, +0.077] | -0.151 [-0.495, +0.183] |
| chunk_obs (ChunkKV-style) | 0.597 | 0.604 | -0.030 [-0.144, +0.071] | -0.269 [-0.593, +0.022] |
| chunk_global (control) | 0.599 | 0.543 | ref | ref |
| subkv (tau = 0.02) | 0.599 | 0.543 | 0.000 (60/60 identical) | 0.000 (60/60 identical) |
| graph (tau = 0.02) | 0.615 | 0.533 | -0.001 [-0.017, +0.016] | +0.071 [-0.034, +0.250] |
| subkv_t001 | 0.552 | 0.499 | +0.107 [-0.073, +0.319] | +0.271 [-0.101, +0.652] |
| subkv_t001_nonatomic | 0.577 | 0.485 | +0.062 [-0.068, +0.217] | +0.279 [-0.136, +0.717] |
| subkv_t001_mean | 0.580 | 0.494 | +0.086 [-0.081, +0.282] | +0.179 [-0.172, +0.549] |
| graph_t001 (legacy betweenness, see section 8) | 0.586 | 0.539 | +0.242 [+0.039, +0.481] | +0.361 [+0.020, +0.721] |
| random | 0.530 | 0.000 | +0.355 [+0.143, +0.586] | +7.634 [+6.542, +8.690] |

Paired F1 differences (bootstrap 95% CI):

| comparison | 50% budget | 20% budget |
|---|---:|---:|
| subkv minus snapkv (v1) | +0.002 [+0.000, +0.007] | -0.067 [-0.144, +0.006] |
| subkv minus snapkv_pool | +0.002 [+0.000, +0.007] | -0.071 [-0.144, -0.000] |
| subkv minus chunk_obs | +0.002 [+0.000, +0.007] | -0.061 [-0.133, +0.006] |
| subkv minus h2o | +0.008 [-0.011, +0.031] | +0.041 [-0.042, +0.130] |
| subkv_t001 minus subkv | -0.047 [-0.106, -0.002] | -0.045 [-0.143, +0.052] |

## 4. Takeaways

1. **Keeping contiguous chunks is the strong part of v1.** At 50% budget every chunk-level policy
   (SubKV, GraphEviction, both chunk controls, SnapKV with pooling) is within about 0.01 NLL of
   the full cache, while token-level H2O and random lose measurably. That matches the intuition
   behind SubKV that whole spans should be kept together.
2. **At the published threshold SubKV and chunk top-k coincide** (identical kept sets in 120 of 120
   evaluations), so the v1 numbers are best read as results for chunk retention.
3. **The budget matters.** 50% is easy for every chunk method; 20% separates them. There,
   question-aware scoring helps most: `chunk_obs` (scored by the last 32 queries, as in SnapKV /
   ChunkKV) matches the full cache, and SnapKV with pooling reaches F1 0.615 vs 0.543 for SubKV.
4. **The episode graph needs more work to pay off.** With a live graph (tau = 0.001) neither the
   atomic rule nor the mean-score variant beat the graph-free control in this setting. Natural next
   steps: score episodes with question-aware attention, choose tau relative to prompt length
   (for example a per-row quantile instead of a fixed value), and try longer contexts and lower
   budgets where structure may matter more.
5. Random collapses at 20% because it evicted the first token (the attention sink) in all 60
   samples; pinning token 0 would be the fair version of that baseline.

## 5. Scope and limits

One model (Qwen3-4B-Thinking-2507, 4-bit NF4, answering after a one-line `<think>` stub), one task,
60 samples per budget, one seed, one selection layer applied to all layers and heads, 2,000-token
contexts. F1 intervals are wide at n = 60. The v1 papers used Qwen2.5 models; the threshold result
in section 2 comes from attention arithmetic rather than from the model. Scaling this to the v2
harness (KVPress, RULER, Llama-3.1-8B) is the obvious next step.

## 6. Other fixes included

- Device is resolved (`engine/device.py`, `$STARK_DEVICE`) instead of hardcoded `cuda:4` / `cuda:5`.
- `hotpotqa_runner.py`, `perplexity.py`, `memory_profiler.py` and `visualize_graph.py` read
  `layer_data[len(layer_data) // 2]` (key 0) while only the middle layer is hooked, which raised a
  `KeyError` for GraphEviction; they now use `ModelWrapper.hooked_attention()`.
- `ModelWrapper` loads eager attention so the hook always gets weights without asking every layer for
  its N x N map; optional NF4 loading reads tensors one at a time (`engine/lowmem_load.py`), which
  avoids mmapping multi-GB shards on low-RAM machines.
- All policies share one signature (`attn_matrix` keyword), and `eviction/registry.py` maps CLI names
  to configured policies; SnapKV gains its pooling step as an option.
- LongBench download extracts only the requested tasks.

## 7. Running the v1 policies in a KVPress harness

`eviction/kvpress_presses.py` provides `SubKVPress` and `GraphEvictionPress` (KVPress `ScorerPress`
subclasses) and `register_v1_presses(registry)`, for handbook item E3.8 ("SubKV and GraphEviction
ported and run once in the new harness").

- Each layer chooses its own kept set from its own head-averaged attention, and that set is shared by
  the layer's KV heads.
- Under SDPA / FlashAttention, where no weights are returned, attention is rebuilt from the layer's
  queries and the cached post-RoPE keys in query blocks. With eager attention the returned weights
  are used directly.
- The policy picks exactly `n_kept` tokens, and the scores are built so that KVPress's own top-k keeps
  exactly that set.

`tests/test_kvpress_presses.py` checks this on a tiny random Llama under both eager and SDPA. The
rebuilt attention matches eager weights to 1e-5, and every layer's compressed cache holds exactly the
policy's kept set. Rebuilding attention costs one S x S float32 map per layer (64 MB at 4k, about
1 GB at 16k). It was tested with kvpress 0.5.5 and transformers 4.57.

Suggested registry entries: `subkv` (published settings), `subkv_q90` (top 10% of chunk pairs as
edges, so the graph is not empty), `subkv_q90_obs` (question-aware episode scores; under
question-hidden eviction the observation window is the end of the context), `graph_eviction` and
`graph_eviction_q90`.

## 8. GraphEviction betweenness fix

`networkx.betweenness_centrality(weight=...)` treats the weight as a path length. GraphEviction
passed attention strengths there, so strongly attending chunks were the *farthest* apart. Paths now
use distance = 1 / attention (`memory/centrality.py`), and there is a test with a strong two-hop path
that only the fixed version detects. `legacy_weight_as_distance=True` (registry name
`graph_t001_legacy`) reproduces the old behaviour. The `graph_t001` rows in section 3 and in
`results/kv_hotpotqa_*.jsonl` were produced before this fix. At the published tau = 0.02 the graph
has no edges, so `graph` results are unaffected. Approximate betweenness (more than 100 chunks) now
uses a fixed seed.

New options for follow-up runs: `edge_quantile` (a length-relative edge threshold) on both graph
builders, and `node_score="obs"` on SubKV (question-aware episode scores). Registry names:
`subkv_q90`, `subkv_q90_obs`, `subkv_q90_obs_nonatomic` and `graph_q90`.

## 9. Reproduce

```powershell
.\.venv\Scripts\Activate.ps1; $env:PYTHONPATH='.'; $env:HF_HUB_OFFLINE='1'
python -m pytest tests -q
python benchmarks/community_diag.py --load-in-4bit --samples 30 --out results/community_diag_hotpotqa.jsonl
python benchmarks/kv_eval.py --load-in-4bit --task hotpotqa --samples 60 --seed 0 --budget 0.5 --out results/kv_hotpotqa_b0.5.jsonl
python benchmarks/kv_eval.py --load-in-4bit --task hotpotqa --samples 60 --seed 0 --budget 0.2 --out results/kv_hotpotqa_b0.2.jsonl
python benchmarks/summarize_kv.py results/kv_hotpotqa_b0.5.jsonl results/kv_hotpotqa_b0.2.jsonl
```
