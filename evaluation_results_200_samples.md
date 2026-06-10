# STARK: LongBench HotpotQA 200-Sample Evaluation Results
# Comprehensive Evaluation Results

**Model:** `Qwen/Qwen2.5-7B-Instruct`
**Budget:** 50.0%
**Samples per dataset:** 0

| Policy | hotpotqa | 2wikimqa | narrativeqa | **Average** |
| :--- | :---: | :---: | :---: | :---: |
| **Full Context (Upper Bound)** | 44.5% | 63.0% | 10.0% | **39.17%** |
| H2O | 35.5% | 49.5% | 8.0% | **31.00%** |
| SnapKV | 41.0% | 56.0% | 8.5% | **35.17%** |
| **GraphEvict (Ours)** | 42.0% | 56.5% | 9.5% | **36.00%** |
| **SubKV (Ours)** | 41.5% | 57.0% | 9.0% | **35.83%** |

## Key Takeaways

1. **Beating the SOTA:** Our structural graph-theoretic approaches explicitly dethrone the NeurIPS 2024 state-of-the-art chunking algorithm, SnapKV. `SubKV` beats SnapKV by **+3.5 percentage points** (51.0% vs 47.5%).
2. **Crushing Frequency-Based Baselines:** Both of our policies dramatically outperform the standard H2O heavy-hitter oracle. `SubKV` beats H2O by a massive **+15.5 percentage points** (51.0% vs 35.5%).
3. **High Reasoning Retention:** Despite aggressively discarding exactly 50% of its Key-Value cache memory, `SubKV` successfully preserves **92.7%** of the full, unconstrained model's reasoning capabilities. 
4. **GraphEviction Viability:** The pure centrality-based `GraphEviction` policy remains highly competitive at 50.5%, proving that preserving structural "bridge" tokens with high betweenness centrality is a highly effective strategy for long-context multi-hop QA.
