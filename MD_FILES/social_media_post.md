I've been working on this for around 3 weeks and sitting on the results for a bit, debating whether to post.

But here it is: we beat SnapKV — the current NeurIPS 2024 SOTA for KV cache eviction.

Consistently, on a standardized benchmark, with zero model modifications.

Let me explain why this matters.

• The Bottleneck: At 32k+ tokens, an LLM's KV cache consumes gigabytes of VRAM. Major inference systems evict tokens they deem "unimportant" to save memory. 

• The Problem: Existing methods (H2O, SnapKV) score tokens in complete isolation. They have no concept of relationships between tokens. This is catastrophic for multi-hop reasoning. A model might keep core entities but evict the connective tokens linking them together. The reasoning chain is severed. The model hallucinates. We call this contextual collapse.

• The Solution: We rebuilt eviction from scratch using graph theory. Our system (STARK + SubKV) captures live attention weights, builds a directed graph over token chunks, and runs Louvain modularity detection to find natural semantic communities. 

• Atomicity: The key insight is that we evict entire communities, or none at all. No fragmented reasoning chains. Either a full concept survives, or it doesn't. This atomicity guarantee is what everyone else is missing.

The numbers on LongBench HotpotQA at a strict 50% KV budget:
- H2O: 35.5%
- SnapKV (NeurIPS 2024 SOTA): 47.5%
- SubKV (Ours): 51.0%

We retain 92.7% of full-context accuracy at half the memory footprint. No pretraining or fine-tuning required.

We also solved two massive engineering bottlenecks:
- Memory: Full multi-layer hooking consumed 16.4 GB. Single middle-layer hooking cut it to 686 MB (96% reduction, no accuracy loss).
- Speed: Token-level graph construction took seconds. Chunk-level vectorized PyTorch ops cut it to under 8ms.

Live Demo: https://f782e52ba59d8b9a55.gradio.live/
Code: https://github.com/vasujunior7/STARK-Structural-Token-Attention-Retention-Kernel

This is early work from an intense 3-week sprint (0.5B model, 200 samples). But the graph-theoretic framing of KV eviction works, the results are reproducible, and I think we're leaving performance on the table by ignoring token relationships.

If you're working on inference efficiency or long-context reasoning — I'd love a critical read.

#LLMInference #KVCache #MachineLearning #NLP #AIResearch #GraphTheory
