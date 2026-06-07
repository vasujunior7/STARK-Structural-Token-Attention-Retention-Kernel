# STARK & SubKV: Graph-Theoretic KV Cache Compression Explained

This document explains where the **STARK** project fits into the LLM ecosystem, how the **SubKV** eviction algorithm operates during live inference, its relationship to **vLLM**, and who can benefit from using it.

---

## 1. Where STARK Fits In (Traditional vs. Ours)

### The Traditional Problem: KV Cache Bottleneck
During long-context LLM inference, the model must store the Key and Value (KV) activation vectors for every single past token processed. This is called the **KV Cache**.
* **Linear Growth:** The KV cache grows linearly with sequence length and batch size.
* **The VRAM Wall:** For context windows like 32k+ tokens, the KV cache consumes massive amounts of GPU memory, often exceeding the model weights themselves. This limits maximum batch sizes, serving throughput, and increases deployment costs.

### Existing Solutions & Their Limitations
To fit the KV cache within a limited GPU budget (e.g., 50% of the original size), standard systems perform eviction:
1. **H2O (Heavy-Hitter Oracle - NeurIPS 2023):** Keeps tokens that historically received the highest attention frequencies.
   * *Limitation:* It evicts tokens individually, which often breaks up semantic clusters or discards crucial "bridge" tokens that link reasoning steps together.
2. **SnapKV (NeurIPS 2024):** Computes importance scores for blocks of tokens using a local observation window (the last few tokens).
   * *Limitation:* It misses long-range global relationships, leading to the partial eviction of semantic concepts (contextual collapse).

### The STARK / SubKV Solution
**SubKV** models the KV cache compression problem using **graph theory**:
* **Attention Flow Graph:** It converts the attention matrix into a directed graph where nodes are token chunks and edges represent attention weights.
* **Episode-Atomic Eviction:** It applies **Louvain community detection** to find tightly-knit clusters of chunks (which represent "reasoning episodes" or coherent topics). 
* **The Atomicity Guarantee:** Instead of evicting individual tokens, SubKV keeps or evicts *entire episodes*. If an episode cannot fit completely within the remaining memory budget, it is **skipped entirely** to prevent partial context fragmentation.

---

## 2. Live Inference Example: Step-by-Step

Let's walk through an example of processing a long document:
> **Prompt:** *"Aditya Kumar is a researcher. He works on AI systems. [10,000 words of legal contracts...] Aditya works at Google. ... Who is Aditya Kumar's employer?"*

During live inference, SubKV performs the following steps:

```
[1] Attention Matrix Capture (Middle Layer)
                |
                v
[2] Token Chunking & Directed Graph Construction
                |
                v
[3] Louvain Clustering into Reasoning Episodes
                |
                v
[4] Episode-Atomic Budget Allocation
                |
                v
[5] Compressed KV Cache Output
```

1. **Forward Hook Capture:** As the prompt passes through the model, a PyTorch hook captures the attention weights from a **middle transformer layer** (e.g., Layer 12 of a 24-layer model). Restriction to a single layer reduces attention-tracking RAM overhead by **96%** (686 MB vs 16.4 GB).
2. **Graph Construction:** The sequence of tokens is chunked into non-overlapping blocks of size 32. The average attention between these blocks forms a directed graph. Edges with attention below a threshold ($\tau = 0.02$) are discarded to maintain efficiency ($<8\text{ms}$).
3. **Reasoning Episode Clustering:** Symmetrizing the graph, we run Louvain community detection, which partitions the chunks into semantic groups:
   * **Episode 0:** Chunks mentioning *"Aditya"*, *"AI systems"*, and *"Google"* (grouped together because they share mutual attention).
   * **Episode 1:** Chunks containing the legal contract details.
   * **Episode 2:** The recent context window (last 32 tokens).
4. **Episode Scoring & Prioritization:** Each episode is scored by summing the attention received by its chunks. Episode 0 and Episode 2 receive high scores due to query-relevance.
5. **Episode-Atomic Eviction:**
   * The recent window (Episode 2) is protected and retained.
   * Episode 0 is high-scoring and fits in the budget, so it is **completely retained**.
   * If Episode 1 is too large to fit in the remaining 50% budget, the allocator **skips it entirely** instead of retaining a fragmented portion.
6. **Result:** The LLM receives a KV cache containing the complete, unfragmented semantic context of Aditya's bio, allowing it to correctly answer: *"Google"*.

---

## 3. Relationship to vLLM

* **Conceptually:** STARK addresses the same system-level bottlenecks that vLLM solves with **PagedAttention** (efficient memory management of KV caches).
* **In this Codebase:** The project contains a simplified simulator of a PagedAttention block manager (`kv_cache/block_manager.py`). This allows rapid prototyping of eviction strategies without compiling or running the heavy C++ codebase of vLLM.
* **Integration Path:** Because SubKV is built with a standard, modular interface (`EvictionPolicy`), it can be integrated directly into high-performance engines like vLLM by wrapping our PyTorch/Python logic during sequence scheduling in vLLM's `BlockSpaceManager`.

---

## 4. Who Can Use This?

* **LLM Serving Providers:** Infrastructure providers (e.g., hosting vLLM or TensorRT-LLM) can use SubKV to compress KV caches, enabling larger batch sizes and higher serving throughput for long-context workloads.
* **AI Developers & Enterprises:** Developers building RAG applications, long-document summarization, or codebase analysis tools can run larger contexts on smaller, cheaper GPUs without losing accuracy due to contextual fragmentation.
* **Researchers:** Anyone researching long-context LLMs, memory optimization, or graph neural networks applied to transformers can use this modular benchmarker to compare eviction policies.
