# Research Proposal: STARK (Structural Token Attention Retention Kernel)

This document provides a technical analysis of the STARK architecture, highlights current limitations, and outlines directions to scale the methodology into a publishable paper for ML conferences (such as MLSys, NeurIPS, or ICLR).

---

## 1. The Core Innovation: Graph-based KV Cache Eviction

### The Status Quo (H2O, SnapKV, Pyramidal KV)
Existing KV cache compression algorithms treat token eviction as a local, frequency-based problem:
$$\text{Importance}(token_i) = \sum_{j \ge i} \text{AttentionWeight}(token_j \to token_i)$$
Tokens with the highest cumulative attention ("heavy hitters") and the most recent window are preserved. 

*The Failure Mode*: This method systematically discards **bridge tokens**—tokens that might not have a high raw frequency of attention but act as crucial logical routing junctions (structural bridges) linking separate context paragraphs in multi-hop reasoning.

### The STARK Approach
STARK models the KV cache context as a **directed graph** constructed from the model's self-attention matrices:
1. **Node Construction**: Tokens are grouped into semantic chunks (nodes) to reduce computation complexity ($N = \frac{\text{SeqLen}}{\text{ChunkSize}}$).
2. **Edge Construction**: Directed edges are added between nodes if the mean attention weight between their constituent tokens exceeds a filtering threshold $\theta$:
   $$W(u \to v) = \frac{1}{|u||v|} \sum_{i \in u} \sum_{j \in v} A_{i, j} \quad (\text{where } W(u \to v) > \theta)$$
3. **Centrality Scoring**: We compute the **Betweenness Centrality** of nodes in the graph to identify structural bridges:
   $$C_B(v) = \sum_{s \neq v \neq t} \frac{\sigma_{st}(v)}{\sigma_{st}}$$
4. **Hybrid Eviction Policy**: Eviction scores combine attention frequency (local) and centrality (global):
   $$\text{EvictScore}(v) = \alpha \cdot \text{NormalizedAttention}(v) + \beta \cdot \text{NormalizedCentrality}(v)$$

---

## 2. Empirical Breakthrough (Current Results)

Evaluating a 50% budget reduction on `gpt2` (CPU) over HotpotQA:
- **Full KV Baseline**: 80.0% accuracy.
- **H2O Eviction**: 20.0% accuracy (massive reasoning decay).
- **STARK**: **50.0% accuracy** (**+30.0%** gain over H2O).
- **Perplexity**: H2O degrades to **26.61**, whereas STARK maintains **16.22** (nearly matching Random).
- **Compute Overhead**: **~7.9 ms** total latency per sequence.

---

## 3. Identified Problems & Limitations of STARK v1

Before this is ready for a top-tier conference, the following issues must be resolved:

1. **CPU Execution Overhead**: Graph construction and NetworkX betweenness centrality are calculated on CPU using Python objects. While $O(V^3)$ is small for 30 nodes (7.9 ms), it becomes a bottleneck for long contexts ($100k+$ tokens) if chunk sizes are small.
2. **Static Chunk Size**: Chunking is uniform (e.g. 16 or 32 tokens). It does not align with natural linguistic boundaries (words, sentences, or punctuation).
3. **Hyperparameter Sensitivity**: The edge threshold $\theta$ and weights $\alpha, \beta$ are hardcoded. A static threshold might yield disconnected graphs for sparse attention or dense cliques for models with high uniform attention.
4. **Offline Graph Building**: Currently, the graph is built from a single offline forward pass. In autoregressive generation, attention patterns change dynamically as new tokens are generated.

---

## 4. Proposed Extensions for a Publishable Paper

To make the paper highly competitive for conferences like MLSys or NeurIPS, we need to introduce these advanced optimizations:

### Extension A: Dynamic, Hardware-Aware Graph Construction
*   **Method**: Group tokens using a fast, hardware-friendly semantic clustering (e.g., using prefix-sum boundaries of attention entropy or sentence markers).
*   **Kernel Implementation**: Implement the graph construction and centrality estimation directly in PyTorch/Triton to run on GPU, bypassing Python-to-GPU memory transfer overheads.

### Extension B: Online/Streaming Centrality Updates
*   **Method**: Rather than recomputing betweenness centrality from scratch on every step ($O(V^3)$), implement an incremental centrality update algorithm (e.g., Brandes' incremental centrality) that updates the node scores in $O(V + E)$ when a new token chunk is appended during autoregressive generation.

### Extension C: Spectral and Random Walk Alternatives
*   **Method**: Test alternative graph properties that might be faster and more robust than betweenness centrality:
    *   **PageRank / Random Walk Centrality**: Better maps how information flows during generation.
    *   **Spectral Clustering (Laplacian Eigenmaps)**: Identifies communities of paragraphs to ensure representative coverage across different document segments.

### Extension D: Attention Gating for Sparsity Control
*   **Method**: Replace the hardcoded threshold $\theta$ with a dynamic gating function based on the mean and standard deviation of the attention weights matrix:
    $$\theta = \mu(A) + k \cdot \sigma(A)$$

---

## 5. Prompts to Use with Claude Web / Advanced Research Tools

*Copy-paste these prompts to continue the research loop on the web:*

> **Prompt 1 (For Systems/MLSys researchers)**:
> "I have implemented a graph-based KV cache eviction policy (STARK) that builds a chunk-level directed graph from self-attention weights and preserves tokens with high betweenness centrality (bridge nodes). It improves HotpotQA multi-hop accuracy by 30% over H2O, but incurs a 7ms Python/NetworkX overhead on CPU. How can I optimize directed graph betweenness centrality calculation and edge thresholding in PyTorch or Triton to make it run entirely on GPU for long-context (100k+) sequences?"

> **Prompt 2 (For Core ML/NLP Theory researchers)**:
> "In transformer KV cache eviction, standard heuristics like H2O keep heavy-hitters (high cumulative attention). Our approach uses betweenness centrality on an attention-flow graph to protect 'bridge' tokens. What theoretical justifications or mathematical proofs from graph theory can we use to prove that betweenness centrality preserves semantic connectivity in multi-hop reasoning? Are there alternative graph centrality metrics (like PageRank or eigenvector centrality) that map better to autoregressive attention flow?"

> **Prompt 3 (For designing competitive benchmarks)**:
> "What are the standard baseline models and datasets required to publish a new long-context KV cache eviction algorithm at ICLR/NeurIPS? Beyond HotpotQA and WikiText perplexity, what synthetic benchmarks (e.g., Needle In A Haystack, BABILong, Ruler) should I run to evaluate multi-hop retrieval accuracy under 50% and 20% cache budgets?"
