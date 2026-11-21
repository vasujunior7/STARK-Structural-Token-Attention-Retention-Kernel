# SubKV Architecture v2 (STARK)
## Novel Approach: Reasoning Episode-Atomic KV Cache Eviction

### 1. Theoretical Foundation
**The Core Theorem**: Partial eviction of a reasoning episode is strictly worse than full eviction. Partial eviction introduces contradictory or fragmented context, misleading the model during generation. Therefore, **episode-atomic eviction** is a necessary condition for preserving multi-hop reasoning under cache compression.

Instead of treating individual tokens (or uniform chunks) as the atomic unit of eviction, we group them into semantically cohesive "reasoning episodes" using community detection on the attention flow graph.

### 2. Phase [0.1] - Directory & Structure Setup
We will transition from the `memory/` module to a dedicated `subkv/` module:
```text
stark/
├── subkv/
│   ├── __init__.py
│   ├── graph.py        # Replaces memory/token_graph.py, constructs attention graph
│   ├── community.py    # Implements Louvain/SCAN community detection for episodes
│   └── evict.py        # Enforces atomic episode eviction
```

### 3. Phase [1] - Community Detection & Atomicity
*   **Graph Construction**: Construct a directed graph from the attention matrices, linking tokens (or small micro-chunks).
*   **Community Detection**: Run an algorithm like Louvain or SCAN over the attention graph to cluster tokens into dense, highly-connected subgraphs. These communities represent "reasoning episodes".
*   **Atomicity Enforcement**: When applying cache pressure (e.g. at a 50% budget limit), the eviction policy evaluates the importance of the entire episode (community). It must strictly enforce the rule: **No partial eviction**. An episode is either 100% retained or 100% evicted.

### 4. Implementation Steps
1. Create `subkv/graph.py` to build `TokenGraph`.
2. Create `subkv/community.py` to identify communities using `networkx` community detection algorithms.
3. Update eviction logic in `subkv/evict.py` to score episodes (e.g., using aggregate centrality/attention) and prune whole episodes while preserving recent windows.
