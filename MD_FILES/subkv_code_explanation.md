# SubKV Code Explanation: Line-by-Line Guide

This document provides a detailed, line-by-line breakdown of the core Python code inside the `subkv/` directory of the STARK project. The `subkv` directory contains the logic for building the attention graph, detecting reasoning episodes, and enforcing episode-atomic eviction.

There are four files in this directory:
1. `__init__.py`
2. `graph.py`
3. `community.py`
4. `evict.py`

---

## 1. `__init__.py`
```python
"""SubKV: Reasoning Episode-Atomic KV Cache Eviction"""
```
**Meaning:** This file just tells Python that the `subkv` directory is a "package" so you can import from it (e.g., `from subkv.graph import ...`). The docstring is just a brief description of the module.

---

## 2. `graph.py`
This file defines the data structures for the graph: `SubKVNode` (a chunk of tokens) and `SubKVGraph` (the network connecting the chunks).

### `SubKVNode` Class
```python
import torch
import networkx as nx
from typing import Dict, List, Optional
from dataclasses import dataclass

@dataclass
class SubKVNode:
    """Represents a chunk of tokens as a node in the SubKV graph."""
    node_id: int
    start_token: int         
    end_token: int           
    importance_score: float  
```
**Meaning:** We import necessary libraries (`torch` for math, `networkx` for graphs). We define a Python dataclass `SubKVNode`. Unlike a traditional token graph where 1 node = 1 token, in SubKV, **1 node = a chunk of tokens** (e.g., tokens 0 through 31). It holds its ID, start/end bounds, and its computed importance score.

```python
    @property
    def chunk_size(self) -> int:
        return self.end_token - self.start_token
    
    def contains_token(self, token_idx: int) -> bool:
        return self.start_token <= token_idx < self.end_token
```
**Meaning:** Helper functions. `chunk_size` calculates how many tokens are in this node. `contains_token` lets you quickly check if a specific token index (like token 15) belongs inside this chunk.

### `SubKVGraph` Class
```python
class SubKVGraph:
    def __init__(self, chunk_size: int = 64, edge_threshold: float = 0.05):
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        
        self.G = nx.DiGraph()
        self.nodes: Dict[int, SubKVNode] = {}
        self._built = False
```
**Meaning:** The initialization sets up an empty Directed Graph (`nx.DiGraph()`). `chunk_size` dictates how many tokens go into one node (default 64). `edge_threshold` is the cutoff for sparse edges (if chunk A pays less than 5% attention to chunk B, we ignore the connection).

```python
    def build(self, attn_matrix: torch.Tensor):
        seq_len = attn_matrix.shape[0]
        n_full_chunks = seq_len // self.chunk_size
        if n_full_chunks == 0:
            raise ValueError(f"Sequence too short ({seq_len}) for chunk_size={self.chunk_size}")
```
**Meaning:** The `build` function receives the raw attention matrix (`attn_matrix`) from the LLM. It calculates how many *complete* chunks fit into the sequence. If the sequence is smaller than the chunk size, it throws an error.

```python
        effective_len = n_full_chunks * self.chunk_size
        attn_matrix = attn_matrix[:effective_len, :effective_len]
```
**Meaning:** We trim any leftover tokens at the end of the sequence that don't fit perfectly into a chunk. This makes the math perfectly uniform for matrix operations.

```python
        chunk_attn = attn_matrix.reshape(
            n_full_chunks, self.chunk_size,
            n_full_chunks, self.chunk_size
        ).mean(dim=[1, 3])
```
**Meaning:** **This is the most critical math trick in the file.** Instead of using slow Python loops to average attention, it reshapes the 2D matrix into a 4D tensor, and then averages (`.mean()`) over the token dimensions (`dim=[1, 3]`). This collapses the massive token-to-token matrix down to a tiny chunk-to-chunk matrix instantly on the GPU.

```python
        self.G.clear()
        self.nodes.clear()
        
        for i in range(n_full_chunks):
            importance = chunk_attn[:, i].mean().item()
            node = SubKVNode(node_id=i, start_token=i * self.chunk_size, 
                             end_token=(i + 1) * self.chunk_size, importance_score=importance)
            self.nodes[i] = node
            self.G.add_node(i, importance=importance, start=node.start_token, end=node.end_token)
```
**Meaning:** We loop through each chunk. Its overall `importance` is calculated by how much attention it *received* from all other chunks (column average). We create the `SubKVNode` object and add it to our `networkx` graph.

```python
        for i in range(n_full_chunks):
            for j in range(n_full_chunks):
                if i == j: continue
                weight = chunk_attn[i, j].item()
                if weight > self.edge_threshold:
                    self.G.add_edge(i, j, weight=weight)
                    
        self._built = True
        return self
```
**Meaning:** We loop through all pairs of chunks. If chunk `i` paid attention to chunk `j`, and the amount (`weight`) is greater than our `edge_threshold` (0.05), we draw a directed edge between them in the graph. We then mark the graph as built.

---

## 3. `community.py`
This file takes the built graph and groups the chunks into semantic "Episodes".

```python
import networkx as nx
from typing import List, Set, Dict
from subkv.graph import SubKVGraph

class CommunityDetector:
    def __init__(self, resolution: float = 1.0):
        self.resolution = resolution
```
**Meaning:** We initialize our `CommunityDetector`. The `resolution` parameter (default 1.0) controls how strict the clustering is. Higher resolution means smaller, more fragmented communities.

```python
    def detect_episodes(self, graph: SubKVGraph) -> List[Set[int]]:
        if not graph._built:
            raise ValueError("Graph must be built before detecting communities.")
        if graph.G.number_of_nodes() == 0:
            return []
```
**Meaning:** Safety checks. Make sure the graph has actually been built and has nodes before we try to detect communities.

```python
        undirected_G = graph.G.to_undirected(reciprocal=False)
```
**Meaning:** The Louvain algorithm mathematically requires an **undirected graph**. We take our directed flow graph (`graph.G`) and convert it. `reciprocal=False` means if $A \rightarrow B$, we just add a connection $A-B$ without requiring mutual $A \leftrightarrow B$ flow.

```python
        communities = nx.algorithms.community.louvain_communities(
            undirected_G, weight='weight', resolution=self.resolution, seed=42)
        return communities
```
**Meaning:** We call the built-in `networkx` Louvain algorithm. It groups the nodes to maximize "modularity" (nodes that talk mostly to each other are put in the same group). We use a fixed `seed=42` so the results are exactly the same every time we run a benchmark. It returns a list of sets (each set contains the IDs of the chunks in that episode).

```python
    def score_episodes(self, graph: SubKVGraph, communities: List[Set[int]]) -> Dict[int, float]:
        scores = {}
        for idx, community in enumerate(communities):
            total_score = 0.0
            for node_id in community:
                total_score += graph.nodes[node_id].importance_score
            scores[idx] = total_score
        return scores
```
**Meaning:** This function assigns a final numerical score to an entire Episode. It simply loops through all the nodes (chunks) inside the episode and adds up their individual `importance_score` (calculated back in `graph.py`).

---

## 4. `evict.py`
This file orchestrates the final decision: who stays in the KV cache, and who gets deleted.

```python
import torch
from typing import Optional
from eviction.base import EvictionPolicy
from subkv.graph import SubKVGraph
from subkv.community import CommunityDetector

class SubKVEviction(EvictionPolicy):
    def __init__(self, recent_window: int = 32, chunk_size: int = 64, 
                 edge_threshold: float = 0.05, resolution: float = 1.0):
        self.recent_window = recent_window
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        self.community_detector = CommunityDetector(resolution=resolution)
```
**Meaning:** `SubKVEviction` inherits from `EvictionPolicy` (defined in another file `eviction/base.py`, establishing a standard interface). We set our window sizes and initialize our `CommunityDetector`.

```python
    def select_tokens_to_keep(self, importance_scores: torch.Tensor, budget: int,
                              protected_indices: Optional[torch.Tensor] = None, 
                              attn_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq_len = importance_scores.shape[0]
        if budget >= seq_len:
            return torch.arange(seq_len)
```
**Meaning:** This is the main function. It receives how many tokens we are allowed to keep (`budget`). If our budget is larger than the sequence itself, we don't need to evict anything! We just return all tokens (`torch.arange(seq_len)`).

```python
        if attn_matrix is None:
            from eviction.h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(importance_scores, budget)
```
**Meaning:** **Fallback Logic.** SubKV *requires* the raw attention matrix to build the graph. If for some reason the engine forgot to pass `attn_matrix`, we fall back to calling the `H2OEviction` policy (which lives in another file, `eviction/h2o.py`), since H2O only needs the `importance_scores`.

```python
        graph = SubKVGraph(chunk_size=self.chunk_size, edge_threshold=self.edge_threshold)
        try:
            graph.build(attn_matrix)
        except ValueError:
            from eviction.h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(importance_scores, budget)
```
**Meaning:** We build the graph using `graph.build()`. If the sequence was too short (causing the `ValueError` we wrote in `graph.py`), we again gracefully fall back to H2O.

```python
        communities = self.community_detector.detect_episodes(graph)
        scores = self.community_detector.score_episodes(graph, communities)
        
        keep_mask = torch.zeros(seq_len, dtype=torch.bool)
        
        recent_start = max(0, seq_len - self.recent_window)
        keep_mask[recent_start:] = True
```
**Meaning:** We get our episodes and their scores. We then create a `keep_mask`, an array of booleans (`True/False`) for every token, defaulting to `False` (evict everything). We immediately set the last 32 tokens (`recent_window`) to `True` because recent context is critical for generation.

```python
        if protected_indices is not None:
            keep_mask[protected_indices] = True
            
        current_kept = keep_mask.sum().item()
        remaining_budget = budget - current_kept
        
        if remaining_budget <= 0:
            indices = torch.where(keep_mask)[0]
            if len(indices) > budget:
                return indices[-budget:]
            return indices
```
**Meaning:** If the user passed `protected_indices`, we mark them `True`. We then check how much budget we have left. If protecting the recent window ate up our entire budget, we just return the most recent indices up to the budget limit and stop immediately.

```python
        sorted_community_indices = sorted(scores.keys(), key=lambda idx: scores[idx], reverse=True)
```
**Meaning:** We rank our episodes by score, sorting them from highest (most important) to lowest (most irrelevant).

```python
        for idx in sorted_community_indices:
            community_nodes = communities[idx]
            community_tokens = []
            for node_id in community_nodes:
                node = graph.nodes[node_id]
                community_tokens.extend(range(node.start_token, node.end_token))
                
            community_tokens = torch.tensor(community_tokens, dtype=torch.long)
```
**Meaning:** We loop through our ranked episodes. For each episode, we find all the chunks inside it. For each chunk, we expand it into a list of specific token indices (`range(start, end)`). We convert this back to a tensor.

```python
            new_tokens = (~keep_mask[community_tokens]).sum().item()
            
            if new_tokens <= remaining_budget:
                keep_mask[community_tokens] = True
                remaining_budget -= new_tokens
            
            if remaining_budget <= 0:
                break
```
**Meaning:** **The Episode-Atomic Rule.** We check how many tokens in this episode are *not already* saved in the mask (`new_tokens`). If these new tokens fit into our `remaining_budget`, we save them (`keep_mask = True`) and deduct the budget. **Notice the absence of an `else` block.** If `new_tokens > remaining_budget`, we do nothing. We skip the episode entirely.

```python
        if remaining_budget > 0:
            remaining_scores = importance_scores.clone()
            remaining_scores[keep_mask] = -float('inf')
            topk = torch.topk(remaining_scores, k=int(remaining_budget))
            keep_mask[topk.indices] = True
            
        return torch.where(keep_mask)[0]
```
**Meaning:** After looping through episodes, if we somehow still have space left in our budget, we act greedily to fill it up. We take the raw token scores, set the tokens we already saved to `-infinity` (so we don't pick them again), and grab the top `K` highest scoring leftover tokens to max out the budget. Finally, we return the list of indices that have `True` in the mask.

```python
    @property
    def name(self) -> str:
        return f"SubKVEviction(res={self.community_detector.resolution})"
```
**Meaning:** A simple property method returning the name of the policy, often used in logging and benchmarking (e.g. printing `"Running SubKVEviction(res=1.0)"`).
