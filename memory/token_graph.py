import torch
import networkx as nx
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class GraphNode:
    """Represents a chunk of tokens as a graph node."""
    node_id: int
    start_token: int         # first token index in this chunk
    end_token: int           # last token index (exclusive)
    importance_score: float  # average attention received
    centrality: float = 0.0  # betweenness centrality (computed later)
    
    @property
    def chunk_size(self) -> int:
        return self.end_token - self.start_token
    
    def contains_token(self, token_idx: int) -> bool:
        return self.start_token <= token_idx < self.end_token


class TokenGraph:
    """
    Dynamic graph of token chunks constructed from attention patterns.
    
    Nodes: chunks of `chunk_size` tokens
    Edges: weighted by average attention flow between chunks
    
    This is the core data structure of STARK's novel contribution.
    """
    
    def __init__(
        self, 
        chunk_size: int = 64,
        edge_threshold: float = 0.05,
        edge_quantile: Optional[float] = None,
    ):
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        self.edge_quantile = edge_quantile  # see subkv.graph.resolve_edge_threshold
        
        self.G = nx.DiGraph()
        self.nodes: Dict[int, GraphNode] = {}
        
        self._built = False
    
    def build(
        self, 
        attn_matrix: torch.Tensor,
        tokens: Optional[List[str]] = None
    ):
        """
        Build graph from attention matrix.
        
        attn_matrix: [seq_len, seq_len] — averaged across layers and heads
        tokens: optional list of token strings for debugging
        """
        seq_len = attn_matrix.shape[0]
        
        # ── Step 1: Chunk the sequence ──────────────────────────
        n_full_chunks = seq_len // self.chunk_size
        if n_full_chunks == 0:
            raise ValueError(f"Sequence too short ({seq_len}) for chunk_size={self.chunk_size}")
        
        # Use only full chunks (drop remainder tokens for now)
        effective_len = n_full_chunks * self.chunk_size
        attn_matrix = attn_matrix[:effective_len, :effective_len]
        
        # ── Step 2: Aggregate attention to chunk level ──────────
        # Reshape: [n_chunks, chunk_size, n_chunks, chunk_size]
        # Then mean over chunk_size dims → [n_chunks, n_chunks]
        chunk_attn = attn_matrix.reshape(
            n_full_chunks, self.chunk_size,
            n_full_chunks, self.chunk_size
        ).mean(dim=[1, 3])   # → [n_chunks, n_chunks]
        
        # ── Step 3: Create nodes ────────────────────────────────
        self.G.clear()
        self.nodes.clear()
        
        for i in range(n_full_chunks):
            # importance = average attention RECEIVED by this chunk
            importance = chunk_attn[:, i].mean().item()
            
            node = GraphNode(
                node_id=i,
                start_token=i * self.chunk_size,
                end_token=(i + 1) * self.chunk_size,
                importance_score=importance,
            )
            self.nodes[i] = node
            self.G.add_node(
                i,
                importance=importance,
                start=node.start_token,
                end=node.end_token,
            )
        
        # ── Step 4: Create edges ────────────────────────────────
        from subkv.graph import resolve_edge_threshold
        threshold = resolve_edge_threshold(chunk_attn, self.edge_threshold, self.edge_quantile)
        self.threshold_used = threshold
        for i in range(n_full_chunks):
            for j in range(n_full_chunks):
                if i == j:
                    continue
                weight = chunk_attn[i, j].item()
                if weight > threshold:
                    self.G.add_edge(i, j, weight=weight)
        
        self._built = True
        return self
    
    def stats(self) -> dict:
        """Summary statistics of the graph."""
        if not self._built:
            return {}
        return {
            "num_nodes": self.G.number_of_nodes(),
            "num_edges": self.G.number_of_edges(),
            "avg_degree": sum(dict(self.G.degree()).values()) / max(self.G.number_of_nodes(), 1),
            "density": nx.density(self.G),
        }
    
    def get_node_for_token(self, token_idx: int) -> Optional[GraphNode]:
        """Find which node contains a given token index."""
        for node in self.nodes.values():
            if node.contains_token(token_idx):
                return node
        return None
    
    def get_neighbors(self, node_id: int, direction: str = "both") -> List[int]:
        """Get neighboring node IDs."""
        if direction == "out":
            return list(self.G.successors(node_id))
        elif direction == "in":
            return list(self.G.predecessors(node_id))
        else:
            return list(set(self.G.successors(node_id)) | 
                       set(self.G.predecessors(node_id)))
