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
    
    @property
    def chunk_size(self) -> int:
        return self.end_token - self.start_token
    
    def contains_token(self, token_idx: int) -> bool:
        return self.start_token <= token_idx < self.end_token


def resolve_edge_threshold(chunk_attn: torch.Tensor, edge_threshold: float,
                           edge_quantile: Optional[float] = None) -> float:
    """Fixed threshold, or (if edge_quantile is set) the quantile of the positive off-diagonal
    chunk weights. A fixed tau does not scale with prompt length: an edge weight is
    (fraction of chunk i's attention on chunk j) / chunk_size, so it shrinks as the prompt grows,
    and at tau = 0.02 a ~2k-token prompt has no edges at all. A quantile keeps graph density
    roughly constant (edge_quantile=0.9 keeps the top 10% of chunk pairs)."""
    if edge_quantile is None:
        return edge_threshold
    c = chunk_attn.shape[0]
    off = chunk_attn[~torch.eye(c, dtype=torch.bool, device=chunk_attn.device)].float()
    off = off[off > 0]
    if off.numel() == 0:
        return float("inf")
    return float(torch.quantile(off.cpu(), edge_quantile))


class SubKVGraph:
    """
    Graph of token chunks constructed from attention patterns, 
    used for community detection (identifying reasoning episodes).
    """
    
    def __init__(
        self, 
        chunk_size: int = 64,
        edge_threshold: float = 0.05,
        edge_quantile: Optional[float] = None,
    ):
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        self.edge_quantile = edge_quantile
        
        self.G = nx.DiGraph()
        self.nodes: Dict[int, SubKVNode] = {}
        
        self._built = False
    
    def build(self, attn_matrix: torch.Tensor):
        """
        Build graph from attention matrix.
        
        attn_matrix: [seq_len, seq_len]
        """
        seq_len = attn_matrix.shape[0]
        
        n_full_chunks = seq_len // self.chunk_size
        if n_full_chunks == 0:
            raise ValueError(f"Sequence too short ({seq_len}) for chunk_size={self.chunk_size}")
        
        effective_len = n_full_chunks * self.chunk_size
        attn_matrix = attn_matrix[:effective_len, :effective_len]
        
        # [n_chunks, chunk_size, n_chunks, chunk_size] -> [n_chunks, n_chunks]
        chunk_attn = attn_matrix.reshape(
            n_full_chunks, self.chunk_size,
            n_full_chunks, self.chunk_size
        ).mean(dim=[1, 3])
        
        self.G.clear()
        self.nodes.clear()
        threshold = resolve_edge_threshold(chunk_attn, self.edge_threshold, self.edge_quantile)
        self.threshold_used = threshold
        
        for i in range(n_full_chunks):
            # importance = average attention RECEIVED by this chunk
            importance = chunk_attn[:, i].mean().item()
            
            node = SubKVNode(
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
        
        for i in range(n_full_chunks):
            for j in range(n_full_chunks):
                if i == j:
                    continue
                weight = chunk_attn[i, j].item()
                if weight > threshold:
                    self.G.add_edge(i, j, weight=weight)
        
        self._built = True
        return self
