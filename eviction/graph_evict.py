import torch
from typing import Optional, Dict
from .base import EvictionPolicy
from memory.token_graph import TokenGraph
from memory.centrality import CentralityComputer

class GraphEviction(EvictionPolicy):
    """
    STARK's novel eviction policy.
    
    Unlike H2O (attention frequency only), this preserves tokens
    that are structurally important in the reasoning graph —
    specifically, tokens with high betweenness centrality that
    act as bridges between reasoning chains.
    
    Key hypothesis: bridge tokens have low attention frequency
    but high betweenness — H2O systematically evicts them,
    causing multi-hop reasoning failures.
    """
    
    def __init__(
        self,
        alpha: float = 0.4,   # attention frequency weight
        beta: float = 0.6,    # betweenness centrality weight
        recent_window: int = 32,
        chunk_size: int = 64,
        edge_threshold: float = 0.05,
        edge_quantile: Optional[float] = None,
        legacy_weight_as_distance: bool = False,
    ):
        self.edge_quantile = edge_quantile
        self.legacy_weight_as_distance = legacy_weight_as_distance
        self.alpha = alpha
        self.beta = beta
        self.recent_window = recent_window
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        self.centrality_computer = CentralityComputer()
    
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None,
        attn_matrix: Optional[torch.Tensor] = None,  # required for graph
    ) -> torch.Tensor:
        """
        Select tokens to keep using graph-structural importance.
        Falls back to H2O if attn_matrix not provided.
        """
        seq_len = importance_scores.shape[0]
        
        if budget >= seq_len:
            return torch.arange(seq_len)
        
        # ── Fallback: no matrix provided ───────────────────────
        if attn_matrix is None:
            from .h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(
                importance_scores, budget
            )
        
        # ── Step 1: Build token graph ───────────────────────────
        graph = TokenGraph(
            chunk_size=self.chunk_size,
            edge_threshold=self.edge_threshold,
            edge_quantile=self.edge_quantile,
        )
        try:
            graph.build(attn_matrix)
        except ValueError:
            # sequence too short for chunking — fall back to H2O
            from .h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(
                importance_scores, budget
            )
        
        # ── Step 2: Compute centrality ──────────────────────────
        centrality = self.centrality_computer.compute_betweenness(
            graph, legacy_weight_as_distance=self.legacy_weight_as_distance)
        
        hybrid_scores = self.centrality_computer.compute_hybrid_importance(
            graph, centrality, alpha=self.alpha, beta=self.beta
        )
        
        # ── Step 3: Map chunk scores back to token scores ───────
        token_hybrid_scores = torch.zeros(seq_len, dtype=importance_scores.dtype, device=importance_scores.device)
        for node_id, score in hybrid_scores.items():
            node = graph.nodes[node_id]
            token_hybrid_scores[node.start_token:node.end_token] = score
        
        # For tokens not in any chunk (remainder), use original importance
        uncovered = token_hybrid_scores == 0
        token_hybrid_scores[uncovered] = importance_scores[uncovered]
        
        # ── Step 4: Always keep recent window ──────────────────
        recent_start = max(0, seq_len - self.recent_window)
        for i in range(recent_start, seq_len):
            token_hybrid_scores[i] = float('inf')
        
        # Also keep protected indices
        if protected_indices is not None:
            for i in protected_indices.tolist():
                if 0 <= i < seq_len:
                    token_hybrid_scores[i] = float('inf')
        
        # ── Step 5: Select top-budget tokens ───────────────────
        topk = torch.topk(token_hybrid_scores, k=budget)
        return topk.indices.sort().values
    
    @property
    def name(self) -> str:
        return f"GraphEviction(a={self.alpha},b={self.beta})"
