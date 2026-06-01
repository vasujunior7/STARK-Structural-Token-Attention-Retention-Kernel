import networkx as nx
import torch
from typing import Dict, Optional
from .token_graph import TokenGraph

class CentralityComputer:
    """
    Computes structural importance of nodes in the token graph.
    Uses betweenness centrality as the primary signal.
    """
    
    def compute_betweenness(
        self, 
        graph: TokenGraph,
        normalized: bool = True,
        k: Optional[int] = None,  # if set, use approximate (sample k nodes)
    ) -> Dict[int, float]:
        """
        Betweenness centrality: fraction of all-pairs shortest paths
        that pass through each node.
        
        High betweenness = structural bridge = important to preserve.
        
        k: number of pivot nodes for approximation.
           Use k = sqrt(num_nodes) for good speed/accuracy tradeoff.
        """
        if k is None and graph.G.number_of_nodes() > 100:
            import math
            k = max(10, int(math.sqrt(graph.G.number_of_nodes())))
        
        centrality = nx.betweenness_centrality(
            graph.G,
            weight='weight',
            normalized=normalized,
            k=k,              # None = exact, int = approximate
        )
        
        # Update nodes in the graph object
        for node_id, score in centrality.items():
            if node_id in graph.nodes:
                graph.nodes[node_id].centrality = score
        
        return centrality
    
    def compute_hybrid_importance(
        self,
        graph: TokenGraph,
        centrality: Dict[int, float],
        alpha: float = 0.5,   # weight for attention frequency
        beta: float = 0.5,    # weight for betweenness centrality
    ) -> Dict[int, float]:
        """
        Combines attention frequency + structural centrality.
        
        hybrid_score(v) = alpha * normalize(attention_freq(v))
                        + beta  * normalize(betweenness(v))
        """
        # Extract raw scores
        attn_scores = {nid: node.importance_score 
                      for nid, node in graph.nodes.items()}
        
        # Normalize to [0, 1]
        def normalize(d: dict) -> dict:
            vals = list(d.values())
            min_v, max_v = min(vals), max(vals)
            if max_v == min_v:
                return {k: 0.5 for k in d}
            return {k: (v - min_v) / (max_v - min_v) for k, v in d.items()}
        
        attn_norm = normalize(attn_scores)
        cent_norm = normalize(centrality)
        
        hybrid = {}
        for node_id in graph.nodes:
            hybrid[node_id] = (
                alpha * attn_norm.get(node_id, 0) +
                beta  * cent_norm.get(node_id, 0)
            )
        
        return hybrid
