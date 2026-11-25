import torch
from typing import Optional
from eviction.base import EvictionPolicy
from subkv.graph import SubKVGraph
from subkv.community import CommunityDetector

class SubKVEviction(EvictionPolicy):
    """
    SubKV's novel episode-atomic eviction policy.
    
    Instead of evicting individual tokens (or chunks), this policy clusters
    tokens into 'reasoning episodes' (communities) on the attention graph.
    It strictly enforces atomic eviction: an episode is either completely
    retained or completely evicted.
    """
    
    def __init__(
        self,
        recent_window: int = 32,
        chunk_size: int = 64,
        edge_threshold: float = 0.05,
        resolution: float = 1.0,
        atomic: bool = True,
        episode_score: str = "sum",
        edge_quantile: Optional[float] = None,
        node_score: str = "global",
        obs_window: int = 32,
    ):
        """
        Ablation switches (defaults reproduce the original policy):
          atomic=False      an episode that does not fit is partially kept, chunk by chunk in
                            importance order, instead of being skipped.
          episode_score     "sum" (original; favours big episodes) or "mean" (per-chunk average).
          edge_quantile     length-relative edge threshold (see subkv.graph.resolve_edge_threshold);
                            overrides edge_threshold when set.
          node_score        "global" (original: mean attention a chunk receives from all queries) or
                            "obs" (mean attention from the last `obs_window` queries, as in SnapKV /
                            ChunkKV). The graph and communities are unchanged; only the scores used
                            to rank episodes, and to fill leftover budget, change.
        """
        assert episode_score in ("sum", "mean")
        assert node_score in ("global", "obs")
        self.edge_quantile = edge_quantile
        self.node_score = node_score
        self.obs_window = obs_window
        self.atomic = atomic
        self.episode_score = episode_score
        self.recent_window = recent_window
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        self.community_detector = CommunityDetector(resolution=resolution)
    
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None,
        attn_matrix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = importance_scores.shape[0]
        
        if budget >= seq_len:
            return torch.arange(seq_len)
        
        # Fallback if no attention matrix
        if attn_matrix is None:
            from eviction.h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(
                importance_scores, budget
            )
            
        # Step 1: Build the graph
        graph = SubKVGraph(
            chunk_size=self.chunk_size,
            edge_threshold=self.edge_threshold,
            edge_quantile=self.edge_quantile,
        )
        try:
            graph.build(attn_matrix)
        except ValueError:
            from eviction.h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(
                importance_scores, budget
            )
            
        if self.node_score == "obs":
            # Question-aware scores: attention from the last obs_window queries only.
            obs = attn_matrix[max(0, seq_len - self.obs_window):].float().mean(0).cpu()
            for node in graph.nodes.values():
                node.importance_score = float(obs[node.start_token:node.end_token].mean())
            importance_scores = obs

        # Step 2: Detect communities (reasoning episodes)
        communities = self.community_detector.detect_episodes(graph)
        scores = self.community_detector.score_episodes(graph, communities)
        if self.episode_score == "mean":
            scores = {i: scores[i] / max(len(communities[i]), 1) for i in scores}
        
        # Step 3: Track which tokens we are keeping
        keep_mask = torch.zeros(seq_len, dtype=torch.bool)
        
        # Always keep recent window
        recent_start = max(0, seq_len - self.recent_window)
        keep_mask[recent_start:] = True
        
        if protected_indices is not None:
            keep_mask[protected_indices] = True
            
        # Uncovered tokens (remainder tokens not in any full chunk)
        # We can protect them or leave them to be evicted. We'll protect them if they are recent.
        # But wait, we want to see how much budget we have left.
        current_kept = keep_mask.sum().item()
        remaining_budget = budget - current_kept
        
        if remaining_budget <= 0:
            # If recent/protected exceed budget, just return top-budget from protected?
            # Or just return whatever is in keep_mask up to budget.
            indices = torch.where(keep_mask)[0]
            if len(indices) > budget:
                return indices[-budget:]
            return indices
            
        # Step 4: Sort communities by score descending
        # We also might want to consider average score per node, but total score is fine.
        sorted_community_indices = sorted(scores.keys(), key=lambda idx: scores[idx], reverse=True)
        
        for idx in sorted_community_indices:
            community_nodes = communities[idx]
            
            # Gather all tokens in this community
            community_tokens = []
            for node_id in community_nodes:
                node = graph.nodes[node_id]
                community_tokens.extend(range(node.start_token, node.end_token))
                
            community_tokens = torch.tensor(community_tokens, dtype=torch.long)
            
            # Count how many of these tokens are NOT already in keep_mask
            new_tokens = (~keep_mask[community_tokens]).sum().item()
            
            # Atomicity: if adding this community exceeds budget, we skip it completely.
            if new_tokens <= remaining_budget:
                keep_mask[community_tokens] = True
                remaining_budget -= new_tokens
            elif not self.atomic:
                # Ablation: keep the episode's best chunks that still fit.
                for node_id in sorted(community_nodes, key=lambda n: graph.nodes[n].importance_score, reverse=True):
                    node = graph.nodes[node_id]
                    sl = slice(node.start_token, node.end_token)
                    new = int((~keep_mask[sl]).sum())
                    if new <= remaining_budget:
                        keep_mask[sl] = True
                        remaining_budget -= new
            
            if remaining_budget <= 0:
                break
                
        # If we still have remaining budget, we could fill it with high-scoring remainder tokens,
        # but to strictly test the policy, keeping fewer tokens is fine, or we can greedily fill.
        # Let's greedily fill any remaining budget with the highest remaining individual tokens
        if remaining_budget > 0:
            remaining_scores = importance_scores.float().clone()
            remaining_scores[keep_mask] = -float('inf')
            topk = torch.topk(remaining_scores, k=int(remaining_budget))
            keep_mask[topk.indices] = True
            
        return torch.where(keep_mask)[0]
    
    @property
    def name(self) -> str:
        return (f"SubKVEviction(res={self.community_detector.resolution},"
                f"atomic={self.atomic},score={self.episode_score},q={self.edge_quantile},"
                f"node={self.node_score})")
