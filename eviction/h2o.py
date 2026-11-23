import torch
from .base import EvictionPolicy
from typing import Optional

class H2OEviction(EvictionPolicy):
    """
    Heavy-Hitter Oracle eviction.
    Keeps tokens with highest cumulative attention scores received.
    Always keeps the most recent `recent_window` tokens (recency bias).
    
    Reference: Zhang et al. 2023 (arxiv 2306.14048)
    """
    
    def __init__(self, recent_window: int = 32):
        """
        recent_window: always keep the last N tokens regardless of score.
        This mimics H2O's "heavy hitter + recent" strategy.
        """
        self.recent_window = recent_window
    
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None,
        attn_matrix: Optional[torch.Tensor] = None,  # unused; accepted so every policy shares one signature
    ) -> torch.Tensor:
        """
        Keep top-k by score, always keeping recent window.
        """
        seq_len = importance_scores.shape[0]
        
        if budget >= seq_len:
            return torch.arange(seq_len)
        
        # Step 1: always keep recent window
        recent_start = max(0, seq_len - self.recent_window)
        recent_indices = set(range(recent_start, seq_len))
        
        # Add protected indices
        if protected_indices is not None:
            recent_indices.update(protected_indices.tolist())
            
        # Step 2: from remaining budget, keep top scorers
        remaining_budget = budget - len(recent_indices)
        
        # mask out recent/protected tokens from selection
        masked_scores = importance_scores.clone()
        for idx in recent_indices:
            if 0 <= idx < seq_len:
                masked_scores[idx] = -float('inf')
        
        if remaining_budget > 0:
            available_candidates = (masked_scores != -float('inf')).sum().item()
            k = min(remaining_budget, int(available_candidates))
            if k > 0:
                topk = torch.topk(masked_scores, k=k)
                heavy_hitter_indices = set(topk.indices.tolist())
            else:
                heavy_hitter_indices = set()
        else:
            heavy_hitter_indices = set()
        
        # Step 3: combine and sort
        keep_indices = sorted(recent_indices | heavy_hitter_indices)
        keep_indices = [idx for idx in keep_indices if 0 <= idx < seq_len]
        return torch.tensor(keep_indices[:budget], dtype=torch.long)
