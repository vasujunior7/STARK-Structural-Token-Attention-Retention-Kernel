import torch
from .base import EvictionPolicy
from typing import Optional

class RandomEviction(EvictionPolicy):
    def __init__(self, seed: int = 42):
        self.seed = seed
    
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None,
        attn_matrix: Optional[torch.Tensor] = None,  # unused; accepted so every policy shares one signature
    ) -> torch.Tensor:
        seq_len = importance_scores.shape[0]
        if budget >= seq_len:
            return torch.arange(seq_len)
            
        # Initialize generator for reproducibility
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        
        # Determine which indices are protected
        protected_set = set()
        if protected_indices is not None:
            protected_set.update(protected_indices.tolist())
            
        # Generate all possible indices
        all_indices = set(range(seq_len))
        candidate_indices = list(all_indices - protected_set)
        
        # Remaining budget for random selection
        remaining_budget = max(0, budget - len(protected_set))
        
        if remaining_budget > 0 and len(candidate_indices) > 0:
            perm = torch.randperm(len(candidate_indices), generator=gen)
            selected_candidates = [candidate_indices[i] for i in perm[:remaining_budget]]
            kept_indices = list(protected_set) + selected_candidates
        else:
            kept_indices = list(protected_set)
            
        kept_indices = sorted(kept_indices)[:budget]
        return torch.tensor(kept_indices, dtype=torch.long)
