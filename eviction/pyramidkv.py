import torch
from typing import Optional
from .base import EvictionPolicy
from .h2o import H2OEviction

class PyramidKVEviction(EvictionPolicy):
    """
    PyramidKV: Dynamic KV Cache Compression (2024).
    
    Instead of a uniform budget across all layers, PyramidKV assigns 
    larger KV cache budgets to lower layers and smaller budgets to 
    higher layers, forming a 'pyramid' shape. 
    """
    
    def __init__(
        self, 
        layer_idx: int, 
        total_layers: int, 
        base_policy: Optional[EvictionPolicy] = None,
        recent_window: int = 32
    ):
        self.layer_idx = layer_idx
        self.total_layers = total_layers
        self.recent_window = recent_window
        # Defaut to H2O for the base selection mechanism if not provided
        self.base_policy = base_policy or H2OEviction(recent_window=recent_window)
        
    def _compute_pyramid_budget(self, base_budget: int, seq_len: int) -> int:
        """
        Compute the actual budget for this layer based on the pyramid allocation.
        Lower layers get more budget, higher layers get less.
        """
        # Simple linear pyramid formulation
        # layer 0 gets max budget (e.g. 1.5 * base_budget)
        # layer N gets min budget (e.g. 0.5 * base_budget)
        # Mean across layers is base_budget
        
        ratio = 1.5 - (self.layer_idx / max(1, self.total_layers - 1))
        # Ensure budget stays within bounds
        budget = int(base_budget * ratio)
        return min(seq_len, max(self.recent_window, budget))

    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None,
        attn_matrix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = importance_scores.shape[0]
        
        # Adjust budget based on layer depth
        pyramid_budget = self._compute_pyramid_budget(budget, seq_len)
        
        if pyramid_budget >= seq_len:
            return torch.arange(seq_len)
            
        # Delegate to base policy with the adjusted budget
        if hasattr(self.base_policy, 'select_tokens_to_keep'):
            # Some base policies might accept attn_matrix
            try:
                return self.base_policy.select_tokens_to_keep(
                    importance_scores, pyramid_budget, protected_indices, attn_matrix
                )
            except TypeError:
                return self.base_policy.select_tokens_to_keep(
                    importance_scores, pyramid_budget, protected_indices
                )
        return torch.arange(seq_len)
        
    @property
    def name(self) -> str:
        return f"PyramidKV({self.base_policy.name})"
