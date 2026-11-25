import torch
from abc import ABC, abstractmethod
from typing import Optional

class EvictionPolicy(ABC):
    """
    Abstract base for KV cache eviction policies.
    All policies receive importance scores and return indices to KEEP.
    """
    
    @abstractmethod
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,   # [seq_len] 
        budget: int,                        # how many tokens to keep
        protected_indices: Optional[torch.Tensor] = None,  # never evict these
        attn_matrix: Optional[torch.Tensor] = None,        # [seq, seq] head-mean attention; ignored by score-only policies
    ) -> torch.Tensor:
        """Returns sorted tensor of token indices to KEEP."""
        pass
    
    def eviction_rate(self, seq_len: int, budget: int) -> float:
        return 1.0 - (budget / seq_len)
    
    @property
    def name(self) -> str:
        return self.__class__.__name__
