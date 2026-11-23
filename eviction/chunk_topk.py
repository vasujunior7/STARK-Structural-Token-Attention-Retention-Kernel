import torch
from typing import Optional
from .base import EvictionPolicy


class ChunkTopKEviction(EvictionPolicy):
    """
    Contiguity control: keep the top-scoring fixed-size chunks, with no graph and no communities.

    This isolates what SubKV / GraphEviction gain from simply keeping whole 32-token chunks
    (the idea of ChunkKV, Liu et al., NeurIPS 2025) from what they gain from the graph.

    score="global": chunk score = mean attention the chunk receives from all queries, which is
                    exactly the node importance SubKV uses (subkv/graph.py). Same signal, no Louvain.
    score="obs":    chunk score = mean attention from the last `obs_window_size` queries
                    (ChunkKV-style, SnapKV signal aggregated per chunk).
    Leftover budget (less than one chunk) is filled with the top individual tokens.
    """

    def __init__(self, chunk_size: int = 32, recent_window: int = 32,
                 score: str = "global", obs_window_size: int = 32):
        assert score in ("global", "obs")
        self.chunk_size = chunk_size
        self.recent_window = recent_window
        self.score = score
        self.obs_window_size = obs_window_size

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
        if attn_matrix is None:
            raise ValueError("ChunkTopKEviction needs attn_matrix")
        attn = attn_matrix.float()

        keep = torch.zeros(seq_len, dtype=torch.bool)
        keep[max(0, seq_len - self.recent_window):] = True
        if protected_indices is not None:
            keep[protected_indices] = True
        remaining = budget - int(keep.sum())
        if remaining <= 0:
            idx = torch.where(keep)[0]
            return idx[-budget:] if len(idx) > budget else idx

        n_chunks = seq_len // self.chunk_size
        if n_chunks > 0:
            eff = n_chunks * self.chunk_size
            if self.score == "global":
                chunk_attn = attn[:eff, :eff].reshape(n_chunks, self.chunk_size, n_chunks, self.chunk_size).mean(dim=(1, 3))
                chunk_scores = chunk_attn.mean(dim=0)  # same as SubKVGraph node importance
            else:
                obs = attn[max(0, seq_len - self.obs_window_size):, :eff]
                chunk_scores = obs.mean(dim=0).reshape(n_chunks, self.chunk_size).mean(dim=1)
            for c in torch.argsort(chunk_scores, descending=True).tolist():
                sl = slice(c * self.chunk_size, (c + 1) * self.chunk_size)
                new = int((~keep[sl]).sum())
                if new <= remaining:
                    keep[sl] = True
                    remaining -= new
                if remaining < 1:
                    break

        if remaining > 0:
            s = importance_scores.float().clone()
            s[keep] = -float("inf")
            keep[torch.topk(s, k=int(remaining)).indices] = True
        return torch.where(keep)[0]

    @property
    def name(self) -> str:
        return f"ChunkTopK(s={self.chunk_size},{self.score})"
