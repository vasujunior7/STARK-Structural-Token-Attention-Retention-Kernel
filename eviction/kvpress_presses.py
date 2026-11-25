"""SubKV and GraphEviction as KVPress presses (for running the v1 policies in a KVPress harness).

Usage:
    from eviction.kvpress_presses import SubKVPress, GraphEvictionPress, register_v1_presses
    press = SubKVPress(compression_ratio=0.875, edge_quantile=0.9)
    with press(model):
        model(input_ids, past_key_values=cache)        # cache is compressed during prefill

    # or add them to KVPress's evaluation registry before evaluate.py runs:
    register_v1_presses(PRESS_REGISTRY)

Differences from the v1 runners, which picked ONE kept set from the middle layer's attention:
- each layer uses its own attention (head-averaged), as KVPress presses do;
- attention is rebuilt from the layer's queries and the cached (post-RoPE) keys in query blocks,
  so it also works under SDPA / FlashAttention where the model returns no weights. With eager
  attention the returned weights are used directly;
- the kept set is shared by all KV heads of a layer.

The v1 policy chooses exactly n_kept tokens; the press turns that set into scores
(kept tokens = 2 + normalised importance, the rest = normalised importance), so KVPress's own
top-k keeps exactly that set.
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from kvpress.presses.scorer_press import ScorerPress
from kvpress.utils import compute_n_kept, get_prerope_query_states


def head_mean_attention(module: nn.Module, hidden_states: torch.Tensor, keys: torch.Tensor,
                        position_embeddings, q_block: int = 256) -> torch.Tensor:
    """Causal attention averaged over query heads, [bsz, S, S] float32, computed in query blocks.

    keys: cached keys [bsz, n_kv, S, d] (RoPE already applied).
    """
    from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

    bsz, n_kv, s, d = keys.shape
    n_heads = module.config.num_attention_heads
    groups = n_heads // n_kv
    cos, sin = position_embeddings
    k = repeat_kv(keys, groups)                                     # [b, H, S, d]
    out = torch.zeros(bsz, s, s, dtype=torch.float32, device=keys.device)
    for start in range(0, s, q_block):
        end = min(s, start + q_block)
        q = get_prerope_query_states(module, hidden_states[:, start:end])   # [b, H, blk, d]
        c, si = cos[:, start:end].unsqueeze(1), sin[:, start:end].unsqueeze(1)
        q = q * c + rotate_half(q) * si
        logits = torch.matmul(q.float(), k.float().transpose(2, 3)) / math.sqrt(d)  # [b, H, blk, S]
        rows = torch.arange(start, end, device=keys.device)[:, None]
        cols = torch.arange(s, device=keys.device)[None, :]
        logits = logits.masked_fill(cols > rows, float("-inf"))
        out[:, start:end] = torch.softmax(logits, dim=-1).mean(1)
    return out


def kept_set_to_scores(kept: torch.Tensor, importance: torch.Tensor, n_kv: int) -> torch.Tensor:
    """[S] kept indices -> [n_kv, S] scores whose top-|kept| is exactly `kept`."""
    imp = importance.float()
    lo, hi = imp.min(), imp.max()
    norm = (imp - lo) / (hi - lo) if hi > lo else torch.zeros_like(imp)
    scores = norm.clone()
    scores[kept.to(scores.device)] += 2.0
    return scores.unsqueeze(0).expand(n_kv, -1)


@dataclass
class _V1PolicyPress(ScorerPress):
    compression_ratio: float = 0.0
    chunk_size: int = 32
    recent_window: int = 32
    edge_threshold: float = 0.02
    edge_quantile: Optional[float] = None
    q_block: int = 256

    def make_policy(self):
        raise NotImplementedError

    def score(self, module, hidden_states, keys, values, attentions, kwargs) -> torch.Tensor:
        bsz, n_kv, s, _ = keys.shape
        if attentions is not None:
            attn = attentions.float().mean(1)                       # [b, S, S]
        else:
            attn = head_mean_attention(module, hidden_states, keys, kwargs["position_embeddings"], self.q_block)
        n_kept = compute_n_kept(s, self.compression_ratio)
        policy = self.make_policy()
        scores = []
        for b in range(bsz):
            a = attn[b].cpu()
            importance = a.sum(0)                                   # attention received, as in v1
            kept = policy.select_tokens_to_keep(importance, n_kept, attn_matrix=a)
            kept = torch.as_tensor(kept, dtype=torch.long)
            scores.append(kept_set_to_scores(kept, importance, n_kv))
        return torch.stack(scores).to(keys.device, dtype=keys.dtype if keys.is_floating_point() else torch.float32)


@dataclass
class SubKVPress(_V1PolicyPress):
    """SubKV (Louvain episodes over the chunk attention graph), one kept set per layer.

    Defaults reproduce the published settings (chunk 32, tau 0.02); at those settings the chunk graph
    is usually empty on long prompts, so also consider edge_quantile=0.9."""
    resolution: float = 1.0
    atomic: bool = True
    episode_score: str = "sum"
    node_score: str = "global"

    def make_policy(self):
        from subkv.evict import SubKVEviction
        return SubKVEviction(recent_window=self.recent_window, chunk_size=self.chunk_size,
                             edge_threshold=self.edge_threshold, edge_quantile=self.edge_quantile,
                             resolution=self.resolution, atomic=self.atomic,
                             episode_score=self.episode_score, node_score=self.node_score,
                             obs_window=self.recent_window)


@dataclass
class GraphEvictionPress(_V1PolicyPress):
    """GraphEviction (attention + betweenness of the chunk graph), with distance = 1 / attention."""
    alpha: float = 0.4
    beta: float = 0.6
    legacy_weight_as_distance: bool = False

    def make_policy(self):
        from eviction.graph_evict import GraphEviction
        return GraphEviction(alpha=self.alpha, beta=self.beta, recent_window=self.recent_window,
                             chunk_size=self.chunk_size, edge_threshold=self.edge_threshold,
                             edge_quantile=self.edge_quantile,
                             legacy_weight_as_distance=self.legacy_weight_as_distance)


def register_v1_presses(registry: dict) -> dict:
    """Add the v1 presses to a KVPress-style {name: press} registry (compression ratio set later)."""
    registry.update({
        "subkv": SubKVPress(),
        "subkv_q90": SubKVPress(edge_quantile=0.9),
        "subkv_q90_obs": SubKVPress(edge_quantile=0.9, node_score="obs"),
        "graph_eviction": GraphEvictionPress(),
        "graph_eviction_q90": GraphEvictionPress(edge_quantile=0.9),
    })
    return registry
