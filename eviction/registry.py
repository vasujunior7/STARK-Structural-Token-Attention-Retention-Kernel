"""One place that maps a CLI policy name to a configured policy.

The settings for the original five names match what benchmarks/longbench_runner.py used for
the published numbers (chunk_size=32, tau=0.02, windows of 32).
"""
from typing import Optional

from .base import EvictionPolicy
from .chunk_topk import ChunkTopKEviction
from .graph_evict import GraphEviction
from .h2o import H2OEviction
from .random_evict import RandomEviction
from .snapkv import SnapKVEviction

ORIGINAL_POLICIES = ["full", "h2o", "snapkv", "graph", "subkv"]
CONTROL_POLICIES = ["random", "snapkv_pool", "chunk_global", "chunk_obs"]
ABLATION_POLICIES = ["subkv_nonatomic", "subkv_mean"]
# At the original tau=0.02 the chunk graph is empty for ~2k-token prompts (an edge needs 64% of a
# chunk's attention on ONE other chunk), so SubKV == chunk_global. tau=0.001 gives a real graph.
LIVE_GRAPH_POLICIES = ["subkv_t001", "subkv_t001_nonatomic", "subkv_t001_mean", "graph_t001", "graph_t001_legacy"]
# Length-relative threshold (top 10% of chunk pairs become edges) and question-aware episode scores.
ADAPTIVE_POLICIES = ["subkv_q90", "subkv_q90_obs", "subkv_q90_obs_nonatomic", "graph_q90"]
ALL_POLICIES = (ORIGINAL_POLICIES + CONTROL_POLICIES + ABLATION_POLICIES + LIVE_GRAPH_POLICIES
                + ADAPTIVE_POLICIES)


def make_policy(name: str, window: int = 32, chunk_size: int = 32) -> Optional[EvictionPolicy]:
    from subkv.evict import SubKVEviction  # local import: subkv imports eviction.base

    if name == "full":
        return None
    if name == "random":
        return RandomEviction(seed=42)
    if name == "h2o":
        return H2OEviction(recent_window=window)
    if name == "snapkv":  # original STARK version: no pooling
        return SnapKVEviction(obs_window_size=window, recent_window=window)
    if name == "snapkv_pool":  # with SnapKV's pooling step
        return SnapKVEviction(obs_window_size=window, recent_window=window, kernel_size=5, pooling="avg")
    if name == "chunk_global":
        return ChunkTopKEviction(chunk_size=chunk_size, recent_window=window, score="global")
    if name == "chunk_obs":
        return ChunkTopKEviction(chunk_size=chunk_size, recent_window=window, score="obs", obs_window_size=window)
    if name == "graph":
        return GraphEviction(alpha=0.4, beta=0.6, recent_window=window, chunk_size=chunk_size, edge_threshold=0.02)
    if name == "subkv":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_threshold=0.02, resolution=1.0)
    if name == "subkv_nonatomic":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_threshold=0.02, atomic=False)
    if name == "subkv_mean":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_threshold=0.02, episode_score="mean")
    if name == "subkv_t001":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_threshold=0.001)
    if name == "subkv_t001_nonatomic":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_threshold=0.001, atomic=False)
    if name == "subkv_t001_mean":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_threshold=0.001, episode_score="mean")
    if name == "graph_t001":  # betweenness with distance = 1 / attention (fixed)
        return GraphEviction(alpha=0.4, beta=0.6, recent_window=window, chunk_size=chunk_size, edge_threshold=0.001)
    if name == "graph_t001_legacy":  # original weight-as-distance betweenness (results committed 2026-11-23)
        return GraphEviction(alpha=0.4, beta=0.6, recent_window=window, chunk_size=chunk_size, edge_threshold=0.001,
                             legacy_weight_as_distance=True)
    if name == "subkv_q90":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_quantile=0.9)
    if name == "subkv_q90_obs":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_quantile=0.9,
                             node_score="obs", obs_window=window)
    if name == "subkv_q90_obs_nonatomic":
        return SubKVEviction(recent_window=window, chunk_size=chunk_size, edge_quantile=0.9,
                             node_score="obs", obs_window=window, atomic=False)
    if name == "graph_q90":
        return GraphEviction(alpha=0.4, beta=0.6, recent_window=window, chunk_size=chunk_size, edge_quantile=0.9)
    raise ValueError(f"Unknown policy: {name}. Choose from {ALL_POLICIES}")


def select(policy: Optional[EvictionPolicy], importance, budget: int, attn_matrix=None):
    """Kept indices (sorted, int64, CPU). policy=None means keep everything."""
    import torch

    n = importance.shape[0]
    if policy is None or budget >= n:
        return torch.arange(n)
    kept = policy.select_tokens_to_keep(importance, budget, attn_matrix=attn_matrix)
    return torch.as_tensor(kept, dtype=torch.long).cpu().sort().values
