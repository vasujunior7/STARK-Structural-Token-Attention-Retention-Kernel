import torch
import pytest
import networkx as nx
from subkv.graph import SubKVGraph
from subkv.community import CommunityDetector
from subkv.evict import SubKVEviction

def test_subkv_graph_build():
    seq_len = 128
    chunk_size = 32
    # Create a random attention matrix
    attn_matrix = torch.rand(seq_len, seq_len)
    # Normalize it roughly like attention
    attn_matrix = attn_matrix / attn_matrix.sum(dim=-1, keepdim=True)
    
    graph = SubKVGraph(chunk_size=chunk_size, edge_threshold=0.01)
    graph.build(attn_matrix)
    
    assert graph._built
    assert len(graph.nodes) == seq_len // chunk_size
    assert graph.G.number_of_nodes() == seq_len // chunk_size

def test_subkv_community_detection():
    # Build a simple graph with clear communities
    seq_len = 64
    chunk_size = 16
    # 4 chunks total
    attn_matrix = torch.zeros(seq_len, seq_len)
    
    # Community 1: chunks 0 and 1
    attn_matrix[0:32, 0:32] = 0.5
    # Community 2: chunks 2 and 3
    attn_matrix[32:64, 32:64] = 0.5
    
    graph = SubKVGraph(chunk_size=chunk_size, edge_threshold=0.01)
    graph.build(attn_matrix)
    
    detector = CommunityDetector(resolution=1.0)
    communities = detector.detect_episodes(graph)
    
    assert len(communities) == 2
    
    c1, c2 = communities
    if 0 in c1:
        assert 1 in c1
        assert 2 in c2 and 3 in c2
    else:
        assert 1 in c2
        assert 2 in c1 and 3 in c1

def test_subkv_eviction_atomicity():
    seq_len = 64
    chunk_size = 16
    # 4 chunks
    attn_matrix = torch.zeros(seq_len, seq_len)
    # Give high importance to chunk 0 and 1
    attn_matrix[:, 0:32] = 0.8
    # Give low importance to chunk 2 and 3
    attn_matrix[:, 32:64] = 0.1
    
    importance_scores = attn_matrix.mean(dim=0)
    
    evict = SubKVEviction(chunk_size=chunk_size, recent_window=0, edge_threshold=0.01)
    
    # Budget of 40 tokens.
    # A single community is 32 tokens. So one community fits, but two don't.
    kept = evict.select_tokens_to_keep(importance_scores, budget=40, attn_matrix=attn_matrix)
    
    # Since we can keep at most 40 tokens, we should keep the highest scoring community (chunks 0 and 1, 32 tokens).
    # The remaining 8 budget might be filled greedily with the top tokens of the rest,
    # OR if we stop at community boundary and leave remainder empty. Wait, the code greedily fills the rest!
    # Let's check the size of kept.
    assert len(kept) <= 40
    
    # At least the 32 tokens of the first community should be strictly kept.
    # The first 32 tokens must be in kept.
    for i in range(32):
        assert i in kept.tolist()
