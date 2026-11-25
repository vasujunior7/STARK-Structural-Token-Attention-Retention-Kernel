import pytest
import torch
from memory.token_graph import TokenGraph, GraphNode
from memory.centrality import CentralityComputer

def test_graph_node_contains_token():
    node = GraphNode(node_id=0, start_token=0, end_token=16, importance_score=0.5)
    assert node.contains_token(0)
    assert node.contains_token(15)
    assert not node.contains_token(16)
    assert node.chunk_size == 16

def test_token_graph_build():
    # Create a fake attention matrix [64, 64]
    attn = torch.rand(64, 64)
    # Make it look more like real attention (row-normalized)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    
    graph = TokenGraph(chunk_size=16, edge_threshold=0.01)
    graph.build(attn)
    
    assert graph._built
    assert graph.G.number_of_nodes() == 4  # 64 / 16
    assert graph.G.number_of_edges() > 0

def test_token_graph_stats():
    attn = torch.rand(64, 64)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    
    graph = TokenGraph(chunk_size=16, edge_threshold=0.01)
    graph.build(attn)
    
    stats = graph.stats()
    assert stats["num_nodes"] == 4
    assert stats["num_edges"] > 0
    assert stats["density"] > 0

def test_token_graph_too_short():
    attn = torch.rand(10, 10)
    graph = TokenGraph(chunk_size=16)
    
    with pytest.raises(ValueError, match="too short"):
        graph.build(attn)

def test_get_node_for_token():
    attn = torch.rand(64, 64)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    
    graph = TokenGraph(chunk_size=16, edge_threshold=0.01)
    graph.build(attn)
    
    node = graph.get_node_for_token(5)
    assert node is not None
    assert node.node_id == 0
    assert node.contains_token(5)
    
    node2 = graph.get_node_for_token(20)
    assert node2 is not None
    assert node2.node_id == 1

def test_centrality_compute():
    attn = torch.rand(64, 64)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    
    graph = TokenGraph(chunk_size=16, edge_threshold=0.01)
    graph.build(attn)
    
    cc = CentralityComputer()
    centrality = cc.compute_betweenness(graph)
    
    assert len(centrality) == 4
    # All centrality values should be >= 0
    assert all(v >= 0 for v in centrality.values())

def test_hybrid_importance():
    attn = torch.rand(64, 64)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    
    graph = TokenGraph(chunk_size=16, edge_threshold=0.01)
    graph.build(attn)
    
    cc = CentralityComputer()
    centrality = cc.compute_betweenness(graph)
    hybrid = cc.compute_hybrid_importance(graph, centrality, alpha=0.5, beta=0.5)
    
    assert len(hybrid) == 4
    # All hybrid values should be in [0, 1]
    assert all(0 <= v <= 1 for v in hybrid.values())

def test_graph_eviction_end_to_end():
    from eviction.graph_evict import GraphEviction
    
    attn = torch.rand(64, 64)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    importance = torch.rand(64)
    
    policy = GraphEviction(alpha=0.4, beta=0.6, chunk_size=16, edge_threshold=0.01, recent_window=8)
    kept = policy.select_tokens_to_keep(importance, budget=32, attn_matrix=attn)
    
    assert len(kept) == 32
    assert torch.all(kept >= 0)
    assert torch.all(kept < 64)
    
    # Recent window tokens should be kept (last 8)
    kept_set = set(kept.tolist())
    for i in range(56, 64):
        assert i in kept_set, f"Recent token {i} was evicted"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_betweenness_uses_attention_as_closeness():
    """A strong two-hop path 0-1-2 should make node 1 central; with the old weight-as-distance
    behaviour the weak direct edge 0-2 is 'shorter' and node 1 gets no betweenness."""
    from memory.centrality import CentralityComputer
    from memory.token_graph import TokenGraph
    g = TokenGraph(chunk_size=1, edge_threshold=0.0)
    g.G.add_nodes_from([0, 1, 2])
    g.G.add_edge(0, 1, weight=0.9)
    g.G.add_edge(1, 2, weight=0.9)
    g.G.add_edge(0, 2, weight=0.01)
    cc = CentralityComputer()
    assert cc.compute_betweenness(g)[1] > 0
    assert cc.compute_betweenness(g, legacy_weight_as_distance=True)[1] == 0
