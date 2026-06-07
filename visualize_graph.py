import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from engine.model_wrapper import ModelWrapper
from memory.token_graph import TokenGraph
from memory.centrality import CentralityComputer

def main():
    print("Loading model for visualization...")
    wrapper = ModelWrapper("Qwen/Qwen2.5-7B-Instruct", device="cuda:4")
    
    text = "The quick brown fox jumps over the lazy dog. " * 8
    result = wrapper.forward(text)
    
    tokens = result['tokens']
    importance = result['importance']
    
    # Get attention weights from a middle layer
    mid_layer = len(wrapper.attn_store.layer_data) // 2
    attn_matrix = wrapper.attn_store.layer_data[mid_layer].weights[0].mean(0)
    
    print("Building token graph...")
    graph = TokenGraph(chunk_size=8, edge_threshold=0.01)
    graph.build(attn_matrix, tokens=tokens)
    
    print("Computing centrality...")
    computer = CentralityComputer()
    centrality = computer.compute_betweenness(graph)
    hybrid = computer.compute_hybrid_importance(graph, centrality, alpha=0.4, beta=0.6)
    
    # ── Viz 1: Graph Visualization ──
    print("Generating token_graph.png...")
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(graph.G, seed=42, k=0.15)
    
    # Node colors by centrality, sizes by average token importance
    centrality_values = [graph.nodes[n].centrality for n in graph.G.nodes()]
    node_sizes = [graph.nodes[n].importance_score * 1500 for n in graph.G.nodes()]
    
    # Draw graph elements
    nx.draw_networkx_nodes(graph.G, pos, node_color=centrality_values, cmap=plt.cm.RdYlBu_r, 
                           node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(graph.G, pos, edge_color="gray", alpha=0.5, width=1.0, arrows=True)
    
    # Use chunk index or a snippet of tokens in label
    labels = {}
    for n in graph.G.nodes():
        node = graph.nodes[n]
        token_snippet = "".join(tokens[node.start_token:node.start_token+2]).replace('Ġ', '')
        labels[n] = f"C{n}: {token_snippet}..."
        
    nx.draw_networkx_labels(graph.G, pos, labels=labels, font_size=8, font_weight="bold")
    
    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlBu_r, norm=plt.Normalize(vmin=min(centrality_values), vmax=max(centrality_values)))
    sm.set_array([])
    plt.colorbar(sm, label='Betweenness Centrality', ax=plt.gca())
    
    plt.title("STARK Token Graph\nNode Color = Centrality, Size = Attention Frequency", fontsize=14, fontweight="bold")
    plt.axis('off')
    
    # Ensure images directory exists
    os.makedirs("images", exist_ok=True)
    plt.savefig("images/token_graph.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # ── Viz 2: Token Importance Comparison Plot ──
    print("Generating importance_comparison.png...")
    plt.figure(figsize=(12, 5))
    seq_len = len(tokens)
    
    # Map node hybrid scores back to tokens
    token_hybrid = np.zeros(seq_len)
    for n_id, score in hybrid.items():
        node = graph.nodes[n_id]
        token_hybrid[node.start_token:node.end_token] = score
        
    token_attn = importance.cpu().numpy()
    
    plt.plot(token_attn, label="H2O Score (Attn Frequency)", color="#3182bd", linewidth=2.0)
    plt.plot(token_hybrid, label="STARK Score (Attn + Centrality)", color="#de2d26", linewidth=2.0, linestyle="--")
    
    plt.xlabel("Token Index", fontsize=12)
    plt.ylabel("Normalized Importance Score", fontsize=12)
    plt.title("Importance Score Comparison: H2O vs STARK", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    
    plt.savefig("images/importance_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Visualizations successfully generated and saved in 'images/'.")

if __name__ == "__main__":
    main()
