import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import time
from contextlib import contextmanager
from dataclasses import dataclass

@dataclass
class ProfileResult:
    wall_time_ms: float
    gpu_memory_allocated_mb: float
    gpu_memory_reserved_mb: float
    graph_construction_ms: float = 0.0
    centrality_computation_ms: float = 0.0

@contextmanager
def timer(label: str, results: dict):
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    results[label] = (end - start) * 1000  # ms

class MemoryProfiler:
    def profile_eviction(self, policy, importance, budget, attn_matrix=None):
        """Profile time breakdown for an eviction policy."""
        timings = {}
        
        with timer("total", timings):
            if attn_matrix is not None and hasattr(policy, 'alpha'):
                with timer("graph_build", timings):
                    from memory.token_graph import TokenGraph
                    g = TokenGraph(chunk_size=getattr(policy, 'chunk_size', 64),
                                   edge_threshold=getattr(policy, 'edge_threshold', 0.05))
                    g.build(attn_matrix)
                
                with timer("centrality", timings):
                    from memory.centrality import CentralityComputer
                    CentralityComputer().compute_betweenness(g)
            
            with timer("eviction", timings):
                if attn_matrix is not None and hasattr(policy, 'alpha'):
                    policy.select_tokens_to_keep(importance, budget, attn_matrix=attn_matrix)
                else:
                    policy.select_tokens_to_keep(importance, budget)
        
        mem_alloc = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
        mem_reserved = torch.cuda.memory_reserved() / 1e6 if torch.cuda.is_available() else 0
        
        return ProfileResult(
            wall_time_ms=timings.get("total", 0),
            gpu_memory_allocated_mb=mem_alloc,
            gpu_memory_reserved_mb=mem_reserved,
            graph_construction_ms=timings.get("graph_build", 0),
            centrality_computation_ms=timings.get("centrality", 0),
        )


def run_profiling(model_id: str = "Qwen/Qwen2.5-7B-Instruct", device: str = "cuda:4"):
    """Run profiling on all eviction policies."""
    from engine.model_wrapper import ModelWrapper
    from eviction.h2o import H2OEviction
    from eviction.random_evict import RandomEviction
    from eviction.graph_evict import GraphEviction
    
    # Use a longer text to get meaningful profiling
    text = "The quick brown fox jumps over the lazy dog. " * 15
    
    print("Loading model...")
    wrapper = ModelWrapper(model_id, device=device)
    result = wrapper.forward(text)
    
    importance = result['importance']
    seq_len = len(result['tokens'])
    budget = seq_len // 2
    
    # Get attention matrix for graph-based policies
    mid_layer = len(wrapper.attn_store.layer_data) // 2
    attn_matrix = wrapper.attn_store.layer_data[mid_layer].weights[0].mean(0)
    
    profiler = MemoryProfiler()
    
    policies = {
        "Random":        RandomEviction(seed=42),
        "H2O":           H2OEviction(recent_window=16),
        "GraphEviction": GraphEviction(alpha=0.4, beta=0.6, chunk_size=16, edge_threshold=0.02),
    }
    
    print("\n" + "="*70)
    print("PROFILING RESULTS")
    print("="*70)
    print(f"{'Policy':<20} {'Total(ms)':>10} {'Graph(ms)':>10} {'Central(ms)':>12} {'Evict(ms)':>10}")
    print("-"*70)
    
    for name, policy in policies.items():
        attn = attn_matrix if hasattr(policy, 'alpha') else None
        result = profiler.profile_eviction(policy, importance, budget, attn_matrix=attn)
        
        print(f"{name:<20} {result.wall_time_ms:>10.2f} "
              f"{result.graph_construction_ms:>10.2f} "
              f"{result.centrality_computation_ms:>12.2f} "
              f"{result.wall_time_ms - result.graph_construction_ms - result.centrality_computation_ms:>10.2f}")
    
    print("="*70)


if __name__ == "__main__":
    run_profiling()
