"""
Measures perplexity degradation under each eviction policy.
Lower perplexity = better language model quality preserved.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import math
from engine.model_wrapper import ModelWrapper
from eviction.base import EvictionPolicy
from typing import Optional


def compute_perplexity_with_eviction(
    wrapper: ModelWrapper,
    text: str,
    policy: Optional[EvictionPolicy] = None,
    budget_ratio: float = 0.5,
) -> float:
    """
    Approximate perplexity after eviction.
    Uses cross-entropy loss on the tokens that survive eviction.
    """
    # 1. Tokenize text
    inputs = wrapper.tokenizer(text, return_tensors="pt").to(wrapper.device)
    input_ids = inputs["input_ids"][0]
    seq_len = input_ids.shape[0]
    
    if seq_len < 2:
        return float('inf')
    
    # 2. Run forward pass to get importance scores and logits
    result = wrapper.forward(text)
    logits = result["logits"][0]  # [seq_len, vocab_size]
    importance = result["importance"]
    
    # 3. If no policy (full KV), compute perplexity on all tokens
    if policy is None:
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:-1, :]  # [seq-1, vocab]
        shift_labels = input_ids[1:]   # [seq-1]
        
        loss_fn = torch.nn.CrossEntropyLoss()
        loss = loss_fn(shift_logits, shift_labels)
        return math.exp(loss.item())
    
    # 4. Apply eviction policy to get kept indices
    budget = int(seq_len * budget_ratio)
    
    if hasattr(policy, 'alpha'):
        mid_layer = len(wrapper.attn_store.layer_data) // 2
        attn_matrix = wrapper.attn_store.layer_data[mid_layer].weights[0].mean(0)
        kept_indices = policy.select_tokens_to_keep(
            importance, budget, attn_matrix=attn_matrix
        )
    else:
        kept_indices = policy.select_tokens_to_keep(
            importance, budget
        )
    kept_set = set(kept_indices.tolist())
    
    # 5. Compute loss only on kept token positions
    # We measure the loss at positions where BOTH the current and next token survived
    losses = []
    loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
    shift_logits = logits[:-1, :]
    shift_labels = input_ids[1:]
    
    all_losses = loss_fn(shift_logits, shift_labels)
    
    for i in range(seq_len - 1):
        if i in kept_set and (i + 1) in kept_set:
            losses.append(all_losses[i].item())
    
    if not losses:
        return float('inf')
    
    mean_loss = sum(losses) / len(losses)
    return math.exp(mean_loss)


def run_perplexity_benchmark(model_id: str = "Qwen/Qwen2.5-7B-Instruct", device: str = "cuda:4"):
    """Run perplexity benchmark on sample texts."""
    from eviction.h2o import H2OEviction
    from eviction.random_evict import RandomEviction
    from eviction.graph_evict import GraphEviction
    
    texts = [
        "The history of artificial intelligence began in antiquity with myths and stories of artificial beings endowed with intelligence. The seeds of modern AI were planted by philosophers who attempted to describe the process of human thinking as the mechanical manipulation of symbols.",
        "In computer science, a hash table is a data structure that implements an associative array, also called a dictionary. A hash table uses a hash function to compute an index into an array of buckets or slots, from which the desired value can be found.",
        "Climate change includes both global warming driven by human-induced emissions of greenhouse gases and the resulting large-scale shifts in weather patterns. Though there have been previous periods of climatic change, since the mid-20th century humans have had an unprecedented impact.",
    ]
    
    print("Loading model...")
    wrapper = ModelWrapper(model_id, device=device)
    
    policies = {
        "Full KV": None,
        "Random (50%)": RandomEviction(seed=42),
        "H2O (50%)": H2OEviction(recent_window=16),
        "GraphEviction (50%)": GraphEviction(alpha=0.4, beta=0.6, chunk_size=16, edge_threshold=0.02),
    }
    
    print("\n" + "="*60)
    print("PERPLEXITY BENCHMARK")
    print("="*60)
    print(f"{'Policy':<25} {'Avg PPL':>10} {'vs Full KV':>12}")
    print("-"*60)
    
    policy_ppls = {}
    for policy_name, policy in policies.items():
        ppls = []
        for text in texts:
            try:
                ppl = compute_perplexity_with_eviction(wrapper, text, policy)
                if not math.isinf(ppl):
                    ppls.append(ppl)
            except Exception as e:
                print(f"  Error on {policy_name}: {e}")
        
        avg_ppl = sum(ppls) / len(ppls) if ppls else float('inf')
        policy_ppls[policy_name] = avg_ppl
    
    full_kv_ppl = policy_ppls.get("Full KV", 0)
    for name, ppl in policy_ppls.items():
        if name == "Full KV":
            delta_str = "  baseline"
        else:
            delta = ppl - full_kv_ppl
            delta_str = f"{delta:+.2f}"
        print(f"{name:<25} {ppl:>10.2f} {delta_str:>12}")
    
    print("="*60)


if __name__ == "__main__":
    run_perplexity_benchmark()
