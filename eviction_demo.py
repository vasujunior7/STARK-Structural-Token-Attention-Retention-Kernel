import torch
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.random_evict import RandomEviction

def main():
    text = (
        "The Eiffel Tower is in Paris. Paris is the capital of France. "
        "Who built the Eiffel Tower? Gustave Eiffel built it."
    )
    
    print("Loading ModelWrapper with Qwen/Qwen2.5-7B-Instruct...")
    wrapper = ModelWrapper("Qwen/Qwen2.5-7B-Instruct", device="cuda:4")
    
    print(f"Running forward pass on text: '{text}'")
    result = wrapper.forward(text)
    
    importance = result['importance']
    tokens = result['tokens']
    seq_len = len(tokens)
    budget = seq_len // 2  
    
    print(f"\nSequence Length: {seq_len} tokens")
    print(f"Eviction Budget: {budget} tokens (50% retention)")
    
    
    h2o = H2OEviction(recent_window=10)
    kept_h2o_indices = h2o.select_tokens_to_keep(importance, budget)
    kept_h2o_tokens = [tokens[i] for i in kept_h2o_indices.tolist()]
    
  
    random_ev = RandomEviction(seed=42)
    kept_rand_indices = random_ev.select_tokens_to_keep(importance, budget)
    kept_rand_tokens = [tokens[i] for i in kept_rand_indices.tolist()]
    
    def safe_format(tok_list):
        return [t.encode('ascii', errors='replace').decode() for t in tok_list]
    
    print("\n" + "="*50)
    print("H2O KEPTS:")
    print(safe_format(kept_h2o_tokens))
    
    print("\n" + "="*50)
    print("RANDOM KEPTS:")
    print(safe_format(kept_rand_tokens))
    
    overlap = len(set(kept_h2o_indices.tolist()) & set(kept_rand_indices.tolist()))
    print("\n" + "="*50)
    print(f"Overlap between H2O and Random kepts: {overlap} / {budget} tokens")

if __name__ == "__main__":
    main()
