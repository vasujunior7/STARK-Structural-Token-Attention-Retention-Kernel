import torch
import argparse
import random
from engine.model_wrapper import ModelWrapper
from eviction.snapkv import SnapKVEviction
from subkv.evict import SubKVEviction

def generate_haystack(num_sentences: int) -> str:
    """Generate a sequence of random background sentences (the haystack)."""
    words = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "apple", "banana", "corporate", "synergy"]
    sentences = []
    for _ in range(num_sentences):
        sentence = " ".join(random.choices(words, k=10)) + "."
        sentences.append(sentence)
    return " ".join(sentences)

def evaluate_niah(model_id: str, haystack_size: int, depth_percent: float, policy_name: str, budget: float):
    print(f"Running Needle In A Haystack (NIAH)")
    print(f"Model: {model_id} | Policy: {policy_name} | Budget: {budget}")
    
    wrapper = ModelWrapper(model_id, device="cuda:5" if torch.cuda.is_available() else "cpu")
    
    # 1. Generate Haystack
    background = generate_haystack(haystack_size)
    needle = " The secret pass-code to the vault is 849302. "
    
    # 2. Insert Needle at specific depth
    words = background.split()
    insert_idx = int(len(words) * depth_percent)
    words.insert(insert_idx, needle)
    
    context = " ".join(words)
    question = "What is the secret pass-code to the vault?"
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    
    # 3. Apply Eviction
    print(f"Prompt length approx {len(prompt.split())} words. Extracting attention...")
    try:
        result = wrapper.forward(prompt)
        print("Forward pass successful. Checking KV constraint...")
        
        policy = None
        if policy_name == "subkv":
            policy = SubKVEviction(chunk_size=32, edge_threshold=0.02)
        elif policy_name == "snapkv":
            policy = SnapKVEviction(obs_window_size=32)
            
        if policy:
            importance = result['importance']
            seq_len = len(result['tokens'])
            target_budget = int(seq_len * budget)
            
            attn_matrix = None
            if hasattr(policy, 'community_detector') or hasattr(policy, 'obs_window_size'):
                # model_wrapper only hooks a single layer, so we grab the first/only key
                target_layer = list(wrapper.attn_store.layer_data.keys())[0]
                attn_matrix = wrapper.attn_store.layer_data[target_layer].weights[0].mean(0)
                
            kept = policy.select_tokens_to_keep(importance, target_budget, attn_matrix=attn_matrix)
            print(f"Kept {len(kept)} / {seq_len} tokens.")
            
            print("Generating answer with compressed context...")
            kept_indices = kept.tolist()
            kept_indices.sort()
            
            # Get input_ids
            max_length = getattr(wrapper.model.config, "n_positions", getattr(wrapper.model.config, "max_position_embeddings", 1024))
            inputs = wrapper.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(wrapper.device)
            input_ids = inputs.input_ids[0]
            
            # Filter the input ids to only include the kept ones
            kept_input_ids = input_ids[kept_indices].unsqueeze(0)
            
            # We don't want the hooks to interfere with generation
            wrapper.remove_hooks()
            
            with torch.no_grad():
                output_ids = wrapper.model.generate(
                    kept_input_ids,
                    max_new_tokens=20,
                    pad_token_id=wrapper.tokenizer.eos_token_id
                )
            
            generated_ids = output_ids[0][kept_input_ids.shape[1]:]
            answer = wrapper.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            
            print(f"\n--- Result ---")
            print(f"Expected: 849302")
            print(f"Model Answer: {answer}")
            if "849302" in answer:
                print("NIAH Test: PASSED ✅")
            else:
                print("NIAH Test: FAILED ❌")
            
    except Exception as e:
        print(f"NIAH evaluation failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--haystack", type=int, default=150, help="Number of sentences in haystack")
    parser.add_argument("--depth", type=float, default=0.5, help="0.0 = start, 1.0 = end")
    parser.add_argument("--policy", type=str, default="subkv")
    parser.add_argument("--budget", type=float, default=0.25)
    args = parser.parse_args()
    
    evaluate_niah(args.model, args.haystack, args.depth, args.policy, args.budget)
