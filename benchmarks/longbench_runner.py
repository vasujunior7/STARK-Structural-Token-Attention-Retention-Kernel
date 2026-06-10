import os
import json
import torch
import argparse
from tqdm import tqdm
from datasets import load_dataset
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.snapkv import SnapKVEviction
from eviction.pyramidkv import PyramidKVEviction
from eviction.graph_evict import GraphEviction
from subkv.evict import SubKVEviction

def setup_policy(policy_name: str, **kwargs):
    if policy_name == "full":
        return None
    elif policy_name == "h2o":
        return H2OEviction(recent_window=32)
    elif policy_name == "snapkv":
        return SnapKVEviction(obs_window_size=32, recent_window=32)
    elif policy_name == "subkv":
        return SubKVEviction(chunk_size=32, edge_threshold=0.02, resolution=1.0)
    elif policy_name == "graph":
        return GraphEviction(alpha=0.4, beta=0.6, chunk_size=32, edge_threshold=0.02)
    else:
        raise ValueError(f"Unknown policy: {policy_name}")

def evaluate_longbench(model_id: str, dataset_name: str, policy_name: str, budget_ratio: float, num_samples: int = 100, offset: int = 0, wrapper=None):
    print(f"Loading LongBench dataset: {dataset_name}...")
    
    data_file = f"data/{dataset_name}.jsonl"
    if not os.path.exists(data_file):
        print("Dataset not found locally. Downloading data.zip...")
        import urllib.request
        import zipfile
        urllib.request.urlretrieve("https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip", "data.zip")
        with zipfile.ZipFile("data.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
            
    dataset = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            dataset.append(json.loads(line))
    
    # Take a subset if requested
    if offset > 0:
        dataset = dataset[offset:]
    if num_samples > 0 and num_samples < len(dataset):
        dataset = dataset[:num_samples]
        
    if wrapper is None:
        wrapper = ModelWrapper(model_id, device="cuda:5" if torch.cuda.is_available() else "cpu")
    policy = setup_policy(policy_name)
    
    correct_count = 0
    total = len(dataset)
    
    print(f"Evaluating {policy_name} at {budget_ratio} budget on {model_id}...")
    for item in tqdm(dataset):
        context = item["context"]
        question = item["input"]
        answers = item["answers"] # List of acceptable answers
        
        # Truncation logic MUST be used. Even though V100 has 32GB, 
        # generating a full N x N attention matrix for all 28 layers 
        # causes an instant CUDA OOM during the forward pass.
        context_tokens = wrapper.tokenizer.encode(context)
        if len(context_tokens) > 2000:
             context = wrapper.tokenizer.decode(context_tokens[:2000])
            
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        
        # In a real setup, we would run autoregressive generation. 
        # For this framework skeleton, we simulate eviction and check context preservation
        # similar to run_benchmark.py, or run real generation if wrapper supports it.
        # Here we just run the forward pass to test the integration.
        try:
            result = wrapper.forward(prompt)
            if policy:
                importance = result['importance']
                tokens = result['tokens']
                seq_len = len(tokens)
                budget = int(seq_len * budget_ratio)
                
                # Retrieve attn_matrix for Graph/SubKV/SnapKV
                attn_matrix = None
                if hasattr(policy, 'community_detector') or hasattr(policy, 'obs_window_size') or hasattr(policy, 'alpha'):
                    if wrapper.attn_store.layer_data:
                        first_layer = list(wrapper.attn_store.layer_data.keys())[0]
                        attn_matrix = wrapper.attn_store.layer_data[first_layer].weights[0].mean(0)
                    
                if attn_matrix is not None:
                    kept_indices = policy.select_tokens_to_keep(importance, budget, attn_matrix=attn_matrix)
                else:
                    kept_indices = policy.select_tokens_to_keep(importance, budget)
                
                kept_tokens = [tokens[i] for i in kept_indices.tolist()]
                kept_text = wrapper.tokenizer.convert_tokens_to_string(kept_tokens)
            else:
                kept_text = prompt
                
            kept_lower = kept_text.lower()
            correct = any(ans.lower().strip() in kept_lower for ans in answers)
            if correct:
                correct_count += 1
                
        except Exception as e:
            print(f"Failed on sample due to: {e}")
            continue
        finally:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            
    actual_samples = len(dataset)
    acc = correct_count / actual_samples if actual_samples > 0 else 0
    print("="*40)
    print(f"LongBench ({dataset_name}) - {model_id}")
    print(f"Policy: {policy_name} (Budget {budget_ratio})")
    print(f"Accuracy: {acc:.1%} ({correct_count}/{actual_samples})")
    print("="*40)
    
    return acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--task", type=str, default="hotpotqa")
    parser.add_argument("--policy", type=str, default="subkv", choices=["full", "h2o", "snapkv", "subkv", "graph"])
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=-1)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    
    evaluate_longbench(args.model, args.task, args.policy, args.budget, args.samples, args.offset)
