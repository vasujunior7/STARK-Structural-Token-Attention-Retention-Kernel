import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import argparse
from datasets import load_dataset
from tqdm import tqdm
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.random_evict import RandomEviction
from eviction.graph_evict import GraphEviction

def run_policy_on_example(
    wrapper: ModelWrapper,
    question: str,
    context: str,
    answer: str,
    policy,
    budget_ratio: float = 0.5,
) -> dict:
    """
    Run one eviction policy on one QA example.
    """
    full_text = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    
    result = wrapper.forward(full_text)
    importance = result['importance']
    tokens = result['tokens']
    seq_len = len(tokens)
    budget = int(seq_len * budget_ratio)
    
    # get attn matrix for graph-based policies and invoke select_tokens_to_keep accordingly
    if hasattr(policy, 'alpha'):  # GraphEviction
        # only one layer is hooked; its key is the layer index, not len(layer_data)//2
        attn_matrix = wrapper.hooked_attention()
        kept_indices = policy.select_tokens_to_keep(
            importance, budget, attn_matrix=attn_matrix
        )
    else:
        kept_indices = policy.select_tokens_to_keep(
            importance, budget
        )
    
    # reconstruct text from kept tokens
    kept_tokens = [tokens[i] for i in kept_indices.tolist()]
    kept_text = wrapper.tokenizer.convert_tokens_to_string(kept_tokens)
    
    # check if answer appears in context surviving eviction
    answer_lower = answer.lower().strip()
    kept_lower = kept_text.lower()
    correct = answer_lower in kept_lower
    
    return {
        "correct": correct,
        "kept_ratio": len(kept_indices) / seq_len,
        "seq_len": seq_len,
    }

def main():
    parser = argparse.ArgumentParser(description="STARK HotpotQA Benchmark Runner")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="HF model name to use")
    parser.add_argument("--num_examples", type=int, default=-1, help="Number of validation examples. -1 for all.")
    parser.add_argument("--device", type=str, default=None, help="Device (default: $STARK_DEVICE or cuda:0)")
    parser.add_argument("--budget", type=float, default=0.5, help="KV Cache budget ratio")
    args = parser.parse_args()

    print(f"Loading HotpotQA validation...")
    if args.num_examples > 0:
        dataset = load_dataset("hotpot_qa", "distractor", split=f"validation[:{args.num_examples}]")
    else:
        dataset = load_dataset("hotpot_qa", "distractor", split="validation")
    
    print(f"Loading model '{args.model}' on {args.device}...")
    wrapper = ModelWrapper(args.model, device=args.device)
    
    # Note: Use small recent_window and chunk_size for shorter models like gpt2
    recent_window = 16 if "gpt2" in args.model else 32
    chunk_size = 16 if "gpt2" in args.model else 32
    
    policies = {
        "Full KV (no eviction)": None,
        "Random (50% budget)":   RandomEviction(seed=42),
        "H2O (50% budget)":      H2OEviction(recent_window=recent_window),
        "GraphEviction (50%)":   GraphEviction(alpha=0.4, beta=0.6, chunk_size=chunk_size, recent_window=recent_window),
    }
    
    results = {name: [] for name in policies}
    
    for i, example in enumerate(tqdm(dataset, desc="Evaluating")):
        question = example['question']
        
        # Build context by joining titles and sentences
        context_parts = []
        for title, sentences in zip(example['context']['title'], example['context']['sentences']):
            context_parts.append(f"{title}: " + "".join(sentences))
        context = "\n".join(context_parts)
        
        answer = example['answer']
        
        for policy_name, policy in policies.items():
            if policy is None:
                # Full KV check
                results[policy_name].append(answer.lower() in context.lower())
            else:
                try:
                    r = run_policy_on_example(
                        wrapper, question, context, answer, policy, budget_ratio=args.budget
                    )
                    results[policy_name].append(r['correct'])
                except Exception as e:
                    print(f"  Error on example {i+1} with {policy_name}: {e}")
                    results[policy_name].append(False)
                    
    # Print results table
    actual_examples = len(dataset)
    print("\n" + "="*60)
    print(f"STARK HOTPOTQA RESULTS ({actual_examples} examples, {int(args.budget*100)}% KV budget)")
    print("="*60)
    print(f"{'Policy':<30} {'Accuracy':>10} {'vs Full KV':>12}")
    print("-"*60)
    
    full_kv_acc = sum(results["Full KV (no eviction)"]) / actual_examples if actual_examples > 0 else 0
    
    for name, correct_list in results.items():
        acc = sum(correct_list) / len(correct_list) if correct_list else 0.0
        delta = acc - full_kv_acc
        delta_str = f"{delta:+.1%}" if name != "Full KV (no eviction)" else "  baseline"
        print(f"{name:<30} {acc:>10.1%} {delta_str:>12}")
    print("="*60)

if __name__ == "__main__":
    main()
