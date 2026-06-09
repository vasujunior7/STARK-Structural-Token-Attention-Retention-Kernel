"""
STARK Benchmark: Compare eviction policies on multi-hop QA.
Produces a comparison table: Full KV | H2O | Random | GraphEviction
Uses Qwen/Qwen2.5-7B-Instruct for testing.
"""

import torch
import json
from tqdm import tqdm
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.random_evict import RandomEviction
from eviction.graph_evict import GraphEviction
from subkv.evict import SubKVEviction
from eviction.snapkv import SnapKVEviction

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
    Returns: dict with 'correct' bool and 'kept_tokens' list
    """
    full_text = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    
    result = wrapper.forward(full_text)
    importance = result['importance']
    tokens = result['tokens']
    seq_len = len(tokens)
    budget = int(seq_len * budget_ratio)
    
    # get attn matrix for graph-based policies and invoke select_tokens_to_keep accordingly
    if isinstance(policy, (GraphEviction, SubKVEviction, SnapKVEviction)):
        layer_idx = list(wrapper.attn_store.layer_data.keys())[0]
        attn_matrix = wrapper.attn_store.layer_data[layer_idx].weights[0].mean(0)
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


# ── Built-in multi-hop QA examples ───────────────────────────
# These simulate HotpotQA-style multi-hop reasoning questions
# so we can evaluate without downloading the full dataset.
MULTI_HOP_EXAMPLES = [
    {
        "context": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was designed by Gustave Eiffel's engineering company. Gustave Eiffel was born in Dijon, France in 1832.",
        "question": "In which country was the designer of the Eiffel Tower born?",
        "answer": "France"
    },
    {
        "context": "The Great Wall of China was built over many centuries. The Ming Dynasty significantly extended the wall. The Ming Dynasty ruled China from 1368 to 1644.",
        "question": "When did the dynasty that extended the Great Wall begin ruling?",
        "answer": "1368"
    },
    {
        "context": "Albert Einstein developed the theory of relativity. He was awarded the Nobel Prize in Physics in 1921. Einstein was born in Ulm, Germany.",
        "question": "Where was the Nobel Prize winning physicist who developed relativity born?",
        "answer": "Ulm"
    },
    {
        "context": "The Mona Lisa was painted by Leonardo da Vinci. It is displayed in the Louvre Museum. The Louvre is located in Paris, France.",
        "question": "In which city is the museum that houses the Mona Lisa?",
        "answer": "Paris"
    },
    {
        "context": "Shakespeare wrote Hamlet around 1600. Hamlet is set in Denmark. Shakespeare was born in Stratford-upon-Avon in England.",
        "question": "In which country is the play Hamlet set?",
        "answer": "Denmark"
    },
    {
        "context": "Marie Curie discovered radium in 1898. She was the first woman to win a Nobel Prize. Marie Curie was born in Warsaw, Poland.",
        "question": "In which city was the discoverer of radium born?",
        "answer": "Warsaw"
    },
    {
        "context": "The Amazon River flows through South America. It is the largest river by discharge volume. The Amazon rainforest surrounds much of the river.",
        "question": "What surrounds the largest river by discharge volume?",
        "answer": "Amazon rainforest"
    },
    {
        "context": "Isaac Newton published Principia Mathematica in 1687. Newton formulated the laws of motion. He was born in Woolsthorpe, England.",
        "question": "When did the scientist who formulated the laws of motion publish Principia?",
        "answer": "1687"
    },
    {
        "context": "The Taj Mahal was commissioned by Mughal Emperor Shah Jahan. It was built in memory of his wife Mumtaz Mahal. The Taj Mahal is located in Agra, India.",
        "question": "Who commissioned the famous monument in Agra?",
        "answer": "Shah Jahan"
    },
    {
        "context": "Charles Darwin proposed the theory of evolution by natural selection. He published On the Origin of Species in 1859. Darwin traveled on HMS Beagle.",
        "question": "What ship did the author of On the Origin of Species travel on?",
        "answer": "HMS Beagle"
    },
    {
        "context": "Thomas Edison invented the phonograph in 1877. He also developed the practical electric light bulb. Edison's laboratory was in Menlo Park, New Jersey.",
        "question": "Where was the laboratory of the inventor of the phonograph?",
        "answer": "Menlo Park"
    },
    {
        "context": "Vincent van Gogh painted The Starry Night in 1889. Van Gogh was a Dutch painter. He lived in Arles, France for a period.",
        "question": "What nationality was the painter of The Starry Night?",
        "answer": "Dutch"
    },
    {
        "context": "The Wright brothers achieved the first powered flight in 1903. The flight took place at Kitty Hawk, North Carolina. Orville Wright piloted the first flight.",
        "question": "Who piloted the first powered flight at Kitty Hawk?",
        "answer": "Orville Wright"
    },
    {
        "context": "Alexander Graham Bell patented the telephone in 1876. Bell was born in Edinburgh, Scotland. He later became a naturalized American citizen.",
        "question": "Where was the inventor of the telephone born?",
        "answer": "Edinburgh"
    },
    {
        "context": "Nikola Tesla developed the alternating current electrical system. Tesla was born in Smiljan, Croatia. He later moved to the United States in 1884.",
        "question": "In which year did the developer of AC electricity move to the US?",
        "answer": "1884"
    },
]


def main():
    print("="*60)
    print("STARK BENCHMARK — Multi-Hop QA Evaluation")
    print("="*60)
    
    num_examples = len(MULTI_HOP_EXAMPLES)
    print(f"\nUsing {num_examples} built-in multi-hop QA examples")
    
    print("Loading model (Qwen/Qwen2.5-0.5B-Instruct on CUDA:4)...")
    wrapper = ModelWrapper("Qwen/Qwen2.5-0.5B-Instruct", device="cuda:4")
    
    # Use smaller chunk_size for gpt2 since sequences are shorter
    policies = {
        "Full KV (no eviction)": None,
        "Random (50% budget)":   RandomEviction(seed=42),
        "H2O (50% budget)":      H2OEviction(recent_window=16),
        "SnapKV (50% budget)":   SnapKVEviction(obs_window_size=16, recent_window=16),
        "GraphEviction (50%)":   GraphEviction(alpha=0.4, beta=0.6, chunk_size=16, edge_threshold=0.02),
        "SubKVEviction (50%)":   SubKVEviction(chunk_size=16, edge_threshold=0.02, resolution=1.0),
    }
    
    results = {name: [] for name in policies}
    
    for i, example in enumerate(MULTI_HOP_EXAMPLES):
        question = example['question']
        context  = example['context']
        answer   = example['answer']
        
        print(f"\n[{i+1}/{num_examples}] Q: {question}")
        
        for policy_name, policy in policies.items():
            if policy is None:
                # Full KV: just check if answer in full context
                correct = answer.lower() in context.lower()
                results[policy_name].append(correct)
            else:
                try:
                    r = run_policy_on_example(
                        wrapper, question, context, answer, policy
                    )
                    results[policy_name].append(r['correct'])
                except Exception as e:
                    print(f"  ERROR with {policy_name}: {e}")
                    results[policy_name].append(False)
    
    # ── Print results table ───────────────────────────────────
    print("\n" + "="*60)
    print(f"STARK BENCHMARK RESULTS ({num_examples} multi-hop examples, 50% KV budget)")
    print("="*60)
    print(f"{'Policy':<30} {'Accuracy':>10} {'vs Full KV':>12}")
    print("-"*60)
    
    full_kv_acc = sum(results["Full KV (no eviction)"]) / num_examples
    
    for name, correct_list in results.items():
        acc = sum(correct_list) / len(correct_list)
        delta = acc - full_kv_acc
        delta_str = f"{delta:+.1%}" if name != "Full KV (no eviction)" else "  baseline"
        print(f"{name:<30} {acc:>10.1%} {delta_str:>12}")
    
    print("="*60)


if __name__ == "__main__":
    main()
