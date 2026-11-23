"""Original STARK LongBench evaluation, kept for comparability but labelled honestly.

Metric ("answer retention"): one forward pass, the policy picks token indices, and a sample is
correct if any gold answer string appears in the detokenized RETAINED PROMPT. Nothing is
generated and no KV cache is pruned, so this measures whether the answer span survives
eviction, not whether the model can still answer. For the real thing see benchmarks/kv_eval.py.

Changes from the original runner:
- device is resolved (no hardcoded cuda:5); see engine/device.py
- failed samples are counted and reported instead of silently scored as wrong
- --sample-mode random --seed N for the random sampling the paper describes
- --max-context-tokens (default 2000, the original value)
- extra policies (controls and ablations) via eviction/registry.py
- results (with per-sample spans) are written to JSON with --out
"""
import argparse
import gc
import json
import os
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.data import load_samples, truncate_context  # noqa: E402
from engine.model_wrapper import ModelWrapper  # noqa: E402
from eviction.registry import ALL_POLICIES, make_policy, select  # noqa: E402


def setup_policy(policy_name: str, **kwargs):
    """Kept for backwards compatibility with older scripts."""
    return make_policy(policy_name)


def n_spans(idx: torch.Tensor) -> int:
    """Number of contiguous runs in a sorted index set."""
    if len(idx) == 0:
        return 0
    return int((idx[1:] != idx[:-1] + 1).sum().item()) + 1


def evaluate_longbench(model_id: str, dataset_name: str, policy_name: str, budget_ratio: float,
                       num_samples: int = 100, offset: int = 0, wrapper=None, sample_mode: str = "first",
                       seed: int = 0, max_context_tokens: int = 2000, return_details: bool = False):
    dataset = load_samples(dataset_name, num_samples, offset, sample_mode, seed)
    if wrapper is None:
        wrapper = ModelWrapper(model_id)
    policy = make_policy(policy_name)

    correct_count, failed = 0, []
    details = []
    print(f"Evaluating {policy_name} at {budget_ratio} budget on {model_id} ({len(dataset)} samples)...")
    for item in tqdm(dataset):
        context = truncate_context(wrapper.tokenizer, item["context"], max_context_tokens)
        prompt = f"Context:\n{context}\n\nQuestion: {item['input']}\nAnswer:"
        try:
            if policy is None:
                kept_text, seq_len, kept = prompt, None, None
            else:
                result = wrapper.forward(prompt)
                tokens = result["tokens"]
                seq_len = len(tokens)
                attn = wrapper.hooked_attention()
                kept = select(policy, result["importance"].float().cpu(), int(seq_len * budget_ratio), attn)
                kept_text = wrapper.tokenizer.convert_tokens_to_string([tokens[i] for i in kept.tolist()])
            hit = any(a.lower().strip() in kept_text.lower() for a in item["answers"])
            correct_count += hit
            details.append({"idx": item["_idx"], "hit": bool(hit), "seq_len": seq_len,
                            "kept": None if kept is None else len(kept),
                            "spans": None if kept is None else n_spans(kept)})
        except Exception as e:  # noqa: BLE001
            print(f"Failed on sample {item['_idx']}: {type(e).__name__}: {str(e)[:200]}")
            failed.append(item["_idx"])
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    n = len(dataset)
    ok = n - len(failed)
    acc_all = correct_count / n if n else 0.0
    acc_ok = correct_count / ok if ok else 0.0
    print("=" * 40)
    print(f"LongBench ({dataset_name}) - {model_id}")
    print(f"Policy: {policy_name} (Budget {budget_ratio})")
    print(f"Answer retention: {acc_all:.1%} ({correct_count}/{n}); "
          f"failed samples: {len(failed)}; over completed: {acc_ok:.1%}")
    print("=" * 40)
    if return_details:
        return {"policy": policy_name, "task": dataset_name, "budget": budget_ratio, "n": n,
                "correct": correct_count, "failed": failed, "answer_retention": acc_all,
                "answer_retention_completed": acc_ok, "samples": details}
    return acc_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--task", type=str, default="hotpotqa")
    parser.add_argument("--policy", type=str, default="subkv", choices=ALL_POLICIES)
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=-1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--sample-mode", choices=["first", "random"], default="first")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-context-tokens", type=int, default=2000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--out", type=str, default=None, help="write a JSON result here")
    args = parser.parse_args()

    w = ModelWrapper(args.model, device=args.device, load_in_4bit=args.load_in_4bit)
    res = evaluate_longbench(args.model, args.task, args.policy, args.budget, args.samples, args.offset,
                             wrapper=w, sample_mode=args.sample_mode, seed=args.seed,
                             max_context_tokens=args.max_context_tokens, return_details=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
