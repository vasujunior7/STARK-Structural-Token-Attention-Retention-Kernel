"""Real KV-cache eviction evaluation.

The original runner (benchmarks/longbench_runner.py) never prunes a cache or generates an
answer. This one does what the paper describes:

1. Prefill the prompt (all but its last token) once, with a hook on the middle layer.
2. For each policy, choose kept indices from that layer's attention (same signals as before),
   index_select every layer's keys/values to those positions, and keep the ORIGINAL position
   ids for everything that follows (RoPE was applied before caching, so kept keys keep theirs).
3. Feed the last prompt token plus the answer through the pruned cache, so every answer token
   sees only retained context:
     - nll: teacher-forced mean NLL of the first gold answer (lower is better), cheap and
       low-variance;
     - f1 / contains: greedy generation, scored with LongBench's qa_f1 and the
       "output contains a gold answer" rule.

The tokens after the context (question, instruction, chat-template tail) are protected for
every policy and count against the budget, and so does the policy's recent window.
"""
import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter
from typing import Dict, List, Optional

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.data import load_samples, truncate_context  # noqa: E402
from eviction.registry import ALL_POLICIES, make_policy  # noqa: E402

# LongBench's official prompts for the two multi-hop tasks (from its dataset2prompt.json).
PROMPTS = {
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
}


# ----------------------------------------------------------------------------- scoring
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(prediction: str, gold: str) -> float:
    p, g = normalize_answer(prediction).split(), normalize_answer(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def best_f1(prediction: str, answers: List[str]) -> float:
    return max(qa_f1(prediction, a) for a in answers)


def contains(prediction: str, answers: List[str]) -> bool:
    p = prediction.lower()
    return any(a.lower().strip() in p for a in answers)


# ----------------------------------------------------------------------------- cache surgery
def _layer_kv(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def prune_cache(cache, kept: torch.Tensor):
    """New DynamicCache holding only positions `kept` (same indices for every layer and head)."""
    from transformers import DynamicCache

    out = DynamicCache()
    for i, (k, v) in enumerate(_layer_kv(cache)):
        idx = kept.to(k.device)
        out.update(k.index_select(2, idx), v.index_select(2, idx), i)
    return out


@torch.no_grad()
def _step(model, ids: torch.Tensor, cache, start_pos: int):
    pos = torch.arange(start_pos, start_pos + ids.shape[1], device=ids.device)[None]
    return model(input_ids=ids, past_key_values=cache, position_ids=pos, use_cache=True).logits


@torch.no_grad()
def answer_nll(model, cache, last_tok: torch.Tensor, answer_ids: torch.Tensor, start_pos: int) -> float:
    ids = torch.cat([last_tok, answer_ids]).to(model.device)[None]
    logits = _step(model, ids, cache, start_pos)[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, answer_ids.to(logits.device)).item()


@torch.no_grad()
def greedy(model, cache, last_tok: torch.Tensor, start_pos: int, max_new: int, stop_ids) -> List[int]:
    ids, pos, out = last_tok.to(model.device)[None], start_pos, []
    for _ in range(max_new):
        logits = _step(model, ids, cache, pos)
        pos += ids.shape[1]
        nxt = int(logits[0, -1].argmax())
        if nxt in stop_ids:
            break
        out.append(nxt)
        ids = torch.tensor([[nxt]], device=model.device)
    return out


# ----------------------------------------------------------------------------- prompt
def build_prompt_ids(tokenizer, task: str, context: str, question: str, chat: bool = True):
    """Returns (ids, n_prefix): ids of the full prompt and the number of tokens up to the end of
    the context. Everything after n_prefix (question, instruction, template tail) is protected."""
    template = PROMPTS.get(task, PROMPTS["hotpotqa"])
    marker = "\u0000CTX_END\u0000"
    user = template.format(context=context + marker, input=question)
    if chat and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True)
        if text.rstrip().endswith("<think>"):
            # Thinking models (e.g. Qwen3-*-Thinking) keep reasoning after an empty <think></think>;
            # a one-line stub makes them answer directly (checked by hand on a toy question).
            text = text.rstrip() + "\nI will give only the short answer.\n</think>\n\n"
    else:
        text = user
    head, tail = text.split(marker)
    head_ids = tokenizer(head, add_special_tokens=False)["input_ids"]
    tail_ids = tokenizer(tail, add_special_tokens=False)["input_ids"]
    return torch.tensor(head_ids + tail_ids), len(head_ids)


# ----------------------------------------------------------------------------- core
def evaluate_sample(wrapper, prompt_ids: torch.Tensor, n_prefix: int, answers: List[str],
                    policies: Dict[str, object], budget_ratio: float, max_new: int = 32,
                    do_generate: bool = True, stop_ids=()) -> Dict[str, dict]:
    tok = wrapper.tokenizer
    model = wrapper.model
    body, last_tok = prompt_ids[:-1], prompt_ids[-1:]
    n = body.shape[0]
    pre = wrapper.prefill(body)
    full_cache, importance, attn = pre["past_key_values"], pre["importance"], pre["attn_matrix"]
    protected = torch.arange(n_prefix, n)
    budget = int(budget_ratio * n)
    answer_ids = torch.tensor(tok(answers[0].strip(), add_special_tokens=False)["input_ids"])
    res = {}
    for name, policy in policies.items():
        t0 = time.time()
        if policy is None:
            kept = torch.arange(n)
        else:
            kept = policy.select_tokens_to_keep(importance, budget, protected_indices=protected, attn_matrix=attn)
            kept = torch.as_tensor(kept, dtype=torch.long).cpu().sort().values
        sel_ms = (time.time() - t0) * 1000
        cache = prune_cache(full_cache, kept)
        kept_len = cache.get_seq_length()
        nll = answer_nll(model, cache, last_tok, answer_ids, n)
        row = {"kept": int(kept.numel()), "budget": budget, "n": n, "sel_ms": round(sel_ms, 1),
               "nll": nll, "sink_kept": bool((kept == 0).any())}
        if do_generate:
            cache.crop(kept_len)
            gen = greedy(model, cache, last_tok, n, max_new, stop_ids)
            text = tok.decode(gen, skip_special_tokens=True).strip()
            row.update({"pred": text, "f1": best_f1(text, answers), "contains": contains(text, answers)})
        del cache
        res[name] = row
    del full_cache, pre
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main():
    from engine.model_wrapper import ModelWrapper

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Thinking-2507")
    ap.add_argument("--task", default="hotpotqa")
    ap.add_argument("--policies", default="full,h2o,snapkv,snapkv_pool,chunk_global,chunk_obs,graph,subkv,subkv_nonatomic,subkv_mean,random")
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--sample-mode", choices=["first", "random"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-context-tokens", type=int, default=2000)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--all-samples", action="store_true",
                    help="also evaluate samples whose gold answer was cut off by truncation (default: skip them)")
    ap.add_argument("--no-generate", action="store_true", help="only compute the teacher-forced NLL")
    ap.add_argument("--device", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--out", required=True, help="JSONL file; one line per sample, appended (resumable)")
    args = ap.parse_args()

    names = [p.strip() for p in args.policies.split(",") if p.strip()]
    for p in names:
        assert p in ALL_POLICIES, p
    policies = {p: make_policy(p) for p in names}

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(l)["idx"] for l in f if l.strip()}
    wrapper = ModelWrapper(args.model, device=args.device, dtype=torch.bfloat16 if args.load_in_4bit else None,
                           load_in_4bit=args.load_in_4bit)
    tok = wrapper.tokenizer
    stop_ids = set(filter(None, [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                                 tok.convert_tokens_to_ids("<|endoftext|>")]))
    # Random order over the whole task; take the first `samples` eligible rows. A row is eligible if a
    # gold answer string survives context truncation (otherwise no policy can matter).
    rows = load_samples(args.task, -1, 0, args.sample_mode, args.seed)
    print(f"{len(done)} already done; policies: {names}")
    taken, skipped = 0, 0
    for item in rows:
        if taken >= args.samples:
            break
        ctx = truncate_context(tok, item["context"], args.max_context_tokens)
        if not args.all_samples and not contains(ctx, item["answers"]):
            skipped += 1
            continue
        taken += 1
        if item["_idx"] in done:
            continue
        ids, n_prefix = build_prompt_ids(tok, args.task, ctx, item["input"])
        t0 = time.time()
        try:
            res = evaluate_sample(wrapper, ids, n_prefix, item["answers"], policies, args.budget,
                                  args.max_new_tokens, not args.no_generate, stop_ids)
            rec = {"idx": item["_idx"], "answers": item["answers"], "prompt_len": int(ids.numel()),
                   "secs": round(time.time() - t0, 1), "results": res}
        except Exception as e:  # noqa: BLE001, recorded so failures are never silent
            rec = {"idx": item["_idx"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(item["_idx"], rec.get("secs"), rec.get("error", ""),
              {k: round(v["nll"], 2) for k, v in rec.get("results", {}).items()}, flush=True)
    print(f"Done: {taken} eligible samples; skipped {skipped} whose answer was cut by truncation.")


if __name__ == "__main__":
    main()
