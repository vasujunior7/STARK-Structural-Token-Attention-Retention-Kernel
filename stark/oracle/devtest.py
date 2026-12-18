"""Development test of the B3 oracle on a synthetic needle prompt (NOT a gate run; no pool-G/P items).

python -m stark.oracle.devtest --model meta-llama/Llama-3.1-8B-Instruct --ctx-tokens 2048 --knockouts 200
Checks: (1) anchor: ungated tail replay vs HF forward on the tail rows (KL);
(2) G1-style: replay vs naive full recomputation under a random 50% eviction mask, |D_replay - D_naive|;
(3) first-order map vs exact single-entry knockouts (Spearman), the attention x ||W_O v|| baseline, and
the planted sign-flipped map (must correlate negatively). Prints timings.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch
from scipy.stats import spearmanr

from stark.oracle.replay import Replay


def build_prompt(tok, n_ctx: int, seed: int = 0):
    rng = random.Random(seed)
    words = ("grass sky river stone cloud field light paper window garden road music evening "
             "market winter bridge lantern harbor forest valley").split()
    code = "".join(rng.choice("0123456789") for _ in range(7))
    filler = []
    while len(tok(" ".join(filler)).input_ids) < n_ctx - 60:
        filler += [rng.choice(words) for _ in range(200)]
    k = len(filler) // 2
    doc = " ".join(filler[:k]) + f" The special magic number is {code}. " + " ".join(filler[k:])
    ctx_text = "<|start_header_id|>user<|end_header_id|>\n\n" + doc
    tail_q = ("\n\nWhat is the special magic number mentioned in the text? Answer with the number only."
              "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    ctx = tok(ctx_text, return_tensors="pt").input_ids                         # adds BOS
    q = tok(tail_q, add_special_tokens=False, return_tensors="pt").input_ids
    return ctx, q, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--ctx-tokens", type=int, default=2048)
    ap.add_argument("--knockouts", type=int, default=200)
    ap.add_argument("--out", default="results/oracle_devtest.json")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    R = Replay(model)
    ctx, q, code = build_prompt(tok, a.ctx_tokens)
    ctx, q = ctx.cuda(), q.cuda()
    rep = {"S": ctx.shape[1], "n_q": q.shape[1], "needle": code}

    # greedy answer with the full cache (teacher-forced afterwards)
    with torch.no_grad():
        gen = model.generate(torch.cat([ctx, q], 1), max_new_tokens=12, do_sample=False)
    ans = gen[:, ctx.shape[1] + q.shape[1]:]
    eos = (ans[0] == tok.convert_tokens_to_ids("<|eot_id|>")).nonzero()
    if len(eos):
        ans = ans[:, : int(eos[0]) + 1]
    tail = torch.cat([q, ans], 1)
    n_q = q.shape[1]
    rep["answer"] = tok.decode(ans[0])

    t0 = time.time(); cache = R.prefill(ctx); rep["t_prefill"] = round(time.time() - t0, 2)

    # (1) anchor
    with torch.no_grad():
        t0 = time.time(); lt = R.tail(cache, tail); rep["t_tail_replay"] = round(time.time() - t0, 3)
        hf = model(torch.cat([ctx, tail], 1)).logits[0, ctx.shape[1]:].float()
        rep["anchor_kl_replay_vs_hf"] = float(R.kl(R.scored(hf, n_q), R.scored(lt, n_q)))
        rep["anchor_argmax_agree"] = float((R.scored(hf, n_q).argmax(-1) == R.scored(lt, n_q).argmax(-1)).float().mean())

    # (2) replay vs naive full recomputation under a random 50% eviction mask
    torch.manual_seed(0)
    keep = torch.rand(R.L, R.KV, cache.length, device="cuda") > 0.5
    keep[:, :, :4] = True
    gate = torch.zeros_like(keep, dtype=torch.float32).masked_fill(~keep, float("-inf"))
    with torch.no_grad():
        lm_r = R.tail(cache, tail, gate)
        t0 = time.time(); lf0 = R.full(ctx, tail, None); lm_f = R.full(ctx, tail, gate); rep["t_full_x2"] = round(time.time() - t0, 2)
        d_r = float(R.kl(R.scored(lt, n_q), R.scored(lm_r, n_q)))
        d_f = float(R.kl(R.scored(lf0, n_q), R.scored(lm_f, n_q)))
    rep.update(D_replay=d_r, D_naive=d_f, abs_diff=abs(d_r - d_f), g1_threshold=1e-3, g1_pass=abs(d_r - d_f) <= 1e-3)

    # (3) first-order map vs exact single-entry knockouts
    t0 = time.time(); g = R.first_order(cache, tail, n_q); rep["t_first_order"] = round(time.time() - t0, 2)
    base = R.attn_value_baseline(cache, tail, n_q)
    pred = -g
    flat = pred.flatten()
    top = torch.topk(flat.abs(), a.knockouts // 2).indices
    rnd = torch.randint(0, flat.numel(), (a.knockouts - len(top),), device="cuda")
    idx = torch.unique(torch.cat([top, rnd]))
    with torch.no_grad():
        nll0 = float(R.nll(R.scored(lt, n_q), tail[0, n_q:]))
        exact = []
        t0 = time.time()
        for i in idx.tolist():
            l, rem = divmod(i, R.KV * cache.length); kv, s = divmod(rem, cache.length)
            gt = torch.zeros(R.L, R.KV, cache.length, device="cuda"); gt[l, kv, s] = float("-inf")
            exact.append(float(R.nll(R.scored(R.tail(cache, tail, gt), n_q), tail[0, n_q:])) - nll0)
        rep["t_per_knockout"] = round((time.time() - t0) / len(idx), 4)
    pf, bf = flat[idx].cpu().numpy(), base.flatten()[idx].cpu().numpy()
    rep["n_knockouts"] = len(idx)
    rep["spearman_first_order_vs_exact"] = float(spearmanr(pf, exact).correlation)
    rep["spearman_baseline_vs_exact"] = float(spearmanr(bf, exact).correlation)
    rep["spearman_signflip_vs_exact (planted fault, must be low/negative)"] = float(spearmanr(-pf, exact).correlation)
    rep["max_exact_dNLL"] = max(exact)
    print(json.dumps(rep, indent=1))
    import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
