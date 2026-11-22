"""Diagnostic for the G1 replay-vs-naive mismatch (does NOT change the gate).

For the G1 items with the largest |dD|, compare three damage values under the same masks:
  D_hf     = replay from HF's fp16 SDPA prefill (what G1 measured),
  D_manual = replay from a context cache built with the manual fp32-attention path,
  D_naive  = naive full recomputation (manual fp32 attention everywhere).
If |D_manual - D_naive| ~ 1e-6 while |D_hf - D_naive| ~ 1e-3, the mismatch comes from fp16 K/V rounding
in the prefill, not from the replay logic (segments, positions, head mapping).
"""
from __future__ import annotations

import glob
import json
import os

import torch

from stark.oracle.g1 import ASSIST, USER, pick_items
from stark.oracle.replay import Replay


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    M = "meta-llama/Llama-3.1-8B-Instruct"
    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    R = Replay(model)
    recs = {int(os.path.basename(f).split("_")[2].split(".")[0]): json.load(open(f))
            for f in glob.glob("results/g1/item_4096_*.json")}
    worst = sorted(recs, key=lambda i: -max(d["abs_diff"] for d in recs[i]["replay_vs_naive"].values()))[:6]
    items = pick_items("/workspace/cshsi/pools", 4096, 39)
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    out = []
    for idx in worst:
        row = items.loc[idx]
        ctx = tok(USER + row.context, return_tensors="pt").input_ids.cuda()
        q = tok(row.question + ASSIST + row.answer_prefix, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            gen = model.generate(torch.cat([ctx, q], 1), max_new_tokens=int(row.max_new_tokens), do_sample=False, pad_token_id=eot)
            ans = gen[:, ctx.shape[1] + q.shape[1]:]
            e = (ans[0] == eot).nonzero(); ans = ans[:, : int(e[0]) + 1] if len(e) else ans
            tail = torch.cat([q, ans], 1); n_q = q.shape[1]; S = ctx.shape[1]
            c_hf, c_man = R.prefill(ctx), R.prefill_manual(ctx)
            l_hf0, l_man0, l_nv0 = R.tail(c_hf, tail), R.tail(c_man, tail), R.full(ctx, tail, None)
            g = torch.Generator(device="cuda").manual_seed(int(idx))
            masks = {}
            for name, rem in [("rand50", 0.5), ("rand875", 0.875)]:
                keep = torch.rand(R.L, R.KV, S, device="cuda", generator=g) > rem; keep[:, :, :4] = True; masks[name] = keep
            so = torch.zeros(R.L, R.KV, S, dtype=torch.bool, device="cuda"); so[:, :, :4] = True; masks["sinks_only"] = so
            for name, keep in masks.items():
                gate = torch.zeros(R.L, R.KV, S, device="cuda").masked_fill(~keep, float("-inf"))
                d_hf = float(R.kl(R.scored(l_hf0, n_q), R.scored(R.tail(c_hf, tail, gate), n_q)))
                d_man = float(R.kl(R.scored(l_man0, n_q), R.scored(R.tail(c_man, tail, gate), n_q)))
                d_nv = float(R.kl(R.scored(l_nv0, n_q), R.scored(R.full(ctx, tail, gate), n_q)))
                r = {"item": idx, "task": row.task, "mask": name, "D_naive": d_nv,
                     "absdiff_hf_prefill": abs(d_hf - d_nv), "absdiff_manual_prefill": abs(d_man - d_nv)}
                out.append(r); print(json.dumps(r), flush=True)
    summary = {"max_absdiff_hf_prefill": max(r["absdiff_hf_prefill"] for r in out),
               "max_absdiff_manual_prefill": max(r["absdiff_manual_prefill"] for r in out)}
    print(json.dumps(summary))
    json.dump({"rows": out, "summary": summary}, open("results/g1/diag_replay.json", "w"), indent=1)


if __name__ == "__main__":
    main()
