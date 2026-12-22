"""Model-generic oracle fidelity check (for a SECOND model, e.g. Mistral-7B-Instruct-v0.3). Confirms, in the
model's real dtype (fp16 on V100), that the certified Replay oracle reproduces the HF forward and that the
gated replay == naive recomputation -- i.e. no architecture-specific bug (RoPE theta, GQA group, norm) before
any mediation Rec is read on the new model. This is a G1b-lite: it does NOT replace G1b's full tiered gate,
it is a soundness smoke so the second-model numbers are trustworthy.

Checks on several synthetic prompts (no pool items):
  anchor      : KL(HF forward || ungated replay.tail) on the scored rows -> oracle reproduces the forward;
  replay==naive: |KL(replay.tail gated) - KL(naive full-recompute gated)| under random 50%/87.5% and sinks-only
               masks -> the gate/segment path is self-consistent.
Expected if sound (fp16): anchor small (<= ~1e-2, the fp16 floor; Llama G1b tier-2 ~7e-5), replay-vs-naive
tiny (<= ~1e-4). A wrong group size or RoPE would blow the anchor far past that.
"""
from __future__ import annotations

import argparse
import json
import random

import torch

from stark.oracle.replay import Replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--n_prompts", type=int, default=4)
    ap.add_argument("--anchor_max", type=float, default=1e-2)
    ap.add_argument("--replay_naive_max", type=float, default=1e-4)
    ap.add_argument("--out", default="results/mistral/oracle_check.json")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="eager").cuda().eval()
    import math
    R = Replay(model)
    info = {"model": a.model, "dtype": a.dtype, "layers": R.L, "q_heads": R.H, "kv_heads": R.KV,
            "group": R.H // R.KV, "head_dim": R.D}
    print(json.dumps(info), flush=True)
    words = "grass sky river stone cloud field light paper window garden road music evening market".split()
    rows, worst_anchor, worst_rn, all_finite = [], 0.0, 0.0, True
    for seed in range(a.n_prompts):
        rng = random.Random(seed)
        code = "".join(rng.choice("0123456789") for _ in range(6))
        doc = " ".join(rng.choice(words) for _ in range(700)) + f" The secret number is {code}. " + \
              " ".join(rng.choice(words) for _ in range(250))
        ctx = tok(doc, return_tensors="pt").input_ids.cuda()
        q = tok(" Question: what is the secret number? Answer:", add_special_tokens=False,
                return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            gen = model.generate(torch.cat([ctx, q], 1), max_new_tokens=6, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            tail = torch.cat([q, gen[:, ctx.shape[1] + q.shape[1]:]], 1)
            n_q, S = q.shape[1], ctx.shape[1]
            cache = R.prefill(ctx)
            l0 = R.tail(cache, tail)
            hf = model(torch.cat([ctx, tail], 1)).logits[0, S:].to(torch.float32)
            anchor = float(R.kl(R.scored(hf, n_q), R.scored(l0, n_q)))
            if not math.isfinite(anchor):
                all_finite = False                           # NaN/inf anchor = model forward broke (e.g. fp16 overflow)
            else:
                worst_anchor = max(worst_anchor, abs(anchor))
            f0 = R.full(ctx, tail, None)
            g = torch.Generator(device="cuda").manual_seed(seed)
            masks = {}
            for name, rem in [("rand50", 0.5), ("rand875", 0.875)]:
                keep = torch.rand(R.L, R.KV, S, device="cuda", generator=g) > rem
                keep[:, :, :4] = True
                masks[name] = keep
            so = torch.zeros(R.L, R.KV, S, dtype=torch.bool, device="cuda"); so[:, :, :4] = True
            masks["sinks_only"] = so
            for name, keep in masks.items():
                gate = torch.zeros(R.L, R.KV, S, device="cuda").masked_fill(~keep, float("-inf"))
                dr = float(R.kl(R.scored(l0, n_q), R.scored(R.tail(cache, tail, gate), n_q)))
                dn = float(R.kl(R.scored(f0, n_q), R.scored(R.full(ctx, tail, gate), n_q)))
                worst_rn = max(worst_rn, abs(dr - dn))
                r = {"seed": seed, "S": S, "mask": name, "anchor_kl": anchor,
                     "replay_vs_naive": abs(dr - dn)}
                rows.append(r); print(json.dumps(r), flush=True)
    ok = all_finite and (worst_anchor <= a.anchor_max) and (worst_rn <= a.replay_naive_max)
    summary = {"all_anchors_finite": all_finite, "max_anchor_kl": worst_anchor, "anchor_max_thr": a.anchor_max,
               "max_replay_vs_naive": worst_rn, "replay_naive_max_thr": a.replay_naive_max,
               "ORACLE_SOUND_ON_MODEL": ok}
    print(json.dumps(summary), flush=True)
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"info": info, "rows": rows, "summary": summary}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
