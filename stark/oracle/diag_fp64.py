"""fp64 logic test of the B3 oracle (the G1b tier-1 setup): a small open Llama-architecture model with GQA,
everything in float64, so fp16/fp32 rounding cannot explain any mismatch.

Checks on several synthetic prompts (no pool items):
  anchor: KL(HF forward || ungated replay) on the scored rows;
  replay vs naive full recomputation under random 50%, random 87.5% and sinks-only masks: |dD|.
Expected if the logic is right: both ~1e-10 or below. A logic error (positions, head mapping, segments)
would show as differences far above that.
"""
from __future__ import annotations

import json
import random

import torch

from stark.oracle.replay import Replay

M = "HuggingFaceTB/SmolLM2-360M-Instruct"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float64, attn_implementation="eager").cuda().eval()
    cfg = model.config
    # transformers' LlamaRMSNorm and LlamaRotaryEmbedding compute internally in float32 even for fp64 models,
    # which caps this test at ~1e-7. Patch both to compute in float64 (test only).
    import types
    for mod in model.modules():
        if type(mod).__name__.endswith("RMSNorm"):
            def rms64(self, x):
                return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
            mod.forward = types.MethodType(rms64, mod)
    rot = model.model.rotary_emb
    def rope64(self, x, position_ids):
        inv = self.inv_freq.to(torch.float64)
        freqs = position_ids[:, :, None].to(torch.float64) * inv[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        sc = getattr(self, "attention_scaling", 1.0)
        return (emb.cos() * sc).to(x.dtype), (emb.sin() * sc).to(x.dtype)
    rot.forward = types.MethodType(rope64, rot)
    R = Replay(model)
    info = {"model": M, "layers": R.L, "q_heads": R.H, "kv_heads": R.KV, "dtype": str(R.dtype), "acc": str(R.acc)}
    print(json.dumps(info), flush=True)
    rows, worst_anchor, worst, worst_m = [], 0.0, 0.0, 0.0
    words = "grass sky river stone cloud field light paper window garden road music evening market".split()
    for seed in range(4):
        rng = random.Random(seed)
        code = "".join(rng.choice("0123456789") for _ in range(6))
        doc = " ".join(rng.choice(words) for _ in range(900)) + f" The secret number is {code}. " + \
              " ".join(rng.choice(words) for _ in range(300))
        ctx = tok(doc, return_tensors="pt").input_ids.cuda()
        q = tok(" Question: what is the secret number? Answer:", add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            gen = model.generate(torch.cat([ctx, q], 1), max_new_tokens=6, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            tail = torch.cat([q, gen[:, ctx.shape[1] + q.shape[1]:]], 1)
            n_q, S = q.shape[1], ctx.shape[1]
            cache = R.prefill(ctx)
            cache_m = R.prefill_manual(ctx)   # same fp64 path as full(); HF eager softmax runs in fp32
            l0 = R.tail(cache, tail)
            l0m = R.tail(cache_m, tail)
            hf = model(torch.cat([ctx, tail], 1)).logits[0, S:].to(torch.float64)
            anchor = float(R.kl(R.scored(hf, n_q), R.scored(l0, n_q)))
            worst_anchor = max(worst_anchor, abs(anchor))
            f0 = R.full(ctx, tail, None)
            g = torch.Generator(device="cuda").manual_seed(seed)
            masks = {}
            for name, rem in [("rand50", 0.5), ("rand875", 0.875)]:
                keep = torch.rand(R.L, R.KV, S, device="cuda", generator=g) > rem; keep[:, :, :4] = True; masks[name] = keep
            so = torch.zeros(R.L, R.KV, S, dtype=torch.bool, device="cuda"); so[:, :, :4] = True; masks["sinks_only"] = so
            for name, keep in masks.items():
                gate = torch.zeros(R.L, R.KV, S, device="cuda", dtype=torch.float64).masked_fill(~keep, float("-inf"))
                dr = float(R.kl(R.scored(l0, n_q), R.scored(R.tail(cache, tail, gate), n_q)))
                dn = float(R.kl(R.scored(f0, n_q), R.scored(R.full(ctx, tail, gate), n_q)))
                dm = float(R.kl(R.scored(l0m, n_q), R.scored(R.tail(cache_m, tail, gate), n_q)))
                worst = max(worst, abs(dr - dn)); worst_m = max(worst_m, abs(dm - dn))
                r = {"seed": seed, "S": S, "mask": name, "D_naive": dn, "absdiff_hf_prefill": abs(dr - dn), "absdiff_manual_prefill": abs(dm - dn), "anchor_kl": anchor}
                rows.append(r); print(json.dumps(r), flush=True)
    summary = {"max_anchor_kl": worst_anchor, "max_absdiff_hf_prefill": worst, "max_absdiff_manual_prefill": worst_m,
               "logic_ok (manual-prefill replay vs naive <= 1e-9)": worst_m <= 1e-9}
    print(json.dumps(summary), flush=True)
    json.dump({"info": info, "rows": rows, "summary": summary}, open("results/g1/diag_fp64.json", "w"), indent=1)


if __name__ == "__main__":
    main()
