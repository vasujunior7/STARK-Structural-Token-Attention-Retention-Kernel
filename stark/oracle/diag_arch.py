"""Localize WHERE the Replay oracle diverges from a model's HF forward (for a new architecture, e.g. Qwen2.5).
Runs HF with output_hidden_states and replicates Replay's per-layer computation on the SAME short prompt (no
cache), reporting per-layer max|replay_h - hf_h|. The first layer that spikes localizes the structural bug.
Also prints per-layer intermediate checks (post-attn vs post-mlp) so attn vs mlp can be told apart.

Usage: python -m stark.oracle.diag_arch --model Qwen/Qwen2.5-7B-Instruct --dtype float32
"""
from __future__ import annotations

import argparse
import json

import torch

from stark.oracle.replay import Replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="eager").cuda().eval()
    R = Replay(model)
    ids = tok("The capital of France is Paris. Question: what is the capital of France? Answer:",
              return_tensors="pt").input_ids.cuda()
    N = ids.shape[1]
    with torch.no_grad():
        hf = model(ids, output_hidden_states=True)
        hs = [h.to(torch.float64) for h in hf.hidden_states]   # [L+1] each [1,N,H]
        # ---- replicate Replay's forward (no cache; the whole seq is the "tail" with kc=None) ----
        pos = torch.arange(N, device=ids.device)[None]
        h = R.m.embed_tokens(ids)
        cos, sin = R.m.rotary_emb(h, position_ids=pos)
        causal = torch.triu(torch.full((N, N), float("-inf"), device=ids.device), diagonal=1)
        rows = []
        emb_err = float((h.to(torch.float64) - hs[0]).abs().max())
        for li, layer in enumerate(R.layers):
            x = layer.input_layernorm(h)
            o, _ = R._attn(layer, x, cos, sin, None, None, None, causal, N)
            h_attn = h + o
            h = h_attn + layer.mlp(layer.post_attention_layernorm(h_attn))
            err = float((h.to(torch.float64) - hs[li + 1]).abs().max())
            scale = float(hs[li + 1].abs().max())
            rows.append({"layer": li, "max_abs_err": err, "rel": err / max(scale, 1e-9), "hf_scale": round(scale, 2)})
            if err / max(scale, 1e-9) > 0.05 and li <= 3:
                print(json.dumps({"FIRST_DIVERGENCE_layer": li, **rows[-1]}), flush=True)
        worst = max(rows, key=lambda r: r["rel"])
        print(json.dumps({"model": a.model, "dtype": a.dtype, "N": N, "emb_err": emb_err, "worst": worst,
                          "all_layers_rel<=0.02": all(r["rel"] <= 0.02 for r in rows)}, indent=1))
        print("PER_LAYER_REL:", json.dumps([round(r["rel"], 4) for r in rows]), flush=True)


if __name__ == "__main__":
    main()
