"""Planted-fault test for G1b (stark/oracle/faults.py): every fault must be able to fail.

python -m stark.oracle.test_faults [--seeds 2] [--out results/g1b/test_faults.json]

Setup (G1b tier-1 style, as stark/oracle/diag_fp64.py): HuggingFaceTB/SmolLM2-360M-Instruct in float64 with
RMSNorm and RoPE patched to true fp64; context K/V from Replay.prefill_manual (the same fp64 path as
Replay.full), so the correct replay matches naive recomputation to ~1e-14. Synthetic ~1.2k-token needle
prompts (no pool items); A = full-cache greedy answer.

Checks (asserted):
  C0  FaultyReplay(fault=None).tail == Replay.tail bit for bit, on every mask;
  C1  floor: max per-row KL(correct replay || naive Replay.full) on the scored rows, every mask;
  C2  all-keep control: every fault F1-F6 equals the correct replay (<= 1e-12), i.e. each deviation lives
      only in the mask handling;
  C3  each fault on its designated mask: max per-row KL(correct || faulty) on the scored rows >= 1e-8
      (>= 1e4 x the 1e-12 control bound; tier-1 threshold is 1e-10) and D_fault != D_naive likewise;
  C4  F7 changes the scored quantity (question-hidden: clean scored logits; question-visible: D under a mask);
  C5  F8 changes the scored quantity (clean scored rows and D).
Every fault is also run on every mask (reported, not asserted) to show which masks expose which fault.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import types

import torch
import torch.nn.functional as F

from stark.oracle.faults import FAULTS, FaultyReplay, scored_rows, scored_targets, split_segments
from stark.oracle.replay import Replay

M = "HuggingFaceTB/SmolLM2-360M-Instruct"
DESIGNATED = {"F1": ["needle_all"], "F2": ["needle_all"], "F3": ["needle_all"], "F4": ["needle_L0_7"],
              "F5": ["needle_all", "rand50"], "F6": ["needle_kv0"]}
VISIBLE = 1e-8      # C3 bar
CONTROL = 1e-12     # C2 bar


def load_fp64():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float64, attn_implementation="eager").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in model.modules():                       # true fp64 RMSNorm (HF computes it in fp32)
        if type(mod).__name__.endswith("RMSNorm"):
            def rms64(self, x):
                return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
            mod.forward = types.MethodType(rms64, mod)
    rot = model.model.rotary_emb                      # true fp64 RoPE

    def rope64(self, x, position_ids):
        inv = self.inv_freq.to(torch.float64)
        freqs = position_ids[:, :, None].to(torch.float64) * inv[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        sc = getattr(self, "attention_scaling", 1.0)
        return (emb.cos() * sc).to(x.dtype), (emb.sin() * sc).to(x.dtype)
    rot.forward = types.MethodType(rope64, rot)
    return tok, model


def build_prompt(tok, seed):
    """ctx = filler | needle | filler, tokenised in parts so the needle span is exact."""
    rng = random.Random(seed)
    words = "grass sky river stone cloud field light paper window garden road music evening market".split()
    code = "".join(rng.choice("0123456789") for _ in range(6))
    enc = lambda s, sp=False: tok(s, add_special_tokens=sp, return_tensors="pt").input_ids
    a = enc(" ".join(rng.choice(words) for _ in range(900)), True)
    n = enc(f" The secret number is {code}.")
    b = enc(" " + " ".join(rng.choice(words) for _ in range(300)))
    ctx = torch.cat([a, n, b], 1).cuda()
    q = enc(" Question: what is the secret number?").cuda()
    prefix = enc(" Answer:").cuda()
    return ctx, q, prefix, (a.shape[1], a.shape[1] + n.shape[1]), code


def kl_rows(p_logits, q_logits):
    lp, lq = F.log_softmax(p_logits, -1), F.log_softmax(q_logits, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def to_gate(keep):
    return torch.zeros(keep.shape, device=keep.device, dtype=torch.float64).masked_fill(~keep, float("-inf"))


def masks_for(R, S, span, seed):
    a, b = span
    ones = lambda: torch.ones(R.L, R.KV, S, dtype=torch.bool, device="cuda")
    m = {"all_keep": ones()}
    k = ones(); k[:, :, a:b] = False; m["needle_all"] = k                 # F1 F2 F3 F5
    k = ones(); k[:8, :, a:b] = False; m["needle_L0_7"] = k               # F4: evicts only in layers 0-7
    k = ones(); k[:, 0, a:b] = False; m["needle_kv0"] = k                 # F6: differs across KV groups
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.rand(R.L, R.KV, S, device="cuda", generator=g) > 0.5; k[:, :, :4] = True; m["rand50"] = k
    k = torch.zeros(R.L, R.KV, S, dtype=torch.bool, device="cuda"); k[:, :, :4] = True; m["sinks_only"] = k
    return m


@torch.no_grad()
def run_seed(tok, model, R, FR, seed, out):
    ctx, q, prefix, span, code = build_prompt(tok, seed)
    full_in = torch.cat([ctx, q, prefix], 1)
    gen = model.generate(full_in, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
    ans = gen[:, full_in.shape[1]:]
    ctx_, tail, n_q = split_segments(ctx, q, prefix, ans)
    S = ctx.shape[1]
    info = {"seed": seed, "S": S, "T": tail.shape[1], "n_q": n_q, "needle_span": list(span), "code": code,
            "answer": tok.decode(ans[0]), "answer_has_code": code in tok.decode(ans[0]).replace(" ", "")}
    print(json.dumps(info), flush=True)
    cache = R.prefill_manual(ctx)
    l0 = R.tail(cache, tail)
    f0 = R.full(ctx, tail)
    sc = lambda l: R.scored(l, n_q)
    rows, fails = [], []
    for mname, keep in masks_for(R, S, span, seed).items():
        gate = to_gate(keep)
        lc = R.tail(cache, tail, gate)
        lf = R.full(ctx, tail, gate)
        d_c, d_n = float(R.kl(sc(l0), sc(lc))), float(R.kl(sc(f0), sc(lf)))
        floor = float(kl_rows(sc(lc), sc(lf)).abs().max())
        bit = float((FR[None].tail(cache, tail, gate, n_q=n_q) - lc).abs().max())       # C0
        if bit != 0.0:
            fails.append(f"C0 seed{seed} {mname}: fault=None differs from Replay.tail by {bit}")
        r = {"seed": seed, "mask": mname, "evicted": int((~keep).sum()), "D_correct": d_c, "D_naive": d_n,
             "floor_maxrowKL_replay_vs_naive": floor, "absdiff_D_replay_vs_naive": abs(d_c - d_n),
             "C0_maxabs_none_vs_replay": bit}
        for f in FAULTS:
            lF = FR[f].tail(cache, tail, gate, n_q=n_q)
            d_f = float(R.kl(sc(l0), sc(lF)))
            mk = float(kl_rows(sc(lc), sc(lF)).abs().max())
            r[f] = {"D_fault": d_f, "maxrowKL_correct_vs_fault": mk, "absdiff_D_fault_vs_naive": abs(d_f - d_n)}
            if f == "F5":
                r[f]["n_kept"] = FR[f]._start_pos(cache, gate)
            if mname == "all_keep" and mk > CONTROL:
                fails.append(f"C2 seed{seed} {f}: all-keep differs from correct, maxrowKL {mk}")
            if mname in DESIGNATED[f] and (mk < VISIBLE or abs(d_f - d_n) < VISIBLE):
                fails.append(f"C3 seed{seed} {f} on {mname}: not visible (maxrowKL {mk}, |dD| {abs(d_f - d_n)})")
        rows.append(r)
        print(json.dumps(r), flush=True)

    # ---------------- F7: answer prefix put into the compressed segment (common-mode helper)
    f7 = {"seed": seed}
    needle_gate = lambda S_, a=span[0], b=span[1]: to_gate(
        torch.ones(R.L, R.KV, S_, dtype=torch.bool, device="cuda").index_fill_(2, torch.arange(a, b, device="cuda"), False))
    #   question-hidden regime: C = doc, Q = question + prefix
    c7, t7, n7 = split_segments(ctx, q, prefix, ans, fault="F7")
    assert t7.shape[1] - n7 == tail.shape[1] - n_q
    cache7 = R.prefill_manual(c7)
    l7 = R.tail(cache7, t7)
    f7["hidden_clean_maxrowKL_correct_vs_F7"] = float(kl_rows(sc(l0), R.scored(l7, n7)).abs().max())
    g_c, g_7 = needle_gate(S), needle_gate(c7.shape[1])
    d_ok = float(R.kl(sc(l0), sc(R.tail(cache, tail, g_c))))
    d_7 = float(R.kl(R.scored(l7, n7), R.scored(R.tail(cache7, t7, g_7), n7)))
    f7.update(hidden_D_correct=d_ok, hidden_D_F7=d_7, hidden_absdiff_D=abs(d_ok - d_7))
    #   question-visible regime: C = doc + question, Q = prefix (token order is preserved under F7)
    cv = torch.cat([ctx, q], 1)
    cvc, tvc, nvc = split_segments(cv, q[:, :0], prefix, ans)
    cv7, tv7, nv7 = split_segments(cv, q[:, :0], prefix, ans, fault="F7")
    assert torch.equal(torch.cat([cvc, tvc], 1), torch.cat([cv7, tv7], 1))
    cache_v, cache_v7 = R.prefill_manual(cvc), R.prefill_manual(cv7)
    lv, lv7 = R.tail(cache_v, tvc), R.tail(cache_v7, tv7)
    f7["visible_clean_maxrowKL_correct_vs_F7 (expected ~0: order preserved, no mask)"] = float(
        kl_rows(R.scored(lv, nvc), R.scored(lv7, nv7)).abs().max())
    lvm = R.tail(cache_v, tvc, needle_gate(cvc.shape[1]))
    lv7m = R.tail(cache_v7, tv7, needle_gate(cv7.shape[1]))
    dv, dv7 = float(R.kl(R.scored(lv, nvc), R.scored(lvm, nvc))), float(R.kl(R.scored(lv7, nv7), R.scored(lv7m, nv7)))
    f7.update(visible_masked_maxrowKL_correct_vs_F7=float(kl_rows(R.scored(lvm, nvc), R.scored(lv7m, nv7)).abs().max()),
              visible_D_correct=dv, visible_D_F7=dv7, visible_absdiff_D=abs(dv - dv7))
    if f7["hidden_clean_maxrowKL_correct_vs_F7"] < VISIBLE:
        fails.append(f"C4 seed{seed}: F7 (hidden) does not change the clean scored logits")
    if f7["visible_absdiff_D"] < VISIBLE:
        fails.append(f"C4 seed{seed}: F7 (visible) does not change D")
    print(json.dumps(f7), flush=True)

    # ---------------- F8: scored rows shifted by one (common-mode helper)
    tgt = scored_targets(tail, n_q)
    lm = R.tail(cache, tail, needle_gate(S))
    f8 = {"seed": seed}
    for sh in (1, -1):
        d_sh = float(R.kl(scored_rows(l0, n_q, sh), scored_rows(lm, n_q, sh)))
        f8[f"shift{sh:+d}"] = {
            "clean_maxrowKL_correct_vs_shifted": float(kl_rows(scored_rows(l0, n_q), scored_rows(l0, n_q, sh)).abs().max()),
            "NLL_clean_correct": float(R.nll(scored_rows(l0, n_q), tgt)),
            "NLL_clean_shifted": float(R.nll(scored_rows(l0, n_q, sh), tgt)),
            "D_correct": float(R.kl(sc(l0), sc(lm))), "D_shifted": d_sh}
        if f8[f"shift{sh:+d}"]["clean_maxrowKL_correct_vs_shifted"] < VISIBLE:
            fails.append(f"C5 seed{seed}: F8 shift {sh} does not change the scored rows")
    assert torch.equal(scored_rows(l0, n_q), sc(l0))
    print(json.dumps(f8), flush=True)
    out.append({"info": info, "masks": rows, "F7": f7, "F8": f8})
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="results/g1b/test_faults.json")
    a = ap.parse_args()
    tok, model = load_fp64()
    R = Replay(model)
    FR = {f: FaultyReplay(model, fault=f) for f in (None,) + FAULTS}
    meta = {"model": M, "layers": R.L, "q_heads": R.H, "kv_heads": R.KV, "G": R.G, "dtype": str(R.dtype),
            "acc": str(R.acc), "F6_map": f"h % {R.KV} instead of h // {R.G}", "F4_split_layer": FR["F4"].split_layer}
    print(json.dumps(meta), flush=True)
    out, fails = [], []
    for seed in range(a.seeds):
        fails += run_seed(tok, model, R, FR, seed, out)
    summary = {"pass": not fails, "failures": fails}
    mask_names = [r["mask"] for r in out[0]["masks"]]
    for f in FAULTS:     # smallest effect of each fault (over seeds) on its designated masks and on every mask
        per = {mk: min(r[f]["maxrowKL_correct_vs_fault"] for s in out for r in s["masks"] if r["mask"] == mk)
               for mk in mask_names}
        summary[f] = {"min_maxrowKL_designated": min(per[mk] for mk in DESIGNATED[f]), "per_mask_min": per}
    summary["max_floor_replay_vs_naive"] = max(r["floor_maxrowKL_replay_vs_naive"] for s in out for r in s["masks"])
    print(json.dumps(summary, indent=1), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"meta": meta, "seeds": out, "summary": summary}, open(a.out, "w"), indent=1)
    assert not fails, fails


if __name__ == "__main__":
    main()
