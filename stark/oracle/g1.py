"""G1_oracle (configs/gates.yaml v2.4.2) on pool G, half A. One shard per GPU; aggregate with --aggregate.

Per item (context / question / answer_prefix from the pool parquet; Llama-3 chat format; teacher-forced
full-cache greedy answer):
  (1) replay vs naive full recomputation: |D_replay(M) - D_naive(M)| for masks M in {random 50%,
      random 87.5% (sinks kept), sinks-only}; gate: max over items and masks <= 1e-3;
  (2) first-order map (pred = -dNLL/dlog_gate) vs exact single-entry knockouts (dNLL) on a stratified
      sample of entries (top |first-order|, top baseline, uniform random); gate: 95% CI lower bound of the
      per-item Spearman >= 0.7;
  (3) top-1% stratum (top 1% of the sampled entries by exact damage): precision@k and Spearman for the
      first-order map and for attention x ||W_O v||; gate: 95% CI lower bound of the paired per-item
      difference in precision@k (first-order minus baseline) > 0 (owner margin, gates v2.4.2);
  planted fault: the sign-flipped map must fail (2).
Bootstrap over items (contexts are the resampling unit), 10,000 resamples, seed 0.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

USER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSIST = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def pick_items(pool_dir, length, n, seed=0):
    df = pd.read_parquet(os.path.join(pool_dir, f"G_{length}_A.parquet"))
    per = max(1, n // df.task.nunique())
    return (df.groupby("task", group_keys=False).apply(lambda g: g.sample(min(per, len(g)), random_state=seed))
              .reset_index(drop=True))


def run_shard(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from stark.oracle.replay import Replay
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    R = Replay(model)
    items = pick_items(a.pools, a.length, a.n)
    items = items.iloc[a.shard::a.nshards]
    os.makedirs(a.out, exist_ok=True)
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    for idx, row in items.iterrows():
        f = os.path.join(a.out, f"item_{a.length}_{idx}.json")
        if os.path.exists(f):
            continue
        t0 = time.time()
        ctx = tok(USER + row.context, return_tensors="pt").input_ids.cuda()
        q = tok(row.question + ASSIST + row.answer_prefix, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            gen = model.generate(torch.cat([ctx, q], 1), max_new_tokens=int(row.max_new_tokens), do_sample=False,
                                 pad_token_id=eot)
        ans = gen[:, ctx.shape[1] + q.shape[1]:]
        e = (ans[0] == eot).nonzero()
        ans = ans[:, : int(e[0]) + 1] if len(e) else ans
        if ans.shape[1] < 1:
            continue
        tail = torch.cat([q, ans], 1); n_q = q.shape[1]; S = ctx.shape[1]
        cache = R.prefill(ctx)
        rec = {"task": row.task, "length": a.length, "S": S, "n_q": n_q, "n_ans": ans.shape[1]}
        with torch.no_grad():
            l0 = R.tail(cache, tail)
            nll0 = float(R.nll(R.scored(l0, n_q), tail[0, n_q:]))
            # (1) replay vs naive
            g = torch.Generator(device="cuda").manual_seed(int(idx))
            masks = {}
            for name, rem in [("rand50", 0.5), ("rand875", 0.875)]:
                keep = torch.rand(R.L, R.KV, S, device="cuda", generator=g) > rem
                keep[:, :, :4] = True
                masks[name] = keep
            so = torch.zeros(R.L, R.KV, S, dtype=torch.bool, device="cuda"); so[:, :, :4] = True
            masks["sinks_only"] = so
            f0 = R.full(ctx, tail, None)
            diffs = {}
            for name, keep in masks.items():
                gate = torch.zeros(R.L, R.KV, S, device="cuda").masked_fill(~keep, float("-inf"))
                dr = float(R.kl(R.scored(l0, n_q), R.scored(R.tail(cache, tail, gate), n_q)))
                dn = float(R.kl(R.scored(f0, n_q), R.scored(R.full(ctx, tail, gate), n_q)))
                diffs[name] = {"D_replay": dr, "D_naive": dn, "abs_diff": abs(dr - dn)}
            rec["replay_vs_naive"] = diffs
        # (2)+(3) first-order vs exact knockouts
        gfo = R.first_order(cache, tail, n_q)
        pred = (-gfo).flatten()
        base = R.attn_value_baseline(cache, tail, n_q).flatten()
        k3 = a.knockouts // 3
        gen_r = torch.Generator(device="cuda").manual_seed(10_000 + int(idx))
        idxs = torch.unique(torch.cat([torch.topk(pred.abs(), k3).indices, torch.topk(base, k3).indices,
                                       torch.randint(0, pred.numel(), (a.knockouts - 2 * k3,), device="cuda", generator=gen_r)]))
        exact = []
        with torch.no_grad():
            for i in idxs.tolist():
                l, rem = divmod(i, R.KV * S); kv, s = divmod(rem, S)
                gt = torch.zeros(R.L, R.KV, S, device="cuda"); gt[l, kv, s] = float("-inf")
                exact.append(float(R.nll(R.scored(R.tail(cache, tail, gt), n_q), tail[0, n_q:])) - nll0)
        ex = np.array(exact); pf = pred[idxs].cpu().numpy(); bf = base[idxs].cpu().numpy()
        k = max(1, int(round(0.01 * len(ex))))
        top_true = set(np.argsort(-ex)[:k])
        def prec(score):
            return len(top_true & set(np.argsort(-score)[:k])) / k
        rec.update({
            "n_entries_sampled": int(len(ex)), "k_top1pct": k,
            "spearman_fo": float(spearmanr(pf, ex).correlation), "spearman_base": float(spearmanr(bf, ex).correlation),
            "spearman_signflip": float(spearmanr(-pf, ex).correlation),
            "prec_at_k_fo": prec(pf), "prec_at_k_base": prec(bf), "prec_at_k_signflip": prec(-pf),
            "top_stratum_spearman_fo": float(spearmanr(pf[list(top_true)], ex[list(top_true)]).correlation) if k >= 3 else None,
            "nll0": nll0, "max_exact_dNLL": float(ex.max()), "seconds": round(time.time() - t0, 1)})
        json.dump(rec, open(f, "w"), indent=1)
        print(json.dumps({"item": int(idx), "task": row.task, "spearman_fo": rec["spearman_fo"],
                          "max_abs_diff": max(d["abs_diff"] for d in diffs.values()), "s": rec["seconds"]}), flush=True)


def ci(x, stat=np.mean, B=10_000, seed=0):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.choice(x, len(x))) for _ in range(B)])
    return float(stat(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), int(len(x))


def aggregate(a):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "item_*.json")))]
    max_diff = max(d["abs_diff"] for r in recs for d in r["replay_vs_naive"].values())
    sp = ci([r["spearman_fo"] for r in recs]); sb = ci([r["spearman_base"] for r in recs])
    sf = ci([r["spearman_signflip"] for r in recs])
    pdiff = ci([r["prec_at_k_fo"] - r["prec_at_k_base"] for r in recs])
    out = {
        "n_items": len(recs), "tasks": sorted({r["task"] for r in recs}),
        "replay_vs_naive_max_abs_diff": max_diff, "replay_pass": max_diff <= 1e-3,
        "spearman_fo (mean, lo95, hi95, n)": sp, "spearman_pass": sp[1] >= 0.7,
        "spearman_baseline": sb, "precision_at_k_fo_minus_base (mean, lo95, hi95, n)": pdiff,
        "top1pct_margin_pass": pdiff[1] > 0,
        "planted_signflip_spearman": sf, "planted_fault_fails": sf[2] < 0.7,
        "mean_seconds_per_item": float(np.mean([r["seconds"] for r in recs])),
    }
    out["G1_verdict"] = "PASS" if (out["replay_pass"] and out["spearman_pass"] and out["top1pct_margin_pass"]
                                   and out["planted_fault_fails"]) else "FAIL"
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.out, "g1_verdict.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--pools", default="/workspace/cshsi/pools")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--n", type=int, default=39)
    ap.add_argument("--knockouts", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="results/g1")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    aggregate(a) if a.aggregate else run_shard(a)
