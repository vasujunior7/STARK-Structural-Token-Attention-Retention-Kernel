"""GPU smoke tests (run on the server; NOT gate results).

  smoke 1  python -m stark.communities.test_smoke_gpu base180900 --model <BASE path> --release <dir> --out <json>
     BASE Llama-3.1-8B, fp16: community 180900 on its released example prompt (cut) and on its released UNCUT prompts
     (the 9 prompts without the `c` flag, which carry full document prefixes, so the released n / s / l should be
     reproducible up to precision). Pre-declared criteria (fixed before the first run, 2026-11-22):
       (a) the replay equals a naive full forward with a down_proj hook: |KL_replay - KL_naive| <= 0.05 + 0.05 * KL
           on every whole-necessity row, and clean replay vs full forward KL <= 1e-3;
       (b) the community REPRODUCES on the example prompt iff whole-necessity KL >= 0.7 AND the clean top-1 equals the
           released base top-1 AND the ablated top-1 equals the released ablated top-1;
       (c) the random null does NOT reproduce iff at most 5% of 200 layer-matched random 7-neuron sets (same per-layer
           counts as 180900, hubs and members excluded) reach KL >= 0.7 on the example prompt.
     The smoke FAILS if (a) or (b) fails or (c) fails.
  smoke 2  `python -m stark.communities.coverage screen ...` on ~5 pool-G items, the all-sub-spans cost variant on 1
     item, and the 180900 positive control on planted items (server launcher: /workspace/cshsi/stark/run_g2_smoke2.sh);
     timing and mechanical checks only (replay vs naive on the top-3 units per item, clean replay vs full forward).

pytest collects nothing here unless STARK_GPU_SMOKE=1 (it needs the 8B model and a GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pytest
import torch

from stark.communities import release as rel
from stark.communities.tests import ZeroDonor, PositionReplay, naive_kl, run_unit_tests, whole_necessity_row

NULL_DRAWS, NULL_SHARE_MAX = 200, 0.05


def _top1(tok, logits):
    p = torch.softmax(logits.float(), -1)
    i = int(p.argmax())
    return tok.decode([i]), float(p[i])


def base180900(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    R = rel.Release(a.release)
    assert R.model == "Llama-3.1-8B"
    hubs = rel.hubs_for_model(rel.RELEASE_MODEL, {rel.RELEASE_MODEL: rel.BASE_HUBS}).hubs
    assert hubs == R.released_hubs("180900"), "released always_on differs from the source HUBS"
    u = R.unit("180900")
    ex_meta = R.meta["180900"]["example"]
    prompts = {p["id"]: p for p in R.example_prompts("180900")}
    example = next(p for p in prompts.values() if p["text"] == ex_meta["prompt"])
    uncut = [p for p in prompts.values() if not p["cut"]]
    out = {"model": a.model, "dtype": "fp16", "unit": u.neurons, "hubs": hubs, "bos": "tokenizer BOS prepended",
           "criteria": __doc__.split("Pre-declared criteria")[1].split("smoke 2")[0].strip(), "prompts": []}
    donor = ZeroDonor()
    ex_hub = {(l, i) for l, i in hubs.items()}
    nulls = [rel.matched_random(u, s, exclude=ex_hub) for s in range(NULL_DRAWS)]
    t0 = time.time()
    for p in [example] + uncut:
        ids = torch.tensor(tok(p["text"])["input_ids"])          # BOS + text
        pos = len(ids) - 1
        rp = PositionReplay(model, ids, pos)
        full = model(input_ids=ids[None].cuda()).logits[0, -1].float()
        lp_f, lp_r = torch.log_softmax(full, -1), torch.log_softmax(rp.clean_logits.float(), -1)
        clean_vs_full = float((lp_f.exp() * (lp_f - lp_r)).sum())
        recs = run_unit_tests(rp, [u], donor=donor, hubs=hubs, subspan_if_whole_nec_ge=None, max_span_layers=24)
        nec = next(r["kl"] for r in recs if r["test"] == "nec_whole")
        main = {r["test"]: r["kl"] for r in recs if r["a"] == 0 and r["b"] == len(u.layers) - 1}
        kl_naive, _ = naive_kl(model, ids, pos, whole_necessity_row(u), hubs, donor)
        # ablated top-1
        row = whole_necessity_row(u)
        masks = {l: torch.ones(1, rp.d_mlp, dtype=torch.bool) for l in row["layers"]}
        for l, idx in row["neurons"].items():
            masks[l][0, idx] = False
        abl = rp._step(1, masks, {l: None for l in masks})[0]
        rec = {"id": p["id"], "cut": p["cut"], "n_tokens": len(ids),
               "released": {"nec": p["nec"], "suff": p["suff"], "layer_nec": p["layer_nec"],
                            "base_top1": p["base_top3"][0], "ablated_top1": p["ablated_top3"][0]},
               "ours": {"nec_whole": nec, "nec_whole_naive": kl_naive, "main_span_only": main.get("only"),
                        "main_span_off": main.get("off"), "main_span_nec_span": main.get("nec_span"),
                        "clean_top1": _top1(tok, rp.clean_logits), "ablated_top1": _top1(tok, abl),
                        "clean_replay_vs_full_kl": clean_vs_full},
               "all_spans": [(r["test"], r["lo"], r["hi"], round(r["kl"], 4)) for r in recs if r["test"] != "nec_whole"]}
        nk = rp.kl_rows([whole_necessity_row(n) for n in nulls], donor, hubs)
        rec["null_random"] = {"n": len(nk), "share_ge_0.7": float((nk >= 0.7).mean()), "median": float(np.median(nk)),
                              "q95": float(np.quantile(nk, 0.95)), "max": float(nk.max())}
        out["prompts"].append(rec)
        print(json.dumps({k: rec[k] for k in ("id", "cut", "released", "ours", "null_random")}), flush=True)
    out["seconds"] = time.time() - t0
    ex = out["prompts"][0]
    ok_a = all(abs(r["ours"]["nec_whole"] - r["ours"]["nec_whole_naive"]) <= 0.05 + 0.05 * r["ours"]["nec_whole_naive"]
               and r["ours"]["clean_replay_vs_full_kl"] <= 1e-3 for r in out["prompts"])
    ok_b = (ex["ours"]["nec_whole"] >= 0.7 and ex["ours"]["clean_top1"][0] == ex["released"]["base_top1"][0]
            and ex["ours"]["ablated_top1"][0] == ex["released"]["ablated_top1"][0])
    ok_c = ex["null_random"]["share_ge_0.7"] <= NULL_SHARE_MAX
    out["result"] = {"a_replay_matches_naive": ok_a, "b_example_reproduces": ok_b, "c_null_does_not_reproduce": ok_c,
                     "smoke1_pass": bool(ok_a and ok_b and ok_c)}
    print(json.dumps(out["result"]), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)


@pytest.mark.skipif(os.environ.get("STARK_GPU_SMOKE") != "1", reason="GPU smoke: set STARK_GPU_SMOKE=1")
def test_smoke1_base180900(tmp_path):
    a = argparse.Namespace(model=os.environ["STARK_BASE_MODEL"], release=os.environ["STARK_GF_RELEASE"],
                           out=str(tmp_path / "smoke1.json"))
    base180900(a)
    assert json.load(open(a.out))["result"]["smoke1_pass"]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("base180900")
    s.add_argument("--model", required=True); s.add_argument("--release", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args()
    base180900(a)


if __name__ == "__main__":
    main()
