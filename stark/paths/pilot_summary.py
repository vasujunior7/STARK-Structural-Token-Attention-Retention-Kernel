"""Descriptive summary of the G3 power-pilot (NOT a verdict). Reads results/g3_pilot/band_*/rec/item_*.json
and reports, per (band, stratum, arm): n, mean Rec, sd, and a crude per-arm n for a target half-width. Also
applies the item dNLL floor (|dNLL_ev| > margin*fp16_floor). No organism re-run, no owner values, no decision.

Usage: python -m stark.paths.pilot_summary --root results/g3_pilot --fp16_floor 2.1e-3 --margin 3 \
                                            --target_halfwidth 0.1 --z 1.96
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

STRATA = {"cwe": "aggregation", "fwe": "aggregation", "qa_1": "qa", "qa_2": "qa",
          "niah_multikey_2": "needle", "niah_multikey_3": "needle"}
ARMS = ["a_heads", "b_neurons", "d_pls", "d_pca", "null_random_neurons", "null_random_rotated",
        "null_wrong_context", "ceiling_oracle_topk", "ceiling_all_neurons"]
KEY = {"a_heads": "Rec_a", "b_neurons": "Rec_b", "d_pls": "Rec_pls"}


def _stats(vals):
    v = [x for x in vals if x is not None]
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None}
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n >= 2 else None
    return {"n": n, "mean": round(m, 4), "sd": (round(sd, 4) if sd is not None else None)}


def _pooled(rs, arm):
    """dNLL-weighted Rec = sum_i(dNLL_ev_i * Rec_i) / sum_i(dNLL_ev_i) = fraction of TOTAL damage recovered.
    Far more stable than mean-of-ratios (small-dNLL items can't blow up the denominator)."""
    num = den = 0.0
    for r in rs:
        rec = r["rec"].get(arm)
        d = r["rec"].get("dNLL_ev")
        if rec is None or d is None:
            continue
        num += d * rec
        den += d
    return round(num / den, 4) if den != 0 else None


def _n_for(sd, halfwidth, z):
    if sd is None or sd == 0:
        return None
    return math.ceil((z * sd / halfwidth) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/g3_pilot")
    ap.add_argument("--fp16_floor", type=float, default=2.1e-3)
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--target_halfwidth", type=float, default=0.1)
    ap.add_argument("--z", type=float, default=1.96)
    a = ap.parse_args()
    thr = a.fp16_floor * a.margin

    bands = sorted(glob.glob(os.path.join(a.root, "band_*")))
    out = {"floor_threshold": thr, "target_halfwidth": a.target_halfwidth, "z": a.z, "bands": {}}
    worst_sd = defaultdict(float)  # per arm, for a conservative n_max
    for bd in bands:
        band = os.path.basename(bd)
        recs = [json.load(open(f)) for f in glob.glob(os.path.join(bd, "rec", "item_*.json"))]
        kept = [r for r in recs if abs(r["rec"].get("dNLL_ev", 0.0)) > thr]
        by_strat = defaultdict(list)
        for r in kept:
            by_strat[STRATA.get(r["task"], r["task"])].append(r)
        bout = {"n_items_total": len(recs), "n_items_above_floor": len(kept), "strata": {}}
        for strat, rs in sorted(by_strat.items()):
            sout = {"n_items": len(rs), "arms": {}, "n_for_halfwidth": {}}
            for arm in ARMS:
                st = _stats([r["rec"].get(arm) for r in rs])
                st["pooled"] = _pooled(rs, arm)
                sout["arms"][arm] = st
                if arm in ("a_heads", "b_neurons", "d_pls"):
                    nf = _n_for(st["sd"], a.target_halfwidth, a.z)
                    sout["n_for_halfwidth"][arm] = nf
                    if st["sd"]:
                        worst_sd[arm] = max(worst_sd[arm], st["sd"])
            bout["strata"][strat] = sout
        out["bands"][band] = bout

    out["n_max_estimate"] = {
        "note": f"items per (stratum,arm) for +-{a.target_halfwidth} half-width at z={a.z}, using the WORST "
                f"per-stratum sd observed; multiply by #strata*#arms for total captures.",
        "worst_sd_per_arm": {k: round(v, 4) for k, v in worst_sd.items()},
        "n_per_cell": {k: _n_for(v, a.target_halfwidth, a.z) for k, v in worst_sd.items()}}
    print(json.dumps(out, indent=1))
    os.makedirs(a.root, exist_ok=True)
    json.dump(out, open(os.path.join(a.root, "pilot_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
