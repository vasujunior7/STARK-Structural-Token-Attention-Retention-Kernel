"""G3_mediation Phase-1 DECISIVE verdict (gates.yaml v2.5.2 phase1_owner_values_2026_11_24; S5 §2.4,
phase1_decisive.decision). Reads results/<root>/band_*/rec/item_*.json (each with rec_by_k), applies the
SIGNED estimand (pooled dNLL-weighted Rec + item dNLL floor + winsorise) and the four-branch decision with
Holm over bands x strata at r*. Pure post-processing of the certified Rec files -- no model, no GPU.

Estimand (signed): per item, winsorise each arm's Rec to [w_lo, w_hi]; keep items with dNLL_ev >= floor;
pooled Rec(arm) = sum_i(dNLL_ev_i * Rec_i) / sum_i(dNLL_ev_i) (share of TOTAL damage recovered). CIs by a
paired item bootstrap (same resample for every arm, so diffs are paired). Branches (mutually exclusive):
  neurons_beyond_heads_and_pls : Holm-adj one-sided p(Rec_b-Rec_a>0) < alpha AND p(Rec_b-Rec_d>0) < alpha
                                 AND point(Rec_b-Rec_a) >= delta AND Rec_b 95% lo >= recovery_floor
  heads_suffice                : (Rec_b-Rec_a) 95% hi < delta AND Rec_a 95% lo >= recovery_floor
  diffuse                      : every arm 95% hi < floor AND all-neurons ceiling 95% lo >= floor
  inconclusive                 : anything else (no claim; reported descriptively)
The verdict is READ in the primary (stratum, band) at r*; other cells + the k-scan are secondary.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

STRATA = {"cwe": "aggregation", "fwe": "aggregation", "qa_1": "qa", "qa_2": "qa",
          "niah_multikey_2": "needle", "niah_multikey_3": "needle"}
ARMS = ("a_heads", "b_neurons", "d_pls", "d_pca", "ceiling_all_neurons", "ceiling_oracle_topk",
        "null_random_neurons", "null_random_rotated", "null_wrong_context")


def _winsor(x, lo, hi):
    if x is None:
        return None
    return float(min(max(x, lo), hi))


def _pooled(w, v, idx):
    """pooled over resample idx (rows of idx). w,v [n]; idx [B,n] -> [B]. NaN-safe."""
    ww, vv = w[idx], v[idx]
    m = np.isfinite(vv)
    num = (ww * np.where(m, vv, 0.0)).sum(1)
    den = (ww * m).sum(1)
    return np.where(den == 0, np.nan, num / np.where(den == 0, 1.0, den))


def cell_decide(items, k, delta, floor, winsor, B, seed, alpha=0.05):
    """items: list of dicts {dNLL_ev, rec_by_k:{str(k):{arm:Rec}}}. Returns pooled CIs, diffs, one-sided p's."""
    recs = [it["rec_by_k"][str(k)] for it in items]
    w = np.array([r["dNLL_ev"] for r in recs], float)
    vals = {arm: np.array([_winsor(r.get(arm), winsor[0], winsor[1]) if r.get(arm) is not None else np.nan
                           for r in recs], float) for arm in ARMS}
    n = len(items)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    full = np.arange(n)[None, :]

    def ci(v):
        pt = float(_pooled(w, v, full)[0]); bs = _pooled(w, v, idx)
        return {"point": round(pt, 4), "lo": round(float(np.nanquantile(bs, 0.025)), 4),
                "hi": round(float(np.nanquantile(bs, 0.975)), 4)}

    def diff(vx, vy):
        pt = float(_pooled(w, vx, full)[0] - _pooled(w, vy, full)[0])
        bs = _pooled(w, vx, idx) - _pooled(w, vy, idx)
        p_gt0 = float(np.mean(bs <= 0))          # one-sided p for H0: diff <= 0
        return {"point": round(pt, 4), "lo": round(float(np.nanquantile(bs, 0.025)), 4),
                "hi": round(float(np.nanquantile(bs, 0.975)), 4), "p_le0": round(p_gt0, 4)}

    out = {"k": k, "n": n, "arms": {a: ci(vals[a]) for a in ("a_heads", "b_neurons", "d_pls", "d_pca",
                                                             "ceiling_all_neurons", "null_random_neurons",
                                                             "null_random_rotated")},
           "b_minus_a": diff(vals["b_neurons"], vals["a_heads"]),
           "b_minus_d": diff(vals["b_neurons"], vals["d_pls"])}
    return out


def verdict_from(cell, delta, floor, holm_p_ba):
    """Apply the four branches to one cell's stats; holm_p_ba = Holm-adjusted p for (b-a)."""
    a, b, d = cell["arms"]["a_heads"], cell["arms"]["b_neurons"], cell["arms"]["d_pls"]
    alln = cell["arms"]["ceiling_all_neurons"]
    ba, bd = cell["b_minus_a"], cell["b_minus_d"]
    if (holm_p_ba < 0.05 and bd["p_le0"] < 0.05 and ba["point"] >= delta and b["lo"] >= floor):
        return "neurons_beyond_heads_and_pls"
    if (ba["hi"] < delta and a["lo"] >= floor):
        return "heads_suffice"
    if (a["hi"] < floor and b["hi"] < floor and d["hi"] < floor):
        return "diffuse" if alln["lo"] >= floor else "inconclusive (not recovered in these bands)"
    return "inconclusive (not recovered in these bands)"


def _holm(pvals):
    """Holm step-down adjusted p-values for a dict name->p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    run = 0.0
    for i, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[name] = round(run, 4)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/g3_phase1")
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--recovery_floor", type=float, default=0.10)
    ap.add_argument("--item_dnll_floor", type=float, default=0.05)
    ap.add_argument("--winsor", default="-0.5,1.5")
    ap.add_argument("--r_star", type=int, default=32)
    ap.add_argument("--k_grid", default="16,32,64,128")
    ap.add_argument("--primary_stratum", default="aggregation")
    ap.add_argument("--primary_band", default="18-21")
    ap.add_argument("--strata", default="aggregation,qa")       # needle dropped
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    winsor = tuple(float(x) for x in a.winsor.split(","))
    kgrid = [int(x) for x in a.k_grid.split(",")]
    keep_strata = set(a.strata.split(","))

    # gather items per (band, stratum)
    cells = {}  # (band, stratum) -> list[item]
    for bd in sorted(glob.glob(os.path.join(a.root, "band_*"))):
        band = os.path.basename(bd).replace("band_", "")
        for f in glob.glob(os.path.join(bd, "rec", "item_*.json")):
            it = json.load(open(f))
            strat = STRATA.get(it["task"], it["task"])
            if "rec_by_k" not in it and "rec" in it:        # pre-k-scan files: single k from meta["k"]
                it["rec_by_k"] = {str(it.get("k", 32)): it["rec"]}
            if strat not in keep_strata or "rec_by_k" not in it:
                continue
            if abs(it["rec"].get("dNLL_ev", 0.0)) < a.item_dnll_floor:   # SIGNED item floor
                continue
            cells.setdefault((band, strat), []).append(it)

    # decide per cell at every k; collect r* (b-a) p-values for Holm over bands x strata
    results = {}
    p_ba_rstar = {}
    for (band, strat), items in cells.items():
        results[f"{band}|{strat}"] = {"n": len(items), "by_k": {}}
        for k in kgrid:
            if not all(str(k) in it["rec_by_k"] for it in items):   # cell didn't compute this k (secondary bands = r* only)
                continue
            c = cell_decide(items, k, a.delta, a.recovery_floor, winsor, a.B, a.seed)
            results[f"{band}|{strat}"]["by_k"][str(k)] = c
            if k == a.r_star:
                p_ba_rstar[f"{band}|{strat}"] = c["b_minus_a"]["p_le0"]
    holm = _holm(p_ba_rstar) if p_ba_rstar else {}

    # verdict per cell at r*, and the headline (primary stratum/band)
    for key, r in results.items():
        cstar = r["by_k"].get(str(a.r_star))
        if cstar is not None:
            r["verdict_at_r_star"] = verdict_from(cstar, a.delta, a.recovery_floor, holm.get(key, 1.0))
            r["holm_p_b_minus_a"] = holm.get(key)
    primary_key = f"{a.primary_band}|{a.primary_stratum}"
    headline = results.get(primary_key, {}).get("verdict_at_r_star", "PRIMARY CELL MISSING")

    # k-scan read in the primary cell: does neuron beat heads at any k?
    kscan = {}
    if primary_key in results:
        for k, c in results[primary_key]["by_k"].items():
            kscan[k] = {"Rec_a": c["arms"]["a_heads"]["point"], "Rec_b": c["arms"]["b_neurons"]["point"],
                        "Rec_d": c["arms"]["d_pls"]["point"], "b_minus_a_lo": c["b_minus_a"]["lo"]}

    out = {"gate": "G3_mediation phase1_decisive", "gates_yaml_version": "2.5.2",
           "estimand": "pooled dNLL-weighted Rec; item floor %.3g; winsor %s" % (a.item_dnll_floor, winsor),
           "owner": {"delta": a.delta, "recovery_floor": a.recovery_floor, "r_star": a.r_star,
                     "primary_stratum": a.primary_stratum, "primary_band": a.primary_band},
           "HEADLINE_verdict": headline, "primary_cell": primary_key,
           "primary_kscan": kscan, "holm_p_b_minus_a_at_r_star": holm, "cells": results}
    os.makedirs(a.root, exist_ok=True)
    json.dump(out, open(os.path.join(a.root, "g3_phase1_verdict.json"), "w"), indent=1)
    print(json.dumps({"HEADLINE_verdict": headline, "primary_cell": primary_key,
                      "primary_kscan": kscan,
                      "per_cell_verdict": {k: v.get("verdict_at_r_star") for k, v in results.items()}}, indent=1))


if __name__ == "__main__":
    main()
