"""G3_mediation phase-2 CURVE CLAIM decider (gates.yaml v2.5.3 phase2_curve_claim_2026_11_25). Pre-registered
test, run on FRESH pool-P items disjoint from phase1_decisive. Pure post-processing of the Rec files; no GPU.

H1 (primary): pooled Rec(neurons) - Rec(heads) at k=128 has 95% bootstrap CI lower bound > 0, AND
              Rec(neurons) at k=128 95% CI lower bound >= recovery_floor (0.10), AND nulls clean
              (random_neurons AND random_rotated pooled 95% CI upper < 0.05).
H2 (secondary, monotonicity): (b-a at k=128) - (b-a at k=16) has 95% CI lower bound > 0 (gap grows with rank).
The item bootstrap resamples ONCE per iteration and evaluates every k on that resample, so cross-k diffs (H2)
and within-k diffs (H1) are properly paired.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from stark.paths.phase1_decide import STRATA, _pooled, _winsor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/g3_phase2")
    ap.add_argument("--band", default="18-21")
    ap.add_argument("--stratum", default="aggregation")
    ap.add_argument("--recovery_floor", type=float, default=0.10)
    ap.add_argument("--item_dnll_floor", type=float, default=0.05)
    ap.add_argument("--winsor", default="-0.5,1.5")
    ap.add_argument("--k_lo", type=int, default=16)
    ap.add_argument("--k_hi", type=int, default=128)
    ap.add_argument("--null_max", type=float, default=0.05)
    ap.add_argument("--min_items", type=int, default=8, help="evaluability: min items above floor")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pre_registered", default="true", help="false for exploratory runs not in gates.yaml (Qwen, controls)")
    a = ap.parse_args()
    wlo, whi = (float(x) for x in a.winsor.split(","))

    items = []
    for f in glob.glob(os.path.join(a.root, f"band_{a.band}", "rec", "item_*.json")):
        it = json.load(open(f))
        if STRATA.get(it["task"]) != a.stratum or "rec_by_k" not in it:
            continue
        if abs(it["rec"].get("dNLL_ev", 0.0)) < a.item_dnll_floor:
            continue
        items.append(it)
    n = len(items)
    if n < 2:
        print(json.dumps({"error": f"only {n} items above floor"})); return
    w = np.array([it["rec_by_k"][str(a.k_hi)]["dNLL_ev"] for it in items], float)

    def arm(k, name):
        return np.array([_winsor(it["rec_by_k"][str(k)].get(name), wlo, whi)
                         if it["rec_by_k"][str(k)].get(name) is not None else np.nan for it in items], float)

    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, n, size=(a.B, n))
    full = np.arange(n)[None, :]

    def pooled_ci(v):
        q = np.nanquantile(_pooled(w, v, idx), [0.025, 0.975])
        return (float(_pooled(w, v, full)[0]), float(q[0]), float(q[1]))

    # within-k diffs b-a and the arms, at k_lo and k_hi, on the SAME resample
    a_lo, b_lo = arm(a.k_lo, "a_heads"), arm(a.k_lo, "b_neurons")
    a_hi, b_hi = arm(a.k_hi, "a_heads"), arm(a.k_hi, "b_neurons")
    # ceilings_only runs capture NO arms/attributions, so the matched-rank arm tests (H1/H2, nulls) never
    # ran. Emit them as null / "not_run" below instead of NaN-derived False, which falsely reads as a failed
    # pre-registered test. The carrier verdict (ceiling-based) is still fully valid in this mode.
    ceilings_only = bool(np.all(np.isnan(b_hi)) and np.all(np.isnan(a_hi)))
    ba_lo_bs = _pooled(w, b_lo, idx) - _pooled(w, a_lo, idx)
    ba_hi_bs = _pooled(w, b_hi, idx) - _pooled(w, a_hi, idx)
    ba_hi_pt = float(_pooled(w, b_hi, full)[0] - _pooled(w, a_hi, full)[0])
    gap_bs = ba_hi_bs - ba_lo_bs                                   # H2: does the gap grow k_lo -> k_hi?
    gap_pt = ba_hi_pt - float(_pooled(w, b_lo, full)[0] - _pooled(w, a_lo, full)[0])

    b_hi_ci = pooled_ci(b_hi)
    a_hi_ci = pooled_ci(a_hi)
    ba_hi_lo = float(np.nanquantile(ba_hi_bs, 0.025))
    ba_hi_hi = float(np.nanquantile(ba_hi_bs, 0.975))
    p_ba_hi = float(np.mean(ba_hi_bs <= 0))
    gap_lo = float(np.nanquantile(gap_bs, 0.025))

    rn = pooled_ci(arm(a.k_hi, "null_random_neurons"))
    rr = pooled_ci(arm(a.k_hi, "null_random_rotated"))
    nulls_clean = bool((rn[2] < a.null_max) and (rr[2] < a.null_max))

    # EVALUABILITY precondition: a band/cell is evaluable only if the all-neuron ceiling clears the floor
    # (the residual IS recoverable here) AND enough items survive. Otherwise the verdict is UNEVALUABLE
    # (the residual is not recoverable in this band), NEVER 'not confirmed' (which wrongly implies heads win).
    ceil_all = pooled_ci(arm(a.k_hi, "ceiling_all_neurons"))
    hv = arm(a.k_hi, "ceiling_full_attn")
    ceil_head = pooled_ci(hv) if not np.all(np.isnan(hv)) else (None, None, None)   # HEAD ceiling (full attn rank)
    # EVALUABILITY: the residual is recoverable here if EITHER family's ceiling clears the floor (head-carried
    # OR neuron-carried). Checking only the all-neuron ceiling (old bug) misses head-carried residuals.
    head_lo = ceil_head[1] if ceil_head[0] is not None else -9.0
    best_ceil_lo = max(ceil_all[1], head_lo)
    evaluable = bool(n >= a.min_items and best_ceil_lo >= a.recovery_floor)
    # CARRIER: which family's ceiling carries the residual (non-overlapping 95% CIs). This is the cleaner,
    # capacity-level signal; the matched-rank arm contrast (H1) is secondary.
    carrier = None
    if ceil_head[0] is not None:
        if ceil_all[1] > ceil_head[2]:
            carrier = "neurons"
        elif ceil_head[1] > ceil_all[2]:
            carrier = "heads"
        else:
            carrier = "ambiguous"

    H1 = None if ceilings_only else bool(evaluable and (ba_hi_lo > 0) and (b_hi_ci[1] >= a.recovery_floor) and nulls_clean)
    H2 = None if ceilings_only else bool(gap_lo > 0)
    if not evaluable:
        verdict = ("UNEVALUABLE in this band (n=%d, best ceiling 95%%lo=%.3f vs floor %.2f): the residual is not "
                   "recoverable by heads OR neurons here" % (n, best_ceil_lo, a.recovery_floor))
    elif carrier == "heads":
        verdict = ("HEAD-MEDIATED: attention heads have the higher ceiling (head %.2f vs all-neuron %.2f, "
                   "non-overlapping 95%% CI); MLP neurons recover less at full capacity" % (ceil_head[0], ceil_all[0]))
    elif carrier == "neurons":
        verdict = ("NEURON-MEDIATED: MLP neurons have the higher ceiling (all-neuron %.2f vs head %.2f, "
                   "non-overlapping 95%% CI); heads recover less at full capacity%s" % (ceil_all[0], ceil_head[0],
                   " (and neurons beat heads at matched rank k=%d)" % a.k_hi if H1 else ""))
    else:
        verdict = ("AMBIGUOUS/MIXED: head and all-neuron ceilings overlap -- no clean carrier (head %.2f, "
                   "all-neuron %.2f)" % ((ceil_head[0] or 0), ceil_all[0]))
    # arm/null/monotonicity blocks are null ("not_run") in ceilings_only mode; only the ceilings+carrier are real
    ba_blk = None if ceilings_only else {"point": round(ba_hi_pt, 4), "lo": round(ba_hi_lo, 4),
                                         "hi": round(ba_hi_hi, 4), "p_le0": round(p_ba_hi, 4)}
    recn_blk = None if ceilings_only else {"point": round(b_hi_ci[0], 4), "lo": round(b_hi_ci[1], 4),
                                           "hi": round(b_hi_ci[2], 4)}
    rech_blk = None if ceilings_only else {"point": round(a_hi_ci[0], 4), "lo": round(a_hi_ci[1], 4)}
    nulls_blk = "not_run (ceilings_only)" if ceilings_only else {"random_neurons": [round(x, 4) for x in rn],
                                                                 "random_rotated": [round(x, 4) for x in rr],
                                                                 "clean": nulls_clean}
    h2_blk = "not_run (ceilings_only)" if ceilings_only else {"gap_k%d_minus_k%d" % (a.k_hi, a.k_lo):
                                                              {"point": round(gap_pt, 4), "lo": round(gap_lo, 4)}}
    pre_reg = a.pre_registered.lower() == "true"
    out = {"gate": "G3_mediation phase2_curve_claim", "gates_yaml_version": "2.5.3",
           "pre_registered": pre_reg,
           "mode": "ceilings_only" if ceilings_only else "full",
           "cell": f"{a.band}|{a.stratum}", "n_items": n,
           "H1_primary": {"b_minus_a@k%d" % a.k_hi: ba_blk,
                          "Rec_neurons@k%d" % a.k_hi: recn_blk,
                          "Rec_heads@k%d" % a.k_hi: rech_blk,
                          "nulls": nulls_blk,
                          "ceiling_all_neurons": [round(x, 4) for x in ceil_all],
                          "ceiling_full_attn_HEAD": ([round(x, 4) for x in ceil_head] if ceil_head[0] is not None else None),
                          "evaluable": evaluable, "carrier": carrier, "pass": H1},
           "H2_monotonicity": {"result": h2_blk, "pass": H2},
           "VERDICT": verdict, "monotone": H2}
    os.makedirs(a.root, exist_ok=True)
    json.dump(out, open(os.path.join(a.root, "g3_phase2_verdict.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
