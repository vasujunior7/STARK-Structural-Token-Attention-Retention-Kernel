"""Final figure: the CARRIER of the training-free KV-eviction residual across models. For each model, the
pooled all-neuron ceiling vs the head (full-attn) ceiling at k=128 (95% CI) in that model's selected band on
its native pool. The non-overlapping 95% CI names the carrier (neurons vs heads); overlap = ambiguous. The
3 comparable models (Llama, Yi, Mistral) all used the SAME strongest rival (kvzip_plus, fp16, 4096). Qwen is
shown set-apart and HATCHED: it is EXPLORATORY and NOT pre-registered, run under a different, weaker press
(ea), fp32 and 2048 ctx (forced by V100 memory), so its ceilings are NOT comparable to the other three.
Carrier labels are derived from the CIs here, not hard-coded. Reads committed rec files; numpy+matplotlib.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from stark.paths.phase1_decide import STRATA, _pooled, _winsor

# Okabe-Ito (CVD-safe): neurons = vermillion, heads = blue
COL = {"neurons": "#D55E00", "heads": "#0072B2"}
# (model label, rec-dir, band-tag, selected layer-band text, k-for-rec-by-k (None=flat 'rec'), comparable?)
MODELS = [
    ("Llama-3.1-8B", "results/llama_v2", "18-21", "18–21", 128, True),
    ("Yi-1.5-9B", "results/yi9/pilot", "36-37-38-39", "36–39", None, True),
    ("Mistral-7B-v0.3", "results/mistral_v2", "18-21", "18–21", 128, True),
    ("Qwen2.5-7B*", "results/qwen_v2", "22-23-24-25", "22–25", 128, False),
]
WIN = (-0.5, 1.5)


def _recs(root, tag, k):
    items = [json.load(open(f)) for f in glob.glob(os.path.join(root, "band_" + tag, "rec", "item_*.json"))]
    out = []
    for it in items:
        if STRATA.get(it["task"]) != "aggregation":
            continue
        rec = it["rec_by_k"][str(k)] if (k is not None and "rec_by_k" in it) else it["rec"]
        if abs(rec.get("dNLL_ev", 0)) >= 0.05:
            out.append(rec)
    return out


def _ci(recs, name, B=10000):
    w = np.array([r["dNLL_ev"] for r in recs], float)
    v = np.array([_winsor(r.get(name), *WIN) if r.get(name) is not None else np.nan for r in recs], float)
    n = len(recs); idx = np.random.default_rng(0).integers(0, n, size=(B, n)); full = np.arange(n)[None, :]
    bs = _pooled(w, v, idx)
    return float(_pooled(w, v, full)[0]), float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))


def _paired(recs, B=10000):
    """paired head - all_neuron on the SAME resample (removes item variance; descriptive supplement)."""
    w = np.array([r["dNLL_ev"] for r in recs], float)
    h = np.array([_winsor(r.get("ceiling_full_attn"), *WIN) if r.get("ceiling_full_attn") is not None else np.nan for r in recs], float)
    nn = np.array([_winsor(r.get("ceiling_all_neurons"), *WIN) if r.get("ceiling_all_neurons") is not None else np.nan for r in recs], float)
    n = len(recs); idx = np.random.default_rng(0).integers(0, n, size=(B, n)); full = np.arange(n)[None, :]
    d = _pooled(w, h, idx) - _pooled(w, nn, idx)
    pt = float(_pooled(w, h, full)[0] - _pooled(w, nn, full)[0])
    return pt, float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))


def _carrier(an, hd):
    if hd[0] is None or np.isnan(hd[0]):
        return "n/a"
    if an[1] > hd[2]:
        return "NEURONS"
    if hd[1] > an[2]:
        return "HEADS"
    return "AMBIGUOUS"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/figures/carrier_dissociation.png")
    a = ap.parse_args()

    # x positions: 3 comparable models grouped, Qwen set apart after a gap
    xpos = [0.0, 1.0, 2.0, 3.4]
    wbar = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2))
    rows = []
    for (name, root, tag, band, k, comp), x in zip(MODELS, xpos):
        recs = _recs(root, tag, k)
        an = _ci(recs, "ceiling_all_neurons"); hd = _ci(recs, "ceiling_full_attn")
        pr = _paired(recs); car = _carrier(an, hd)
        rows.append(dict(name=name, band=band, x=x, comp=comp, n=len(recs), an=an, hd=hd, pr=pr, car=car))
        hatch = None if comp else "///"
        ax.bar(x - wbar / 2, an[0], wbar, color=COL["neurons"], hatch=hatch, edgecolor="white" if comp else "#333333",
               yerr=[[an[0] - an[1]], [an[2] - an[0]]], capsize=4, error_kw=dict(lw=1.2, ecolor="#444444"))
        ax.bar(x + wbar / 2, hd[0], wbar, color=COL["heads"], hatch=hatch, edgecolor="white" if comp else "#333333",
               yerr=[[hd[0] - hd[1]], [hd[2] - hd[0]]], capsize=4, error_kw=dict(lw=1.2, ecolor="#444444"))
    # legend proxies
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL["neurons"], label="all-neuron ceiling"),
                       Patch(color=COL["heads"], label="head ceiling (full attn)"),
                       Patch(facecolor="#bbbbbb", hatch="///", edgecolor="#333333", label="Qwen: exploratory, non-comparable")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8.5, ncol=3)
    ax.axhline(0.10, color="#555555", lw=1, ls="--")
    ax.annotate("recovery floor 0.10", (2.62, 0.10), color="#555555", fontsize=8, ha="right",
                xytext=(0, 4), textcoords="offset points")
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.axvline(2.7, color="#cccccc", lw=1, ls=":")
    for r in rows:
        c = COL["neurons"] if r["car"] == "NEURONS" else (COL["heads"] if r["car"] == "HEADS" else "#555555")
        ax.annotate(f"carrier:\n{r['car']}", (r["x"], 0.92), ha="center", fontsize=9, fontweight="bold", color=c)
        ax.annotate(f"band {r['band']}", (r["x"], -0.06), ha="center", fontsize=7.5, color="#777777")
        # paired head-neu delta (descriptive supplement)
        p = r["pr"]; sgn = "heads" if p[0] > 0 else "neurons"
        ax.annotate(f"paired Δ(h−n)={p[0]:+.2f}\n[{p[1]:+.2f},{p[2]:+.2f}]", (r["x"], -0.145), ha="center",
                    fontsize=6.6, color="#999999")
    ax.set_xticks(xpos); ax.set_xticklabels([m[0] for m in MODELS], fontsize=10)
    ax.set_ylabel("pooled Rec ceiling (fraction of eviction ΔNLL recoverable)")
    ax.set_ylim(-0.20, 1.04); ax.set_xlim(-0.6, xpos[-1] + 0.5)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eeeeee", lw=0.8)
    fig.suptitle("The carrier of the strongest-rival KV-eviction residual dissociates across models\n"
                 "all-neuron vs head ceiling (own native pool, own band, 95% CI); non-overlapping CI = carrier",
                 fontsize=12, y=1.02)
    fig.text(0.5, -0.10,
             "3 comparable models (Llama, Yi, Mistral): same strongest rival kvzip_plus, fp16, 4096 ctx, full "
             "arms+ceilings.   *Qwen EXPLORATORY & not pre-registered: weaker ea press, fp32, 2048 ctx, "
             "ceilings-only (V100-forced) — ceilings NOT comparable to the other three.",
             ha="center", fontsize=7.3, color="#666666", wrap=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(json.dumps({"saved": a.out, "carriers": {r["name"]: r["car"] for r in rows},
                      "paired_h_minus_n": {r["name"]: [round(x, 3) for x in r["pr"]] for r in rows}}, indent=1))


if __name__ == "__main__":
    main()
