"""Final figure: the CARRIER dissociation across models. For each model, the pooled all-neuron ceiling vs the
head (full-attn) ceiling at k=128 (95% CI) in that model's selected band on its native pool. The higher ceiling
names the carrier: neurons (Llama, Yi) vs heads (Mistral). Reads committed rec files; numpy+matplotlib, no GPU.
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
# (model label, rec-dir, band-tag, selected layer-band text)
MODELS = [
    ("Llama-3.1-8B", "results/llama_v2", "18-21", "18–21"),
    ("Yi-1.5-9B", "results/yi9/pilot", "36-37-38-39", "36–39"),
    ("Mistral-7B-v0.3", "results/mistral_v2", "18-21", "18–21"),
]


def ceil(root, tag, name, k=128, winsor=(-0.5, 1.5), B=10000):
    items = [json.load(open(f)) for f in glob.glob(os.path.join(root, "band_" + tag, "rec", "item_*.json"))]
    items = [it for it in items if STRATA.get(it["task"]) == "aggregation" and "rec_by_k" in it
             and abs(it["rec"].get("dNLL_ev", 0)) >= 0.05]
    w = np.array([it["rec_by_k"][str(k)]["dNLL_ev"] for it in items], float)
    v = np.array([_winsor(it["rec_by_k"][str(k)].get(name), *winsor)
                  if it["rec_by_k"][str(k)].get(name) is not None else np.nan for it in items], float)
    n = len(items); idx = np.random.default_rng(0).integers(0, n, size=(B, n)); full = np.arange(n)[None, :]
    bs = _pooled(w, v, idx)
    return float(_pooled(w, v, full)[0]), float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975)), n


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/figures/carrier_dissociation.png")
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(MODELS)); wbar = 0.36
    for j, (arm, dx, lab) in enumerate([("ceiling_all_neurons", -wbar/2, "all-neuron ceiling"),
                                        ("ceiling_full_attn", +wbar/2, "head ceiling (full attn)")]):
        col = COL["neurons"] if "neuron" in arm else COL["heads"]
        pts, los, his, ns = [], [], [], []
        for _, root, tag, _b in MODELS:
            p, lo, hi, n = ceil(root, tag, arm); pts.append(p); los.append(lo); his.append(hi); ns.append(n)
        ax.bar(x + dx, pts, wbar, color=col, label=lab,
               yerr=[np.array(pts) - np.array(los), np.array(his) - np.array(pts)],
               capsize=4, error_kw=dict(lw=1.2, ecolor="#444444"))
    ax.axhline(0.10, color="#555555", lw=1, ls="--")
    ax.annotate("recovery floor 0.10", (len(MODELS) - 0.5, 0.10), color="#555555", fontsize=8,
                ha="right", xytext=(0, 3), textcoords="offset points")
    ax.axhline(0, color="#cccccc", lw=0.8)
    # carrier labels
    carriers = ["NEURONS", "NEURONS", "HEADS"]
    for i, (name, root, tag, band) in enumerate(MODELS):
        ax.annotate(f"carrier:\n{carriers[i]}", (i, 0.80), ha="center", fontsize=9, fontweight="bold",
                    color=COL["neurons"] if carriers[i] == "NEURONS" else COL["heads"])
        ax.annotate(f"band {band}", (i, -0.06), ha="center", fontsize=7.5, color="#777777")
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in MODELS], fontsize=10)
    ax.set_ylabel("pooled Rec ceiling (fraction of eviction ΔNLL recoverable)")
    ax.set_ylim(-0.1, 0.92); ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    fig.suptitle("The carrier of the training-free KV-eviction residual is model-dependent\n"
                 "all-neuron vs head ceiling per model (own native pool, own band, 95% CI); higher bar = carrier",
                 fontsize=12, y=1.03)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(json.dumps({"saved": a.out}))


if __name__ == "__main__":
    main()
