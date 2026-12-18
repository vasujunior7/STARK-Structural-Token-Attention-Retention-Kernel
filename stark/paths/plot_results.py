"""Central results figure: pooled Rec vs matched rank k, per arm (heads / neurons / PLS), for Llama (CONFIRMED)
and Mistral (NOT confirmed) side by side -> the model-dependence of MLP-neuron mediation. Reads the committed
pool-P aggregation rec files; recomputes the SIGNED pooled dNLL-weighted estimand (floor 0.05, winsor [-0.5,1.5])
with bootstrap CIs. No model, no GPU. Colorblind-safe (Okabe-Ito). Saves a PNG.

Usage: python -m stark.paths.plot_results --out results/figures/model_dependence.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from stark.paths.phase1_decide import STRATA, _pooled, _winsor

# Okabe-Ito colorblind-safe palette (the reference CVD-safe set for scientific figures)
COL = {"a_heads": "#0072B2", "b_neurons": "#D55E00", "d_pls": "#009E73"}
LAB = {"a_heads": "heads", "b_neurons": "neurons", "d_pls": "PLS"}
KS = [16, 32, 64, 128]


def load(root, band="18-21", stratum="aggregation", floor=0.05):
    items = []
    for f in glob.glob(os.path.join(root, f"band_{band}", "rec", "item_*.json")):
        it = json.load(open(f))
        if STRATA.get(it["task"]) != stratum or "rec_by_k" not in it:
            continue
        if abs(it["rec"].get("dNLL_ev", 0.0)) < floor:
            continue
        items.append(it)
    return items


def pooled_curve(items, arm, winsor=(-0.5, 1.5), B=10000, seed=0):
    n = len(items)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    full = np.arange(n)[None, :]
    pts, los, his = [], [], []
    for k in KS:
        w = np.array([it["rec_by_k"][str(k)]["dNLL_ev"] for it in items], float)
        v = np.array([_winsor(it["rec_by_k"][str(k)].get(arm), *winsor)
                      if it["rec_by_k"][str(k)].get(arm) is not None else np.nan for it in items], float)
        pts.append(float(_pooled(w, v, full)[0]))
        bs = _pooled(w, v, idx)
        los.append(float(np.nanquantile(bs, 0.025))); his.append(float(np.nanquantile(bs, 0.975)))
    return np.array(pts), np.array(los), np.array(his)


def panel(ax, items, title, floor=0.10):
    x = np.array(KS)
    for arm in ("a_heads", "b_neurons", "d_pls"):
        pt, lo, hi = pooled_curve(items, arm)
        ax.fill_between(x, lo, hi, color=COL[arm], alpha=0.15, linewidth=0)
        ax.plot(x, pt, color=COL[arm], lw=2, marker="o", ms=6, label=LAB[arm])
        ax.annotate(LAB[arm], (x[-1], pt[-1]), color=COL[arm], fontsize=10, fontweight="bold",
                    xytext=(8, 0), textcoords="offset points", va="center")
    ax.axhline(floor, color="#555555", lw=1, ls="--")
    ax.annotate("recovery floor 0.10", (x[0], floor), color="#555555", fontsize=8,
                xytext=(0, 4), textcoords="offset points")
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("matched rank  k"); ax.set_title(title, fontsize=11)
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_xlim(x[0] / 1.15, x[-1] * 1.9)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", default="results/g3_phase2")
    ap.add_argument("--mistral", default="results/mistral/g3_phase2")
    ap.add_argument("--out", default="results/figures/model_dependence.png")
    a = ap.parse_args()
    la, mi = load(a.llama), load(a.mistral)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    panel(axes[0], la, f"Llama-3.1-8B  (n={len(la)})  —  CONFIRMED")
    panel(axes[1], mi, f"Mistral-7B-v0.3  (n={len(mi)})  —  not confirmed")
    axes[0].set_ylabel("pooled Rec  (fraction of eviction ΔNLL recovered)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("MLP-neuron mediation of the KV-eviction residual is model-dependent\n"
                 "late-layer aggregation (18–21), pool P, pooled dNLL-weighted Rec ± 95% CI",
                 fontsize=12, y=1.02)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(json.dumps({"saved": a.out, "n_llama": len(la), "n_mistral": len(mi)}))


if __name__ == "__main__":
    main()
