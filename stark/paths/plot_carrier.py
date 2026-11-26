"""Final figure: the CARRIER of the training-free KV-eviction residual is MODEL-dependent. For each model, the
pooled all-neuron ceiling vs the head (full-attn) ceiling at k=128 (95% CI) in its selected band on its native
pool; the non-overlapping 95% CI names the carrier (neurons/heads), overlap=ambiguous. LEFT group: 3
protocol-matched models (same strongest rival kvzip_plus, fp16, 4096) -- a clean dissociation. RIGHT group
(hatched, ea press, depth-resolved): Qwen2.5-7B (fp32/2048, late band, both recover) next to Llama-ea at the
MATCHED late band (25-28) and at mid (18-21) -- Llama stays neuron-dominant at BOTH depths. Head ceilings rise
with depth in both models tested, so Qwen's high absolute head ceiling is partly a late-depth effect; a paired
supplement shows the Qwen-Llama difference persists at both bands but narrows with depth (report Sec 6.4).
Reads committed rec files; numpy+matplotlib, no GPU.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from stark.paths.phase1_decide import STRATA, _pooled, _winsor

COL = {"neurons": "#D55E00", "heads": "#0072B2"}  # Okabe-Ito (CVD-safe)
# (label, rec-dir, band-tag, band-text, k (None=flat 'rec'), group)  group: "matched" (kvzip_plus) | "ea"
MODELS = [
    ("Llama-3.1-8B", "results/llama_v2", "18-21", "18–21 (56–69%)", 128, "matched"),
    ("Yi-1.5-9B", "results/yi9/pilot", "36-37-38-39", "36–39 (75–83%)", None, "matched"),
    ("Mistral-7B-v0.3", "results/mistral_v2", "18-21", "18–21 (56–69%)", 128, "matched"),
    ("Qwen2.5-7B", "results/qwen_v2", "22-23-24-25", "22–25 (79–93%)", 128, "ea"),
    ("Llama·ea late", "results/llama_ctrl_ea2048_late", "25-26-27-28", "25–28 (78–91%)", 128, "ea"),
    ("Llama·ea mid", "results/llama_ctrl_ea2048", "18-19-20-21", "18–21 (56–69%)", 128, "ea"),
]
WIN = (-0.5, 1.5)


def _recs(root, tag, k):
    out = []
    for f in glob.glob(os.path.join(root, "band_" + tag, "rec", "item_*.json")):
        it = json.load(open(f))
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
    w = np.array([r["dNLL_ev"] for r in recs], float)
    h = np.array([_winsor(r.get("ceiling_full_attn"), *WIN) if r.get("ceiling_full_attn") is not None else np.nan for r in recs], float)
    nn = np.array([_winsor(r.get("ceiling_all_neurons"), *WIN) if r.get("ceiling_all_neurons") is not None else np.nan for r in recs], float)
    n = len(recs); idx = np.random.default_rng(0).integers(0, n, size=(B, n)); full = np.arange(n)[None, :]
    d = _pooled(w, h, idx) - _pooled(w, nn, idx)
    return float(_pooled(w, h, full)[0] - _pooled(w, nn, full)[0]), float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))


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
    from matplotlib.patches import Patch
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/figures/carrier_dissociation.png")
    a = ap.parse_args()

    xpos = [0.0, 1.0, 2.0, 3.4, 4.4, 5.4]   # 3 matched | gap | 3 ea (Qwen, Llama-ea late, Llama-ea mid)
    wbar = 0.36
    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    rows = []
    for (name, root, tag, band, k, grp), x in zip(MODELS, xpos):
        recs = _recs(root, tag, k)
        an = _ci(recs, "ceiling_all_neurons"); hd = _ci(recs, "ceiling_full_attn")
        pr = _paired(recs); car = _carrier(an, hd)
        rows.append(dict(name=name, band=band, x=x, grp=grp, n=len(recs), an=an, hd=hd, pr=pr, car=car))
        hatch = None if grp == "matched" else "///"
        edge = "white" if grp == "matched" else "#333333"
        ax.bar(x - wbar / 2, an[0], wbar, color=COL["neurons"], hatch=hatch, edgecolor=edge,
               yerr=[[an[0] - an[1]], [an[2] - an[0]]], capsize=4, error_kw=dict(lw=1.2, ecolor="#444444"))
        ax.bar(x + wbar / 2, hd[0], wbar, color=COL["heads"], hatch=hatch, edgecolor=edge,
               yerr=[[max(hd[0] - hd[1], 0)], [max(hd[2] - hd[0], 0)]], capsize=4, error_kw=dict(lw=1.2, ecolor="#444444"))
    ax.axhline(0.10, color="#555555", lw=1, ls="--")
    ax.annotate("recovery floor 0.10", (2.62, 0.10), color="#555555", fontsize=8, ha="right",
                xytext=(0, 4), textcoords="offset points")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(2.7, color="#cccccc", lw=1, ls=":")
    ax.annotate("ea press (depth-resolved) →", (4.4, 1.0), ha="center", fontsize=8.5, color="#777777", style="italic")
    for r in rows:
        c = COL["neurons"] if r["car"] == "NEURONS" else (COL["heads"] if r["car"] == "HEADS" else "#555555")
        ax.annotate(f"carrier:\n{r['car']}", (r["x"], 0.905), ha="center", fontsize=9, fontweight="bold", color=c)
        ax.annotate(r['band'], (r["x"], -0.085), ha="center", fontsize=6.8, color="#777777")
        p = r["pr"]
        ax.annotate(f"paired Δ(h−n)={p[0]:+.2f}\n[{p[1]:+.2f},{p[2]:+.2f}]", (r["x"], -0.175), ha="center",
                    fontsize=6.6, color="#999999")
    ax.set_xticks(xpos); ax.set_xticklabels([m[0] for m in MODELS], fontsize=9.5)
    ax.set_ylabel("pooled Rec ceiling (fraction of eviction ΔNLL recoverable)")
    ax.set_ylim(-0.24, 1.06); ax.set_xlim(-0.6, xpos[-1] + 0.5)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.legend(handles=[Patch(color=COL["neurons"], label="all-neuron ceiling"),
                       Patch(color=COL["heads"], label="head ceiling (full attn)"),
                       Patch(facecolor="#bbbbbb", hatch="///", edgecolor="#333333", label="ea press (exploratory)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5, ncol=3)
    fig.suptitle("What carries the training-free KV-eviction residual is model-dependent (press- & depth-controlled)\n"
                 "all-neuron vs head ceiling (own native pool, own band, 95% CI); non-overlapping CI = carrier",
                 fontsize=12, y=1.02)
    fig.text(0.5, -0.13,
             "Left: 3 protocol-matched models (strongest rival kvzip_plus, fp16, 4096) — a clean dissociation "
             "(Llama/Yi neurons, Mistral heads).   Right (ea press, depth-resolved control): at MATCHED late depth "
             "(~79–91%) Qwen recovers via BOTH (ambiguous by the pre-set rule) while Llama·ea stays NEURON-dominant "
             "at both depths. Head ceilings rise with depth in both models tested (Llama head −0.01→0.27 mid→late), "
             "so Qwen's high absolute head ceiling is partly a late-depth effect. A paired supplement (descriptive) "
             "shows the Qwen−Llama difference persists at both bands (Δ +0.70 mid, +0.16 late, CIs exclude 0) but "
             "narrows with depth. Qwen exploratory / not pre-registered; absolute ceilings not comparable (report §6.4).",
             ha="center", fontsize=7.0, color="#666666", wrap=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(json.dumps({"saved": a.out, "carriers": {r["name"]: r["car"] for r in rows},
                      "paired_h_minus_n": {r["name"]: [round(x, 3) for x in r["pr"]] for r in rows}}, indent=1))


if __name__ == "__main__":
    main()
