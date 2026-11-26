"""Per-model mediation driver (M2): band pilot -> select band -> full curve -> curve_decide, all in one
server-side process (robust to ssh drops; nohup it). Runs the mediation module as subprocesses, picks the
band with the highest ceiling 95% lower bound (max of all-neuron and head ceiling), then the full k-scan curve
there, then the carrier verdict. Writes a STATUS line to <out>/driver_status.json at each step.

Usage (nohup on the server):
  python -m stark.paths.run_model_pilot --model 01-ai/Yi-1.5-9B-Chat --pools /workspace/cshsi/pools_yi \
     --dtype float16 --bands 12-15,24-27,36-39 --gpus 6,7,4 --out results/yi9 [--pilot_quota 8 --quota 20]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from stark.paths.phase1_decide import STRATA, _pooled, _winsor

PY = sys.executable
MED = [PY, "-m", "stark.paths.mediation"]
RIVAL = "fwe=kvzip_plus_0.875/masked_nonuniform"


def _status(out, **kw):
    kw["t"] = time.strftime("%H:%M:%S")
    json.dump(kw, open(os.path.join(out, "driver_status.json"), "w"), indent=1)
    print(json.dumps(kw), flush=True)


def _env(gpu):
    e = dict(os.environ)
    e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return e


def _run_band(a, band, gpu, out, quota, kgrid, rstar, logname):
    tag = band.replace(",", "-")
    cmd = MED + ["--model", a.model, "--tasks", "cwe,fwe", "--quota", str(quota), "--fit_quota", str(a.fit_quota),
                 "--k_grid", kgrid, "--r_star", str(rstar), "--half", "A", "--pool", "P", "--length", str(a.length),
                 "--pools", a.pools, "--model_dtype", a.dtype, "--band", band, "--rival_override", a.rival_override,
                 "--out", os.path.join(out, "band_" + tag)]
    if a.ceilings_only:
        cmd.append("--ceilings_only")
    lf = open(os.path.join(a.out, logname + "_" + tag + ".log"), "w")
    return subprocess.Popen(cmd, stdout=lf, stderr=lf, env=_env(gpu))


def _ceiling_lo(root_band, winsor=(-0.5, 1.5), floor_items=0.05):
    items = [json.load(open(f)) for f in glob.glob(os.path.join(root_band, "rec", "item_*.json"))]
    items = [it for it in items if STRATA.get(it["task"]) == "aggregation" and "rec_by_k" in it
             and abs(it["rec"].get("dNLL_ev", 0)) >= floor_items]
    if len(items) < 2:
        return None, len(items), None, None
    k = sorted(int(x) for x in items[0]["rec_by_k"])[-1]
    w = np.array([it["rec_by_k"][str(k)]["dNLL_ev"] for it in items], float)
    def lo(name):
        v = np.array([_winsor(it["rec_by_k"][str(k)].get(name), *winsor)
                      if it["rec_by_k"][str(k)].get(name) is not None else np.nan for it in items], float)
        n = len(items); idx = np.random.default_rng(0).integers(0, n, size=(5000, n))
        return float(np.nanquantile(_pooled(w, v, idx), 0.025))
    return max(lo("ceiling_all_neurons"), lo("ceiling_full_attn")), len(items), lo("ceiling_all_neurons"), lo("ceiling_full_attn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--pools", required=True)
    ap.add_argument("--dtype", default="float16"); ap.add_argument("--bands", required=True, help="comma list like 12,13,14,15 groups split by ;")
    ap.add_argument("--gpus", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pilot_quota", type=int, default=8); ap.add_argument("--quota", type=int, default=20)
    ap.add_argument("--fit_quota", type=int, default=4); ap.add_argument("--recovery_floor", type=float, default=0.10)
    ap.add_argument("--length", type=int, default=4096); ap.add_argument("--ceilings_only", action="store_true")
    ap.add_argument("--sequential", action="store_true", help="run bands one at a time (fp32 uses a whole GPU)")
    ap.add_argument("--rival_override", default=RIVAL, help="press override; use a no-backward press (ea) for fp32")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bands = a.bands.split(";")                     # e.g. "12,13,14,15;24,25,26,27;36,37,38,39"
    gpus = a.gpus.split(",")
    pilot_out = os.path.join(a.out, "pilot")

    # ---- band pilot (parallel) ----
    _status(a.out, step="band_pilot_launch", bands=bands, gpus=gpus, sequential=a.sequential)
    if a.sequential:                                               # fp32: one band at a time on gpus[0]
        for b in bands:
            _run_band(a, b, gpus[0], pilot_out, a.pilot_quota, "128", 128, "pilot").wait()
    else:
        procs = [_run_band(a, b, gpus[i % len(gpus)], pilot_out, a.pilot_quota, "128", 128, "pilot") for i, b in enumerate(bands)]
        for p in procs:
            p.wait()
    # ---- select band by max ceiling lo ----
    sel, best = None, -9.0
    cinfo = {}
    for b in bands:
        tag = b.replace(",", "-")
        lo, n, an, hd = _ceiling_lo(os.path.join(pilot_out, "band_" + tag))
        cinfo[tag] = {"best_ceiling_lo": lo, "n": n, "allneu_lo": an, "head_lo": hd}
        if lo is not None and lo > best:
            best, sel = lo, b
    _status(a.out, step="band_selected", selected=sel, best_ceiling_lo=best, per_band=cinfo)
    if sel is None:
        _status(a.out, step="ABORT", reason="no band produced evaluable items (model may not do the task)")
        return

    # ---- full curve on the selected band ----
    seltag = sel.replace(",", "-")
    _status(a.out, step="full_curve_launch", band=sel)
    p = _run_band(a, sel, gpus[0], a.out, a.quota, "16,32,64,128", 32, "curve")
    p.wait()

    # ---- decide ----
    from stark.paths import curve_decide as CD
    sys.argv = ["curve_decide", "--root", a.out, "--band", seltag, "--stratum", "aggregation",
                "--recovery_floor", str(a.recovery_floor), "--item_dnll_floor", "0.05", "--winsor=-0.5,1.5"]
    try:
        CD.main()
        v = json.load(open(os.path.join(a.out, "g3_phase2_verdict.json")))
        _status(a.out, step="DONE", selected_band=sel, carrier=v["H1_primary"].get("carrier"),
                verdict=v["VERDICT"], head_ceiling=v["H1_primary"]["ceiling_full_attn_HEAD"],
                allneu_ceiling=v["H1_primary"]["ceiling_all_neurons"], n=v["n_items"])
    except Exception as e:  # noqa: BLE001
        _status(a.out, step="DECIDE_ERROR", err=str(e))


if __name__ == "__main__":
    main()
