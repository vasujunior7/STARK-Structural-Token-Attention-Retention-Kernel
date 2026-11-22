"""G0_harness check (configs/gates.yaml): compare V100 fp16 cells with the leaderboard reference cells.

Usage: python -m stark.analysis.g0_check --results results/g0 [--fp16-fp32-diff X]

Rule (gates.yaml G0_harness.pass): each cell within ±1.0 point, or within the fp16-vs-fp32 difference
plus 1.0 if that is larger, capped at 2.0; LU-KV + EA sub-task floors met. Until the fp16-vs-fp32
difference is measured, the strict ±1.0 tolerance is applied (and the 2.0 cap is reported).
Planted fault (must be flagged): the question-visible SnapKV cell scored against the hidden reference.
Only aggregate scores are printed; per-item predictions stay sealed (G0 carve-out).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import yaml

DIRS = {  # gates.yaml reference key -> leaderboard-style result dir suffix
    "no_press": "no_press__0.00", "snapkv_0.50_hidden": "snapkv__0.50", "snapkv_0.50_visible": "snapkv__0.50__query_aware",
    "expected_attention_0.75": "expected_attention__0.75", "expected_attention_0.875": "expected_attention__0.88",
    "lukv_ea_0.75": "lukv__0.75", "lukv_ea_0.875": "lukv__0.88", "kvzip_0.875": "kvzip__0.88",
    "kvzip_plus_0.875": "kvzip_plus__0.88",
}
PREFIX = "ruler__4096__meta-llama--Llama-3.1-8B-Instruct__"


def load(results: str, suffix: str):
    paths = glob.glob(os.path.join(results, PREFIX + suffix, "metrics.json")) + \
        glob.glob(os.path.join(results, PREFIX + suffix, "*", "metrics.json"))
    if not paths:
        return None
    m = json.load(open(sorted(paths)[-1], encoding="utf-8"))
    sub = {k: v["string_match"] for k, v in m.items() if isinstance(v, dict) and "string_match" in v}
    return sum(sub.values()) / len(sub), sub


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/g0")
    ap.add_argument("--gates", default="configs/gates.yaml")
    ap.add_argument("--fp16-fp32-diff", type=float, default=None)
    a = ap.parse_args()
    g0 = yaml.safe_load(open(a.gates, encoding="utf-8"))["gates"]["G0_harness"]
    ref, floors = g0["reference_cells"], g0["subtask_floors"]
    tol = 1.0 if a.fp16_fp32_diff is None else min(max(1.0, a.fp16_fp32_diff + 1.0), 2.0)
    rows, ok_all, missing = [], True, []
    for key, suffix in DIRS.items():
        r = load(a.results, suffix)
        if r is None:
            missing.append(key)
            continue
        mean, sub = r
        d = mean - ref[key]
        ok = abs(d) <= tol
        fl = floors.get(key)
        fl_ok = all(sub.get(t, -1) >= v for t, v in fl.items()) if fl else True
        ok_all &= ok and fl_ok
        rows.append({"cell": key, "v100_fp16": round(mean, 2), "leaderboard": ref[key], "diff": round(d, 2),
                     "within_tol": ok, "within_cap_2.0": abs(d) <= 2.0,
                     "subtask_floors": (None if not fl else {t: sub.get(t) for t in fl}), "floors_ok": fl_ok,
                     "niah_single_3": sub.get("niah_single_3"), "niah_multikey_3": sub.get("niah_multikey_3"),
                     "cwe": sub.get("cwe"), "qa_1": sub.get("qa_1")})
    vis = load(a.results, DIRS["snapkv_0.50_visible"])
    planted = None
    if vis is not None:
        planted = {"visible_vs_hidden_reference_diff": round(vis[0] - ref["snapkv_0.50_hidden"], 2),
                   "flagged": abs(vis[0] - ref["snapkv_0.50_hidden"]) > tol}
    out = {"tolerance_used": tol, "tolerance_basis": "strict ±1.0 (fp16-vs-fp32 diff not yet measured)"
           if a.fp16_fp32_diff is None else f"fp16-fp32 diff {a.fp16_fp32_diff}", "cells": rows,
           "missing_cells": missing, "planted_fault_question_visible": planted,
           "g0_verdict": ("incomplete" if missing else ("PASS" if ok_all and planted and planted["flagged"] else "FAIL"))}
    print(json.dumps(out, indent=1))
    with open(os.path.join(a.results, "g0_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
