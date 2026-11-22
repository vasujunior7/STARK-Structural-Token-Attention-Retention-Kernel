"""Compare the fp16 and fp32 runs of the G0 fp16-vs-fp32 check (same 50 RULER-4k items, full cache).

Usage: python compare_fp16_fp32.py --root results/fp16_fp32
Reports: mean of the sub-task string_match in each precision, their difference, and how many generated
answers are identical. Reported result (2026-11-22): 93.47 vs 93.47, difference 0.00, 50/50 identical.
The G0 tolerance is max(1.0, |difference| + 1.0), capped at 2.0 (configs/gates.yaml G0_harness.pass).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os


def load(root: str, prec: str):
    m = json.load(open(glob.glob(os.path.join(root, prec, "*", "metrics.json"))[0]))
    sub = {k: v["string_match"] for k, v in m.items() if isinstance(v, dict) and "string_match" in v}
    rows = list(csv.DictReader(open(glob.glob(os.path.join(root, prec, "*", "predictions.csv"))[0], encoding="utf-8")))
    return sum(sub.values()) / len(sub), sub, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/fp16_fp32")
    a = ap.parse_args()
    m16, s16, r16 = load(a.root, "fp16")
    m32, s32, r32 = load(a.root, "fp32")
    col = "predicted_answer" if "predicted_answer" in r16[0] else [c for c in r16[0] if "pred" in c][0]
    same = sum(x[col].strip() == y[col].strip() for x, y in zip(r16, r32))
    d = m16 - m32
    out = {"fp16_mean": round(m16, 2), "fp32_mean": round(m32, 2), "difference": round(d, 2),
           "identical_answers": f"{same}/{len(r16)}", "g0_tolerance": min(max(1.0, abs(d) + 1.0), 2.0),
           "per_subtask_fp16_fp32": {k: (s16[k], s32[k]) for k in s16}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
