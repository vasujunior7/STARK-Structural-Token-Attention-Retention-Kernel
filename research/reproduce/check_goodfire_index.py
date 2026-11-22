"""Reproduce the Goodfire Neuron Communities facts cited in the reports.

Claims checked (GOODFIRE_ANALYSIS.md, S4 App. D, S5 §2.4b, FINAL_SUMMARY.md):
  * 1,941 released communities; 34 of class "retrieval" (retrieval and computation);
  * coverage 10.3 / 8.7 / 3.3 % (any / >= 4 / >= 12 layers);
  * only two communities named as copy units: 180900 (L23-27, 7 neurons, 135 prompts) and
    224555 (main span L17-23, 24 neurons, 43 prompts; whole community 44 neurons over L15-29);
  * 1,842 of 1,941 example prompts are cut; model field "Llama-3.1-8B".
Usage: python -I check_goodfire_index.py [--index index.json]   (downloads the release if no file is given)
Exit 0 only if every stated value matches; a planted wrong value must be caught (failure control).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import urllib.request

URL = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/index.json"


def load(path: str | None) -> dict:
    if path:
        return json.load(open(path, encoding="utf-8"))
    req = urllib.request.Request(URL, headers={"User-Agent": "research-check/0.1", "Accept-Encoding": "gzip"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    return json.loads(raw)


def facts(d: dict) -> dict:
    comms = d["communities"]
    by_id = {c["id"]: c for c in comms}
    copy_named = sorted(c["id"] for c in comms if c["class"] == "retrieval" and c["name"].lower().startswith("copy"))
    c1, c2 = by_id["180900"], by_id["224555"]
    return {
        "n_communities": len(comms),
        "n_retrieval_class": sum(c["class"] == "retrieval" for c in comms),
        "coverage": [d["stats"]["coverage_any"], d["stats"]["coverage_4"], d["stats"]["coverage_12"]],
        "copy_named_ids": copy_named,
        "180900": [c1["layer_min"], c1["layer_max"], c1["n_neurons"], c1["n_prompts"]],
        "224555_main": [c2["layer_min"], c2["layer_max"], c2["n_neurons"], c2["n_prompts"]],
        "224555_total": [c2["total"]["layer_min"], c2["total"]["layer_max"], c2["total"]["n_neurons"]],
        "n_examples_cut": sum(bool(c.get("example", {}).get("cut")) for c in comms),
        "model": d["model"],
    }


STATED = {
    "n_communities": 1941, "n_retrieval_class": 34, "coverage": [10.3, 8.7, 3.3],
    "copy_named_ids": ["180900", "224555"], "180900": [23, 27, 7, 135], "224555_main": [17, 23, 24, 43],
    "224555_total": [15, 29, 44], "n_examples_cut": 1842, "model": "Llama-3.1-8B",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index")
    a = ap.parse_args()
    f = facts(load(a.index))
    bad = [k for k, v in STATED.items() if f.get(k) != v]
    for k in STATED:
        print(f"{k}: computed {f.get(k)}  stated {STATED[k]}  {'OK' if k not in bad else 'MISMATCH'}")
    planted = dict(STATED, n_retrieval_class=35)                 # failure control
    caught = [k for k, v in planted.items() if f.get(k) != v] == ["n_retrieval_class"]
    print("CONTROL planted wrong value caught:", caught)
    return 0 if (not bad and caught) else 1


if __name__ == "__main__":
    sys.exit(main())
