"""Recompute KVPress leaderboard cells (RULER-4k, Llama-3.1-8B-Instruct) from raw metrics.json.

Mean of the 13 sub-task string_match values, as in NOTES.md (2026-11-20). Prints the Space commit.
"""
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
API = "https://huggingface.co/api/spaces/nvidia/kvpress-leaderboard"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-check/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), r.headers


info = json.loads(get(API)[0])
sha = info.get("sha")
print("Space commit:", sha)

paths, url = [], f"{API}/tree/main?recursive=true&limit=1000"
while url:
    body, headers = get(url)
    paths += [x["path"] for x in json.loads(body)]
    link = headers.get("Link") or ""
    url = link[link.find("<") + 1:link.find(">")] if 'rel="next"' in link else None
metrics = [p for p in paths if p.endswith("metrics.json") and "llama-3.1-8b" in p.lower() and "ruler__4096" in p]
print("Llama RULER-4k metrics files:", len(metrics))

WANT = ["no_press", "expected_attention__0.75", "expected_attention__0.88", "lukv__0.75", "lukv__0.88",
        "kvzip__0.88", "kvzip__0.94", "kvzip_plus__0.88", "kvzip_plus__0.94", "duo_attention__0.75",
        "duo_attention__0.88", "duo_attention_on_the_fly__0.75", "snapkv__0.50"]
SUB = ["niah_single_3", "niah_multikey_3", "cwe", "qa_1"]
for w in WANT:
    hits = [p for p in metrics if f"__{w}/" in p or p.split("__")[-1].startswith(w)]
    hits = [p for p in metrics if ("__" + w + "/") in p] or [p for p in metrics if w == "no_press" and "no_press" in p]
    if not hits:
        print(f"{w}: not found")
        continue
    for p in hits:
        raw = get(f"https://huggingface.co/spaces/nvidia/kvpress-leaderboard/resolve/{sha}/{p}")[0]
        m = json.loads(raw)
        vals = {}
        for k, v in m.items():
            if isinstance(v, dict) and "string_match" in v:
                vals[k] = v["string_match"]
        mean = sum(vals.values()) / len(vals) if vals else float("nan")
        sub = " ".join(f"{s}={vals.get(s, float('nan')):.2f}" for s in SUB)
        print(f"{w}: n_subtasks={len(vals)} mean={mean:.2f} | {sub} | {p}")


# ---- assertion block (added 2026-11-21): the plan's stated values must match the recomputation ----
STATED = {  # value stated in configs/gates.yaml and the plan documents
    "no_press": 95.69, "expected_attention__0.75": 75.94, "expected_attention__0.88": 45.13,
    "lukv__0.75": 95.06, "lukv__0.88": 91.83, "kvzip__0.88": 92.80, "kvzip__0.94": 74.37,
    "kvzip_plus__0.88": 93.35, "kvzip_plus__0.94": 74.16, "duo_attention__0.75": 73.20,
    "duo_attention__0.88": 26.50, "duo_attention_on_the_fly__0.75": 93.71, "snapkv__0.50": 69.66,
}


def check(recomputed, stated, tol=0.005):
    return [k for k, v in stated.items() if k not in recomputed or abs(recomputed[k] - v) > tol]


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--assert":
    rec = {}
    for w in WANT:
        hits = [p for p in metrics if ("__" + w + "/") in p] or [p for p in metrics if w == "no_press" and "no_press" in p]
        if hits:
            m = json.loads(get(f"https://huggingface.co/spaces/nvidia/kvpress-leaderboard/resolve/{sha}/{hits[0]}")[0])
            vals = [v["string_match"] for v in m.values() if isinstance(v, dict) and "string_match" in v]
            rec[w] = round(sum(vals) / len(vals), 2)
    bad = check(rec, STATED)
    planted = {**STATED, "lukv__0.88": 91.93}  # failure control: a wrong stated value must be caught
    caught = check(rec, planted) == ["lukv__0.88"]
    print("MISMATCHES:", bad, "| planted control caught:", caught)
    sys.exit(0 if (not bad and caught) else 1)
