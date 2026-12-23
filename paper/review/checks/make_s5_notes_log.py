"""Build the Stage 5 per-edit log (markdown) from the structured agent logs.

Usage: python -I make_notes_log.py <repo_root> <out_md>
Inputs (committed under research/review/raw/): S5_editor_logs.json, S5_fix_logs.json, S5_propagation_logs.json
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT, OUT = sys.argv[1], sys.argv[2]
RAW = os.path.join(ROOT, "research", "review", "raw")
FILES = ["MASTER_RESEARCH_PLAN.md", "RECOMMENDED_DIRECTION.md", "EXPERIMENTAL_PLAN.md", "ARCHITECTURE.md",
         "RESEARCH_HYPOTHESES.md", "NOVELTY_AUDIT.md", "KV_CACHE_SOTA.md", "GOODFIRE_ANALYSIS.md",
         "PUBLICATION_STRATEGY.md"]


def cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def base(name):
    return name.replace("\\", "/").split("/")[-1]


editor = json.load(open(os.path.join(RAW, "S5_editor_logs.json"), encoding="utf-8"))
fixes = json.load(open(os.path.join(RAW, "S5_fix_logs.json"), encoding="utf-8"))
prop = json.load(open(os.path.join(RAW, "S5_propagation_logs.json"), encoding="utf-8"))

rows = {f: [] for f in FILES}
for f, r in editor.items():
    for e in r["edits"]:
        rows[base(f)].append(("1 editor", e))
for x in fixes.get("round1", []):
    for e in (x.get("fix") or {}).get("edits", []):
        rows[base(x["file"])].append(("2 review-fix", e))
for x in fixes.get("round2", []):
    for e in (x.get("fix") or {}).get("edits", []):
        rows[base(x["file"])].append(("3 cross-fix", e))
for x in prop.get("fixes", []):
    for e in x.get("edits", []):
        rows[base(x["file"])].append(("4 R18–R38", e))
for fname, label in [("S5_propagation2_logs.json", "5 R39–R50"), ("S5_propagation3_logs.json", "6 R51–R61")]:
    p2 = os.path.join(RAW, fname)
    if os.path.exists(p2):
        for x in json.load(open(p2, encoding="utf-8")).get("fixes", []):
            for e in x.get("edits", []):
                rows[base(x["file"])].append((label, e))

out = []
total = 0
for f in FILES:
    rs = rows[f]
    total += len(rs)
    out.append(f"<details><summary><code>{f}</code> — {len(rs)} logged edits</summary>\n")
    out.append("| Pass | Section | Change | Source | Verification |")
    out.append("|---|---|---|---|---|")
    for p, e in rs:
        out.append(f"| {p} | {cell(e['section'])} | {cell(e['change'])} | {cell(e['source'])} | {cell(e['verification'])} |")
    out.append("\n</details>\n")
open(OUT, "w", encoding="utf-8").write("\n".join(out))
print("rows:", total, {f: len(v) for f, v in rows.items()})
