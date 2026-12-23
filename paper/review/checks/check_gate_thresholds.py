"""Check that every numeric threshold in configs/gates.yaml v1 survives in the current version.

Usage: python -I research/review/checks/check_gate_thresholds.py <repo_root> [v1_commit]
Every numeric leaf of v1 must be (a) present unchanged (same leaf name and value; known renames
allowed) outside `retired:`, or (b) kept in `retired:` with the same value. Anything else is an
unflagged change and fails. Failure control: the same check is run on a copy of the current file
with one v1 threshold silently altered; it must report exactly that leaf.
Exit 0 only if the real check passes and the control fails as it should.
"""
import copy
import subprocess
import sys

import yaml

sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]
V1 = sys.argv[2] if len(sys.argv) > 2 else "7a17be4"
RENAMES = {"kvzip_0.88": "kvzip_0.875"}
SKIP = {"version"}

v1 = yaml.safe_load(subprocess.run(["git", "-C", ROOT, "show", f"{V1}:configs/gates.yaml"],
                                   capture_output=True, text=True, encoding="utf-8").stdout)
cur = yaml.safe_load(open(f"{ROOT}/configs/gates.yaml", encoding="utf-8"))


def leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(node, list) and node and all(isinstance(x, (int, float)) for x in node):
        yield path, tuple(node)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, node


def classify(v1doc, curdoc):
    live = {}
    ret = {}
    for path, val in leaves(curdoc):
        target = ret if path and path[0] == "retired" else live
        target.setdefault(path[-1], set()).add(val)
    rows, bad = [], []
    for path, val in leaves(v1doc):
        name = path[-1]
        if name in SKIP:
            continue
        name2 = RENAMES.get(name, name)
        if val in live.get(name, set()) or val in live.get(name2, set()):
            rows.append((path, val, "unchanged"))
        elif val in ret.get(name, set()) or val in ret.get(name2, set()):
            rows.append((path, val, "retired (kept in retired:)"))
        else:
            rows.append((path, val, "CHANGED, NOT FLAGGED"))
            bad.append(path)
    return rows, bad


rows, bad = classify(v1, cur)
for path, val, status in rows:
    print(f"{'/'.join(path)} = {val}: {status}")
print(f"\nv1 numeric leaves: {len(rows)}; unflagged changes: {len(bad)}")

planted = copy.deepcopy(cur)
planted["gates"]["G1_oracle"]["pass"]["first_order_vs_exact_spearman_min"] = 0.6  # silent change
_, bad_ctrl = classify(v1, planted)
caught = bad_ctrl == [("gates", "G1_oracle", "pass", "first_order_vs_exact_spearman_min")]
print("CONTROL silent change caught:", caught)
sys.exit(0 if (not bad and caught) else 1)
