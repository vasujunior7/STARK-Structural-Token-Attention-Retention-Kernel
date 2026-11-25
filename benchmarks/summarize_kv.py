"""Summarize kv_eval.py JSONL output into a markdown table with paired bootstrap CIs.

Columns: mean gold-answer NLL, NLL increase over full context, F1, "contains" accuracy, and the
paired difference in NLL against a reference policy (default chunk_global, the no-graph control)
with a 95% bootstrap interval. Negative = better than the reference.
"""
import argparse
import json
import random
import statistics as st


def boot_ci(diffs, iters=5000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def summarize(path, ref="chunk_global"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "results" in r]
    pols = list(rows[0]["results"].keys())
    lines = [f"**{path}**: {len(rows)} samples, {len(errors)} errors, "
             f"budget {rows[0]['results'][pols[-1]]['budget']}/{rows[0]['results'][pols[-1]]['n']} tokens (first sample)\n",
             f"| policy | NLL | dNLL vs full | median dNLL vs full | F1 | contains | dNLL vs {ref} [95% CI] | better than {ref} |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pols:
        nll = [r["results"][p]["nll"] for r in rows]
        dfull = [r["results"][p]["nll"] - r["results"]["full"]["nll"] for r in rows] if "full" in pols else [0]
        f1 = [r["results"][p].get("f1", float("nan")) for r in rows]
        con = [r["results"][p].get("contains", False) for r in rows]
        if ref in pols and p != ref:
            d = [r["results"][p]["nll"] - r["results"][ref]["nll"] for r in rows]
            lo, hi = boot_ci(d)
            wins = sum(x < -1e-6 for x in d)
            ties = sum(abs(x) <= 1e-6 for x in d)
            cmp = f"{st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]"
            wr = f"{wins}/{len(d)}" + (f" ({ties} tied)" if ties else "")
        else:
            cmp, wr = "ref", ""
        lines.append(f"| {p} | {st.mean(nll):.3f} | {st.mean(dfull):+.3f} | {st.median(dfull):+.3f} | {st.mean(f1):.3f} | "
                     f"{sum(con)/len(con):.1%} | {cmp} | {wr} |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ref", default="chunk_global")
    a = ap.parse_args()
    print("\n\n".join(summarize(p, a.ref) for p in a.paths))
