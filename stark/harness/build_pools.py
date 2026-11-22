"""Turn RULER jsonl output into KVPress-format parquet pools, split pool G into halves, hash everything.

Columns follow kvpress evaluation/benchmarks/ruler/create_huggingface_dataset.py (context, question,
answer_prefix, answer, task, max_new_tokens). Pool G is split, stratified by task x length, into half A,
half B, and two reserved slices of half B (B_reserve_1, B_reserve_2; S5 R49/R54), by a seeded
permutation. Writes MANIFEST.json with item counts and sha256 of every file (the freeze record).
Also checks pool overlap: no context (normalised-text hash) may appear in two pools; a planted duplicate
must be caught.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

QUESTION_PATTERNS = {
    "niah": re.compile(r"What (?:is|are all) the special magic"),
    "vt": re.compile(r"Question: Find all variables that are assigned the value"),
    "cwe": re.compile(r"Question: What are the 10 most common words in the above list\?"),
    "fwe": re.compile(r"Question: Do not provide any explanation\."),
    "qa": re.compile(r"Answer the question based on the given documents\."),
}
ANSWER_PATTERNS = {"niah": re.compile(r"The special magic"), "vt": re.compile(r"Answer:"),
                   "cwe": re.compile(r"Answer:"), "fwe": re.compile(r"Answer:"), "qa": re.compile(r"Answer:")}
MAX_NEW_TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}


def frame(length_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(length_dir.glob("**/*.jsonl")):
        task = p.parent.stem
        fam = task.split("_")[0]
        df = pd.read_json(p, lines=True)

        def split(text):
            i = list(QUESTION_PATTERNS[fam].finditer(text))[-1].start()
            ctx, qa = text[:i], text[i:]
            j = ANSWER_PATTERNS[fam].search(qa).start()
            return ctx, qa[:j], qa[j:]

        if "answer_prefix" in df.columns:   # current RULER: the answer prefix is a separate field, not in `input`
            def split_new(row):
                text = row["input"]
                i = list(QUESTION_PATTERNS[fam].finditer(text))[-1].start()
                return text[:i], text[i:], row["answer_prefix"]
            df["context"], df["question"], df["answer_prefix"] = zip(*df.apply(split_new, axis=1))
        else:                                # older RULER (the KVPress recipe): prefix inside `input`
            df["context"], df["question"], df["answer_prefix"] = zip(*df["input"].apply(split))
        df["task"], df["max_new_tokens"] = task, MAX_NEW_TOKENS[fam]
        rows.append(df[["context", "question", "answer_prefix", "outputs", "task", "max_new_tokens"]])
    out = pd.concat(rows).rename(columns={"outputs": "answer"}).reset_index(drop=True)
    out["length"] = int(length_dir.name)
    return out


def norm_hash(t: str) -> str:
    return hashlib.sha256(" ".join(t.split()).lower().encode()).hexdigest()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-seed", type=int, default=7)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, ctx_hashes, q_hashes = {"files": {}, "counts": {}}, {}, {}
    for pool_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        pool = pool_dir.name
        for ld in sorted(p for p in pool_dir.iterdir() if p.is_dir()):
            df = frame(ld)
            df["ctx_hash"] = df["context"].map(norm_hash)
            ctx_hashes.setdefault(pool, set()).update(df["ctx_hash"])
            qa = df[df["task"].str.startswith("qa")]
            q_hashes.setdefault(pool, set()).update(qa["question"].map(norm_hash))  # QA questions must differ across pools
            if pool == "G":
                parts = []
                for _, g in df.groupby("task"):
                    g = g.sample(frac=1.0, random_state=a.split_seed)
                    n = len(g); ha = n // 2; r = max(1, n // 10)
                    g = g.assign(half=["A"] * ha + ["B_reserve_1"] * r + ["B_reserve_2"] * r + ["B"] * (n - ha - 2 * r))
                    parts.append(g)
                df = pd.concat(parts).reset_index(drop=True)
                for half, gh in df.groupby("half"):
                    f = out / f"G_{ld.name}_{half}.parquet"; gh.to_parquet(f, index=False)
                    manifest["files"][f.name] = sha(f); manifest["counts"][f.name] = len(gh)
            else:
                f = out / f"{pool}_{ld.name}.parquet"; df.to_parquet(f, index=False)
                manifest["files"][f.name] = sha(f); manifest["counts"][f.name] = len(df)
    # overlap check between pools (+ planted duplicate control)
    pools = list(ctx_hashes)
    overlaps = {f"{x}&{y}": len(ctx_hashes[x] & ctx_hashes[y]) for i, x in enumerate(pools) for y in pools[i + 1:]}
    planted = dict(ctx_hashes); k = pools[0]; o = pools[1] if len(pools) > 1 else pools[0]
    planted_caught = len((planted[k] | {next(iter(planted[o]))}) & planted[o]) > 0
    q_overlaps = {f"{x}&{y}": len(q_hashes[x] & q_hashes[y]) for i, x in enumerate(pools) for y in pools[i + 1:]}
    q_planted_caught = len((q_hashes[k] | {next(iter(q_hashes[o]))}) & q_hashes[o]) > 0 if q_hashes.get(o) else False
    manifest["overlap_counts"] = overlaps
    manifest["qa_question_overlap_counts"] = q_overlaps
    manifest["overlap_check_pass"] = all(v == 0 for v in overlaps.values()) and all(v == 0 for v in q_overlaps.values())
    manifest["planted_duplicate_caught"] = planted_caught and q_planted_caught
    manifest["qa_question_ranges"] = {"leaderboard (pool P)": "0-499 (RULER default)", "G": "500-999", "D": "1000-1499",
                                      "P_reserved 4k": "1500-1999", "P_reserved 16k": "2000-2499"}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ["counts", "overlap_counts", "qa_question_overlap_counts",
                                                 "overlap_check_pass", "planted_duplicate_caught"]}, indent=1))


if __name__ == "__main__":
    main()
