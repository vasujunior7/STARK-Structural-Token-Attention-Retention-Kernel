"""Does Louvain actually find multi-chunk "episodes" on real attention?

For each sample: prefill once, build SubKV's chunk graph at several edge thresholds, and report
graph density, community count and sizes, and whether SubKV's kept set is identical to the
plain chunk baseline (ChunkTopK, score="global"), which uses the same chunk importance without
any graph. Prefill only, no generation, so it is cheap.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.data import load_samples, truncate_context  # noqa: E402
from benchmarks.kv_eval import build_prompt_ids  # noqa: E402
from eviction.chunk_topk import ChunkTopKEviction  # noqa: E402
from subkv.community import CommunityDetector  # noqa: E402
from subkv.evict import SubKVEviction  # noqa: E402
from subkv.graph import SubKVGraph  # noqa: E402


def analyse(attn, importance, protected, budget, taus, chunk=32):
    n = attn.shape[0]
    out = {}
    chunk_kept = ChunkTopKEviction(chunk_size=chunk, score="global").select_tokens_to_keep(
        importance, budget, protected_indices=protected, attn_matrix=attn)
    for tau in taus:
        g = SubKVGraph(chunk_size=chunk, edge_threshold=tau).build(attn)
        comms = CommunityDetector().detect_episodes(g)
        sizes = sorted((len(c) for c in comms), reverse=True)
        sub_kept = SubKVEviction(chunk_size=chunk, edge_threshold=tau).select_tokens_to_keep(
            importance, budget, protected_indices=protected, attn_matrix=attn)
        same = set(sub_kept.tolist()) == set(chunk_kept.tolist())
        out[str(tau)] = {"chunks": g.G.number_of_nodes(), "edges": g.G.number_of_edges(),
                         "isolated": sum(1 for v in g.G.nodes if g.G.degree(v) == 0),
                         "communities": len(comms), "sizes_top5": sizes[:5],
                         "singletons": sum(1 for s in sizes if s == 1),
                         "subkv_equals_chunk": same,
                         "jaccard": len(set(sub_kept.tolist()) & set(chunk_kept.tolist())) /
                                    len(set(sub_kept.tolist()) | set(chunk_kept.tolist()))}
    # chunk-level attention statistics, to see where tau sits
    c = n // chunk
    ca = attn[:c * chunk, :c * chunk].reshape(c, chunk, c, chunk).mean(dim=(1, 3))
    off = ca[~torch.eye(c, dtype=torch.bool)]
    off = off[off > 0]
    out["chunk_attn_quantiles"] = [round(float(q), 5) for q in torch.quantile(off, torch.tensor([0.5, 0.9, 0.99]))]
    return out


def main():
    from engine.model_wrapper import ModelWrapper

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Thinking-2507")
    ap.add_argument("--task", default="hotpotqa")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--taus", default="0.02,0.005,0.002,0.001")
    ap.add_argument("--max-context-tokens", type=int, default=2000)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    taus = [float(t) for t in args.taus.split(",")]

    w = ModelWrapper(args.model, dtype=torch.bfloat16 if args.load_in_4bit else None, load_in_4bit=args.load_in_4bit)
    rows = load_samples(args.task, args.samples, 0, "random", args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for item in rows:
            ctx = truncate_context(w.tokenizer, item["context"], args.max_context_tokens)
            ids, n_prefix = build_prompt_ids(w.tokenizer, args.task, ctx, item["input"])
            pre = w.prefill(ids[:-1])
            n = ids.numel() - 1
            rec = {"idx": item["_idx"], "n": n,
                   **analyse(pre["attn_matrix"], pre["importance"], torch.arange(n_prefix, n), int(args.budget * n), taus)}
            del pre
            torch.cuda.empty_cache()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(item["_idx"], {t: (rec[t]["communities"], rec[t]["subkv_equals_chunk"]) for t in map(str, taus)},
                  rec["chunk_attn_quantiles"], flush=True)


if __name__ == "__main__":
    main()
