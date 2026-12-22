"""Run KVPress's own evaluation/evaluate.py on V100 with the B0 fixes (ARCHITECTURE B1/B2; S3 §1).

Usage:
    python -m stark.harness.kvpress_eval --kvpress /workspace/cshsi/kvpress -- \
        --dataset ruler --data_dir 4096 --model meta-llama/Llama-3.1-8B-Instruct \
        --press_name snapkv --compression_ratio 0.5 --output_dir results/g0 --device cuda:0

What it adds to the unmodified KVPress script:
  1. patches transformers' use_gqa_in_sdpa -> False, so K/V are expanded with repeat_kv (B0 A2);
  2. runs everything inside an efficient-only SDPA context, so a silent math fallback raises (B0 A1);
  3. forces fp16 + sdpa via --model_kwargs unless the caller sets them (V100 has no native bf16).
It records the kvpress commit, torch/transformers versions and the patch state in run_env.json.
"""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys


def main() -> None:
    argv = sys.argv[1:]
    kvpress_dir = argv[argv.index("--kvpress") + 1]
    rest = argv[argv.index("--") + 1:]
    if "--model_kwargs" not in rest:
        rest += ["--model_kwargs", '{"dtype": "float16", "attn_implementation": "sdpa"}']

    import torch
    import transformers
    import transformers.integrations.sdpa_attention as sa
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sa.use_gqa_in_sdpa = lambda *a, **k: False

    # On the shared host other users' jobs can grab memory on our card after we start (G0 OOMs,
    # 2026-11-21). Reserve it in PyTorch's caching allocator up front; it is reused by our own
    # allocations and never returned while this process runs. Set via STARK_RESERVE_GB (0 = off).
    reserve_gb = float(os.environ.get("STARK_RESERVE_GB", "0"))
    if reserve_gb > 0:
        blk = torch.empty(int(reserve_gb * 2**30), dtype=torch.uint8, device="cuda:0")
        del blk  # memory stays reserved by the allocator
        print(f"[stark] reserved {torch.cuda.memory_reserved(0) / 2**30:.1f} GiB on this card")
    commit = subprocess.run(["git", "-C", kvpress_dir, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    env = {"kvpress_commit": commit, "torch": torch.__version__, "transformers": transformers.__version__,
           "use_gqa_in_sdpa_patched": True, "sdpa_backend": "EFFICIENT_ATTENTION only", "argv": rest,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    out_dir = rest[rest.index("--output_dir") + 1] if "--output_dir" in rest else ""
    if not os.path.isabs(out_dir):
        sys.exit("--output_dir must be an absolute path (the script runs from kvpress/evaluation)")
    os.makedirs(out_dir, exist_ok=True)
    tag = "_".join(x.strip("-") for x in rest if not x.startswith("{"))[:150].replace("/", "-")
    with open(os.path.join(out_dir, f"run_env_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=1)

    eval_dir = os.path.join(kvpress_dir, "evaluation")
    sys.path.insert(0, eval_dir)
    os.chdir(eval_dir)
    sys.argv = [os.path.join(eval_dir, "evaluate.py")] + rest
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
