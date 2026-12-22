"""B0 smoke test for V100 (sm_70), fp16, PyTorch SDPA (ARCHITECTURE.md B0; S3 §1; S5 §6, R32).

Usage:
    python -m stark.env.smoke --model meta-llama/Llama-3.1-8B-Instruct --gpu 0 --out results/smoke
    python -m stark.env.smoke --model <id> --gpu auto        # picks the card with most free memory

Assertions (each must FAIL if the problem it targets is present):
  A1  prefill runs inside an efficient-only SDPA backend context (raises if SDPA falls back to math)
  A2  SDPA spy: on every attention call, enable_gqa is False and K/V head counts equal Q head counts
  A3  peak(8k) - peak(4k) < 2 GB (the math kernel's quadratic score tensor would add several GB)
  A4  prefill peak <= 18 / 22 / 27 GB at 4k / 16k / 32k (pre-declared bounds; a breach fails)
  A5  finite activations, max |activation| < 32,752 on every decoder layer output
Not run here (reported as such): fp16 gradient underflow (needs the attribution code and the
owner's top-5 agreement rate), G1b anchors (need B1-TF and the owner's anchor tolerance).

Failure controls: `--control math` forces the math kernel; A1 must then fail.
`--control gqa` leaves HF's GQA path unpatched; A2 must then record enable_gqa=True (on
PyTorch >= 2.5) and fail.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import time

BOUNDS_GB = {4096: 18.0, 16384: 22.0, 32768: 27.0}   # pre-declared (S5 §6 / R32); never replaced by measurements
SLOPE_MAX_GB = 2.0                                    # A3
ACT_MAX = 32752.0                                     # A5


def pick_gpu(arg: str, need_gb: float) -> int:
    if arg != "auto":
        return int(arg)
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    free = sorted(((int(f.split(",")[1]), int(f.split(",")[0])) for f in out.strip().splitlines()), reverse=True)
    mib, idx = free[0]
    if mib / 1024 < need_gb:
        sys.exit(f"no card with {need_gb} GB free (best: GPU {idx}, {mib/1024:.1f} GB)")
    return idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--out", default="results/smoke")
    ap.add_argument("--control", choices=["none", "math", "gqa"], default="none")
    ap.add_argument("--need-gb", type=float, default=20.0)
    a = ap.parse_args()

    gpu = pick_gpu(a.gpu, a.need_gb)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report = {"model": a.model, "gpu_physical": gpu, "control": a.control, "torch": torch.__version__,
              "cuda": torch.version.cuda, "transformers": transformers.__version__, "python": platform.python_version(),
              "device_name": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
              "assertions": {}, "not_run": ["fp16 gradient underflow (needs attribution code; top-5 rate unset)",
                                            "G1b anchors (needs B1-TF; anchor tolerance unset)"]}

    # --- SDPA GQA fix (S3 §1): make HF expand K/V with repeat_kv instead of passing enable_gqa=True
    patched = False
    if a.control != "gqa":
        try:
            import transformers.integrations.sdpa_attention as sa
            if hasattr(sa, "use_gqa_in_sdpa"):
                sa.use_gqa_in_sdpa = lambda *args, **kw: False
                patched = True
        except Exception as e:  # noqa: BLE001
            report["patch_error"] = repr(e)
    report["use_gqa_in_sdpa_patched"] = patched

    # --- SDPA spy (A2)
    calls = []
    real_sdpa = F.scaled_dot_product_attention

    def spy(q, k, v, *args, **kw):
        calls.append({"q_heads": q.shape[1], "k_heads": k.shape[1], "enable_gqa": bool(kw.get("enable_gqa", False)),
                      "mask": kw.get("attn_mask", None) is not None, "len": q.shape[2]})
        return real_sdpa(q, k, v, *args, **kw)

    F.scaled_dot_product_attention = spy
    torch.nn.functional.scaled_dot_product_attention = spy

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()

    # --- activation hooks (A5)
    act = {"max": 0.0, "finite": True}

    def hook(_m, _i, o):
        h = o[0] if isinstance(o, tuple) else o
        act["finite"] &= bool(torch.isfinite(h).all())
        act["max"] = max(act["max"], float(h.detach().abs().max()))

    for layer in model.model.layers:
        layer.register_forward_hook(hook)

    backend = [SDPBackend.MATH] if a.control == "math" else [SDPBackend.EFFICIENT_ATTENTION]
    text = open(__file__, encoding="utf-8").read() * 200   # deterministic filler; only lengths matter
    ids_all = tok(text, return_tensors="pt").input_ids
    peaks, a1_errors = {}, {}
    for L in [int(x) for x in a.lengths.split(",")]:
        ids = ids_all[:, :L].cuda()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        calls.clear()
        t0 = time.time()
        try:
            with torch.no_grad(), sdpa_kernel(backend):
                model(ids, use_cache=True)
            torch.cuda.synchronize()
            peaks[L] = torch.cuda.max_memory_allocated() / 2**30
            report.setdefault("prefill_seconds", {})[L] = round(time.time() - t0, 2)
            report.setdefault("sdpa_calls", {})[L] = {"n": len(calls), "enable_gqa_any": any(c["enable_gqa"] for c in calls),
                                                     "unequal_heads_any": any(c["q_heads"] != c["k_heads"] for c in calls)}
        except Exception as e:  # noqa: BLE001  (A1 failure, OOM, or kernel rejection)
            a1_errors[L] = f"{type(e).__name__}: {str(e)[:300]}"
            torch.cuda.empty_cache()

    report["peak_gb"] = {L: round(v, 2) for L, v in peaks.items()}
    report["prefill_errors"] = a1_errors
    A = report["assertions"]
    A["A1_efficient_only"] = not a1_errors
    sc = report.get("sdpa_calls", {})
    A["A2_no_gqa_in_sdpa"] = bool(sc) and not any(v["enable_gqa_any"] or v["unequal_heads_any"] for v in sc.values())
    A["A3_slope_8k_4k_lt_2GB"] = (4096 in peaks and 8192 in peaks and peaks[8192] - peaks[4096] < SLOPE_MAX_GB)
    A["A4_prefill_bounds"] = all(L in peaks and peaks[L] <= b for L, b in BOUNDS_GB.items()
                                 if str(L) in a.lengths.split(","))
    A["A5_finite_activations"] = act["finite"] and act["max"] < ACT_MAX
    report["activation_max"] = round(act["max"], 1)
    report["all_pass"] = all(A.values())

    os.makedirs(a.out, exist_ok=True)
    name = f"smoke_report{'' if a.control == 'none' else '_control_' + a.control}.json"
    with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    print(json.dumps({"assertions": A, "peak_gb": report["peak_gb"], "errors": a1_errors}, default=str))
    return 0 if report["all_pass"] or a.control != "none" else 1


if __name__ == "__main__":
    sys.exit(main())
