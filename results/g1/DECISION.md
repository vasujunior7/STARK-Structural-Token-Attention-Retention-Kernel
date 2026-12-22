# G1 outcome and owner decisions (2026-11-23)

**Verdict as computed: FAIL** (configs/gates.yaml v2.4.2, thresholds unchanged; `g1_verdict.json`).

| Criterion | Result | Threshold | |
|---|---|---|---|
| replay vs naive recomputation, max abs dD | 0.0113 | <= 1e-3 | FAIL |
| first-order vs exact Spearman, mean [95% CI] | 0.691 [0.678, 0.705] | lower bound >= 0.7 | FAIL |
| top-1% precision@k, first-order minus attention x norm(W_O v) | +0.26 [0.21, 0.31] | lower bound > 0 | PASS |
| planted sign-flipped map | -0.69 | must fail | control works |

**Cause of the replay failure (diagnosed after the verdict; `diag_replay.json`, `diag_fp64.json`):**
numerical, not a logic error. In a fully fp64 run (small Llama-architecture model with GQA; RMSNorm and
RoPE patched to fp64) replay and naive recomputation agree to 1e-14 under every mask; with transformers'
internal fp32 steps the floor is ~1e-7; on the 8B model in fp16 the gap reaches 0.0113 under heavy masks.

**Owner decisions, made after seeing the G1 result (recorded as such):**
1. The replay criterion stays FAIL as computed. Whether the oracle may label anything is decided by
   G1b (oracle = harness), whose tolerance tau was pre-declared as noise-calibrated. No G1 threshold is changed.
2. The pre-declared G1 on_fail applies: later analyses use sampled exact knockouts only, not the
   first-order map.
