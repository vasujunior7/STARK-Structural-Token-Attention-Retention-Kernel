"""Transparency proofs for the G3_mediation restoration hooks (mediation.py docstring cites these; S5 §2.4).
CPU + fp64 toy (an organism item), so fp16/CUDA rounding cannot mask a hook bug. Run either under pytest or
directly: `python -m stark.paths.test_mediation`.

What is proved (the hooks wrap an UNMODIFIED Replay.tail; they may only read/overwrite two activation tensors):
  P1  empty restore plan                       == Replay.tail(cache, tail, gate)   BITWISE
      (no units selected -> the hook returns None -> the certified gated tail is untouched).
  P2  full attn-output restore, ALL layers, ALL rows, under the EVICTED gate == Replay.tail(cache, tail, None)
      within the declared fp32-storage tolerance (captures are stored in fp32; see Restorer._hook). Restoring
      every head's attn output to its clean value at every layer/row keeps the residual clean by induction,
      so the logits are the clean logits -- attention never gets to read the evicted cache into the output.
  P3  after the `_mode` context exits, the model carries NO residual forward-pre-hooks (the shared model also
      serves press_keepset / B1; a leaked hook would corrupt them).
  P4  a NEURON restore with the empty index set is a no-op == gated tail BITWISE (plan present, nothing chosen).
"""
from __future__ import annotations

import numpy as np
import torch

from stark.oracle.replay import Replay
from stark.paths import mediation as MED
from stark.paths import organisms as ORG


def _item(kind="O1_head_sparse", seed=123):
    struct = ORG._structure(kind, np.random.default_rng(0))
    return ORG.build_item(kind, struct, item_seed=seed)


def _all_rows(tail):
    return torch.ones(tail.shape[1], dtype=torch.bool)


def test_p1_empty_plan_bitwise():
    it = _item()
    R, cache, tail, gate = it["R"], it["cache"], it["tail"], it["gate"]
    band = list(range(R.L))
    base = Replay.tail(R, cache, tail, gate)
    rst = MED.Restorer(R, band, _all_rows(tail))
    with MED._mode(rst, "restore", {}):                 # empty plan: hooks present but select nothing
        got = Replay.tail(R, cache, tail, gate)
    assert torch.equal(base, got), f"empty plan changed the logits: max|d|={float((base - got).abs().max())}"


def test_p2_full_attn_restore_recovers_clean():
    it = _item()
    R, cache, tail, gate = it["R"], it["cache"], it["tail"], it["gate"]
    band = list(range(R.L))
    rows = _all_rows(tail)
    clean_logits = Replay.tail(R, cache, tail, None)
    rst = MED.Restorer(R, band, rows)
    clean_acts = MED.capture_acts(R, rst, cache, tail, None)        # clean attn/mlp acts at all rows
    plan = MED._plan_full_attn(clean_acts, band)                    # overwrite every attn output to clean
    with MED._mode(rst, "restore", plan):
        got = Replay.tail(R, cache, tail, gate)                     # under the EVICTED gate
    d = float((clean_logits - got).abs().max())
    assert d <= 1e-5, f"full attn restore did not recover clean logits (fp32-storage tol): max|d|={d}"


def test_p3_hooks_removed_after_block():
    it = _item()
    R = it["R"]
    rst = MED.Restorer(R, list(range(R.L)), _all_rows(it["tail"]))
    with MED._mode(rst, "record"):
        Replay.tail(R, it["cache"], it["tail"], it["gate"])
    assert rst.handles == [], "forward-pre-hooks leaked past the _mode block"
    # and the model really has none registered on the hooked submodules
    for li in range(R.L):
        lyr = R.layers[li]
        assert len(lyr.mlp.down_proj._forward_pre_hooks) == 0
        assert len(lyr.self_attn.o_proj._forward_pre_hooks) == 0


def test_p4_empty_neuron_index_bitwise():
    it = _item()
    R, cache, tail, gate = it["R"], it["cache"], it["tail"], it["gate"]
    band = list(range(R.L))
    base = Replay.tail(R, cache, tail, gate)
    rst = MED.Restorer(R, band, _all_rows(tail))
    clean_acts = MED.capture_acts(R, rst, cache, tail, None)
    plan = MED._plan_neurons({"band": band}, clean_acts, {li: [] for li in band}, band)
    with MED._mode(rst, "restore", plan):
        got = Replay.tail(R, cache, tail, gate)
    assert torch.equal(base, got), f"empty neuron set changed the logits: max|d|={float((base - got).abs().max())}"


def _main():
    tests = [test_p1_empty_plan_bitwise, test_p2_full_attn_restore_recovers_clean,
             test_p3_hooks_removed_after_block, test_p4_empty_neuron_index_bitwise]
    results = {}
    ok = True
    for t in tests:
        try:
            t()
            results[t.__name__] = "PASS"
        except AssertionError as e:
            results[t.__name__] = f"FAIL: {e}"
            ok = False
        except Exception as e:  # noqa: BLE001
            results[t.__name__] = f"ERROR: {type(e).__name__}: {e}"
            ok = False
    import json
    print(json.dumps({"all_pass": ok, "tests": results}, indent=1))
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _main() else 1)
