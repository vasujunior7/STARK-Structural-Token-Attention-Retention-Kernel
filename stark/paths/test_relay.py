"""Tests for G3b relay (stark/paths/relay.py). CPU + fp64; no GPU, no 8B model, no pool data.

Two kinds of check:
  (1) the selective-position gate REUSES the certified Replay path -- proven by bit-for-bit equality on a
      toy GQA model (and the hand-wired circuits);
  (2) the four hand-wired 2-layer circuits classify correctly, a swapped label is caught, and a planted
      instrument fault (row mask ignored) misclassifies -- so the validation can fail.
Run:  python -m pytest stark/paths/test_relay.py -q     (or: python stark/paths/test_relay.py)
"""
from __future__ import annotations

import torch

from stark.oracle.replay import Cache, Replay
from stark.oracle.faults import FaultyReplay
from stark.paths import relay as RL
from stark.paths.relay import RelayReplay, answer_rows_mask, build_circuit, classify, validate_circuits

torch.manual_seed(0)


# ---------------------------------------------------------------- a random GQA toy that Replay accepts
def _random_model(H=8, KV=2, D=4, L=2, V=16, S_emb=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    hid = H * D
    from stark.paths.relay import _Iddentity, _Zero, _Rotary, _lin

    def rnd(a, b):
        return torch.randn(a, b, generator=g, dtype=torch.float64) * 0.3

    class Cfg:
        num_attention_heads, num_key_value_heads, head_dim, hidden_size, vocab_size = H, KV, D, hid, V

    def mk_attn():
        a = torch.nn.Module()
        a.q_proj = _lin(rnd(H * D, hid))
        a.k_proj = _lin(rnd(KV * D, hid))
        a.v_proj = _lin(rnd(KV * D, hid))
        a.o_proj = _lin(rnd(hid, H * D))
        return a

    def mk_layer():
        ly = torch.nn.Module()
        ly.input_layernorm = _Iddentity()
        ly.post_attention_layernorm = _Iddentity()
        ly.self_attn = mk_attn()
        ly.mlp = _Zero()
        return ly

    emb = torch.nn.Embedding(V, hid).double()
    with torch.no_grad():
        emb.weight.copy_(rnd(V, hid))
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([mk_layer() for _ in range(L)])
    inner.embed_tokens = emb
    inner.rotary_emb = _Rotary(D)
    inner.norm = _Iddentity()
    model = torch.nn.Module()
    model.model = inner
    model.lm_head = _lin(rnd(V, hid))
    model.config = Cfg()
    return model, H, KV, D, L, V


def _random_cache(R, S, seed=1):
    g = torch.Generator().manual_seed(seed)
    ks = [torch.randn(1, R.KV, S, R.D, generator=g, dtype=torch.float64) for _ in range(R.L)]
    vs = [torch.randn(1, R.KV, S, R.D, generator=g, dtype=torch.float64) for _ in range(R.L)]
    return Cache(ks, vs, S)


def _random_gate(R, S, seed=2, frac=0.5):
    g = torch.Generator().manual_seed(seed)
    keep = torch.rand(R.L, R.KV, S, generator=g) > frac
    keep[:, :, :2] = True                                            # keep sinks (finite row always)
    return torch.zeros(R.L, R.KV, S, dtype=torch.float32).masked_fill(~keep, float("-inf"))


# =============================================================== (1) reuse / equality proofs
def test_all_rows_gated_equals_certified_tail():
    model, H, KV, D, L, V = _random_model()
    R = RelayReplay(model)
    S, T = 30, 6
    cache = _random_cache(R, S)
    tail = torch.randint(0, V, (1, T))
    gate = _random_gate(R, S)
    sel = R.tail_selective(cache, tail, gate, torch.ones(T, dtype=torch.bool))
    ref = Replay.tail(R, cache, tail, gate)
    assert torch.equal(sel, ref), "all-rows-gated selective != certified Replay.tail(gate)"


def test_no_rows_gated_equals_clean():
    model, H, KV, D, L, V = _random_model(seed=3)
    R = RelayReplay(model)
    S, T = 25, 5
    cache = _random_cache(R, S, seed=4)
    tail = torch.randint(0, V, (1, T))
    gate = _random_gate(R, S, seed=5)
    sel = R.tail_selective(cache, tail, gate, torch.zeros(T, dtype=torch.bool))
    clean = Replay.tail(R, cache, tail, None)
    assert torch.equal(sel, clean), "no-rows-gated selective != clean Replay.tail(None)"


def test_answer_rows_gated_equals_F1():
    """rows >= n_q gated == FaultyReplay('F1'), an independent implementation already in the repo."""
    model, H, KV, D, L, V = _random_model(seed=6)
    R = RelayReplay(model)
    F = FaultyReplay(model, fault="F1")
    S, T, n_q = 28, 7, 3
    cache = _random_cache(R, S, seed=7)
    tail = torch.randint(0, V, (1, T))
    gate = _random_gate(R, S, seed=8)
    sel = R.tail_selective(cache, tail, gate, answer_rows_mask(T, n_q, "token"))
    f1 = F.tail(cache, tail, gate, n_q=n_q)
    assert torch.equal(sel, f1), "rows>=n_q selective != FaultyReplay('F1')"


def test_circuits_reuse_certified_path():
    """On each circuit, D_both via tail_selective(all True) == certified Replay.tail(gate)."""
    for kind in ("direct", "relay", "redundant", "synergistic"):
        model, cache, tail, n_q, gate = build_circuit(kind)
        R = RelayReplay(model)
        T = tail.shape[1]
        gate_l = [gate[i] for i in range(gate.shape[0])]
        sel = R.tail_selective(cache, tail, torch.stack(gate_l), torch.ones(T, dtype=torch.bool))
        ref = Replay.tail(R, cache, tail, gate)
        assert torch.equal(sel, ref), f"{kind}: selective all-True != certified tail(gate)"


# =============================================================== (2) circuit classification
def test_four_circuits_classified_correctly():
    ok, details = validate_circuits("scored")
    assert ok, f"a validation circuit was misclassified: {details}"


def test_swapped_label_is_caught():
    """A deliberately swapped expected map must NOT all-match (the test can fail)."""
    _, details = validate_circuits("scored")
    got = {k: details[k]["got"] for k in details}
    swapped = {"direct": "relay", "relay": "direct", "redundant": "synergistic", "synergistic": "redundant"}
    all_match_swapped = all(got[k] == swapped[k] for k in swapped)
    assert not all_match_swapped, "swapped labels matched -> classifier has no discriminating power"


def test_instrument_fault_misclassifies():
    """Planted instrument fault: RelayReplay(ignore_row_gated=True) gates every row -> D_ans=D_q=D_both,
    so every circuit looks synergistic. The 'direct' circuit must stop being classified 'direct'."""
    model, cache, tail, n_q, gate = build_circuit("direct")
    Rbad = RelayReplay(model, ignore_row_gated=True)
    s = RL.damage_split(Rbad, cache, tail, gate, n_q, "scored")
    db = max(s["D_both"], 1e-12)
    label = classify(s["phi_dir"] / db, s["phi_rel"] / db, s["interaction"] / db)
    assert label != "direct", f"instrument fault still classified 'direct' as direct (label={label})"


def test_shapley_identity():
    for kind in ("direct", "relay", "redundant", "synergistic"):
        model, cache, tail, n_q, gate = build_circuit(kind)
        R = RelayReplay(model)
        s = RL.damage_split(R, cache, tail, gate, n_q, "scored")
        assert abs((s["phi_dir"] + s["phi_rel"]) - s["D_both"]) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print("ALL PASS (%d tests)" % len(fns))
