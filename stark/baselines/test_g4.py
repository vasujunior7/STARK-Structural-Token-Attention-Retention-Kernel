"""Tests for G4-residual (stark/baselines/rivals.py, step0.py). CPU + fp64; no GPU, no 8B model, no pool data,
no kvpress (the arm presses and the real-item path are server-only; those paths are exercised by the smoke run).

Covered here:
  * step0 search on a structural CPU toy: recoverable at budget >= needed, budget-limited below, and an
    answer-blind / sign-flipped search loses -- so the positive control and the classification can FAIL;
  * topk_keep keeps exactly the budget and always the sinks; importance has the right sign;
  * firstorder_refine never does worse than firstorder_topk on a random GQA toy;
  * the rivals aggregate withholds the best rival / residual until the owner values are set, and the
    best rival is the lowest sub-task MEAN damage.
Run:  python -m pytest stark/baselines/test_g4.py -q    (or: python stark/baselines/test_g4.py)
"""
from __future__ import annotations

import torch

from stark.baselines import step0 as S0
from stark.harness.teacher_forced import gate_from_keep
from stark.oracle.replay import Replay

torch.manual_seed(0)


# =============================================================== step0 structural toy
def test_toy_classifies_recoverable_and_budget_limited():
    ok, detail = S0.validate_step0_toy()
    assert ok, f"CPU toy misclassified: {detail}"


def test_toy_blind_search_loses_control():
    """The answer-blind search must recover less than the first-order search at the same budget (control can fail)."""
    _, d = S0.validate_step0_toy()
    assert d["D_blind_at_full_budget"] > d["D_search_recoverable"] + 1e-6


def test_budget_limited_is_not_recovered():
    _, d = S0.validate_step0_toy()
    assert d["rec_recoverable"] >= 0.9 and d["rec_budget_limited"] <= 0.5


# =============================================================== topk_keep / importance
def test_topk_keep_exact_budget_and_sinks():
    imp = torch.randn(2, 3, 20)
    B = 2 * 3 * 4 + 5
    keep = S0.topk_keep(imp, B, n_sink=4)
    assert int(keep.sum()) == B, "topk_keep did not keep exactly the budget"
    assert bool(keep[..., :4].all()), "topk_keep dropped a sink column"


def test_topk_keep_floors_at_sinks():
    imp = torch.randn(1, 2, 10)
    keep = S0.topk_keep(imp, 0, n_sink=3)              # budget below the forced sinks
    assert int(keep.sum()) == 1 * 2 * 3


def test_importance_sign_on_toy():
    """Evicting the highest-importance entry raises dNLL (importance = predicted damage of eviction)."""
    model, cache, tail, n_q, a_ids, _ = S0.build_budget_toy(K=3)
    R = Replay(model)
    nll_clean = float(Replay.nll(Replay.scored(R.tail(cache, tail, None), n_q), a_ids))
    imp = S0.importance_at(R, cache, tail, n_q, a_ids, torch.zeros(R.L, R.KV, cache.length))
    li, kv, s = [int(x) for x in (imp == imp.max()).nonzero()[0]]
    keep = torch.ones(R.L, R.KV, cache.length, dtype=torch.bool)
    keep[li, kv, s] = False
    d = S0.answer_dnll(R, cache, tail, n_q, a_ids, nll_clean, gate_from_keep(keep))
    assert d > 1e-6, "evicting the top-importance entry did not raise dNLL"


# =============================================================== random GQA toy: refine never worse than topk
def _random_model(H=8, KV=2, D=4, L=2, V=16, seed=0):
    from stark.paths.relay import _Iddentity, _Rotary, _Zero, _lin
    g = torch.Generator().manual_seed(seed)
    hid = H * D

    def rnd(a, b):
        return torch.randn(a, b, generator=g, dtype=torch.float64) * 0.3

    class Cfg:
        num_attention_heads, num_key_value_heads, head_dim, hidden_size, vocab_size = H, KV, D, hid, V

    def mk_attn():
        a = torch.nn.Module()
        a.q_proj, a.k_proj, a.v_proj, a.o_proj = _lin(rnd(H * D, hid)), _lin(rnd(KV * D, hid)), _lin(rnd(KV * D, hid)), _lin(rnd(hid, H * D))
        return a

    def mk_layer():
        ly = torch.nn.Module()
        ly.input_layernorm, ly.post_attention_layernorm = _Iddentity(), _Iddentity()
        ly.self_attn, ly.mlp = mk_attn(), _Zero()
        return ly
    emb = torch.nn.Embedding(V, hid).double()
    with torch.no_grad():
        emb.weight.copy_(rnd(V, hid))
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([mk_layer() for _ in range(L)])
    inner.embed_tokens, inner.rotary_emb, inner.norm = emb, _Rotary(D), _Iddentity()
    model = torch.nn.Module()
    model.model, model.lm_head, model.config = inner, _lin(rnd(V, hid)), Cfg()
    return model


def test_refine_not_worse_than_topk():
    model = _random_model(seed=5)
    R = Replay(model)
    S, T, n_q = 30, 6, 3
    g = torch.Generator().manual_seed(7)
    cache_k = [torch.randn(1, R.KV, S, R.D, generator=g, dtype=torch.float64) for _ in range(R.L)]
    cache_v = [torch.randn(1, R.KV, S, R.D, generator=g, dtype=torch.float64) for _ in range(R.L)]
    from stark.oracle.replay import Cache
    cache = Cache(cache_k, cache_v, S)
    tail = torch.randint(0, 16, (1, T))
    a_ids = tail[0, n_q:]
    nll_clean = float(Replay.nll(Replay.scored(R.tail(cache, tail, None), n_q), a_ids))
    B = R.L * R.KV * 10
    k_top, _ = S0.run_search(R, cache, tail, n_q, a_ids, nll_clean, B, "firstorder_topk")
    k_ref, _ = S0.run_search(R, cache, tail, n_q, a_ids, nll_clean, B, "firstorder_refine", refine_rounds=3)
    d_top = S0.answer_dnll(R, cache, tail, n_q, a_ids, nll_clean, S0.keep_to_gate(k_top))
    d_ref = S0.answer_dnll(R, cache, tail, n_q, a_ids, nll_clean, S0.keep_to_gate(k_ref))
    assert d_ref <= d_top + 1e-9, "refine did worse than topk"


# =============================================================== rivals aggregate (owner gating, best rival)
def test_rivals_best_rival_is_lowest_mean_damage():
    from stark.baselines import rivals as RV
    recs = []
    # ea_uniform heavily damaged, lukv_ea least damaged -> best rival must be lukv_ea
    for i in range(4):
        recs.append({"budgets": {"0.875": {"arms": {
            "ea_uniform": {"dNLL": 1.0 + 0.1 * i, "KL": 1.0, "task_string_match": 0.0},
            "lukv_ea": {"dNLL": 0.01 * (i + 1), "KL": 0.02, "task_string_match": 1.0},
            "kvzip": {"dNLL": 0.5, "KL": 0.5, "task_string_match": 0.5},
            "kvzip_plus": {"dNLL": 0.4, "KL": 0.4, "task_string_match": 0.6}}}}})
    dmg = {arm: RV._mean_damage(recs, arm, 0.875, "dNLL_mean") for arm in RV.RIVAL_ARMS}
    best = min(dmg, key=lambda k: dmg[k])
    assert best == "lukv_ea", f"best rival {best} != lukv_ea; damages {dmg}"


def test_rivals_aggregate_withholds_without_owner(tmp_path):
    import json
    import os
    from stark.baselines import rivals as RV
    d = tmp_path / "rivals"
    os.makedirs(d / "items")
    rec = {"task": "niah_single_3", "item": 1, "half": "A", "kvpress_commit": "x",
           "budgets": {"0.875": {"arms": {a: {"keep_frac": 0.12, "dNLL": 0.1, "KL": 0.1, "task_string_match": 1.0}
                                          for a in list(RV.RIVAL_ARMS) + [RV.ANCHOR_ARM]}}},
           "fp16_floor_candidate": {"dNLL_noise": 1e-5}}
    json.dump(rec, open(d / "items" / "item_1.json", "w"))
    import argparse
    a = argparse.Namespace(out=str(d), select_out=None, budgets="0.875", best_rival_rule=None,
                           residual_endpoint=None, fp16_floor=None, match_fraction=False)
    RV.aggregate(a)
    v = json.load(open(d / "g4_rivals_verdict.json"))
    assert "UNEVALUABLE" in v["G4_residual_verdict"] and "best_rival_rule" in v["owner_values_missing"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    import tempfile
    for fn in fns:
        if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
            import pathlib
            fn(pathlib.Path(tempfile.mkdtemp()))
        else:
            fn()
        print("PASS", fn.__name__)
    print("ALL PASS (%d tests)" % len(fns))
