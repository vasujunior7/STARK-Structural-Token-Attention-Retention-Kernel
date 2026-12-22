"""CPU unit tests on a tiny random Llama (run on the server: `python -m pytest -q stark/communities/test_cpu.py`).

Each test can fail for the reason it names: the replay must equal a naive full forward with a down_proj pre-hook, a
wrong neuron index / wrong position / wrong layer must change the result, certification must follow the source rule,
the nulls must preserve what they claim to preserve, and the verdict must refuse while values are unset.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from stark.communities import coverage as cov
from stark.communities import release as rel
from stark.communities.tests import (ActivationDonor, PositionReplay, ZeroDonor, certify, naive_kl, run_unit_tests,
                                     subspan_rows, whole_necessity_row)


@pytest.fixture(scope="module")
def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=48, num_hidden_layers=5, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, rope_theta=10000.0)
    m = LlamaForCausalLM(cfg).double().eval()
    m.config._attn_implementation = "eager"
    for p in m.parameters():
        p.data.mul_(4.0)                                       # make interventions bite
    ids = torch.randint(0, 97, (1, 40))
    return m, ids


def test_clean_replay_equals_forward(tiny):
    m, ids = tiny
    for pos in (1, 17, 39):
        rp = PositionReplay(m, ids, pos)
        ref = m(input_ids=ids[:, :pos + 1]).logits[0, -1].double()
        assert torch.allclose(rp.clean_logits.double(), ref, atol=1e-5), pos


@pytest.mark.parametrize("op", ["ablate", "keep_only"])
def test_intervention_equals_naive(tiny, op):
    m, ids = tiny
    pos, hubs = 25, {2: 5}
    rp = PositionReplay(m, ids, pos)
    row = {"op": op, "layers": [1, 2, 4], "neurons": {1: [3, 7], 2: [0], 4: [11, 12, 13]}}
    for donor in (ZeroDonor(), ActivationDonor({l: torch.randn(48, dtype=torch.float64) for l in range(5)})):
        kl_r = float(rp.kl_rows([row], donor, hubs)[0])
        kl_n, _ = naive_kl(m, ids, pos, row, hubs, donor)
        assert kl_r > 1e-4, "intervention had no effect: the test would not detect a wiring error"
        assert abs(kl_r - kl_n) < 1e-6 * max(1, kl_n), (op, donor.name, kl_r, kl_n)


def test_wrong_wiring_is_detected(tiny):
    """Off-by-one neuron, wrong layer, or the wrong position must give a different KL (the check has power)."""
    m, ids = tiny
    pos = 25
    rp = PositionReplay(m, ids, pos)
    row = {"op": "ablate", "layers": [2], "neurons": {2: [5, 9]}}
    good = float(rp.kl_rows([row], ZeroDonor(), {})[0])
    for bad in ({"op": "ablate", "layers": [2], "neurons": {2: [6, 10]}},
                {"op": "ablate", "layers": [3], "neurons": {3: [5, 9]}}):
        assert abs(float(rp.kl_rows([bad], ZeroDonor(), {})[0]) - good) > 1e-6
    kl_wrong_pos, _ = naive_kl(m, ids, pos - 1, row, {}, ZeroDonor())
    assert abs(kl_wrong_pos - good) > 1e-6


def test_identity_rows_are_zero(tiny):
    m, ids = tiny
    rp = PositionReplay(m, ids, 30)
    kl = rp.kl_rows([{"op": "ablate", "layers": [1], "neurons": {1: []}}], ZeroDonor(), {})
    assert abs(float(kl[0])) < 1e-10
    # resample with the item's own activations is the identity too
    kl = rp.kl_rows([{"op": "keep_only", "layers": [0, 3], "neurons": {}}], ActivationDonor(rp.clean_acts), {})
    assert abs(float(kl[0])) < 1e-10


def test_batching_invariance(tiny):
    m, ids = tiny
    rp = PositionReplay(m, ids, 30)
    u = rel._unit("u", [(0, 1), (1, 2), (3, 4), (3, 5)])
    rows = [whole_necessity_row(u)] + subspan_rows(u, 0, 2) + subspan_rows(u, 1, 1)
    a = rp.kl_rows(rows, ZeroDonor(), {1: 7}, chunk=1)
    b = rp.kl_rows(rows, ZeroDonor(), {1: 7}, chunk=64)
    assert np.allclose(a, b, atol=1e-9)


def test_subspans_skip_nonmember_layers():
    u = rel._unit("u", [(23, 1), (24, 2), (25, 3), (27, 4)])         # layout of 180900
    rows = subspan_rows(u, 2, 3)
    assert rows[0]["layers"] == [25, 27]                               # L26 stays clean
    from stark.communities.tests import subspans
    assert len(subspans(4)) == 10                                      # = released n_spans_evaluated for 180900


def _recs(nec_whole, spans):
    out = [{"unit": "c", "kind": "community", "cls": "x", "test": "nec_whole", "a": -1, "b": -1, "lo": 0, "hi": 1,
            "kl": nec_whole}]
    for (a, b), (ns, only, off) in spans.items():
        for t, v in (("nec_span", ns), ("only", only), ("off", off)):
            out.append({"unit": "c", "kind": "community", "cls": "x", "test": t, "a": a, "b": b, "lo": a, "hi": b, "kl": v})
    return out


def test_certify_rule():
    th = dict(tau_nec=0.7, tau_suff=0.2, tau_layer=0.7)
    ok = _recs(2.0, {(0, 0): (0.1, 0.5, 3.0), (0, 1): (1.0, 0.1, 3.0)})
    assert certify(ok, **th, necessity="source_span_local")["c"] == {"certified": True, "span": (0, 1), "nec_whole": 2.0,
                                                                    "subspans_computed": True}
    assert not certify(_recs(0.5, {(0, 1): (1.0, 0.1, 3.0)}), **th, necessity="source_span_local")["c"]["certified"]
    assert not certify(_recs(2.0, {(0, 1): (1.0, 0.3, 3.0)}), **th, necessity="source_span_local")["c"]["certified"]
    assert not certify(_recs(2.0, {(0, 1): (1.0, 0.1, 0.5)}), **th, necessity="source_span_local")["c"]["certified"]
    span_local_fails = _recs(2.0, {(0, 1): (0.3, 0.1, 3.0)})
    assert not certify(span_local_fails, **th, necessity="source_span_local")["c"]["certified"]
    assert certify(span_local_fails, **th, necessity="source_whole")["c"]["certified"]
    with pytest.raises(ValueError):
        certify(ok, tau_nec=None, tau_suff=0.2, tau_layer=0.7, necessity="source_span_local")


def test_hubs_refuse_unregistered_model():
    reg = {rel.RELEASE_MODEL: rel.BASE_HUBS}
    assert len(rel.hubs_for_model(rel.RELEASE_MODEL, reg).hubs) == 17
    with pytest.raises(KeyError):
        rel.hubs_for_model("meta-llama/Llama-3.1-8B-Instruct", reg)


def test_nulls_preserve_structure():
    us = [rel._unit(str(k), [(l, 100 * k + j) for l in (3, 5) for j in range(k + 1)], cls="c", gamma=64) for k in range(6)]
    us += [rel._unit("99", [(3, 1), (7, 2)], cls="d", gamma=256)]
    sh = rel.shuffled_dictionary(us, seed=0)
    for u, s in zip(us, sh):
        assert sorted(u.by_layer()) == sorted(s.by_layer())
        assert {l: len(v) for l, v in u.by_layer().items()} == {l: len(v) for l, v in s.by_layer().items()}
    for g in (64, 256):
        a = sorted(n for u in us if u.gamma == g for n in u.neurons)
        b = sorted(n for u, s in zip(us, sh) if u.gamma == g for n in s.neurons)
        assert a == b                                                    # neuron frequencies preserved per gamma
    assert any(u.neurons != s.neurons for u, s in zip(us, sh))           # it actually shuffles
    hub = {(3, 0)}
    r = rel.matched_random(us[2], seed=1, exclude=hub)
    assert {l: len(v) for l, v in r.by_layer().items()} == {l: len(v) for l, v in us[2].by_layer().items()}
    assert not (set(r.neurons) & (set(us[2].neurons) | hub))
    assert rel.matched_random(us[2], seed=1, exclude=hub) == r            # seeded
    assert rel.matched_random(us[2], seed=2, exclude=hub) != r


def test_verdict_refuses_when_unset(tmp_path):
    s = {"dictionaries": {"community": {"overall": {"share": .5, "ci_lo": .4, "ci_hi": .6}},
                          "null_matched_random:0": {"overall": {"share": .01, "ci_lo": 0, "ci_hi": .05}}}}
    unset = tmp_path / "g.yaml"
    unset.write_text("gates:\n  G2_coverage:\n    pass: {coverage_floor: unset, primary_statistic: unset}\n"
                     "    null_failure_criterion: unset\n")
    with pytest.raises(RuntimeError, match="unset"):
        cov.g2_verdict(s, coverage_floor=0.1, primary_statistic="overall", null_failure_criterion=lambda d: True,
                       control_passed=True, gates_yaml=unset)
    signed = tmp_path / "s.yaml"
    signed.write_text("gates:\n  G2_coverage:\n    pass: {coverage_floor: 0.1, primary_statistic: overall}\n"
                      "    null_failure_criterion: 'ci_hi < 0.1'\n")
    with pytest.raises(RuntimeError, match="required"):
        cov.g2_verdict(s, coverage_floor=None, primary_statistic="overall", null_failure_criterion=lambda d: True,
                       control_passed=True, gates_yaml=signed)
    with pytest.raises(RuntimeError, match="differ"):
        cov.g2_verdict(s, coverage_floor=0.2, primary_statistic="overall", null_failure_criterion=lambda d: True,
                       control_passed=True, gates_yaml=signed)
    with pytest.raises(RuntimeError, match="null_shuffled"):              # only one of the two named nulls
        cov.g2_verdict(s, coverage_floor=0.1, primary_statistic="overall", null_failure_criterion=lambda d: True,
                       control_passed=True, gates_yaml=signed)
    s["dictionaries"]["null_shuffled:0"] = {"overall": {"share": .01, "ci_lo": 0, "ci_hi": .05}}
    crit = lambda d: d["overall"]["ci_hi"] < 0.1
    assert cov.g2_verdict(s, coverage_floor=0.1, primary_statistic="overall", null_failure_criterion=crit,
                          control_passed=True, gates_yaml=signed)["verdict"] == "pass"
    assert cov.g2_verdict(s, coverage_floor=0.1, primary_statistic="overall", null_failure_criterion=crit,
                          control_passed=False, gates_yaml=signed)["verdict"] == "void"


def test_real_gates_yaml_refuses():
    """The repo's gates.yaml has the G2 values unset today: the verdict must refuse."""
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "configs" / "gates.yaml"
    if not p.exists():
        pytest.skip("configs/gates.yaml not present on this host")
    with pytest.raises(RuntimeError, match="unset"):
        cov.g2_verdict({"dictionaries": {}}, coverage_floor=0.1, primary_statistic="overall",
                       null_failure_criterion=lambda d: True, control_passed=True, gates_yaml=p)


def test_summary_counts():
    cert = {"i1": {"a": {"certified": True}, "r": {"certified": False}},
            "i2": {"a": {"certified": False}, "r": {"certified": True}},
            "i3": {"a": {"certified": False}, "r": {"certified": False}}}
    meta = {"a": ("community", "retrieval", "community"), "r": ("null_matched_random", "retrieval", "null_matched_random:0")}
    s = cov.summarize(cert, meta, damaged=None)
    assert s["dictionaries"]["community"]["overall"]["k"] == 1 and s["n_items"] == 3
    assert s["dictionaries"]["community"]["damaged"].startswith("not computed")
    s = cov.summarize(cert, meta, damaged={"i1": True, "i2": True, "i3": False})
    assert s["dictionaries"]["community"]["damaged"]["n"] == 2 and s["dictionaries"]["community"]["damaged"]["k"] == 1


def test_dictionary_key():
    assert cov.dictionary_key({"kind": "community", "unit": "180900"}) == "community"
    assert cov.dictionary_key({"kind": "null_matched_random", "unit": "rnd12:180900"}) == "null_matched_random:12"
    assert cov.dictionary_key({"kind": "null_shuffled", "unit": "shuf0:180900"}) == "null_shuffled:0"


class _CharTok:
    """Minimal tokenizer stand-in: fixed pieces, decode = concatenation."""
    def __init__(self, pieces): self.p = pieces
    def decode(self, ids, skip_special_tokens=False): return "".join(self.p[i] for i in ids)


def test_locate_content_token_skips_preamble():
    pieces = ["The", " special", " number", " is", ":", " 46", "573", "79", "."]
    tok = _CharTok(pieces)
    hit = cov.locate_content_token(tok, list(range(len(pieces))), ["4657379"], "earliest_gold_first_alnum")
    assert hit["ans_index"] == 5 and hit["preamble"].endswith(": ")
    assert cov.locate_content_token(tok, list(range(len(pieces))), ["999"], "earliest_gold_first_alnum") is None
    # multi-gold: earliest occurrence wins
    pieces = [" Bob", " and", " Alice"]
    hit = cov.locate_content_token(_CharTok(pieces), [0, 1, 2], ["Alice", "Bob"], "earliest_gold_first_alnum")
    assert hit["ans_index"] == 0 and hit["gold"] == "Bob"
    with pytest.raises(ValueError):
        cov.locate_content_token(tok, [0], ["x"], "something_else")


def test_certify_refuses_tau_below_prefilter(tmp_path):
    import argparse
    (tmp_path / "kl").mkdir()
    (tmp_path / "meta.json").write_text(json.dumps({"subspan_if_whole_nec_ge": 0.7}))
    (tmp_path / "located.jsonl").write_text(json.dumps({"item_id": "i", "status": "ok"}) + chr(10))
    (tmp_path / "kl" / "i.jsonl").write_text(chr(10).join(json.dumps(dict(r, item_id="i")) for r in _recs(0.6, {})) + chr(10))
    a = argparse.Namespace(screen=str(tmp_path), tag="t", tau_nec=0.5, tau_suff=0.2, tau_layer=0.7,
                           necessity="source_span_local", damage_labels=None)
    with pytest.raises(RuntimeError, match="pre-filter"):
        cov.run_certify(a)
    a.tau_nec = 0.7
    cov.run_certify(a)                                                   # at or above the pre-filter: runs
    assert (tmp_path / "summary_t.json").exists()
