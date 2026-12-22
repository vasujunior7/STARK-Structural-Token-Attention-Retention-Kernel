"""G4_residual, Step 0 — answer-aware subset keep-set SEARCH (configs/gates.yaml v2.5.0 G4_residual.step0;
S5 §2.3b). An ORACLE UPPER BOUND on recoverability: it is NOT a deployable method.

Given the gold answer, at a fixed budget, find a keep-set of the allowed size that minimises answer damage.
Reading (gates.yaml): 'not recovered by the search' is a LOWER BOUND on recoverability, never 'unrecoverable'
(a search shows damage IS recoverable; it can never show no subset recovers it -- S5 §1 Axis 1 lead correction).
The search splits each item's damage into 'recovered by the search' (recoverable) vs 'not recovered' (possibly
budget-limited: the search cannot recover it even knowing the answer).

Instrument. Arbitrary keep-sets (not produced by any press) are evaluated with the certified oracle
stark.oracle.replay.Replay (B3), which G1b certified equal to the harness's B1-TF pass for keep-sets that keep a
subset of full-prefill entries at their original positions -- exactly what a subset search produces. The LU-KV+EA
control keep-set, the EA-uniform arm keep-set and every search keep-set are scored on the SAME instrument (B3),
with the SAME targets (the full-cache greedy answer A_full) and the SAME rows (Replay.scored), so the positive
control compares like with like (council note: LU-KV damage ~0.025 is only ~10x G1b's tau; mixing B3 and B1-TF
could decide the control).

Budget (entry level). The budget is the LU-KV+EA keep-set's realised number of kept context entries over
[layer, KV-head, position]. LU-KV allocates DIFFERENT budgets per head, so a position-uniform search could not
even contain LU-KV's set; the search is over entries and keeps exactly that many (sinks always kept). The budget
UNIT is part of the owner's search_procedure (below).

Search (answer-aware; never seeded from LU-KV, or the control could not fail). Importance of an entry =
-dNLL/dlog_gate at that entry (the first-order gradient of the ANSWER NLL; Replay.first_order generalised to a
base gate), i.e. the predicted answer damage of evicting it. Procedures:
  firstorder_topk    keep the sink columns + the global top-(B - sinks) entries by clean (gate=0) importance.
  firstorder_refine  firstorder_topk, then --refine_rounds rounds that recompute importance under a SOFT mask
                     (evicted entries at a finite negative log-gate so their gradient is non-zero and an entry
                     can be re-selected), re-take the top-B, and keep the mask with the lowest MEASURED dNLL.
Planted-fault procedures (must LOSE the positive control -- so the control can fail): random_blind (answer-blind
random keep-set) and antifirstorder (keep the LEAST important entries). The search procedure and the budget unit
are an OWNER value with NO silent default (gates.yaml step0.search_procedure); run_shard REFUSES without --search_procedure.

Positive control (gates.yaml step0.positive_control, must pass): on the same items, at the same budget, the search
recovers at least as much as LU-KV+EA's keep-set -> D_search <= D_lukv (within --control_tol). A search that loses
to a fixed published keep-set is broken -> the gate is VOID (global_rules.void_rule).

OWNER values (signed before Phase 0 week 3; --aggregate WITHHOLDS the classification until supplied):
  search_procedure   --search_procedure {firstorder_topk, firstorder_refine} (+budget unit = LU-KV kept entries);
                     the planted-fault procedures are never a signed choice.
  recoverable_share  --recoverable_share FLOAT in (0,1]: the share of an item's damage the search must recover for
                     the item to count 'recoverable' (gates.yaml step0.recoverable_share, S5 R24); unset -> UNEVALUABLE.
Recovered share denominator = the ARM's damage, D_arm (EA-uniform): rec = (D_arm - D_search)/D_arm (the sinks-only
version is reported as secondary). Items whose D_arm is below --floor_guard are NOT_EVALUABLE (nothing to recover;
most LU-KV / KVzip items; council: strong presses barely damage context-necessary items).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from stark.oracle.replay import Cache, Replay
from stark.paths.relay import _Iddentity, _Rotary, _ReadoutNorm, _Zero, _lin

SEARCH_PROCEDURES = ("firstorder_topk", "firstorder_refine")      # owner-signable
FAULT_PROCEDURES = ("random_blind", "antifirstorder")             # never signed; must lose the control
SOFT_NEG = -10.0                                                  # finite log-gate for refine re-ranking


# ====================================================================== damage + importance (certified oracle)
def answer_dnll(R: Replay, cache: Cache, tail_ids, n_q, a_ids, nll_clean, gate):
    """Signed answer-token dNLL of a keep-set (gate) vs the full cache, on the scored rows (B3)."""
    l = R.tail(cache, tail_ids, gate)
    return float(Replay.nll(Replay.scored(l, n_q), a_ids)) - nll_clean


def importance_at(R: Replay, cache: Cache, tail_ids, n_q, a_ids, base_gate):
    """Entry importance = -dNLL/dlog_gate at base_gate [L,KV,S]: predicted answer damage of evicting each entry."""
    gate = base_gate.clone().requires_grad_(True)
    logits = R.tail(cache, tail_ids, gate)
    loss = Replay.nll(Replay.scored(logits, n_q), a_ids)
    (g,) = torch.autograd.grad(loss, gate)
    return -g.detach()


def topk_keep(importance, B, n_sink):
    """Boolean keep [L,KV,S] of exactly min(B, numel) entries: the sink columns (forced) + the top by importance."""
    L, KV, S = importance.shape
    imp = importance.clone()
    imp[..., :n_sink] = float("inf")                              # sinks always kept (top of the ranking)
    B = int(max(n_sink * L * KV, min(B, imp.numel())))
    idx = torch.topk(imp.flatten(), B).indices
    keep = torch.zeros(imp.numel(), dtype=torch.bool, device=importance.device)
    keep[idx] = True
    return keep.view(L, KV, S)


def keep_to_gate(keep):
    from stark.harness.teacher_forced import gate_from_keep
    return gate_from_keep(keep)


def soft_base_gate(keep):
    """0 on kept entries, SOFT_NEG on evicted: a differentiable mask for refine re-ranking."""
    g = torch.zeros(keep.shape, dtype=torch.float32, device=keep.device)
    return g.masked_fill_(~keep.bool(), SOFT_NEG)


def run_search(R, cache, tail_ids, n_q, a_ids, nll_clean, budget, procedure, refine_rounds=0, seed=0):
    """Return (keep [L,KV,S] bool, trace). procedure in SEARCH_PROCEDURES or FAULT_PROCEDURES."""
    L, KV, S = R.L, R.KV, cache.length
    n_sink = 4
    trace = {"procedure": procedure, "budget_entries": int(budget)}
    if procedure in ("random_blind",):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        imp = torch.rand(L, KV, S, generator=rng).to(tail_ids.device)
        return topk_keep(imp, budget, n_sink), trace
    imp0 = importance_at(R, cache, tail_ids, n_q, a_ids, torch.zeros(L, KV, S, device=tail_ids.device))
    if procedure == "antifirstorder":
        return topk_keep(-imp0, budget, n_sink), trace
    keep = topk_keep(imp0, budget, n_sink)
    best_d = answer_dnll(R, cache, tail_ids, n_q, a_ids, nll_clean, keep_to_gate(keep))
    trace["round_dnll"] = [best_d]
    if procedure == "firstorder_refine":
        for _ in range(refine_rounds):
            imp = importance_at(R, cache, tail_ids, n_q, a_ids, soft_base_gate(keep))
            cand = topk_keep(imp, budget, n_sink)
            d = answer_dnll(R, cache, tail_ids, n_q, a_ids, nll_clean, keep_to_gate(cand))
            trace["round_dnll"].append(d)
            if d < best_d - 1e-9:
                keep, best_d = cand, d
            else:
                break
    elif procedure != "firstorder_topk":
        raise ValueError(f"unknown search procedure {procedure}")
    return keep, trace


# ====================================================================== per-item (GPU, real items)
def evaluate_item_step0(c, row, arms, procedure, refine_rounds, control_tol, budget_scale=1.0):
    """LU-KV+EA budget + control, EA-uniform arm damage, sinks-only, and the search, all via B3. budget_scale<1
    is a budget STRESS (plant a 'budget-limited' case on a real item by shrinking the budget below LU-KV's)."""
    from stark.oracle import g1b
    from stark.harness import teacher_forced as tf
    tok = c.tok
    regime = "question_hidden"
    R = Replay(c.model)
    strings = g1b.regime_strings(row, regime)
    ctx, q = g1b.segments(tf, tok, row, regime)
    ctx, q = ctx.cuda(), q.cuda()
    S, n_q = ctx.shape[1], q.shape[1]
    mnt = int(row.max_new_tokens)
    ans_full, _, a_full, pre = g1b.b1_generate(c.pipe, c.rec, None, strings, mnt)
    if not (torch.equal(pre["context_ids"].cpu(), ctx.cpu()) and torch.equal(pre["questions_ids"][0].cpu(), q.cpu())):
        raise RuntimeError("segment helper != KVPress preprocess")
    tail = torch.cat([q, a_full.to(q.device)], 1)
    a_ids = tail[0, n_q:]
    with torch.no_grad(), tf.harness_sdpa():
        full_cache = R.prefill(ctx)
    l_clean = R.tail(full_cache, tail, None)
    nll_clean = float(Replay.nll(Replay.scored(l_clean, n_q), a_ids))

    def dmg(keep):
        return answer_dnll(R, full_cache, tail, n_q, a_ids, nll_clean, keep_to_gate(keep))

    # LU-KV+EA keep-set: the control and the budget source
    _, keep_lukv = tf.press_keepset(c.model, tok, arms["lukv_ea"](0.875)(S), ctx)
    B = int(keep_lukv.sum().item() * budget_scale)
    D_lukv = dmg(keep_lukv)
    # EA-uniform arm damage (recoverable denominator)
    _, keep_ea = tf.press_keepset(c.model, tok, arms["ea_uniform"](0.875)(S), ctx)
    D_arm = dmg(keep_ea)
    # sinks-only (secondary denominator)
    keep_sinks = torch.zeros(R.L, R.KV, S, dtype=torch.bool, device=ctx.device)
    keep_sinks[..., :4] = True
    D_sinks = dmg(keep_sinks)
    # the search + two planted faults (so the control can fail)
    results = {}
    for proc in (procedure, "random_blind", "antifirstorder"):
        keep_s, trace = run_search(R, full_cache, tail, n_q, a_ids, nll_clean, B, proc, refine_rounds)
        D_s = dmg(keep_s)
        results[proc] = {"D_search": D_s, "kept_entries": int(keep_s.sum().item()), "trace": trace,
                         "positive_control_pass (D_search <= D_lukv)": bool(D_s <= D_lukv + control_tol)}
    del full_cache
    D_s = results[procedure]["D_search"]
    return {"task": row.task, "S": S, "n_q": n_q, "n_ans": int(a_full.shape[1]),
            "budget_entries": B, "budget_scale": budget_scale, "n_sinks": 4,
            "D_lukv": D_lukv, "D_arm_ea_uniform": D_arm, "D_sinks": D_sinks,
            "search_procedure": procedure, "search": results,
            "D_search": D_s,
            "rec_vs_arm (D_arm-D_search)/D_arm": ((D_arm - D_s) / D_arm) if abs(D_arm) > 1e-12 else None,
            "rec_vs_sinks (D_sinks-D_search)/D_sinks": ((D_sinks - D_s) / D_sinks) if abs(D_sinks) > 1e-12 else None,
            "rec_lukv_vs_sinks": ((D_sinks - D_lukv) / D_sinks) if abs(D_sinks) > 1e-12 else None}


# ====================================================================== structural CPU toy (must be able to fail)
def build_budget_toy(K=3, n_distract=3, keep_margin=0.4):
    """A 1-layer, K-head fp64 toy whose answer is an AND over K context secrets: head j reads secret position
    (1+j); o_proj SUMS the heads into a readout; a saturating norm needs ~all K secrets to cross the threshold,
    so evicting ANY one secret breaks the answer (no softmax renormalisation across heads). Budget >= sinks+K ->
    recoverable (keep every secret); budget < that -> budget-limited (some head loses its secret -> AND fails),
    for ANY allocation. Ground truth is structural, as in relay.build_circuit. Returns model, cache, tail, n_q,
    a_ids, needed_budget (entries to recover)."""
    H = KV = K
    D = 4
    hid = H * D
    V = 2
    # Non-saturated regime: the clean answer is confident but OFF the tanh/softmax saturation, so the
    # first-order answer gradient (importance) is informative at the secret entries (a saturated toy would
    # give zero gradient everywhere). Verified: secret importance >> distractor importance, rec~1 at budget
    # >= needed, rec~0 below.
    BIG, M, GAIN, BETA = 4.0, 1.0, 2.0, 6.0
    S = 1 + K + n_distract                                        # pos0 sink, pos 1..K secrets, rest distractors
    n_sink = 1
    theta = (K - keep_margin) * M                                # need ~all K secret contributions
    C_READ = 0                                                    # readout hidden channel
    e_sec, e_sink = 0, 1                                          # per-head key address dims

    class Cfg:
        num_attention_heads, num_key_value_heads, head_dim, hidden_size, vocab_size = H, KV, D, hid, V

    # tail: row0 Q, rows 1..3 scored/answer (n_q=2). Answer-producing rows carry marker C_PROD=2.
    n_q, T = 2, 4
    C_PROD = 2
    emb = torch.zeros(T, hid, dtype=torch.float64)
    for r in range(n_q - 1, T):
        emb[r, C_PROD] = 1.0
    embed = torch.nn.Embedding(T, hid).double()
    with torch.no_grad():
        embed.weight.copy_(emb)

    # q_proj: every head h, answer rows query head-h secret key (via C_PROD) + a weak sink pull
    q = torch.zeros(H * D, hid, dtype=torch.float64)
    qb = torch.zeros(H * D, dtype=torch.float64)
    for h in range(H):
        q[h * D + e_sec, C_PROD] = BIG
        qb[h * D + e_sink] = 0.5 * BIG
    k = torch.zeros(H * D, hid, dtype=torch.float64)             # tail keys unused (queries point at context)
    v = torch.zeros(H * D, hid, dtype=torch.float64)
    o = torch.zeros(hid, H * D, dtype=torch.float64)            # SUM each head's secret read into C_READ
    for h in range(H):
        o[C_READ, h * D + e_sec] = 1.0

    k_ctx = torch.zeros(1, KV, S, D, dtype=torch.float64)
    v_ctx = torch.zeros(1, KV, S, D, dtype=torch.float64)
    for h in range(H):
        k_ctx[0, h, 1 + h, e_sec] = BIG                         # head h secret key at pos 1+h
        k_ctx[0, h, 0, e_sink] = BIG                            # sink key (fallback, value 0)
        v_ctx[0, h, 1 + h, e_sec] = M                           # secret value -> e_sec -> C_READ
    lm_w = torch.zeros(V, hid, dtype=torch.float64)
    lm_w[0, C_READ] = BETA
    lm_head = _lin(lm_w)

    def mk():
        a = torch.nn.Module()
        a.q_proj, a.k_proj, a.v_proj, a.o_proj = _lin(q, qb), _lin(k), _lin(v), _lin(o)
        return a
    layer = torch.nn.Module()
    layer.input_layernorm, layer.post_attention_layernorm = _Iddentity(), _Iddentity()
    layer.self_attn, layer.mlp = mk(), _Zero()
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([layer])
    inner.embed_tokens, inner.rotary_emb, inner.norm = embed, _Rotary(D), _ReadoutNorm(C_READ, theta, GAIN)
    model = torch.nn.Module()
    model.model, model.lm_head, model.config = inner, lm_head, Cfg()
    for p in model.parameters():                                  # never need param grads (only gate grads)
        p.requires_grad_(False)
    cache = Cache([k_ctx], [v_ctx], S)
    tail_ids = torch.tensor([[0, 1, 2, 3]])
    needed = H * n_sink + K          # sinks (one per head) + K secret entries
    # a_ids (the gold teacher-forced answer) = the full-cache greedy classes, as A_full is in the real path
    with torch.no_grad():
        a_ids = Replay.scored(Replay(model).tail(cache, tail_ids, None), n_q).argmax(-1)
    return model, cache, tail_ids, n_q, a_ids, needed


def validate_step0_toy(K=3):
    """Recoverable at budget >= needed; budget-limited below; an answer-blind search recovers less (the control
    can fail). Each with structural ground truth. Returns (ok, details)."""
    model, cache, tail, n_q, a_ids, needed = build_budget_toy(K)
    R = Replay(model)
    l_clean = R.tail(cache, tail, None)
    nll_clean = float(Replay.nll(Replay.scored(l_clean, n_q), a_ids))

    def dmg(keep):
        return answer_dnll(R, cache, tail, n_q, a_ids, nll_clean, keep_to_gate(keep))
    # sinks-only maximal damage
    keep_sinks = torch.zeros(R.L, R.KV, cache.length, dtype=torch.bool)
    keep_sinks[..., :1] = True
    D_sinks = dmg(keep_sinks)
    out = {"K": K, "needed_budget": needed, "D_sinks": D_sinks}
    # recoverable: budget = needed (first-order search with the toy's single sink column)
    keep_r = _toy_search(R, cache, tail, n_q, a_ids, nll_clean, needed)
    D_r = dmg(keep_r)
    rec_r = (D_sinks - D_r) / D_sinks if D_sinks > 1e-12 else None
    # budget-limited: budget = needed - 2 (drop two secrets); no allocation can recover the AND
    keep_b = _toy_search(R, cache, tail, n_q, a_ids, nll_clean, needed - 2)
    D_b = dmg(keep_b)
    rec_b = (D_sinks - D_b) / D_sinks if D_sinks > 1e-12 else None
    # answer-blind at sufficient budget: recovers less
    keep_blind = _toy_blind(R, cache, needed, seed=0)
    D_blind = dmg(keep_blind)
    out.update({"D_search_recoverable": D_r, "rec_recoverable": rec_r,
                "D_search_budget_limited": D_b, "rec_budget_limited": rec_b,
                "D_blind_at_full_budget": D_blind})
    ok_recoverable = rec_r is not None and rec_r >= 0.9
    ok_budget_limited = rec_b is not None and rec_b <= 0.5
    ok_blind_loses = D_blind > D_r + 1e-6
    out["checks"] = {"recoverable (rec >= 0.9)": bool(ok_recoverable),
                     "budget_limited (rec <= 0.5)": bool(ok_budget_limited),
                     "blind_search_loses (D_blind > D_recoverable)": bool(ok_blind_loses)}
    ok = ok_recoverable and ok_budget_limited and ok_blind_loses
    return ok, out


def _toy_search(R, cache, tail, n_q, a_ids, nll_clean, budget):
    """First-order top-B with n_sink=1 (the toy keeps a single sink column), used by the CPU validation."""
    imp = importance_at(R, cache, tail, n_q, a_ids, torch.zeros(R.L, R.KV, cache.length))
    return topk_keep(imp, budget, n_sink=1)


def _toy_blind(R, cache, budget, seed=0):
    rng = torch.Generator().manual_seed(seed)
    imp = torch.rand(R.L, R.KV, cache.length, generator=rng)
    return topk_keep(imp, budget, n_sink=1)


# ====================================================================== shard
def _dump_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def run_shard(a):
    from stark.oracle import g1b
    from stark.baselines.rivals import make_arms, task_orders, kvpress_commit
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if a.search_procedure is None:
        raise SystemExit("run_shard refuses: --search_procedure is an owner value with no silent default "
                         "(gates.yaml step0.search_procedure)")
    ns = argparse.Namespace(tier=2, model=a.model, kvpress=a.kvpress)
    c = g1b.setup(ns)
    arms, _ = make_arms(g1b._registry(a.kvpress))
    df, orders = task_orders(a.pools, a.length, a.half)
    tasks = sorted(orders) if not a.tasks else a.tasks.split(",")
    mine = tasks[a.shard::a.nshards]
    out = a.out
    for d in ("screen", "items"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    plant = set(int(x) for x in a.plant_items.split(",")) if a.plant_items else set()
    commit = kvpress_commit(a.kvpress)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for task in mine:
            found = 0
            for idx in orders[task]:
                if found >= a.quota:
                    break
                row = df.loc[idx]
                sf = os.path.join(out, "screen", f"{task}_{idx}.json")
                if os.path.exists(sf):
                    scr = json.load(open(sf))
                else:
                    scr = g1b.screen_item(c, row)
                    _dump_atomic(scr, sf)
                if not scr["context_necessary"]:
                    continue
                found += 1
                f = os.path.join(out, "items", f"item_{idx}.json")
                if os.path.exists(f):
                    continue
                scale = a.plant_budget_scale if int(idx) in plant else 1.0
                t0 = time.time()
                r = evaluate_item_step0(c, row, arms, a.search_procedure, a.refine_rounds, a.control_tol, scale)
                r["item"] = int(idx); r["half"] = a.half; r["kvpress_commit"] = commit
                r["planted_budget_limited"] = int(idx) in plant
                r["seconds"] = round(time.time() - t0, 1)
                _dump_atomic(r, f)
                print(json.dumps({"item": int(idx), "task": task, "D_lukv": round(r["D_lukv"], 5),
                                  "D_search": round(r["D_search"], 5), "D_arm": round(r["D_arm_ea_uniform"], 5),
                                  "ctrl": r["search"][a.search_procedure]["positive_control_pass (D_search <= D_lukv)"],
                                  "s": r["seconds"]}), flush=True)


# ====================================================================== aggregate / verdict
def aggregate(a):
    from stark.paths.relay import TASK_FAMILY
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "items", "item_*.json")))]
    ok_toy, toy = validate_step0_toy()
    owner_missing = []
    if a.search_procedure is None:
        owner_missing.append("search_procedure")
    if a.recoverable_share is None:
        owner_missing.append("recoverable_share")

    out = {"gate": "G4_residual.step0", "gates_yaml_version": "2.5.0", "spec": "S5 §2.3b",
           "n_items": len(recs), "read_half": (recs[0].get("half") if recs else None),
           "kvpress_commit": (recs[0].get("kvpress_commit") if recs else None),
           "owner_values": {"search_procedure": a.search_procedure, "recoverable_share": a.recoverable_share,
                            "floor_guard": a.floor_guard, "control_tol": a.control_tol},
           "owner_values_missing": owner_missing,
           "cpu_toy_validation": {"all_correct": ok_toy, "detail": toy}}

    # positive control over the signed procedure (both planted faults must LOSE it)
    proc = a.search_procedure
    if proc is not None and recs and all(proc in r["search"] for r in recs):
        n_pass = sum(1 for r in recs if r["search"][proc]["positive_control_pass (D_search <= D_lukv)"])
        faults = {}
        for fp in FAULT_PROCEDURES:
            losers = [r for r in recs if fp in r["search"]
                      and not r["search"][fp]["positive_control_pass (D_search <= D_lukv)"]]
            faults[fp] = {"n_items_fault_loses_control": len(losers), "n_items": len(recs)}
        out["positive_control"] = {"procedure": proc, "n_items": len(recs), "n_control_pass": n_pass,
                                   "all_items_pass": n_pass == len(recs), "planted_faults": faults}

    if not ok_toy:
        out["step0_verdict"] = "VOID (the structural CPU toy was misclassified; the search is broken)"
    elif owner_missing:
        out["step0_verdict"] = "UNEVALUABLE (owner values unset: %s)" % ", ".join(owner_missing)
    else:
        share = float(a.recoverable_share)
        cells = {}
        for r in recs:
            fam = TASK_FAMILY.get(r["task"], r["task"])
            D_arm = r["D_arm_ea_uniform"]
            rec = r.get("rec_vs_arm (D_arm-D_search)/D_arm")
            if abs(D_arm) < a.floor_guard:
                cls = "NOT_EVALUABLE (D_arm below floor_guard; nothing to recover)"
            elif rec is not None and rec >= share:
                cls = "recoverable"
            else:
                cls = "budget_limited (lower bound; not recovered by the search)"
            cells.setdefault(fam, {}).setdefault(r["task"], []).append(
                {"item": r["item"], "class": cls, "rec_vs_arm": rec, "D_arm": D_arm,
                 "D_search": r["D_search"], "D_lukv": r["D_lukv"], "planted": r.get("planted_budget_limited")})
        ctrl = out.get("positive_control", {})
        n_rec = sum(1 for fam in cells.values() for t in fam.values() for x in t if x["class"] == "recoverable")
        n_bl = sum(1 for fam in cells.values() for t in fam.values()
                   if True for x in t if x["class"].startswith("budget_limited"))
        out["classification"] = cells
        out["n_recoverable"], out["n_budget_limited"] = n_rec, n_bl
        if not ctrl.get("all_items_pass", False):
            out["step0_verdict"] = ("VOID (positive control failed: the search did not recover at least as much as "
                                    "LU-KV+EA at the same budget on every item; gates.yaml step0.positive_control)")
        else:
            out["step0_verdict"] = ("VALID: control passed; %d recoverable, %d budget-limited (lower bound)" % (n_rec, n_bl))
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "g4_step0_verdict.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gate", "n_items", "owner_values_missing",
                                          "cpu_toy_validation", "step0_verdict") if k in out}, indent=1))


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--kvpress", default="/workspace/cshsi/kvpress")
    ap.add_argument("--pools", default="/workspace/cshsi/pools")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--half", default="A", choices=["A", "B"])
    ap.add_argument("--quota", type=int, default=50)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="results/g4/step0")
    ap.add_argument("--refine_rounds", type=int, default=3, help="firstorder_refine re-ranking rounds")
    ap.add_argument("--control_tol", type=float, default=1e-4, help="D_search <= D_lukv + control_tol (robustness, not a scientific choice)")
    ap.add_argument("--floor_guard", type=float, default=1e-3, help="items with |D_arm| below this are NOT_EVALUABLE")
    ap.add_argument("--plant_items", default="", help="comma item ids to stress with --plant_budget_scale (plant a budget-limited case)")
    ap.add_argument("--plant_budget_scale", type=float, default=0.1, help="budget multiplier on planted items")
    ap.add_argument("--validate_toy", action="store_true", help="run only the CPU structural toy validation")
    ap.add_argument("--aggregate", action="store_true")
    # [OWNER] open values; the shard REFUSES without a procedure, the aggregate WITHHOLDS the classification
    ap.add_argument("--search_procedure", default=None, choices=list(SEARCH_PROCEDURES),
                    help="[OWNER] search procedure (budget unit = LU-KV kept entries); no silent default")
    ap.add_argument("--recoverable_share", type=float, default=None,
                    help="[OWNER] share of an item's damage the search must recover to count 'recoverable'")
    return ap


if __name__ == "__main__":
    a = build_argparser().parse_args()
    if a.validate_toy:
        ok, details = validate_step0_toy()
        print(json.dumps({"all_correct": ok, "detail": details}, indent=1))
    elif a.aggregate:
        aggregate(a)
    else:
        run_shard(a)
