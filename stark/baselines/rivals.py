"""G4_residual, Axis 1 — the rival-repair pilot (configs/gates.yaml v2.5.0 G4_residual; S5 §2.3b).

How much eviction damage is LEFT after the strongest training-free repairs, and does any of it exceed
the fp16 noise floor? This is the pilot (Phase 0, pool G, question hidden, 0.75 and 0.875 removed,
per-item outputs, certified B1-TF labels). The FINAL residual is measured once on pool P in Phase 1;
the pilot runs on pool G (b* selected on half A, the residual read on half B -- S5 R56).

Arms (four rivals), each at compression ratios 0.75 and 0.875, question_hidden regime:
  ea_uniform  Expected Attention as LU-KV's INNER scorer applied UNIFORMLY. This is the exact object
              LU-KV wraps: reg['lukv'].press == ExpectedAttentionPress(epsilon=2e-2) (n_sink=4), run as a
              standalone ScorerPress (uniform per-(layer,KV-head) budget, physical pruning). The LU-KV
              'window=1' is a property of LU-KV's head-wise allocation, not of the standalone scorer;
              the uniform arm has no window parameter (reported).
  lukv_ea     reg['lukv'] = LUKVPress(ExpectedAttentionPress(epsilon=2e-2), sink=4, window=1): head-level
              offline budget allocation around the SAME scorer (masking press; variable per-head budgets).
  kvzip       reg['kvzip'] = KVzipPress() (reconstruction; masking).
  kvzip_plus  reg['kvzip_plus'] = KVzipPress(kvzip_plus_normalization=True) (output-normalised scoring).
Anchor (reported, NOT a rival): adakv_ea_anchor = reg['expected_attention'] = AdaKVPress(
  ExpectedAttentionPress(epsilon=1e-2)). The leaderboard AdaKV-EA row differs from the ea_uniform arm in
  BOTH the scorer epsilon (1e-2 vs 2e-2) AND the allocation (AdaKV per-head masking vs uniform pruning);
  it is printed next to ea_uniform so the distinction is visible (S5 §2.3b; smoke requirement).
DuoAttention is NOT in the pilot arms (reported by fraction of entries removed in Phase 1 only; S5 §2.3b).

Per item, per arm, per budget (certified B1-TF path, stark/harness/teacher_forced.py, gate G1b):
  task metric  RULER string_match of the arm's own harness generation (g1b.b1_generate + g1b.ruler_score);
  answer dNLL  teacher-forced answer-token NLL under the arm's compressed cache MINUS the full-cache
               B1-TF NLL (signed), on the scored answer rows (Replay.scored); = the G4 damage label
               (S5 §2.1: G4 keep-set labels come from B1-TF, not the B3 replay);
  KL           mean KL(p_full || p_arm) over the scored rows (reported alongside dNLL);
  keep_frac    realised retained fraction of context entries (for the same-retained-fraction comparability
               rule: LU-KV's 0.875 row actually removes 0.880, so arms are compared at realised fractions,
               and --match_fraction can pin the other arms to LU-KV's realised removal).
The full-cache reference and a candidate fp16 floor (dNLL / KL between the single-pass and token-by-token
B1-TF of the FULL cache) are measured per item and reported descriptively -- the floor's definition is an
owner trigger rule set in the week-1 gates commit before the floor is measured (S5 R51), not chosen here.

OWNER values (configs/gates.yaml; signed in a flagged commit BEFORE the pilot runs -- global_rules.unset,
default_event). --aggregate WITHHOLDS the best rival and the residual-vs-floor reading until each is set,
exactly as run_g1b.sh / run_g3b.sh refuse an unsigned run:
  best_rival_selection_rule   --best_rival_rule {dNLL_mean, task_score, kl_mean}: the endpoint on which the
                              best rival per (sub-task x budget) is chosen (on the sub-task MEAN, never a
                              per-item minimum) and the tie rule; unset -> residual UNEVALUABLE (gates.yaml
                              G4_residual.best_rival_selection_rule).
  residual_endpoint_and_floor --residual_endpoint {dNLL, task_score} and --fp16_floor FLOAT (in that unit):
                              the residual's unit and the measured fp16 floor it is compared with; unset ->
                              the 'exceeds the floor' verdict is withheld (floor measured in week 2;
                              gates.yaml G4_residual.venue_trigger.residual_endpoint_and_floor, S5 R44/R51).
Nothing here chooses these; the shards write raw per-item damage, the aggregate applies the signed rule.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import subprocess
import time

import numpy as np
import torch

from stark.oracle.replay import Replay

BUDGETS = (0.75, 0.875)
RIVAL_ARMS = ("ea_uniform", "lukv_ea", "kvzip", "kvzip_plus")   # best-rival chosen among these
ANCHOR_ARM = "adakv_ea_anchor"                                   # reported only, never a rival
BEST_RIVAL_RULES = ("dNLL_mean", "task_score", "kl_mean")
RESIDUAL_ENDPOINTS = ("dNLL", "task_score")
EA_EPS_LUKV = 2e-2            # LU-KV inner scorer epsilon (asserted against the registry)
EA_EPS_ADAKV = 1e-2          # AdaKV-EA anchor scorer epsilon (asserted against the registry)


# ====================================================================== arm presses
def make_arms(reg):
    """Return {arm_name: budget->(S->press)} for the four rivals + the anchor. Raises if the registry does
    not match the pre-declared scorer settings (so a drifted kvpress commit cannot silently change an arm)."""
    from kvpress import AdaKVPress, ExpectedAttentionPress

    lukv = reg["lukv"]
    lukv_inner = lukv.press
    if not isinstance(lukv_inner, ExpectedAttentionPress):
        raise TypeError(f"reg['lukv'].press is {type(lukv_inner).__name__}, expected ExpectedAttentionPress")
    if abs(float(lukv_inner.epsilon) - EA_EPS_LUKV) > 1e-12 or int(lukv_inner.n_sink) != 4:
        raise ValueError(f"LU-KV inner scorer != EA(epsilon=2e-2, n_sink=4): "
                         f"epsilon={lukv_inner.epsilon}, n_sink={lukv_inner.n_sink}")
    if int(getattr(lukv, "sink", -1)) != 4 or int(getattr(lukv, "window", -1)) != 1:
        raise ValueError(f"LU-KV wrapper != (sink=4, window=1): sink={getattr(lukv,'sink',None)}, "
                         f"window={getattr(lukv,'window',None)}")
    anchor = reg["expected_attention"]
    if not isinstance(anchor, AdaKVPress) or not isinstance(anchor.press, ExpectedAttentionPress) \
            or abs(float(anchor.press.epsilon) - EA_EPS_ADAKV) > 1e-12:
        raise ValueError("reg['expected_attention'] != AdaKVPress(ExpectedAttentionPress(epsilon=1e-2))")

    def ea_uniform(r):
        def f(S):
            p = copy.deepcopy(lukv_inner)      # EXACTLY LU-KV's inner scorer, applied standalone (uniform)
            p.compression_ratio = r
            return p
        return f

    def reg_arm(name, r):
        def f(S):
            p = copy.deepcopy(reg[name])
            p.compression_ratio = r
            return p
        return f

    arms = {
        "ea_uniform": ea_uniform,
        "lukv_ea": lambda r: reg_arm("lukv", r),
        "kvzip": lambda r: reg_arm("kvzip", r),
        "kvzip_plus": lambda r: reg_arm("kvzip_plus", r),
        "adakv_ea_anchor": lambda r: reg_arm("expected_attention", r),
    }
    meta = {"ea_uniform": {"family": "analytic/uniform-pruning", "scorer": "EA(eps=2e-2,n_sink=4) standalone",
                           "budget_mode": "uniform_physical", "window": "n/a (standalone scorer)"},
            "lukv_ea": {"family": "head-level allocation", "scorer": "EA(eps=2e-2)", "budget_mode": "masked_nonuniform"},
            "kvzip": {"family": "reconstruction", "budget_mode": "masked_nonuniform"},
            "kvzip_plus": {"family": "reconstruction + output norm", "budget_mode": "masked_nonuniform"},
            "adakv_ea_anchor": {"family": "AdaKV-EA leaderboard anchor", "scorer": "EA(eps=1e-2)",
                                "budget_mode": "masked_nonuniform", "role": "anchor only (not a rival)"}}
    return arms, meta


def kvpress_commit(kvpress_dir):
    try:
        return subprocess.check_output(["git", "-C", kvpress_dir, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception as e:
        return f"unknown ({type(e).__name__})"


# ====================================================================== per-item damage (B1-TF)
def _dnll_kl(tf, model, cache, tail, S, n_q, a_ids, ref_scored, nll_full, acc):
    """Answer dNLL (signed) and mean KL(p_full||p_arm) over the scored rows, via the certified B1-TF pass."""
    l_tf = tf.b1_tf_logits(model, cache, tail, S)
    sc = Replay.scored(l_tf, n_q)
    dnll = float(Replay.nll(sc, a_ids)) - nll_full
    kl = float(Replay.kl(ref_scored, sc))
    return dnll, kl


def evaluate_item_rivals(c, row, arms, meta, budgets=BUDGETS, match_fraction=False, measure_floor=True):
    """Per budget x arm (question_hidden only, the pilot regime): realised keep_frac, task string_match of the
    arm's own generation, answer dNLL and KL via B1-TF. Reuses g1b's pipeline, segment helper and press_keepset.
    LU-KV is evaluated first per budget so --match_fraction can pin the other arms to its realised removal."""
    from stark.oracle import g1b
    tf, tok = c.tf, c.tok
    acc = c.acc
    regime = "question_hidden"
    strings = g1b.regime_strings(row, regime)
    ctx, q = g1b.segments(tf, tok, row, regime)
    ctx, q = ctx.cuda(), q.cuda()
    S, n_q = ctx.shape[1], q.shape[1]
    mnt = int(row.max_new_tokens)
    refs = list(row.answer)

    ans_full, _, a_full, pre = g1b.b1_generate(c.pipe, c.rec, None, strings, mnt)
    if not (torch.equal(pre["context_ids"].cpu(), ctx.cpu()) and torch.equal(pre["questions_ids"][0].cpu(), q.cpu())):
        raise RuntimeError(f"segment helper != KVPress preprocess ({regime}); harness alignment broken")
    tail = torch.cat([q, a_full.to(q.device)], 1)
    a_ids = tail[0, n_q:]

    # full-cache B1-TF reference (press=None -> all entries kept) + a candidate fp16 floor
    full_cache, _ = tf.press_keepset(c.model, tok, None, ctx)
    l_full = tf.b1_tf_logits(c.model, full_cache, tail, S)
    ref_scored = Replay.scored(l_full, n_q)
    nll_full = float(Replay.nll(ref_scored, a_ids))
    rec = {"task": row.task, "S": S, "n_q": n_q, "n_ans": int(a_full.shape[1]),
           "score_full": g1b.ruler_score(ans_full, refs, row.task), "nll_full": nll_full, "budgets": {}}
    if measure_floor:
        l_tw = tf.b1_tf_logits_tokenwise(c.model, full_cache, tail, S)
        sc_tw = Replay.scored(l_tw, n_q)
        rec["fp16_floor_candidate"] = {  # descriptive only; the floor's definition is an owner trigger rule
            "note": "single-pass vs token-by-token B1-TF of the FULL cache (no eviction); same unit as dNLL/KL",
            "dNLL_noise": float(Replay.nll(sc_tw, a_ids)) - nll_full,
            "KL_noise": float(Replay.kl(ref_scored, sc_tw))}

    for r in budgets:
        order = ["lukv_ea"] + [a for a in (list(RIVAL_ARMS) + [ANCHOR_ARM]) if a != "lukv_ea"]
        br = {}
        target_removed = None
        for arm in order:
            make = arms[arm](r)
            if match_fraction and arm not in ("lukv_ea",) and target_removed is not None:
                # pin this arm's nominal removal to LU-KV's realised removal at this budget
                make = arms[arm](target_removed)
            press = make(S)
            ans_b1, _, _, _ = g1b.b1_generate(c.pipe, c.rec, copy.deepcopy(press), strings, mnt)
            cache, keep = tf.press_keepset(c.model, tok, press, ctx)
            keep_frac = float(keep.float().mean())
            if arm == "lukv_ea":
                target_removed = 1.0 - keep_frac
            dnll, kl = _dnll_kl(tf, c.model, cache, tail, S, n_q, a_ids, ref_scored, nll_full, acc)
            br[arm] = {"keep_frac": keep_frac, "removed_frac": 1.0 - keep_frac,
                       "b1_answer": ans_b1[:200], "task_string_match": g1b.ruler_score(ans_b1, refs, row.task),
                       "dNLL": dnll, "KL": kl, "budget_mode": meta[arm].get("budget_mode"),
                       "is_rival": arm in RIVAL_ARMS}
            del cache
            torch.cuda.empty_cache()
        rec["budgets"][str(r)] = {"match_fraction_target_removed": target_removed if match_fraction else None,
                                  "arms": br}
    del full_cache
    return rec


# ====================================================================== shard
def task_orders(pool_dir, length, half):
    import pandas as pd
    df = pd.read_parquet(os.path.join(pool_dir, f"G_{length}_{half}.parquet"))
    orders = {}
    for task, g in df.groupby("task"):
        idx = np.array(sorted(g.index))
        orders[task] = idx[np.random.default_rng(0).permutation(len(idx))].tolist()
    return df, orders


def _dump_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def run_shard(a):
    from stark.oracle import g1b
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ns = argparse.Namespace(tier=2, model=a.model, kvpress=a.kvpress)
    c = g1b.setup(ns)
    reg = g1b._registry(a.kvpress)
    arms, meta = make_arms(reg)
    budgets = tuple(float(x) for x in a.budgets.split(","))
    df, orders = task_orders(a.pools, a.length, a.half)
    tasks = sorted(orders) if not a.tasks else a.tasks.split(",")
    mine = tasks[a.shard::a.nshards]
    out = a.out
    for d in ("screen", "items"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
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
                    print(json.dumps({"screen": int(idx), "task": task, "cn": scr["context_necessary"],
                                      "full": scr["score_full"], "sinks": scr["score_sinks"]}), flush=True)
                if not scr["context_necessary"]:
                    continue
                found += 1
                f = os.path.join(out, "items", f"item_{idx}.json")
                if os.path.exists(f):
                    continue
                t0 = time.time()
                r = evaluate_item_rivals(c, row, arms, meta, budgets, a.match_fraction, a.measure_floor)
                r["item"] = int(idx); r["half"] = a.half; r["kvpress_commit"] = commit
                r["seconds"] = round(time.time() - t0, 1)
                _dump_atomic(r, f)
                print(json.dumps({"item": int(idx), "task": task, "half": a.half, "s": r["seconds"]}), flush=True)


# ====================================================================== aggregate / verdict
from stark.paths.relay import TASK_FAMILY  # noqa: E402  (reuse the signed sub-task -> family map)


def _per_cell(recs, arm, budget, endpoint):
    """Per-item values of `endpoint` for one arm at one budget, pooled over the given records."""
    key = {"dNLL_mean": "dNLL", "dNLL": "dNLL", "kl_mean": "KL", "task_score": "task_string_match"}[endpoint]
    out = []
    for r in recs:
        b = r["budgets"].get(str(budget))
        if b and arm in b["arms"]:
            out.append(b["arms"][arm][key])
    return np.array(out, float)


def _mean_damage(recs, arm, budget, rule):
    """Sub-task MEAN damage for one arm at one budget under the best-rival rule (lower = better rival).
    task_score is a SCORE (higher better) -> damage = 1 - score so 'min damage' = best rival consistently."""
    if rule == "task_score":
        v = _per_cell(recs, arm, budget, "task_score")
        return float(np.mean(1.0 - v)) if len(v) else None
    endpoint = "dNLL" if rule == "dNLL_mean" else "kl_mean"
    v = _per_cell(recs, arm, budget, endpoint)
    return float(np.mean(v)) if len(v) else None


def boot_mean_ci(vals, B=10_000, seed=0):
    vals = np.asarray(vals, float)
    n = len(vals)
    if n == 0:
        return None, None, None, 0
    rng = np.random.default_rng(seed)
    bs = np.array([vals[rng.integers(0, n, n)].mean() for _ in range(B)])
    return float(vals.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), n


def aggregate(a):
    read = a.out
    select = a.select_out or a.out      # S5 R56: b* selected on half A, residual read on half B
    recs_read = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(read, "items", "item_*.json")))]
    recs_sel = ([json.load(open(f)) for f in sorted(glob.glob(os.path.join(select, "items", "item_*.json")))]
                if a.select_out else recs_read)
    budgets = tuple(float(x) for x in a.budgets.split(","))
    owner_missing = []
    if a.best_rival_rule is None:
        owner_missing.append("best_rival_rule")
    if a.residual_endpoint is None or a.fp16_floor is None:
        owner_missing.append("residual_endpoint_and_floor")

    def groups(recs):
        g = {}
        for r in recs:
            g.setdefault(TASK_FAMILY.get(r["task"], r["task"]), {}).setdefault(r["task"], []).append(r)
        return g

    out = {"gate": "G4_residual (Axis 1 pilot)", "gates_yaml_version": "2.5.0", "spec": "S5 §2.3b",
           "n_items_read": len(recs_read), "n_items_select": len(recs_sel),
           "read_half": (recs_read[0].get("half") if recs_read else None),
           "select_half": (recs_sel[0].get("half") if recs_sel else None),
           "kvpress_commit": (recs_read[0].get("kvpress_commit") if recs_read else None),
           "arms": {"rivals": list(RIVAL_ARMS), "anchor": ANCHOR_ARM},
           "owner_values": {"best_rival_rule": a.best_rival_rule, "residual_endpoint": a.residual_endpoint,
                            "fp16_floor": a.fp16_floor, "match_fraction": a.match_fraction},
           "owner_values_missing": owner_missing}

    # realised retained fractions per arm (same-retained-fraction comparability; LU-KV 0.875 removes ~0.880)
    comp = {}
    for b in budgets:
        comp[str(b)] = {}
        for arm in list(RIVAL_ARMS) + [ANCHOR_ARM]:
            kf = [rr["budgets"][str(b)]["arms"][arm]["keep_frac"] for rr in recs_read
                  if str(b) in rr["budgets"] and arm in rr["budgets"][str(b)]["arms"]]
            if kf:
                comp[str(b)][arm] = {"keep_frac_mean": float(np.mean(kf)), "removed_mean": 1.0 - float(np.mean(kf))}
        kfs = [v["keep_frac_mean"] for v in comp[str(b)].values() if v]
        comp[str(b)]["max_keep_frac_spread"] = (max(kfs) - min(kfs)) if kfs else None
    out["comparability_realised_fractions"] = comp
    out["anchor_vs_ea_uniform"] = {
        str(b): {"ea_uniform": comp[str(b)].get("ea_uniform"), "adakv_ea_anchor": comp[str(b)].get(ANCHOR_ARM),
                 "note": "different scorer epsilon (2e-2 vs 1e-2) AND allocation (uniform pruning vs AdaKV masking)"}
        for b in budgets}

    # candidate fp16 floor distribution (descriptive; owner sets the definition)
    fl = [rr.get("fp16_floor_candidate", {}).get("dNLL_noise") for rr in recs_read]
    fl = [abs(x) for x in fl if x is not None]
    out["fp16_floor_candidates_dNLL"] = ({"n": len(fl), "max": float(np.max(fl)), "p99": float(np.quantile(fl, 0.99)),
                                          "median": float(np.median(fl))} if fl else None)

    if owner_missing:
        out["G4_residual_verdict"] = "UNEVALUABLE (owner values unset: %s)" % ", ".join(owner_missing)
        _write(out, a.out)
        return

    # best rival per (family, sub-task, budget): chosen on the SELECT set (half A), residual read on READ (half B)
    gsel, gread = groups(recs_sel), groups(recs_read)
    table = {}
    for fam, subs in gread.items():
        table[fam] = {}
        for task, rr_read in subs.items():
            rr_sel = gsel.get(fam, {}).get(task, rr_read)
            table[fam][task] = {}
            for b in budgets:
                dmg = {arm: _mean_damage(rr_sel, arm, b, a.best_rival_rule) for arm in RIVAL_ARMS}
                dmg = {k: v for k, v in dmg.items() if v is not None}
                if not dmg:
                    continue
                best = min(dmg, key=lambda k: dmg[k])
                vals = _per_cell(rr_read, best, b, a.residual_endpoint if a.residual_endpoint == "dNLL" else "task_score")
                if a.residual_endpoint == "task_score":
                    vals = 1.0 - vals                       # residual as a loss, same orientation as the floor
                point, lo, hi, n = boot_mean_ci(vals)
                exceeds = bool(hi is not None and hi > a.fp16_floor)   # CI upper bound vs the signed floor
                table[fam][task][str(b)] = {
                    "best_rival": best, "select_damage_by_arm": dmg,
                    "residual_%s (mean, lo95, hi95, n)" % a.residual_endpoint: (point, lo, hi, n),
                    "fp16_floor": a.fp16_floor, "residual_exceeds_floor (hi95 > floor)": exceeds,
                    "read_on_half": (rr_read[0].get("half") if rr_read else None),
                    "selected_on_half": (rr_sel[0].get("half") if rr_sel else None)}
    out["residual_table"] = table
    n_exceed = sum(1 for fam in table.values() for t in fam.values() for c in t.values()
                   if c.get("residual_exceeds_floor (hi95 > floor)"))
    out["n_cells_residual_exceeds_floor"] = n_exceed
    out["pre_declared_move_note"] = ("if NO cell's residual exceeds the floor -> pre-declared move (0.9375 or "
                                     "16k/LooGLE; gates.yaml G4_residual.pre_declared_move / move_order, owner)")
    out["G4_residual_verdict"] = ("PILOT COMPLETE: %d sub-task x budget cell(s) have a best-rival residual whose "
                                  "95%% CI upper bound exceeds the floor" % n_exceed)
    _write(out, a.out)


def _write(out, d):
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "g4_rivals_verdict.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gate", "n_items_read", "owner_values_missing",
                                          "G4_residual_verdict") if k in out}, indent=1))


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--kvpress", default="/workspace/cshsi/kvpress")
    ap.add_argument("--pools", default="/workspace/cshsi/pools")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--half", default="A", choices=["A", "B"], help="pool G half (b* selected on A, residual read on B; R56)")
    ap.add_argument("--budgets", default="0.75,0.875")
    ap.add_argument("--quota", type=int, default=50, help="context-necessary items per task")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="results/g4/rivals")
    ap.add_argument("--select_out", default=None, help="half-A items dir for best-rival selection (R56); default = --out")
    ap.add_argument("--match_fraction", action="store_true", help="pin non-LU-KV arms to LU-KV's realised removal")
    ap.add_argument("--no_floor", dest="measure_floor", action="store_false", help="skip the per-item fp16 floor candidate")
    ap.add_argument("--aggregate", action="store_true")
    # [OWNER] open values; residual + best rival are WITHHELD until supplied (global_rules.unset)
    ap.add_argument("--best_rival_rule", default=None, choices=list(BEST_RIVAL_RULES),
                    help="[OWNER] endpoint on which the best rival per sub-task x budget is chosen")
    ap.add_argument("--residual_endpoint", default=None, choices=list(RESIDUAL_ENDPOINTS),
                    help="[OWNER] residual unit (paired with --fp16_floor)")
    ap.add_argument("--fp16_floor", type=float, default=None, help="[OWNER] measured fp16 floor in the residual unit")
    return ap


if __name__ == "__main__":
    a = build_argparser().parse_args()
    if a.aggregate:
        aggregate(a)
    else:
        run_shard(a)
