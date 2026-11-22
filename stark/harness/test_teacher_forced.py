"""Self-tests for B1-TF (stark/harness/teacher_forced.py). GPU server only, one process, one model load.

    stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.harness.test_teacher_forced \
        --out logs/b1tf_selftest.json

Synthetic ~2k-token needle prompt (no pool data, no leaderboard RULER items). Pre-declared limits:
  T0  oracle prefill K/V (Replay.prefill) == the harness's uncompressed prefill K/V (bitwise);
  T1  no-op press (None, KnormPress(0.0)): keep all True; b1_tf_logits vs the full-sequence HF forward and
      vs Replay.tail(gate=None): max per-row KL on the scored rows <= 1e-3;
  T2  per press: kept counts equal the press's budget; cache not mutated by the b1_tf calls; two calls
      bitwise identical; KEY CHECK max per-row KL(B3 || B1-TF) on the scored (answer) rows <= 1e-3;
  T3  planted controls: keep mask rolled by one position -> mean scored KL >= 10x the correct one (must be
      caught); also reported: positions from the compressed length (pruning presses), full-cache tail (F1);
  T4  b1_tf_logits vs b1_tf_logits_tokenwise per-row KL (all tail rows): reported (q99.9, max); sanity
      limit max <= 1e-2;
  T5  the real KVPressTextGenerationPipeline on the same context/question/press (own DynamicCache passed in):
      its cache (values; keys at kept positions), its modules' masked_key_indices and its answer equal
      press_keepset's cache, the masks stored on it and a greedy decode through it.
Scored rows = rows n_q-1 .. T-2 (they predict the answer tokens), as Replay.scored.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

import torch
import torch.nn.functional as F

KL_LIMIT = 1e-3
SHIFT_RATIO = 10.0
TOKENWISE_SANITY = 1e-2


def needle_prompt(seed: int = 0, n_sent: int = 150, depth: float = 0.4):
    rng = random.Random(seed)
    adj = "quiet bright ancient narrow golden muddy distant crowded silent windy humid frozen".split()
    noun = "harbor library market bridge orchard tower garden valley station museum river village".split()
    verb = "repainted visited measured rebuilt photographed cleaned mapped described guarded opened".split()
    who = "the mayor a painter two engineers the council a traveller the baker some students a sailor".split()
    sents = [f"In {1700 + rng.randrange(300)}, {rng.choice(who)} {rng.choice(verb)} the {rng.choice(adj)} "
             f"{rng.choice(noun)} near the {rng.choice(adj)} {rng.choice(noun)}." for _ in range(n_sent)]
    needle = "The special magic number for Lisbon is 4829163."
    sents.insert(int(depth * n_sent), needle)
    context = " ".join(sents)
    question = "\n\nWhat is the special magic number for Lisbon mentioned in the text above?"
    answer_prefix = "Answer: The special magic number for Lisbon is"
    return context, question, answer_prefix


def kl_rows(p_logits, q_logits):
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def stats(x):
    x = x.double().cpu()
    return {"max": float(x.max()), "q99": float(torch.quantile(x, 0.99)), "q999": float(torch.quantile(x, 0.999)),
            "mean": float(x.mean()), "n": int(x.numel())}


@torch.no_grad()
def greedy_answer(model, cache, q_ids, n_ctx, max_new=16):
    """Full-cache greedy answer, as generate_answer does it (pipeline.py:293-321)."""
    from stark.harness.teacher_forced import _installed_masks, _shallow_copy, harness_sdpa
    c = _shallow_copy(cache)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    with _installed_masks(model, cache), harness_sdpa():
        pos = torch.arange(n_ctx, n_ctx + q_ids.shape[1], device=q_ids.device)[None]
        out = model(input_ids=q_ids, past_key_values=c, position_ids=pos, logits_to_keep=1)
        ids = [out.logits[0, -1].argmax()]
        p = n_ctx + q_ids.shape[1]
        for _ in range(max_new - 1):
            if ids[-1].item() in eos:
                break
            out = model(input_ids=ids[-1].view(1, 1), past_key_values=c, position_ids=torch.tensor([[p]], device=q_ids.device))
            ids.append(out.logits[0, -1].argmax())
            p += 1
    return torch.stack(ids)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip", default="", help="comma-separated press names to skip")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from stark.harness import teacher_forced as tf
    tf.ensure_harness_env()
    from kvpress import (AdaKVPress, ExpectedAttentionPress, KnormPress, KVzipPress, LUKVPress, SnapKVPress)
    from kvpress.utils import compute_n_kept
    from stark.oracle.replay import Replay

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    R = Replay(model)
    res = {"model": a.model, "limits": {"kl": KL_LIMIT, "shift_ratio": SHIFT_RATIO, "tokenwise_sanity": TOKENWISE_SANITY}}
    fails = []

    def check(name, ok, info=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)
        if not ok:
            fails.append(name)

    # ---------------------------------------------------------------- prompt (pipeline tokenisation)
    context, question, answer_prefix = needle_prompt()
    ctx, q = tf.encode_like_pipeline(tok, context, question, answer_prefix)
    ctx, q = ctx.cuda(), q.cuda()
    S, n_q = ctx.shape[1], q.shape[1]
    g1_style = tok("<|start_header_id|>user<|end_header_id|>\n\n" + context, return_tensors="pt").input_ids
    res["prompt"] = {"S": S, "n_q": n_q, "ctx_head": tok.decode(ctx[0, :45]), "q_text": tok.decode(q[0]),
                     "g1_style_S": int(g1_style.shape[1]), "g1_style_head": tok.decode(g1_style[0, :12])}
    print(json.dumps(res["prompt"], indent=1), flush=True)

    cache0, keep0 = tf.press_keepset(model, tok, None, ctx)
    ans = greedy_answer(model, cache0, q, S)
    tail = torch.cat([q, ans], 1)
    T = tail.shape[1]
    sc = slice(n_q - 1, T - 1)
    res["prompt"]["answer"] = tok.decode(ans[0])
    res["prompt"]["n_ans"] = int(ans.shape[1])
    print("answer:", repr(res["prompt"]["answer"]), flush=True)

    # ---------------------------------------------------------------- T0 oracle prefill == harness prefill
    with tf.harness_sdpa():
        rc = R.prefill(ctx)
    dk = max(float((rc.keys[i] - cache0.layers[i].keys).abs().max()) for i in range(R.L))
    dv = max(float((rc.values[i] - cache0.layers[i].values).abs().max()) for i in range(R.L))
    res["T0"] = {"max_abs_dK": dk, "max_abs_dV": dv}
    check("T0 oracle prefill K/V == harness prefill K/V (bitwise)", dk == 0 and dv == 0, f"dK={dk} dV={dv}")

    # ---------------------------------------------------------------- T1 no-op press
    res["T1"] = {}
    with tf.harness_sdpa():
        full = model(input_ids=torch.cat([ctx, tail], 1)).logits[0, S:].float()
    lo0 = R.tail(rc, tail, None)
    for name, press in [("none", None), ("knorm_0.0", KnormPress(compression_ratio=0.0))]:
        c, k = tf.press_keepset(model, tok, press, ctx) if press is not None else (cache0, keep0)
        lh = tf.b1_tf_logits(model, c, tail, S)
        a_full, a_or = kl_rows(full, lh), kl_rows(lo0, lh)
        res["T1"][name] = {"keep_all": bool(k.all()), "kl_vs_full_forward_scored": stats(a_full[sc]),
                           "kl_vs_full_forward_all": stats(a_full), "kl_oracle_vs_b1tf_scored": stats(a_or[sc])}
        check(f"T1 {name}: keep all True", bool(k.all()))
        check(f"T1 {name}: KL(full fwd || B1-TF) scored max <= {KL_LIMIT}", float(a_full[sc].max()) <= KL_LIMIT,
              f"max={float(a_full[sc].max()):.3e} (all rows max={float(a_full.max()):.3e})")
        check(f"T1 {name}: KL(B3 || B1-TF) scored max <= {KL_LIMIT}", float(a_or[sc].max()) <= KL_LIMIT,
              f"max={float(a_or[sc].max()):.3e}")
    lh_none = tf.b1_tf_logits(model, cache0, tail, S)
    tw0 = kl_rows(tf.b1_tf_logits_tokenwise(model, cache0, tail, S), lh_none)
    res["T4"] = {"none": stats(tw0)}
    res["T4_scored"] = {"none": stats(tw0[sc])}

    # ---------------------------------------------------------------- T5 helper: real pipeline vs press_keepset
    from transformers import DynamicCache
    from kvpress.pipeline import KVPressTextGenerationPipeline
    pipe = KVPressTextGenerationPipeline(model=model, tokenizer=tok)
    res["T5"] = {}

    def pipeline_equivalence(name, press, c, keep):
        """The pipeline's own cache (sliced back to the context, pipeline.py:251, 267-269), its modules'
        masked_key_indices and its answer must equal press_keepset's cache / stored masks / a greedy decode
        through press_keepset's cache. Masked presses: keys compared on kept positions only (decoding leaves
        fake keys at masked positions in the pipeline's cache)."""
        pc = DynamicCache()
        with torch.no_grad(), tf.harness_sdpa():
            out = pipe(context, question=question, answer_prefix=answer_prefix, press=press, max_new_tokens=16, cache=pc)
        mods = tf._attn_modules(model)
        pm = [getattr(m, "masked_key_indices", None) for m in mods]
        for m in mods:
            m.masked_key_indices = None
        mine = getattr(c, "stark_masked_key_indices", None) or [None] * len(mods)
        ok_mask = True
        for a_, b_ in zip(pm, mine):
            if (a_ is None) != (b_ is None):
                ok_mask = False
            elif a_ is not None:
                ok_mask &= all(torch.equal(x.cpu(), y.cpu()) for x, y in zip(a_, b_))
        ok_v = all(torch.equal(x.values, y.values) for x, y in zip(pc.layers, c.layers))
        ok_k = True
        for li, (x, y) in enumerate(zip(pc.layers, c.layers)):
            if x.keys.shape != y.keys.shape:
                ok_k = False
                continue
            if mine[li] is None or mine[li][-1].numel() == 0:
                ok_k &= torch.equal(x.keys, y.keys)
            else:
                rowkeep = torch.ones(y.keys.shape[1:3], dtype=torch.bool, device=y.keys.device)
                _, h_, s_ = (t.to(y.keys.device) for t in mine[li])
                rowkeep[h_, s_] = False
                ok_k &= torch.equal(x.keys[0][rowkeep], y.keys[0][rowkeep])
        mine_ans = tok.decode(greedy_answer(model, c, q, S, max_new=16)[0], skip_special_tokens=True)
        ok_a = out["answer"] == mine_ans
        res["T5"][name] = {"values_equal": ok_v, "kept_keys_equal": ok_k, "masks_equal": ok_mask,
                           "answers_equal": ok_a, "pipeline_answer": out["answer"], "b1_greedy_answer": mine_ans}
        check(f"T5 {name}: real pipeline cache values/kept keys bitwise equal, masks equal, answer equal",
              ok_v and ok_k and ok_mask and ok_a, json.dumps(res["T5"][name]))

    pipeline_equivalence("none", None, cache0, keep0)

    # ---------------------------------------------------------------- T2/T3/T4 per press
    ada = AdaKVPress(ExpectedAttentionPress(epsilon=1e-2)); ada.compression_ratio = 0.75   # registry expected_attention
    presses = [
        ("snapkv_0.5", "prune", SnapKVPress(compression_ratio=0.5)),
        ("ea_0.75_physical", "prune", ExpectedAttentionPress(compression_ratio=0.75, epsilon=1e-2)),
        ("adakv_ea_0.75", "mask", ada),
        ("lukv_ea_0.875", "mask", LUKVPress(ExpectedAttentionPress(epsilon=2e-2), compression_ratio=0.875, sink=4, window=1)),
        ("kvzip_0.875", "mask", KVzipPress(compression_ratio=0.875)),
    ]
    skip = set(x for x in a.skip.split(",") if x)
    res["T2"], res["T3"] = {}, {}
    L, KV = R.L, R.KV
    for name, mode, press in presses:
        if name in skip:
            continue
        print(f"--- {name} ({mode})", flush=True)
        try:
            c, keep = tf.press_keepset(model, tok, press, ctx)
        except Exception as e:  # noqa: BLE001
            check(f"T2 {name}: press_keepset ran", False, repr(e))
            continue
        r = {}
        lens = [int(l.keys.shape[2]) for l in c.layers]
        counts = keep.sum(-1)                                                    # [L, KV]
        r["kept_frac_mean"] = float(keep.float().mean())
        r["kept_per_head_min_max"] = [int(counts.min()), int(counts.max())]
        r["cache_len_min_max"] = [min(lens), max(lens)]
        # ---- budget
        if name in ("snapkv_0.5", "ea_0.75_physical"):
            nk = compute_n_kept(S, press.compression_ratio)
            ok = bool((counts == nk).all()) and all(x == nk for x in lens)
            check(f"T2 {name}: every (layer, head) keeps n_kept={nk}; cache length {nk}", ok, f"counts {r['kept_per_head_min_max']} lens {r['cache_len_min_max']}")
        elif name == "adakv_ea_0.75":
            nk = compute_n_kept(S, 0.75); n_safe = max(1, int(nk * 0.2))
            ok = bool((counts.sum(-1) == KV * nk).all()) and bool((counts >= n_safe).all()) and all(x == S for x in lens)
            check(f"T2 {name}: per-layer total = KV*n_kept ({KV * nk}), each head >= n_safe ({n_safe}), cache length S", ok,
                  f"per-layer totals {sorted(set(counts.sum(-1).tolist()))[:4]} head min {int(counts.min())}")
        elif name == "lukv_ea_0.875":
            curves = press._budget_curves
            ti = max(0, min(98, int(round(press.compression_ratio * 100)) - 1))
            exp = torch.zeros(L, KV, dtype=torch.long, device=keep.device)
            ties = 0
            for li in range(L):                     # lukv_press.py:152-180, on the same device as the press
                rates = (1.0 - torch.as_tensor(curves[ti, li], device=keep.device, dtype=torch.float32)).clamp(0, 1)
                ideal = rates * S
                tot = max(KV, min(KV * S, int(torch.round(ideal.sum()).item())))
                base = torch.floor(ideal).long()
                rem = tot - int(base.sum())
                if rem > 0:
                    frac = ideal - base
                    kk = min(rem, KV)
                    srt = frac.sort(descending=True).values
                    if kk < KV and bool(srt[kk - 1] == srt[kk]):   # tie at the cut: topk's pick is arbitrary
                        ties += 1
                    base[torch.topk(frac, k=kk).indices] += 1
                exp[li] = base.clamp(1, S)
            mism = (counts != exp)
            r["curve_row"] = ti
            r["lukv_count_mismatch"] = [[int(l), int(h), int(counts[l, h]), int(exp[l, h])] for l, h in mism.nonzero().tolist()]
            r["lukv_layers_with_tie_at_cut"] = ties
            ok = int(mism.sum()) == 0 and bool(keep[:, :, :4].all()) and bool(keep[:, :, S - 1].all()) and all(x == S for x in lens)
            check(f"T2 {name}: per-head counts == LU-KV curve row {ti} (exact); sinks 0-3 and last kept; cache length S", ok,
                  f"head mismatches {r['lukv_count_mismatch']} layers with a tie at the cut {ties}")
        elif name == "kvzip_0.875":
            tot = L * KV * S
            ok = int(keep.sum()) == tot - int(tot * 0.875) and bool(keep[:, :, :4].all()) and all(x == S for x in lens)
            check(f"T2 {name}: total kept = {tot - int(tot * 0.875)}; sinks kept; cache length S", ok, f"total {int(keep.sum())}")
        # ---- B1-TF, immutability, determinism
        cs0 = tf.cache_checksum(c)
        lh = tf.b1_tf_logits(model, c, tail, S)
        lt = tf.b1_tf_logits_tokenwise(model, c, tail, S)
        lh2 = tf.b1_tf_logits(model, c, tail, S)
        cs1 = tf.cache_checksum(c)
        check(f"T2 {name}: cache unchanged by b1_tf calls", cs0 == cs1)
        check(f"T2 {name}: b1_tf_logits deterministic (bitwise)", torch.equal(lh, lh2))
        # ---- KEY CHECK: oracle replay under the harness keep set
        lo = R.tail(rc, tail, tf.gate_from_keep(keep))
        k_ok = kl_rows(lo, lh)
        r["kl_oracle_vs_b1tf_scored"] = stats(k_ok[sc])
        r["kl_oracle_vs_b1tf_all"] = stats(k_ok)
        r["kl_oracle_vs_b1tf_all_argmax_row"] = int(k_ok.argmax())          # rows < n_q-1 are unscored Q rows
        r["argmax_agree_scored"] = float((lo[sc].argmax(-1) == lh[sc].argmax(-1)).float().mean())
        check(f"T2 {name}: KEY KL(B3 || B1-TF) scored max <= {KL_LIMIT}", float(k_ok[sc].max()) <= KL_LIMIT,
              f"max={float(k_ok[sc].max()):.3e} mean={float(k_ok[sc].mean()):.3e} (all-rows max {float(k_ok.max()):.3e})")
        res["T2"][name] = r
        # ---- T3 planted controls
        p = {}
        k_sh = kl_rows(R.tail(rc, tail, tf.gate_from_keep(torch.roll(keep, 1, dims=-1))), lh)
        p["shift1_scored"] = stats(k_sh[sc])
        ratio = float(k_sh[sc].mean()) / max(float(k_ok[sc].mean()), 1e-12)
        p["shift1_ratio_mean"] = ratio
        check(f"T3 {name}: keep mask rolled by 1 caught (mean KL ratio >= {SHIFT_RATIO})", ratio >= SHIFT_RATIO,
              f"ratio={ratio:.1f} shifted mean={float(k_sh[sc].mean()):.3e} max={float(k_sh[sc].max()):.3e}")
        p["F1_full_cache_tail_vs_b1tf_scored"] = stats(kl_rows(lo0, lh)[sc])
        if mode == "prune":
            lbad = tf.b1_tf_logits(model, c, tail, lens[0])
            p["positions_from_compressed_len_scored"] = stats(kl_rows(lo, lbad)[sc])
        res["T3"][name] = p
        print("   T3", json.dumps({k: (v if not isinstance(v, dict) else {kk: f"{vv:.3e}" for kk, vv in v.items() if kk in ("max", "mean")}) for k, v in p.items()}), flush=True)
        # ---- T4 tokenwise
        tw = kl_rows(lt, lh)
        res["T4"][name] = stats(tw)
        res["T4_scored"][name] = stats(tw[sc])
        # ---- T5 the real KVPress pipeline on the same inputs
        pipeline_equivalence(name, press, c, keep)
        del c, keep, lh, lt, lh2, lo
        torch.cuda.empty_cache()

    check("T2 no stale masked state: B1-TF on the no-press cache after all presses is bitwise unchanged",
          torch.equal(tf.b1_tf_logits(model, cache0, tail, S), lh_none))
    allrows = [v for v in res["T4"].values()]
    q999 = max(v["q999"] for v in allrows); mx = max(v["max"] for v in allrows)
    res["T4_summary"] = {"max_q999_over_presses": q999, "max_over_presses": mx, "tau_if_from_this": max(1e-3, 10 * q999),
                         "scored_rows_max_over_presses": max(v["max"] for v in res["T4_scored"].values())}
    check(f"T4 tokenwise vs one-forward: max per-row KL <= {TOKENWISE_SANITY}", mx <= TOKENWISE_SANITY,
          f"q99.9(max over presses)={q999:.3e} max={mx:.3e}")
    res["fails"] = fails
    res["seconds"] = time.time() - t0
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        import os
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print("ALL PASS" if not fails else f"FAILURES: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
