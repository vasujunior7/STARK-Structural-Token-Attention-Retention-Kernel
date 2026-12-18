"""G1b_oracle_equals_harness (configs/gates.yaml v2.4.2; S5 §2.1-§2.2, R45). One shard per GPU; --aggregate.

B3 = the oracle under test (stark/oracle/replay.py: full prefill + masked tail replay, gate from the harness keep-set).
B1 = the harness: KVPress's own pipeline call (its own preprocess, its own press prefill, its own greedy decode).
B1-TF = the harness's compressed cache, teacher-forced (stark/harness/teacher_forced.py).

Per item and regime (question_hidden: context compressed before the question; question_visible: KVPress
--query_aware, i.e. context = context + question, question = ""):
  A_full   = the full-cache greedy answer, from the pipeline with press=None (generation-time logits captured);
  per cell (keep-set x budget mode, CELLS below):
    B1 gen   : pipeline call with the press -> B1's own greedy tokens + generation-time logits (anchor; strata);
    cache, keep = press_keepset(...)           (segments = teacher_forced.encode_like_pipeline; asserted equal
                                                to the ids the pipeline call itself built)
    B1-TF    : b1_tf_logits(cache, Q + A_full)     B1-TF-tw: b1_tf_logits_tokenwise(cache, Q + A_full) (tau)
    anchor   : b1_tf_logits(cache, Q + A_B1) rows vs B1's generation-time rows        (sealed, see below)
    B3       : Replay.tail(full_cache, Q + A_full, gate_from_keep(keep))
    faults   : FaultyReplay(model, F).tail(...) for F1-F3, F5, F6 on every declared cell; F4 on the F4 cell only
  F7 (anchor): faults.split_segments(fault="F7"): the answer prefix goes into the compressed segment
               (ANCHOR_FAULT_CELLS; one extra press prefill each);
  F8 (anchor): faults.scored_rows(shift=1): scored rows shifted by one (every cell).
All KL values are per answer row (Replay.scored rows), KL(B3 || B1-TF), computed in fp32 (fp64 in tier 1).

AGGREGATE RULE (gates.yaml v2.4.4, `refinement_2026_11_23_after_first_run`, a flagged post-hoc owner decision made
after the first full run exposed KVPress's finite fake-key masking): tier-1 1e-10 applies to uniform_physical cells
only; masked presses are certified at tier-2's tau (`masked_at_tau`); the replay-vs-naive fp64 logic check is
reported (`oracle_logic_check`); the tier-1 anchor bound is 1e-9 (--anchor_kl_max_tier1), tier 2 stays at tau.
v2.4.5 (`refinement_2_2026_11_24_anchor`, flagged post-hoc): the anchor is KL-based (100%-argmax dropped), tier-2
anchor = pooled p99 and its CI upper bound <= tau; tier-1 anchor 1e-9 on physical cells, masked cells at tau; F7/F8
must still fail the anchor, else the anchor is VOID (`aggregate_anchor`).
PASS needs every entry of `criteria` (see `aggregate`). Owner values were set in gates.yaml v2.4.3 / v2.4.4.

PRE-DECLARED CHOICES (fixed in this file before any G1b number was seen; [OWNER] = set later by the owner):
  [OWNER] context-necessary (`is_context_necessary`): question_hidden regime; RULER item score (KVPress
          string_match_all, string_match_part for qa_*) == 1.0 with the full cache AND < 1.0 with only the 4 sink
          tokens kept (sinks-only, uniform-physical press, via the KVPress pipeline = harness B1 generations).
  [OWNER] anchor tolerance (R45; now set, KL-based since v2.4.5): --anchor_kl_max (tier 2) / --anchor_kl_max_tier1;
          without them no anchor statistic is emitted, only row counts, and the overall verdict is UNEVALUABLE.
          Anchor rows are written to <out>/anchor/ and are never printed by the runner.
  screening: pool G half A at --length; per task a fixed order (numpy default_rng(0) permutation of that task's
          rows); screened in that order until QUOTA_PER_TASK = ceil(200/13) = 16 context-necessary items per task
          (or the task is exhausted). Selection uses harness generations only (strata_rule).
  cells (CELLS): sinks-only {masked_nonuniform: AdaKV(StreamingLLM n_sink=4), uniform_physical: StreamingLLM
          n_sink=4}, at compression ratio 1 - 4.5/S (keeps exactly 4); EA 0.75 and EA 0.875 {masked_nonuniform:
          registry `expected_attention` = AdaKV(EA eps=1e-2); uniform_physical: EA eps=1e-2}; LU-KV+EA 0.875
          {masked_nonuniform: registry `lukv`}; KVzip 0.875 {masked_nonuniform: registry `kvzip`}; the one
          uniform-physical press: registry `snapkv` at 0.50 (a G0 reference cell in both regimes).
  F4 keep-set: PerLayerCompressionPress(EA eps=1e-2, 0.875 in layers 0-7, 0 elsewhere) (uniform physical).
  needle-lost: task in {niah_single_3, niah_multikey_3} and B1 item score < 1.0 under the registry EA press at
          0.75 or 0.875 in either regime.
  [OWNER] tau rows: per-row KL(B1-TF-tw || B1-TF) over every declared cell (both regimes, all items); computed
          and reported on BOTH the answer rows (proposed default: the pass rule scores answer tokens) and all
          tail rows; tau = max(1e-3, 10 x q99.9). --tau_rows selects; unset -> UNEVALUABLE.
  tier-2 endpoint: pooled 99th percentile of the clean per-row KL over the declared cells; 95% CI by bootstrap
          over items (10,000 resamples, seed 0); pass iff the upper 95% bound <= tau (global CI rule).
  [OWNER] fault preconditions (faults.py): a fault is judged only on cells where it can act: F1/F2 any eviction;
          F3 evictions in layer 0; F4 evictions in layers 0-7 (and only the F4 keep-set); F5 the harness cache is
          physically shortened; F6 the keep-set differs across KV heads. --fault_reading_approved; unset ->
          UNEVALUABLE. Results are also reported per (fault, cell).
  per-item fault statistic: s_i(F) = 99th percentile of item i's per-row KL(F-B3 || B1-TF) over the cells where F's
          precondition holds; F "fails" (is caught) on item i iff s_i(F) > tau (tier 2) or > 1e-10 (tier 1, max
          instead of q99). Share caught over needle-lost items (with >= 1 such cell), Wilson 95% interval;
          requirement: lower bound >= 0.90.
  power: min over needle-lost items of s_i(F1) >= 10 tau, else tier 2 must be redone in fp32 (reported only).
  anchor faults: F7 on ANCHOR_FAULT_CELLS, F8 on every cell; each must fail the anchor on every item it is run on.
  tier 1: SmolLM2-360M-Instruct, fp64 (RMSNorm/RoPE patched to fp64 as in diag_fp64.py), sdpa (math backend);
          items = the first --tier1_per_task items of each task in the screening order (not screened; logic test);
          LU-KV is not applicable (no budget curve for this model) and is recorded as such; a KVPress cell that
          cannot run in fp64 (KVzip: torch.full overflow in its mask) is recorded as not applicable.
          torch 2.6's CUDA float64 (log_)softmax is wrong for odd lengths in ~(1000, 1024) (self-check recorded per
          item; fp32/fp16 unaffected); tier 1 routes softmax (both sides) and SDPA to exact formulas
          (`install_fp64_softmax`, `sdpa_reference`).
"""
from __future__ import annotations

import argparse
import copy
import glob
import inspect
import json
import math
import os
import re
import sys
import time
import types

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

TIER2_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
TIER1_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
N_SINK = 4
ITEMS_MIN = 200
N_TASKS = 13
QUOTA_PER_TASK = math.ceil(ITEMS_MIN / N_TASKS)          # 16
NEEDLE_TASKS = ("niah_single_3", "niah_multikey_3")
TIER1_KL_MAX = 1.0e-10
FAULTS_T2 = ("F1", "F2", "F3", "F5", "F6")             # on every declared cell
FAULT_F4 = "F4"                                         # on the F4 keep-set only
ANCHOR_FAULT_CELLS = ("ea_0.875/masked_nonuniform",)    # F7 (needs an extra press prefill per cell)
OWNER_REQUIRED = ("anchor_tolerance", "anchor_tolerance_tier1", "context_necessary_definition", "tau_rows",
                  "fault_precondition_reading")
NEEDLE_LOST_MIN = 35                                    # gates.yaml v2.4.3 owner_values needle_lost_min


# ====================================================================== harness / segment helpers
def regime_strings(row, regime: str) -> dict:
    """What evaluate.py hands the pipeline: --query_aware moves the question into the context (evaluate.py:360-363)."""
    if regime == "question_visible":
        return {"context": row.context + row.question, "question": "", "answer_prefix": row.answer_prefix}
    if regime == "question_hidden":
        return {"context": row.context, "question": row.question, "answer_prefix": row.answer_prefix}
    raise ValueError(regime)


def segments(tf, tok, row, regime: str):
    """Shared segment helper for B3 and B1-TF (NOT used by the B1 pipeline call, which preprocesses on its own):
    teacher_forced.encode_like_pipeline. Clean split: C = ctx_ids, Q = q_ids (question + template + prefix)."""
    ctx, q = tf.encode_like_pipeline(tok, row.context, row.question, row.answer_prefix, regime=regime)
    return ctx, q


def segments_f7(tf, tok, row, regime: str, ans_ids):
    """F7 (common-mode fault, faults.split_segments): the answer prefix goes into the compressed segment."""
    from stark.oracle.faults import split_segments
    ctx, q_wo = tf.encode_like_pipeline(tok, row.context, row.question, "", regime=regime)
    prefix = tok.encode(row.answer_prefix, add_special_tokens=False, return_tensors="pt")
    return split_segments(ctx, q_wo, prefix, ans_ids.cpu(), fault="F7")


class LogitRecorder:
    """Forward hook on the CausalLM: records logits[0, -1] of every call while active (B1 generation time).
    The prefill (model.model, no lm_head) and KVzip's reconstruction passes do not reach this hook."""

    def __init__(self, model, acc):
        self.rows, self.on, self.acc = [], False, acc
        model.register_forward_hook(self._hook)

    def _hook(self, mod, args, out):
        if self.on:
            self.rows.append(out.logits[0, -1].detach().to(self.acc).clone())

    def __enter__(self):
        self.rows, self.on = [], True
        return self

    def __exit__(self, *a):
        self.on = False


def b1_generate(pipe, rec, press, strings, max_new_tokens):
    """B1 = KVPress pipeline end to end. Returns (answer text, gen logits [n,V], gen ids [1,n], pipeline ids)."""
    captured = {}
    orig = pipe.preprocess

    def pre(*a, **k):
        out = orig(*a, **k)
        captured.update(out)
        return out
    pipe.preprocess = pre
    try:
        with rec:
            out = pipe(strings["context"], question=strings["question"], answer_prefix=strings["answer_prefix"],
                       press=press, max_new_tokens=max_new_tokens)
    finally:
        del pipe.preprocess
    logits = torch.stack(rec.rows)
    ids = logits.argmax(-1)[None]
    return out["answer"], logits, ids, captured


def ruler_score(pred: str, refs, task: str) -> float:
    """KVPress benchmarks/ruler/calculate_metrics.py for one item, in [0, 1]."""
    pred = re.sub(r"[\x00-\x1f]", "", pred.strip()).strip().lower()
    refs = [str(r) for r in refs]
    hits = [1.0 if r.lower() in pred else 0.0 for r in refs]
    return max(hits) if task.split("_")[0] == "qa" else sum(hits) / len(refs)


def is_context_necessary(score_full: float, score_sinks: float) -> bool:
    """[OWNER, pending approval] Context-necessary: correct with the full cache, wrong with only the 4 sinks kept."""
    return score_full >= 1.0 and score_sinks < 1.0


# ====================================================================== presses (cells)
def _registry(kvpress_dir):
    sys.path.insert(0, os.path.join(kvpress_dir, "evaluation"))
    from evaluate_registry import PRESS_REGISTRY
    return PRESS_REGISTRY


def make_cells(reg, n_layers):
    from kvpress import AdaKVPress, ExpectedAttentionPress, PerLayerCompressionPress, StreamingLLMPress

    def fresh(name, cr):
        def f(S):
            p = copy.deepcopy(reg[name]); p.compression_ratio = cr; return p
        return f

    def sinks_cr(S):
        return 1.0 - (N_SINK + 0.5) / S

    cells = [
        ("sinks_only", "masked_nonuniform", lambda S: AdaKVPress(StreamingLLMPress(compression_ratio=sinks_cr(S), n_sink=N_SINK))),
        ("sinks_only", "uniform_physical", lambda S: StreamingLLMPress(compression_ratio=sinks_cr(S), n_sink=N_SINK)),
        ("ea_0.75", "masked_nonuniform", fresh("expected_attention", 0.75)),
        ("ea_0.75", "uniform_physical", lambda S: ExpectedAttentionPress(compression_ratio=0.75, epsilon=1e-2)),
        ("ea_0.875", "masked_nonuniform", fresh("expected_attention", 0.875)),
        ("ea_0.875", "uniform_physical", lambda S: ExpectedAttentionPress(compression_ratio=0.875, epsilon=1e-2)),
        ("lukv_ea_0.875", "masked_nonuniform", fresh("lukv", 0.875)),
        ("kvzip_0.875", "masked_nonuniform", fresh("kvzip", 0.875)),
        ("snapkv_0.50", "uniform_physical", fresh("snapkv", 0.5)),
    ]
    out = {f"{k}/{m}": {"keep_set": k, "budget_mode": m, "make": f, "declared": True} for k, m, f in cells}
    crs = [0.875] * 8 + [0.0] * (n_layers - 8)
    out["f4_ea_0.875_layers0-7/uniform_physical"] = {
        "keep_set": "f4_ea_0.875_layers0-7", "budget_mode": "uniform_physical", "declared": False,
        "make": lambda S: PerLayerCompressionPress(ExpectedAttentionPress(epsilon=1e-2), compression_ratios=list(crs))}
    return out


def sinks_physical(S):
    from kvpress import StreamingLLMPress
    return StreamingLLMPress(compression_ratio=1.0 - (N_SINK + 0.5) / S, n_sink=N_SINK)


# ====================================================================== numerics
def kl_rows(p_logits, q_logits, acc):
    lp, lq = _log_softmax64(p_logits.to(acc), -1), _log_softmax64(q_logits.to(acc), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def r4(t):
    return [float(f"{x:.4e}") for x in t.detach().double().cpu().tolist()]


def cache_lens(cache):
    if hasattr(cache, "layers"):
        return [int(l.keys.shape[-2]) for l in cache.layers]
    if hasattr(cache, "key_cache"):
        return [int(k.shape[-2]) for k in cache.key_cache]
    if hasattr(cache, "keys"):
        return [int(k.shape[-2]) for k in cache.keys]
    return None


def call_tail(R, cache, tail, gate, n_q):
    fn = R.tail
    if "n_q" in inspect.signature(fn).parameters:
        return fn(cache, tail, gate, n_q=n_q)
    return fn(cache, tail, gate)


_TORCH_SOFTMAX, _TORCH_LOG_SOFTMAX = torch.softmax, torch.log_softmax
_F_SOFTMAX, _F_LOG_SOFTMAX, _T_SOFTMAX = F.softmax, F.log_softmax, torch.Tensor.softmax


def _softmax64(x, dim=-1, *a, **k):
    """Exact softmax for float64 CUDA tensors. torch 2.6's CUDA (log_)softmax kernel is WRONG in float64 for odd
    lengths in ~(1000, 1024) with several rows (e.g. length 1005 x 45 rows: max abs error 0.79; it also reads out
    of bounds: an illegal-memory-access crash was observed). fp32/fp16 are unaffected (checked on lengths 5-4093).
    Tier 1 only; other dtypes go to the original kernel."""
    dtype = k.get("dtype")
    if x.dtype == torch.float64 and x.is_cuda and dtype in (None, torch.float64):
        m = x - x.amax(dim, keepdim=True)
        e = m.exp()
        return e / e.sum(dim, keepdim=True)
    return _TORCH_SOFTMAX(x, dim, *a, **k)


def _log_softmax64(x, dim=-1, *a, **k):
    dtype = k.get("dtype")
    if x.dtype == torch.float64 and x.is_cuda and dtype in (None, torch.float64):
        m = x - x.amax(dim, keepdim=True)
        return m - m.exp().sum(dim, keepdim=True).log()
    return _TORCH_LOG_SOFTMAX(x, dim, *a, **k)


def install_fp64_softmax():
    """Tier 1: route torch.softmax / F.softmax / Tensor.softmax / log_softmax (used by Replay, transformers and the
    KVPress scorers) to the exact float64 formulas above. Applied to both sides alike."""
    torch.softmax = _softmax64
    torch.log_softmax = _log_softmax64
    F.softmax = lambda x, dim=None, _stacklevel=3, dtype=None: _softmax64(x, dim, dtype=dtype) if dtype else _softmax64(x, dim)
    F.log_softmax = lambda x, dim=None, _stacklevel=3, dtype=None: _log_softmax64(x, dim, dtype=dtype) if dtype else _log_softmax64(x, dim)
    torch.Tensor.softmax = lambda self, dim, dtype=None: _softmax64(self, dim, dtype=dtype) if dtype else _softmax64(self, dim)


def softmax_fp64_selfcheck():
    """Documents the torch CUDA float64 softmax defect (max abs error vs CPU on random inputs)."""
    g = torch.Generator().manual_seed(0)
    out = {}
    for n in (1005, 1006):
        x = torch.randn(45, n, dtype=torch.float64, generator=g) * 5
        out[f"len_{n}x45"] = float((_TORCH_SOFTMAX(x.cuda(), -1).cpu() - _TORCH_SOFTMAX(x, -1)).abs().max())
    return out


def sdpa_reference(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """Exact softmax(q k^T * scale + mask) v (torch semantics: boolean mask True = attend; is_causal = top-left
    tril). Tier 1 only. EFFICIENT_ATTENTION has no fp64 kernel and the MATH backend inherits the float64 softmax
    defect (`_softmax64`), so tier 1 routes torch.nn.functional.scaled_dot_product_attention (called by
    transformers' sdpa_attention_forward, under KVPress's attention patch) to this function. Everything else in
    the KVPress/transformers path is unchanged."""
    assert dropout_p == 0.0
    if enable_gqa and key.shape[1] != query.shape[1]:
        rep_ = query.shape[1] // key.shape[1]
        key, value = key.repeat_interleave(rep_, 1), value.repeat_interleave(rep_, 1)
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    s = (query @ key.transpose(-1, -2)) * scale
    if is_causal:
        L_, S_ = query.shape[-2], key.shape[-2]
        s = s.masked_fill(~torch.ones(L_, S_, dtype=torch.bool, device=s.device).tril(), float("-inf"))
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else s + attn_mask
    return _softmax64(s, -1) @ value


def sdpa_math_fp64_selfcheck():
    """Documents the torch SDPA MATH fp64 defect: max abs error vs the exact reference on random inputs."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    g = torch.Generator(device="cuda").manual_seed(0)
    out = {}
    for lk in (1005, 1006, 1007):
        q, k, v = (torch.randn(1, 4, n, 64, device="cuda", dtype=torch.float64, generator=g) for n in (1, lk, lk))
        ref = torch.softmax(q @ k.transpose(-1, -2) / 8, -1) @ v
        with sdpa_kernel([SDPBackend.MATH]):
            o = _TORCH_SDPA(q, k, v)
        out[f"key_len_{lk}"] = float((o - ref).abs().max())
    return out


_TORCH_SDPA = F.scaled_dot_product_attention


def patch_fp64(model):
    """Tier 1 only (as in stark/oracle/diag_fp64.py): RMSNorm and RoPE computed in float64."""
    for mod in model.modules():
        if type(mod).__name__.endswith("RMSNorm"):
            def rms64(self, x):
                return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
            mod.forward = types.MethodType(rms64, mod)
    rot = model.model.rotary_emb

    def rope64(self, x, position_ids):
        inv = self.inv_freq.to(torch.float64)
        freqs = position_ids[:, :, None].to(torch.float64) * inv[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        sc = getattr(self, "attention_scaling", 1.0)
        return (emb.cos() * sc).to(x.dtype), (emb.sin() * sc).to(x.dtype)
    rot.forward = types.MethodType(rope64, rot)


# ====================================================================== item order
def task_orders(pool_dir, length):
    df = pd.read_parquet(os.path.join(pool_dir, f"G_{length}_A.parquet"))
    orders = {}
    for task, g in df.groupby("task"):
        idx = np.array(sorted(g.index))
        orders[task] = idx[np.random.default_rng(0).permutation(len(idx))].tolist()
    return df, orders


# ====================================================================== shard
class Ctx:
    pass


def setup(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    import transformers.integrations.sdpa_attention as sa
    import kvpress  # noqa: F401  (registers the pipeline, patches attention)
    from stark.oracle.replay import Replay
    from stark.oracle.faults import FaultyReplay
    from stark.harness import teacher_forced as tf
    c = Ctx()
    c.tier = a.tier
    c.model_id = TIER1_MODEL if a.tier == 1 else a.model
    # tier-2 dtype: fp16 by default, but bf16/fp32 for bf16-native models that overflow fp16 (e.g. Qwen).
    _dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = torch.float64 if a.tier == 1 else _dt.get(getattr(a, "model_dtype", None) or "float16", torch.float16)
    sa.use_gqa_in_sdpa = lambda *x, **k: False          # B0 A2 (as stark/harness/kvpress_eval.py)
    tf.ensure_harness_env()
    c.sdpa_selfcheck = None
    c.tok = AutoTokenizer.from_pretrained(c.model_id)
    c.model = AutoModelForCausalLM.from_pretrained(c.model_id, dtype=dtype, attn_implementation="sdpa").cuda().eval()
    for p in c.model.parameters():
        p.requires_grad_(False)
    if a.tier == 1:
        patch_fp64(c.model)
    c.acc = torch.float64 if a.tier == 1 else torch.float32
    c.pipe = pipeline("kv-press-text-generation", model=c.model, tokenizer=c.tok)
    c.rec = LogitRecorder(c.model, c.acc)
    c.R = Replay(c.model)
    c.faults = {f: FaultyReplay(c.model, fault=f) for f in FAULTS_T2 + (FAULT_F4,)}
    if a.tier == 1:
        # EFFICIENT_ATTENTION has no fp64 kernel. Tier 1 replaces teacher_forced.harness_sdpa (module attribute,
        # at run time; the file is not edited) by the MATH backend, the only SDPA backend that runs fp64.
        from torch.nn.attention import SDPBackend, sdpa_kernel
        tf.harness_sdpa = lambda: sdpa_kernel([SDPBackend.MATH])
        c.sdpa_selfcheck = {"sdpa_math": sdpa_math_fp64_selfcheck(), "softmax": softmax_fp64_selfcheck()}
        print(json.dumps({"torch_fp64_defect_selfcheck_max_abs_err": c.sdpa_selfcheck}), flush=True)
        torch.nn.functional.scaled_dot_product_attention = sdpa_reference
        install_fp64_softmax()
    c.tf = tf
    c.cells = make_cells(_registry(a.kvpress), c.R.L)
    c.lukv_ok = a.tier == 2
    return c


def evaluate_item(c, row, a):
    from stark.oracle.faults import scored_rows
    tf, R, tok = c.tf, c.R, c.tok
    acc = c.acc
    mnt = int(row.max_new_tokens)
    refs = list(row.answer)
    rec = {"task": row.task, "tier": c.tier, "model": c.model_id, "regimes": {},
           "tier1_sdpa": None if c.tier == 2 else {"replaced_by": "sdpa_reference + exact fp64 softmax",
                                                   "torch_fp64_defect_selfcheck": c.sdpa_selfcheck}}
    anc = {"task": row.task, "regimes": {}}
    for regime in ("question_hidden", "question_visible"):
        t_reg = time.time()
        strings = regime_strings(row, regime)
        ctx, q = segments(tf, tok, row, regime)
        ctx, q = ctx.cuda(), q.cuda()
        S, n_q = ctx.shape[1], q.shape[1]
        ans_full, _, a_full, pre = b1_generate(c.pipe, c.rec, None, strings, mnt)
        ids_match = (torch.equal(pre["context_ids"].cpu(), ctx.cpu())
                     and torch.equal(pre["questions_ids"][0].cpu(), q.cpu()))
        if not ids_match:
            raise RuntimeError(f"segment helper != KVPress preprocess ({regime}); the harness alignment is broken")
        tail = torch.cat([q, a_full.to(q.device)], 1)
        with torch.no_grad():
            with tf.harness_sdpa():                      # = the harness's uncompressed prefill, bitwise
                full_cache = R.prefill(ctx)
        rr = {"S": S, "n_q": n_q, "n_ans": int(a_full.shape[1]), "full_answer": ans_full,
              "score_full": ruler_score(ans_full, refs, row.task), "cells": {}}
        ar = {"cells": {}}
        for name, cell in c.cells.items():
            if cell["keep_set"].startswith("lukv") and not c.lukv_ok:
                rr["cells"][name] = {"not_applicable": "no LU-KV budget curve for this model"}
                continue
            def _cell():
                t0 = time.time(); tm = {}
                cr = {"keep_set": cell["keep_set"], "budget_mode": cell["budget_mode"], "declared": cell["declared"]}
                # -- B1: harness generation (pipeline end to end)
                ans_b1, gen_logits, a_b1, _ = b1_generate(c.pipe, c.rec, cell["make"](S), strings, mnt)
                cr["b1_answer"] = ans_b1; cr["b1_score"] = ruler_score(ans_b1, refs, row.task)
                tm["b1_gen"] = time.time() - t0; t1 = time.time()
                # -- harness cache + keep-set (helper segments)
                cache, keep = tf.press_keepset(c.model, tok, cell["make"](S), ctx)
                lens0 = cache_lens(cache)
                tm["press_keepset"] = time.time() - t1; t1 = time.time()
                with torch.no_grad():
                    l_tf = tf.b1_tf_logits(c.model, cache, tail, S)
                    cr["b1_tf_dtype"] = str(l_tf.dtype)
                    assert cache_lens(cache) == lens0, "b1_tf_logits changed the cache"
                    tm["b1_tf"] = time.time() - t1; t1 = time.time()
                    if cell["declared"]:
                        l_tw = tf.b1_tf_logits_tokenwise(c.model, cache, tail, S)
                        assert cache_lens(cache) == lens0, "b1_tf_logits_tokenwise changed the cache"
                        cr["kl_tw_vs_tf"] = r4(kl_rows(R.scored(l_tw, n_q), R.scored(l_tf, n_q), acc))
                        cr["kl_tw_vs_tf_all_rows"] = r4(kl_rows(l_tw, l_tf, acc))
                        tm["b1_tf_tokenwise"] = time.time() - t1; t1 = time.time()
                    # -- anchor (sealed): B1-TF fed B1's own greedy tokens vs B1's generation-time logits
                    l_anc = tf.b1_tf_logits(c.model, cache, torch.cat([q, a_b1.to(q.device)], 1), S)
                    assert cache_lens(cache) == lens0
                    rows_tf = scored_rows(l_anc, n_q)                 # n_gen rows (== Replay.scored)
                    rows_f8 = scored_rows(l_anc, n_q, shift=1)        # F8: scored rows shifted by one
                    ar["cells"][name] = {
                        "n_rows": int(gen_logits.shape[0]),
                        "clean_kl": r4(kl_rows(gen_logits, rows_tf, acc)),
                        "clean_argmax_agree": (gen_logits.argmax(-1) == rows_tf.argmax(-1)).int().tolist(),
                        "F8_kl": r4(kl_rows(gen_logits, rows_f8, acc)),
                        "F8_argmax_agree": (gen_logits.argmax(-1) == rows_f8.argmax(-1)).int().tolist()}
                    tm["anchor_tf"] = time.time() - t1; t1 = time.time()
                    # -- B3 and the planted faults
                    gate = tf.gate_from_keep(keep)
                    kept = keep.float()
                    cr["keep_frac"] = float(kept.mean()); cr["keep_frac_layer_minmax"] = [float(kept.mean((1, 2)).min()), float(kept.mean((1, 2)).max())]
                    cr["sinks_all_kept"] = bool(keep[..., :N_SINK].all())
                    lens = torch.tensor(lens0)
                    ev0 = ~keep[0]; ev07 = ~keep[:8]
                    cr["fault_precondition"] = {
                        "F1": bool((~keep).any()), "F2": bool((~keep).any()),
                        "F3": bool(ev0.any()),                                   # layer 0 has evictions
                        "F4": bool(ev07.any()),                                  # layers 0-7 have evictions
                        "F5": bool((lens < S).any()),                            # the harness cache is shortened
                        "F6": bool((keep != keep[:, :1]).any())}                 # keep differs across KV heads
                    l_b3 = R.tail(full_cache, tail, gate)
                    ref_rows = R.scored(l_tf, n_q)
                    cr["kl_b3_vs_tf"] = r4(kl_rows(R.scored(l_b3, n_q), ref_rows, acc))
                    tm["b3"] = time.time() - t1; t1 = time.time()
                    flist = FAULTS_T2 if cell["declared"] else (FAULT_F4,)
                    cr["faults"] = {}
                    for fz in flist:
                        lf = call_tail(c.faults[fz], full_cache, tail, gate, n_q)
                        cr["faults"][fz] = r4(kl_rows(R.scored(lf, n_q), ref_rows, acc))
                    tm["faults"] = time.time() - t1; t1 = time.time()
                del cache, l_tf, l_anc
                # -- F7 (anchor common-mode fault): faulty shared helper -> extra press prefill
                if name in ANCHOR_FAULT_CELLS:
                    ctx7, tail7, nq7 = segments_f7(tf, tok, row, regime, a_b1)
                    ctx7, tail7 = ctx7.cuda(), tail7.cuda()
                    cache7, _ = tf.press_keepset(c.model, tok, cell["make"](ctx7.shape[1]), ctx7)
                    with torch.no_grad():
                        l7 = tf.b1_tf_logits(c.model, cache7, tail7, ctx7.shape[1])
                    rows7 = scored_rows(l7, nq7)
                    ar["cells"][name]["F7_kl"] = r4(kl_rows(gen_logits, rows7, acc))
                    ar["cells"][name]["F7_argmax_agree"] = (gen_logits.argmax(-1) == rows7.argmax(-1)).int().tolist()
                    del cache7, l7
                    tm["anchor_F7"] = time.time() - t1
                cr["seconds"] = {k: round(v, 2) for k, v in tm.items()}
                cr["seconds_total"] = round(time.time() - t0, 2)
                rr["cells"][name] = cr
                torch.cuda.empty_cache()
            try:
                _cell()
            except Exception as e:                       # tier 1: record a KVPress cell that cannot run in fp64
                if c.tier == 2:
                    raise
                rr["cells"][name] = {"not_applicable": f"{type(e).__name__}: {e}"[:300],
                                     "keep_set": cell["keep_set"], "budget_mode": cell["budget_mode"]}
                ar["cells"].pop(name, None)
                torch.cuda.empty_cache()
        del full_cache
        rr["seconds"] = round(time.time() - t_reg, 1)
        rec["regimes"][regime] = rr
        anc["regimes"][regime] = ar
    return rec, anc


def screen_item(c, row):
    """Context-necessary screen, question_hidden regime, harness (pipeline) generations only."""
    t0 = time.time()
    strings = regime_strings(row, "question_hidden")
    mnt = int(row.max_new_tokens)
    ans_full, _, _, pre = b1_generate(c.pipe, c.rec, None, strings, mnt)
    S = pre["context_ids"].shape[1]
    ans_s, _, _, _ = b1_generate(c.pipe, c.rec, sinks_physical(S), strings, mnt)
    sf, ss = ruler_score(ans_full, list(row.answer), row.task), ruler_score(ans_s, list(row.answer), row.task)
    return {"task": row.task, "S": int(S), "full_answer": ans_full, "sinks_answer": ans_s,
            "score_full": sf, "score_sinks": ss, "context_necessary": is_context_necessary(sf, ss),
            "seconds": round(time.time() - t0, 1)}


def _dump_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def run_shard(a):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    c = setup(a)
    df, orders = task_orders(a.pools, a.length)
    tasks = sorted(orders) if not a.tasks else a.tasks.split(",")
    mine = tasks[a.shard::a.nshards]
    out = a.out
    for d in ("screen", "items", "anchor"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    backend = [SDPBackend.MATH] if a.tier == 1 else [SDPBackend.EFFICIENT_ATTENTION]
    with sdpa_kernel(backend):
        for task in mine:
            found = 0
            limit = a.tier1_per_task if a.tier == 1 else a.quota
            for idx in orders[task]:
                if found >= limit:
                    break
                row = df.loc[idx]
                if a.tier == 2:
                    sf = os.path.join(out, "screen", f"{task}_{idx}.json")
                    if os.path.exists(sf):
                        scr = json.load(open(sf))
                    else:
                        scr = screen_item(c, row)
                        _dump_atomic(scr, sf)
                        print(json.dumps({"screen": int(idx), "task": task, "cn": scr["context_necessary"],
                                          "full": scr["score_full"], "sinks": scr["score_sinks"], "s": scr["seconds"]}), flush=True)
                    if not scr["context_necessary"]:
                        continue
                rank = found                 # rank of this item among the task's context-necessary items, in order
                found += 1
                if rank % a.rank_nshards != a.rank_shard:   # parallelise within a task; selection is unchanged
                    continue
                f = os.path.join(out, "items", f"item_{idx}.json")
                if os.path.exists(f):
                    continue
                t0 = time.time()
                rec, anc = evaluate_item(c, row, a)
                rec["item"] = int(idx); rec["seconds"] = round(time.time() - t0, 1)
                anc["item"] = int(idx)
                _dump_atomic(anc, os.path.join(out, "anchor", f"item_{idx}.json"))   # sealed: never printed
                _dump_atomic(rec, f)
                summ = {"item": int(idx), "task": task, "s": rec["seconds"]}
                for rg, rr in rec["regimes"].items():
                    cl = [x for cc in rr["cells"].values() if cc.get("declared") for x in cc["kl_b3_vs_tf"]]
                    tw = [x for cc in rr["cells"].values() if cc.get("declared") for x in cc["kl_tw_vs_tf"]]
                    summ[rg] = {"n_ans": rr["n_ans"], "clean_max": max(cl), "tw_max": max(tw),
                                "s": rr["seconds"]}
                print(json.dumps(summ), flush=True)


# ====================================================================== aggregate
def boot_ci(per_item, stat, B=10_000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(per_item)
    point = stat(np.concatenate(per_item))
    bs = np.empty(B)
    for b in range(B):
        bs[b] = stat(np.concatenate([per_item[i] for i in rng.integers(0, n, n)]))
    return float(point), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), n


def wilson(k, n, z=1.959964):
    if n == 0:
        return None, None, None, 0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half), n


def _cells(rec, declared=None):
    for rg, rr in rec["regimes"].items():
        for name, cc in rr["cells"].items():
            if "not_applicable" in cc or (declared is not None and cc.get("declared") != declared):
                continue
            yield rg, name, cc


def _rows(rec, key, declared=True, cell_filter=None):
    """Concatenated per-row values of `key` over the item's cells. Fault keys (F1..F6) use only the cells where
    that fault's precondition holds (pending owner approval of this reading)."""
    out = []
    for rg, name, cc in _cells(rec, declared):
        if cell_filter and not cell_filter(rg, name):
            continue
        if key.startswith("F"):
            if not cc.get("fault_precondition", {}).get(key, False):
                continue
            v = cc.get("faults", {}).get(key)
        else:
            v = cc.get(key)
        if v is not None:
            out.extend(v)
    return np.array(out, dtype=float)


def needle_lost(rec):
    if rec["task"] not in NEEDLE_TASKS:
        return False
    return any(rr["cells"][c]["b1_score"] < 1.0 for rr in rec["regimes"].values()
               for c in ("ea_0.75/masked_nonuniform", "ea_0.875/masked_nonuniform"))


def _stat(rows, tier):
    if len(rows) == 0:
        return None
    return float(rows.max()) if tier == 1 else float(np.quantile(rows, 0.99))


def fault_stat(rec, fz, tier, cell_filter=None):
    return _stat(_rows(rec, fz, declared=(fz != FAULT_F4), cell_filter=cell_filter), tier)


def _fault_table(recs, tier, thr):
    """Per fault: share of items caught (over items with >= 1 cell meeting the precondition; the item statistic
    pools the item's applicable cells over both regimes), and the same per (regime, keep-set, budget mode) cell."""
    names = sorted({f"{rg}:{n}" for r in recs for rg, n, _ in _cells(r)})
    out = {}
    for fz in FAULTS_T2 + (FAULT_F4,):
        s = [x for x in (fault_stat(r, fz, tier) for r in recs) if x is not None]
        k = sum(x > thr for x in s)
        per_cell = {}
        for n in names:
            sc = [x for x in (fault_stat(r, fz, tier, lambda rg, m, n=n: f"{rg}:{m}" == n) for r in recs) if x is not None]
            if sc:
                per_cell[n] = {"caught": int(sum(x > thr for x in sc)), "n_items": len(sc), "min_stat": min(sc)}
        out[fz] = {"caught": int(k), "n_items_with_precondition": len(s), "min_stat": min(s, default=None),
                   "wilson95": wilson(k, len(s)), "per_cell": per_cell}
    return out


def aggregate_tier2(d, owner):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "items", "item_*.json")))]
    if not recs:
        return {"status": "no items"}, None
    tw_ans = [_rows(r, "kl_tw_vs_tf") for r in recs]
    tw_all = [_rows(r, "kl_tw_vs_tf_all_rows") for r in recs]
    q_ans = float(np.quantile(np.concatenate(tw_ans), 0.999))
    q_all = float(np.quantile(np.concatenate(tw_all), 0.999))
    taus = {"answer": max(1e-3, 10 * q_ans), "all": max(1e-3, 10 * q_all)}
    rows_choice = owner.get("tau_rows") or "answer"          # proposed default; owner value pending
    tau = taus[rows_choice]
    clean = [_rows(r, "kl_b3_vs_tf") for r in recs]
    p99 = boot_ci(clean, lambda x: np.quantile(x, 0.99))
    per_cell = {}
    for r in recs:
        for rg, name, cc in _cells(r):
            per_cell.setdefault(f"{rg}:{name}", []).extend(cc["kl_b3_vs_tf"])
    per_cell = {k: {"p99": float(np.quantile(v, 0.99)), "max": float(np.max(v)), "n_rows": len(v)}
                for k, v in per_cell.items()}
    nl = [r for r in recs if needle_lost(r)]
    ft_nl = _fault_table(nl, 2, tau) if nl else {}
    ft_all = _fault_table(recs, 2, tau)
    faults = {}
    for fz in FAULTS_T2 + (FAULT_F4,):
        w = ft_nl[fz]["wilson95"] if nl else (None, None, None, 0)
        # Wilson lower bound of n/n is n/(n+3.84): >= 0.90 needs >= 35 needle-lost items with a cell meeting
        # the precondition (owner decision: item count vs interval method), see "fault_rule_feasible".
        faults[fz] = {"needle_lost (share, lo95, hi95, n)": w,
                      "pass (lo95 >= 0.90)": (w[1] is not None and w[1] >= 0.90),
                      "needle_lost_per_cell": ft_nl[fz]["per_cell"] if nl else {},
                      "all_items": {k: ft_all[fz][k] for k in ("caught", "n_items_with_precondition", "min_stat")},
                      "all_items_per_cell": ft_all[fz]["per_cell"],
                      "min_stat_needle_lost": ft_nl[fz]["min_stat"] if nl else None,
                      "fault_rule_feasible (wilson lo95 of n/n >= 0.90)": (wilson(w[3], w[3])[1] or 0) >= 0.90}
    f1min = faults["F1"]["min_stat_needle_lost"]
    f1_cells = ft_nl["F1"]["per_cell"] if nl else {}
    f1min_cell = min((v["min_stat"] for v in f1_cells.values()), default=None)
    f1argmin_cell = min(f1_cells, key=lambda k: f1_cells[k]["min_stat"]) if f1_cells else None
    tasks = {}
    for r in recs:
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
    pending = "" if owner.get("tau_rows") else " (proposed default; owner value pending)"
    out = {
        "n_items": len(recs), "items_min": ITEMS_MIN, "items_min_met": len(recs) >= ITEMS_MIN, "items_per_task": tasks,
        "n_needle_lost": len(nl),
        "tau": {"rows_used": rows_choice + pending,
                "answer_rows": {"q99.9": q_ans, "tau": taus["answer"], "max": float(np.concatenate(tw_ans).max()),
                                "n_rows": int(sum(len(x) for x in tw_ans))},
                "all_tail_rows": {"q99.9": q_all, "tau": taus["all"], "max": float(np.concatenate(tw_all).max()),
                                  "n_rows": int(sum(len(x) for x in tw_all))},
                "tau": tau, "direction": "KL(B1-TF-tokenwise || B1-TF)"},
        "endpoint_p99_clean_kl (point, lo95, hi95, n_items)": p99,
        "endpoint_n_rows": int(sum(len(x) for x in clean)),
        "tier2_pass (hi95 <= tau)": p99[2] <= tau, "tier2_pass_point (p99 <= tau)": p99[0] <= tau,
        "tier2_pass_under_each_tau": {k: p99[2] <= v for k, v in taus.items()},
        "per_cell": per_cell, "planted_faults": faults,
        "power": {"reading": "pooled: item statistic over the item's cells (gates.yaml fault_rule_reading: pooled)",
                  "min_F1_stat_needle_lost": f1min, "ratio_to_tau": (f1min / tau) if f1min else None,
                  "ok (>= 10x)": bool(f1min is not None and f1min >= 10 * tau),
                  "per_cell_reading": {"min_F1_stat": f1min_cell, "at_cell": f1argmin_cell,
                                       "ratio_to_tau": (f1min_cell / tau) if f1min_cell else None,
                                       "ok (>= 10x)": bool(f1min_cell is not None and f1min_cell >= 10 * tau)},
                  "note": "if not ok, gates.yaml requires tier 2 to be redone in fp32 (not done automatically)"},
        "b1_tf_dtypes": sorted({cc.get("b1_tf_dtype") for r in recs for _, _, cc in _cells(r)}),
        "seconds_per_item_mean": float(np.mean([r["seconds"] for r in recs])),
    }
    out["anchor"] = aggregate_anchor(d, owner, tau, tier=2)
    return out, tau


def aggregate_tier1(d, owner, tau=None):
    """Tier 1 (gates.yaml v2.4.4 refinement_2026_11_23_after_first_run): the strict 1e-10 rule applies to
    PHYSICAL-PRUNING cells (uniform_physical) only; masked cells are reported, not held to 1e-10."""
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "items", "item_*.json")))]
    if not recs:
        return {"status": "no items"}
    allc = np.concatenate([_rows(r, "kl_b3_vs_tf", dec) for r in recs for dec in (True, False)])
    by_mode, n_by_mode = {}, {}
    for mode in ("masked_nonuniform", "uniform_physical"):
        v = np.concatenate([_rows(r, "kl_b3_vs_tf", dec, lambda rg, n, m=mode: n.endswith(m))
                            for r in recs for dec in (True, False)])
        by_mode[mode] = float(v.max()) if len(v) else None
        n_by_mode[mode] = int(len(v))
    per_cell = {}
    for r in recs:
        for rg, rr in r["regimes"].items():
            for name, cc in rr["cells"].items():
                if "not_applicable" in cc:
                    per_cell.setdefault(name, {"not_applicable": cc["not_applicable"]})
                else:
                    e = per_cell.setdefault(name, {"max": 0.0, "n_rows": 0})
                    if "max" in e:
                        e["max"] = max(e["max"], max(cc["kl_b3_vs_tf"])); e["n_rows"] += len(cc["kl_b3_vs_tf"])
    ft = _fault_table(recs, 1, TIER1_KL_MAX)
    faults = {fz: {**{k: v[k] for k in ("caught", "n_items_with_precondition", "min_stat", "per_cell")},
                   "pass (every item)": v["n_items_with_precondition"] > 0
                   and v["caught"] == v["n_items_with_precondition"]}
              for fz, v in ft.items()}
    clean_max = float(np.max(allc))
    phys = by_mode["uniform_physical"]
    tw = np.concatenate([_rows(r, "kl_tw_vs_tf") for r in recs])
    return {"n_items": len(recs), "threshold": TIER1_KL_MAX,
            "strict_rule_physical_cells": {"max_per_row_kl": phys, "n_rows": n_by_mode["uniform_physical"],
                                           "pass (<= 1e-10)": phys is not None and phys <= TIER1_KL_MAX},
            "masked_cells_descriptive": {"max_per_row_kl": by_mode["masked_nonuniform"],
                                         "n_rows": n_by_mode["masked_nonuniform"],
                                         "note": "not held to 1e-10 (v2.4.4): KVPress masks with a finite fake key"},
            "clean_pass": phys is not None and phys <= TIER1_KL_MAX,
            "as_originally_specified_all_cells": {"max_per_row_kl": clean_max, "pass": clean_max <= TIER1_KL_MAX},
            "clean_max_by_budget_mode": by_mode, "per_cell": per_cell,
            "tw_vs_tf_max": float(tw.max()), "planted_faults": faults,
            "sdpa": recs[0].get("tier1_sdpa"),
            "b1_tf_dtypes": sorted({cc.get("b1_tf_dtype") for r in recs for _, _, cc in _cells(r)}),
            "anchor": aggregate_anchor(d, owner, tau, tier=1)}


def masked_at_tau(d, tau):
    """v2.4.4: masked/non-uniform presses certified at tier-2's tau. Pass = every masked (regime, cell) p99 <= tau
    AND the upper 95% bound (bootstrap over items) of the pooled masked p99 <= tau."""
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "items", "item_*.json")))]
    is_m = lambda rg, n: n.endswith("masked_nonuniform")
    pooled = [_rows(r, "kl_b3_vs_tf", True, is_m) for r in recs]
    pooled = [x for x in pooled if len(x)]
    p = boot_ci(pooled, lambda x: np.quantile(x, 0.99))
    cells = {}
    for r in recs:
        for rg, name, cc in _cells(r, True):
            if is_m(rg, name):
                cells.setdefault(f"{rg}:{name}", []).extend(cc["kl_b3_vs_tf"])
    cells = {k: {"p99": float(np.quantile(v, 0.99)), "max": float(np.max(v)), "n_rows": len(v)} for k, v in cells.items()}
    every = all(v["p99"] <= tau for v in cells.values())
    return {"tau": tau, "per_cell": cells, "every_cell_p99_le_tau": every,
            "pooled_masked_p99 (point, lo95, hi95, n_items)": p,
            "pass": bool(every and p[2] <= tau)}


def oracle_logic_check(diag_path, t1):
    """v2.4.4: replay == naive recomputation, both with exact -inf, in fp64 (no harness involved)."""
    out = {"source": diag_path}
    try:
        s = json.load(open(diag_path))["summary"]
        out["replay_vs_naive_max_absdiff_manual_prefill"] = s.get("max_absdiff_manual_prefill")
        out["logic_ok (<= 1e-9)"] = s.get("logic_ok (manual-prefill replay vs naive <= 1e-9)")
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["tier1_uniform_physical_max_kl_vs_harness"] = (t1.get("strict_rule_physical_cells") or {}).get("max_per_row_kl")
    return out


def aggregate_anchor(d, owner, tau, tier):
    """Anchor (gates.yaml v2.4.5, refinement_2_2026_11_24_anchor; flagged post-hoc owner decision): KL-based, the
    100%-argmax clause is dropped (argmax agreement is reported only).
      tier 2: pooled p99 of per-row KL(B1 generation || B1-TF) over every item and cell <= tau AND its 95% CI upper
              bound (bootstrap over items, 10,000 resamples, seed 0) <= tau (the main tier-2 endpoint form);
      tier 1: max per-row KL <= 1e-9 on uniform_physical cells; masked cells certified at tier-2's tau (every masked
              cell's p99 <= tau AND pooled masked p99 CI upper bound <= tau), mirroring v2.4.4.
    Discriminating power: F7 and F8 must still fail the anchor on every item they are run on: item statistic =
    99th percentile of the item's F rows over its cells; fails iff > tau (conservative: tau >= 1e-9). If either is
    not caught on every item, the anchor is VOID."""
    files = sorted(glob.glob(os.path.join(d, "anchor", "item_*.json")))
    if owner.get("anchor_tolerance") is None or (tier == 1 and owner.get("anchor_tolerance_tier1") is None):
        return {"status": "UNEVALUABLE: anchor tolerance for this tier unset; anchor files not opened",
                "n_files": len(files)}
    if tau is None:
        return {"status": "UNEVALUABLE: tier-2 tau unavailable", "n_files": len(files)}
    kl_t2 = owner["anchor_tolerance"]["kl_max"]
    kl_t2 = tau if kl_t2 == "tau" else float(kl_t2)
    clean_all, clean_phys, clean_mask, mask_cells = [], [], [], {}
    f7, f8, flips, n_rows = {}, {}, 0, 0
    for f in files:
        a = json.load(open(f))
        ca, cp, cm, r7, r8 = [], [], [], [], []
        for rg, rr in a["regimes"].items():
            for name, cc in rr["cells"].items():
                k = cc["clean_kl"]
                ca.extend(k); n_rows += len(k); flips += int(len(k) - sum(cc["clean_argmax_agree"]))
                if name.endswith("uniform_physical"):
                    cp.extend(k)
                else:
                    cm.extend(k); mask_cells.setdefault(f"{rg}:{name}", []).extend(k)
                r8.extend(cc["F8_kl"])
                if "F7_kl" in cc:
                    r7.extend(cc["F7_kl"])
        clean_all.append(np.array(ca, float)); clean_phys.append(np.array(cp, float)); clean_mask.append(np.array(cm, float))
        if r7:
            f7[a["item"]] = float(np.quantile(r7, 0.99))
        f8[a["item"]] = float(np.quantile(r8, 0.99))
    res = {"tier": tier, "criterion": "KL-based (gates.yaml v2.4.5); argmax agreement reported only",
           "n_items": len(files), "n_rows": n_rows,
           "argmax_flips_descriptive": {"rows": flips, "share": flips / n_rows if n_rows else None}}

    def fault(dct, name):
        v = list(dct.values())
        return {"items_failing_anchor": int(sum(x > tau for x in v)), "n_items": len(v),
                "min_item_p99_kl": min(v, default=None), "median_item_p99_kl": float(np.median(v)) if v else None,
                f"{name}_fails_anchor (every item)": bool(v) and all(x > tau for x in v)}
    res["F7"] = fault(f7, "F7"); res["F8"] = fault(f8, "F8")
    res["discriminating_power_ok"] = res["F7"]["F7_fails_anchor (every item)"] and res["F8"]["F8_fails_anchor (every item)"]
    if tier == 2:
        p = boot_ci([x for x in clean_all if len(x)], lambda x: np.quantile(x, 0.99))
        res.update({"kl_max": kl_t2, "pooled_p99_kl (point, lo95, hi95, n_items)": p,
                    "max_row_kl": float(np.concatenate(clean_all).max()),
                    "rows_above_kl_max": int((np.concatenate(clean_all) > kl_t2).sum()),
                    "clean_pass": bool(p[0] <= kl_t2 and p[2] <= kl_t2)})
    else:
        k1 = float(owner["anchor_tolerance_tier1"])
        phys = np.concatenate(clean_phys)
        pm = boot_ci([x for x in clean_mask if len(x)], lambda x: np.quantile(x, 0.99)) if any(len(x) for x in clean_mask) else None
        cells = {c: {"p99": float(np.quantile(v, 0.99)), "max": float(np.max(v)), "n_rows": len(v)} for c, v in mask_cells.items()}
        mask_ok = bool(pm is not None and pm[2] <= tau and all(v["p99"] <= tau for v in cells.values()))
        phys_ok = bool(len(phys) and phys.max() <= k1)
        res.update({"physical_cells": {"kl_max": k1, "max_row_kl": float(phys.max()) if len(phys) else None,
                                       "n_rows": int(len(phys)), "pass": phys_ok},
                    "masked_cells_certified_at_tau": {"tau": tau, "per_cell": cells,
                                                      "pooled_p99 (point, lo95, hi95, n_items)": pm, "pass": mask_ok},
                    "clean_pass": phys_ok and mask_ok})
    if not res["discriminating_power_ok"]:
        res["status"] = "VOID: F7 or F8 no longer fails the anchor"
    return res


def aggregate(a):
    owner = {k: None for k in OWNER_REQUIRED}
    if a.anchor_kl_max is not None:   # v2.4.5: KL-based; --anchor_argmax_min is no longer used
        owner["anchor_tolerance"] = {"kl_max": a.anchor_kl_max if a.anchor_kl_max == "tau" else float(a.anchor_kl_max),
                                     "argmax": "dropped (gates.yaml v2.4.5); reported only"}
    if a.anchor_kl_max_tier1 is not None:
        owner["anchor_tolerance_tier1"] = float(a.anchor_kl_max_tier1)
    owner["context_necessary_definition"] = a.cn_definition_approved
    owner["tau_rows"] = a.tau_rows
    owner["fault_precondition_reading"] = a.fault_reading_approved
    missing = [k for k in OWNER_REQUIRED if owner[k] is None]
    t2, tau = aggregate_tier2(os.path.join(a.out, "tier2"), owner)
    t1 = aggregate_tier1(os.path.join(a.out, "tier1"), owner, tau)
    out = {"gate": "G1b_oracle_equals_harness", "gates_yaml_version": "2.4.5",
           "rule_source": "configs/gates.yaml G1b_oracle_equals_harness incl. refinement_2026_11_23_after_first_run "
                          "(v2.4.4) and refinement_2_2026_11_24_anchor (v2.4.5); both flagged, post-hoc owner decisions",
           "owner_values": owner, "owner_values_missing": missing, "tier1": t1, "tier2": t2}
    if tau is not None:
        out["masked_presses_certified_at_tau"] = masked_at_tau(os.path.join(a.out, "tier2"), tau)
    out["oracle_logic_check"] = oracle_logic_check(a.diag_fp64, t1 if "status" not in t1 else {})
    checks = {}
    if missing:
        verdict = "UNEVALUABLE"
    elif "status" in t1 or "status" in t2 or not t2.get("items_min_met"):
        verdict = "INCOMPLETE"
    else:
        an1, an2 = t1["anchor"], t2["anchor"]
        nl_ok = t2["n_needle_lost"] >= NEEDLE_LOST_MIN
        checks = {
            "tier1_physical_le_1e-10": t1["clean_pass"],
            "tier2_endpoint_hi95_le_tau": t2["tier2_pass (hi95 <= tau)"],
            "masked_presses_certified_at_tau": out["masked_presses_certified_at_tau"]["pass"],
            "tier1_faults_fail_every_item": all(v["pass (every item)"] for v in t1["planted_faults"].values()),
            "tier2_faults_needle_lost_wilson_lo95_ge_0.90": all(v["pass (lo95 >= 0.90)"] for v in t2["planted_faults"].values()),
            f"needle_lost_n_ge_{NEEDLE_LOST_MIN}": nl_ok,
            "power_pooled_ge_10x_tau": t2["power"]["ok (>= 10x)"],
            "anchor_tier1_kl (physical <= 1e-9, masked at tau)": bool(an1.get("clean_pass")),
            "anchor_tier2_kl (pooled p99 and CI upper <= tau)": bool(an2.get("clean_pass")),
            "anchor_F7_F8_fail_tier1": bool(an1.get("discriminating_power_ok")),
            "anchor_F7_F8_fail_tier2": bool(an2.get("discriminating_power_ok")),
        }
        controls = (checks["tier1_faults_fail_every_item"] and checks["tier2_faults_needle_lost_wilson_lo95_ge_0.90"])
        anchor_void = not (checks["anchor_F7_F8_fail_tier1"] and checks["anchor_F7_F8_fail_tier2"])
        if anchor_void:
            verdict = "VOID (anchor: F7 or F8 no longer fails the anchor; v2.4.5)"
        elif not nl_ok:
            verdict = (f"INCONCLUSIVE (needle-lost n = {t2['n_needle_lost']} < {NEEDLE_LOST_MIN}: the fault criterion is "
                       "reported descriptively, never loosened)")
        elif not controls:
            verdict = "VOID (a planted fault was not caught; R55 / re-run rule)"
        elif not checks["power_pooled_ge_10x_tau"]:
            verdict = "REDO_TIER2_IN_FP32 (power rule)"
        elif all(checks.values()):
            verdict = "PASS"
        else:
            verdict = "FAIL"
    out["criteria"] = checks
    out["G1b_verdict"] = verdict
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "g1b_verdict.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=2, choices=[1, 2])
    ap.add_argument("--model", default=TIER2_MODEL)
    ap.add_argument("--kvpress", default="/workspace/cshsi/kvpress")
    ap.add_argument("--pools", default="/workspace/cshsi/pools")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--quota", type=int, default=QUOTA_PER_TASK, help="context-necessary items per task (tier 2)")
    ap.add_argument("--tier1_per_task", type=int, default=1)
    ap.add_argument("--tasks", default="", help="comma list (smoke tests); default all 13")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--rank_shard", type=int, default=0, help="within-task split: evaluate CN items with rank %% n == k")
    ap.add_argument("--rank_nshards", type=int, default=1)
    ap.add_argument("--out", default="results/g1b")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--anchor_kl_max", default=None, help="[OWNER] number or 'tau'; unset -> anchor UNEVALUABLE")
    ap.add_argument("--anchor_argmax_min", default=None, help="unused since gates.yaml v2.4.5 (anchor is KL-based)")
    ap.add_argument("--anchor_kl_max_tier1", default=None, help="[OWNER] tier-1 anchor per-row KL bound (v2.4.4: 1e-9)")
    ap.add_argument("--diag_fp64", default="results/g1/diag_fp64.json", help="replay-vs-naive fp64 logic check (v2.4.4)")
    ap.add_argument("--cn_definition_approved", default=None, help="[OWNER] reference to the approval (commit/note)")
    ap.add_argument("--tau_rows", default=None, choices=["answer", "all"], help="[OWNER] rows for tau calibration")
    ap.add_argument("--fault_reading_approved", default=None,
                    help="[OWNER] approval reference: faults judged only on cells where their precondition holds")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a)
    else:
        a.out = os.path.join(a.out, f"tier{a.tier}")
        run_shard(a)
