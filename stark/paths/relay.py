"""G3b_relay (configs/gates.yaml v2.4.5 G3b_relay; S5 §2.3, M02/M03). Relay split of eviction damage.

Measures, BEFORE any read-path analysis (before F, B, Delta or mu_f/Sigma_f exist), how much of the
eviction damage that reaches the answer travels the DIRECT path (answer rows reading the evicted context)
vs a RELAY through question/template rows (the Q rows). Per sub-task x regime, >= 50 context-necessary
items per family, on HALF B of pool G.

Selective-position damage (the one new idea). The certified oracle `stark.oracle.replay.Replay.tail`
applies an additive log-gate [L,KV,S] (0 keep, -inf evict) to the context reads of EVERY tail row. G3b
needs the gate applied to only SOME tail rows:
  D_both = gate on ALL tail rows' context reads   == the normal oracle damage == Replay.tail(cache,tail,gate);
  D_ans  = gate on the ANSWER rows only; Q rows read the FULL (unevicted) context;
  D_q    = gate on the Q rows only; answer rows read the full context.
`RelayReplay.tail_selective(cache, tail, gate, row_gated)` implements this by folding the gate into the
additive attention mask for the rows where `row_gated` is true (exactly the FaultyReplay._additive pattern)
and calling the UNMODIFIED `Replay._attn`. The certified attention path (fp32 q.k, softmax, p.v, o_proj,
RoPE, the whole tail ladder) is reused unchanged; the only new code builds the per-(row, context-key) mask.
Because the tail causal mask is 0 on the context columns (Replay.tail: causal[:, :S] == 0), folding the
gate in (s + (0 + g)) is bit-for-bit the certified path (s + 0) + g when EVERY row is gated. test_relay.py
asserts, in fp64 on a toy model and in fp32 on a real item:
  row_gated all-True  == Replay.tail(cache, tail, gate)        (D_both certified)
  row_gated all-False == Replay.tail(cache, tail, None)        (clean)
  row_gated (rows>=n_q) == FaultyReplay('F1').tail(...)        (an independent repo implementation)
D_both and the clean reference are taken from the untouched Replay.tail; tail_selective is used only for
D_ans and D_q. Each D = mean over the SCORED answer rows (Replay.scored) of KL(p_full || p_masked), fp32
(fp64 in the CPU circuits), the same KL and rows as the G1b oracle damage.

Two-player Shapley split (S5 §2.3; players = {answer rows, Q rows}):
  phi_dir = 0.5*(D_ans + D_both - D_q), phi_rel = 0.5*(D_q + D_both - D_ans), interaction = D_both-D_ans-D_q.
  phi_dir + phi_rel == D_both (asserted). Shares phi_dir/D_both, phi_rel/D_both, interaction/D_both.
  Paired bootstrap 95% CIs: contexts (items) are the resampling unit, 10,000 resamples, seed 0; shares are
  ratios of SUMS inside each resample (per-item ratios explode when D_both ~ 0, which happens under KVzip /
  LU-KV). A (sub-task, regime) cell whose pooled D_both <= D_BOTH_FLOOR is NOT_EVALUABLE, never a pass.
  Rule (gates.yaml): answer-read-path claims allowed only where lower 95% bound of phi_dir/D_both >= 0.5;
  where phi_rel/D_both >= 0.2 the analysis must ALSO run at Q positions.

Validation (gates.yaml validation_must_classify_correctly / on_fail): four hand-wired 2-layer CPU circuits
(relay / direct / redundant / synergistic) with structurally known ground truth, run through the SAME
RelayReplay and the SAME classify() as the real gate, in fp64 on CPU. Each must be classified correctly or
G3b is VOID. A deliberately swapped label must misclassify, and an instrument fault (row_gated ignored) must
misclassify at least one circuit (so the test can fail). See build_circuit / classify / test_relay.py.

PRE-DECLARED CHOICES (fixed here before any half-B number is seen; [OWNER] = an open value the owner signs in
a flagged commit; --aggregate is UNEVALUABLE until each [OWNER] flag is supplied, mirroring G1b and
global_rules.unset):
  data: pool G HALF B only: /workspace/cshsi/pools/G_<length>_B.parquet. build_pools.py writes the reserved
        slices as SEPARATE files (G_<length>_B_reserve_{1,2}.parquet), so reading G_<length>_B.parquet
        already excludes B_reserve_1/B_reserve_2 (global_rules.rerun_rule). Per task a fixed order
        (numpy default_rng(0) permutation of that task's rows), the SAME scheme g1b.task_orders uses on
        half A. Screened context-necessary exactly as g1b.screen_item does (question_hidden; full-cache
        item score == 1.0 AND sinks-only score < 1.0), reusing g1b.screen_item unchanged.
  damage rows: KL(p_full || p_masked) over Replay.scored rows (answer tokens), fp32; = the G1b oracle damage.
  [OWNER] press (which keep-set defines the eviction for the split): --press, a key of g1b.make_cells
        (default proposal 'ea_0.875/masked_nonuniform'; other strong presses 'lukv_ea_0.875/masked_nonuniform',
        'kvzip_0.875/masked_nonuniform'). The split is reported for every press in --press (comma list); the
        GATE DECISION uses --decision_press. Unset decision press -> UNEVALUABLE.
  [OWNER] answer/Q boundary (which tail rows are 'answer positions'): --answer_boundary in
        {scored (default; rows >= n_q-1, i.e. the answer-PRODUCING / scored rows, matching Replay.scored),
         token (rows >= n_q, i.e. the answer-TOKEN input rows, matching FaultyReplay F1)}. The spec says
        'answer positions' without fixing whether the last template row n_q-1 (which predicts a_0, and for
        needles is the retrieval row) is an answer or a Q position. Both are computed per item; the gate
        decision uses --answer_boundary. Open decision, flagged. Unset -> UNEVALUABLE.
  earlier-answer rows: the spec's prose relay is 'through question/template/earlier-answer rows', but the
        two-player D_ans/D_q/D_both construction is a FIXED row partition {answer, Q}; a per-scored-row
        'rows before t are the relay' reading is position-dependent and needs m F2-style replays (m x cost).
        DEFAULT here: the fixed partition (earlier-answer rows are ANSWER rows, i.e. part of the direct
        player); phi_rel is relay through Q rows only. The per-row reading is reported as an open decision,
        not run. Flagged.
  [OWNER] phi_rel 0.2 trigger reading: the spec qualifies phi_dir by its lower 95% bound but gives phi_rel
        >= 0.2 with no CI word. --phi_rel_rule in {point (default), upper, lower}; the Q-position-analysis
        requirement reads this statistic. Reported for all three; decision uses the flag. Unset -> UNEVALUABLE.
  [OWNER] multiplicity: --multiplicity {holm (default; global_rules.multiplicity), none_descriptive} across the
        decision cells, with --multiplicity_signed as the approval reference (unset -> UNEVALUABLE). Holm is a
        one-sided bootstrap-p-value Holm over the answer-read-path claim family (H0 phi_dir_share < 0.5).
  [OWNER] family map: --family_map_approved signs the sub-task->family map (TASK_FAMILY); unset -> UNEVALUABLE.
  [OWNER] D_both floor: --d_both_floor, the pooled-D_both floor below which a cell is NOT_EVALUABLE (shares
        undefined); unset -> UNEVALUABLE. Proposal: tie to G1b's tau (~2.6e-3), not the 1e-4 default.
  earlier-answer / question-visible Q rows: in question_visible the question is inside the evicted context
        (regime_strings moves it there), so the Q player is template + answer-prefix rows only (n_q small);
        in question_hidden the Q player includes the question rows. This asymmetry is reported, flagged open.
  circuits: classify() thresholds CLASSIFY_* are fixed here before the circuits run.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from stark.oracle.replay import Replay

# ---- pre-declared constants (fixed before any half-B number) -----------------------------------------
D_BOTH_FLOOR = 1.0e-4            # nats; DEFAULT only -- [OWNER] --d_both_floor overrides. Cells with pooled
                                # D_both <= floor*n are NOT_EVALUABLE (share denominator too small). This is an
                                # owner value: G1b's masked-press p99 KL reaches ~1.3e-4 and tau ~2.6e-3, so the
                                # proposal is to tie the floor to G1b's tau rather than leave it at 1e-4.
PHI_DIR_CLAIM_MIN = 0.5         # gates.yaml: answer-read-path claim iff lower95(phi_dir/D_both) >= this
PHI_REL_QPOS_MIN = 0.2          # gates.yaml: Q-position analysis required iff phi_rel/D_both >= this
ITEMS_PER_FAMILY_MIN = 50       # spec: >= 50 context-necessary items per family
BOOT_B = 10_000
BOOT_SEED = 0
# classify() thresholds (structural ground truth of the 2-layer circuits; pre-declared)
CLASSIFY_DOMINANT_SHARE = 0.70  # a share this high (with small interaction) => direct / relay
CLASSIFY_FLAT_INTERACT = 0.30   # |interaction/D_both| below this => no synergy/redundancy signal
CLASSIFY_STRONG_INTERACT = 0.30  # interaction/D_both >= this => redundant; <= -this => synergistic
DEFAULT_PRESS = "ea_0.875/masked_nonuniform"


# ====================================================================== selective-position replay
class RelayReplay(Replay):
    """Adds the position-selective gate WITHOUT touching Replay.tail's certified correctness path.
    `ignore_row_gated=True` is the planted INSTRUMENT FAULT used by test_relay.py (gate every row, i.e.
    always D_both); it must misclassify at least one circuit."""

    def __init__(self, model, ignore_row_gated: bool = False):
        super().__init__(model)
        self.ignore_row_gated = ignore_row_gated

    def _selective_mask(self, gate_l, causal, S, T, row_gated):
        """Fold gate_l ([KV,S]) into the additive mask [H,T,S+T] for the rows where row_gated is True.
        Same algebra as FaultyReplay._additive; causal is 0 on the context columns so for an all-True
        row_gated this reproduces Replay._attn's gate branch bit for bit."""
        g = gate_l.repeat_interleave(self.G, dim=0).to(self.acc)          # [H, S]
        m = causal.to(self.acc).expand(self.H, T, S + T).clone()
        rg = torch.ones(T, dtype=torch.bool, device=m.device) if self.ignore_row_gated else row_gated.to(m.device)
        m[:, rg, :S] = m[:, rg, :S] + g[:, None, :]
        return m

    @torch.no_grad()
    def tail_selective(self, cache, tail_ids: torch.Tensor, gate: torch.Tensor, row_gated: torch.Tensor):
        """Replay the tail with `gate` applied only to the context reads of rows where row_gated is True.
        row_gated: bool [T]. Returns logits [T, V] (self.acc). gate must be non-None."""
        if gate is None:
            raise ValueError("tail_selective needs a gate; use Replay.tail(cache, tail, None) for the clean run")
        S, T = cache.length, tail_ids.shape[1]
        dev = tail_ids.device
        pos = torch.arange(S, S + T, device=dev)[None]
        h = self.m.embed_tokens(tail_ids)
        cos, sin = self.m.rotary_emb(h, position_ids=pos)
        causal = torch.zeros(T, S + T, device=dev)
        causal[:, S:] = torch.triu(torch.full((T, T), float("-inf"), device=dev), diagonal=1)
        for li, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            if gate[li] is None or S == 0:
                mask = causal
            else:
                mask = self._selective_mask(gate[li], causal, S, T, row_gated)
            o, _ = self._attn(layer, x, cos, sin, cache.keys[li], cache.values[li], None, mask, T)
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.model.lm_head(self.m.norm(h)).to(self.acc)[0]


def answer_rows_mask(T: int, n_q: int, boundary: str) -> torch.Tensor:
    """bool[T], True on the ANSWER rows. boundary='scored' -> rows >= n_q-1 (the answer-producing / scored
    rows, matching Replay.scored); boundary='token' -> rows >= n_q (answer-token input rows, matching F1)."""
    b = (n_q - 1) if boundary == "scored" else n_q
    m = torch.zeros(T, dtype=torch.bool)
    m[b:] = True
    return m


# ====================================================================== damage + Shapley
def damage_split(R: RelayReplay, cache, tail_ids, gate, n_q: int, boundary: str):
    """Returns dict with D_ans, D_q, D_both and the Shapley split for one item under one press and boundary.
    D_both and the clean reference use the UNTOUCHED Replay.tail (certified); D_ans/D_q use tail_selective."""
    T = tail_ids.shape[1]
    ans = answer_rows_mask(T, n_q, boundary).to(tail_ids.device)
    qrow = ~ans
    l_full = Replay.tail(R, cache, tail_ids, None)                        # certified clean
    l_both = Replay.tail(R, cache, tail_ids, gate)                        # certified D_both
    l_ans = R.tail_selective(cache, tail_ids, gate, ans)
    l_q = R.tail_selective(cache, tail_ids, gate, qrow)
    ref = R.scored(l_full, n_q)
    D_both = float(R.kl(ref, R.scored(l_both, n_q)))
    D_ans = float(R.kl(ref, R.scored(l_ans, n_q)))
    D_q = float(R.kl(ref, R.scored(l_q, n_q)))
    return shapley(D_ans, D_q, D_both)


def damage_all_boundaries(R: RelayReplay, cache, tail_ids, gate, n_q: int, boundaries):
    """Same as damage_split but the certified clean + D_both passes (Replay.tail) run ONCE and only the
    boundary-dependent D_ans/D_q change. Returns {boundary: shapley-dict}."""
    l_full = Replay.tail(R, cache, tail_ids, None)                        # certified clean, once
    l_both = Replay.tail(R, cache, tail_ids, gate)                        # certified D_both, once
    ref = R.scored(l_full, n_q)
    D_both = float(R.kl(ref, R.scored(l_both, n_q)))
    T = tail_ids.shape[1]
    out = {}
    for bnd in boundaries:
        ans = answer_rows_mask(T, n_q, bnd).to(tail_ids.device)
        l_ans = R.tail_selective(cache, tail_ids, gate, ans)
        l_q = R.tail_selective(cache, tail_ids, gate, ~ans)
        D_ans = float(R.kl(ref, R.scored(l_ans, n_q)))
        D_q = float(R.kl(ref, R.scored(l_q, n_q)))
        out[bnd] = shapley(D_ans, D_q, D_both)
    return out


def shapley(D_ans, D_q, D_both):
    phi_dir = 0.5 * (D_ans + D_both - D_q)
    phi_rel = 0.5 * (D_q + D_both - D_ans)
    inter = D_both - D_ans - D_q
    assert abs((phi_dir + phi_rel) - D_both) < 1e-9 + 1e-6 * abs(D_both), "phi_dir + phi_rel != D_both"
    return {"D_ans": D_ans, "D_q": D_q, "D_both": D_both,
            "phi_dir": phi_dir, "phi_rel": phi_rel, "interaction": inter}


def classify(phi_dir_share, phi_rel_share, interaction_share) -> str:
    """Pre-declared classifier on the (sub-task) shares. Structural truth of the four circuits:
      direct: phi_dir_share ~ 1, interaction ~ 0;  relay: phi_rel_share ~ 1, interaction ~ 0;
      redundant: shares ~ 0.5, interaction_share >> 0 (removing one path barely hurts; both hurts a lot);
      synergistic: shares ~ 0.5, interaction_share << 0 (each path alone is necessary)."""
    if interaction_share >= CLASSIFY_STRONG_INTERACT and abs(phi_dir_share - 0.5) < 0.25:
        return "redundant"
    if interaction_share <= -CLASSIFY_STRONG_INTERACT and abs(phi_dir_share - 0.5) < 0.25:
        return "synergistic"
    if abs(interaction_share) < CLASSIFY_FLAT_INTERACT and phi_dir_share >= CLASSIFY_DOMINANT_SHARE:
        return "direct"
    if abs(interaction_share) < CLASSIFY_FLAT_INTERACT and phi_rel_share >= CLASSIFY_DOMINANT_SHARE:
        return "relay"
    return "unclassified"


# ====================================================================== bootstrap (paired, ratio of sums)
def paired_share_ci(items, num_key, den_key="D_both", B=BOOT_B, seed=BOOT_SEED, return_dist=False):
    """items: list of per-item dicts. Point = sum(num)/sum(den) over all items. CI = bootstrap over items
    (contexts), num and den resampled with the SAME indices. Returns (point, lo95, hi95, n, den_sum);
    with return_dist, also the bootstrap sample array (for a one-sided Holm p-value)."""
    num = np.array([it[num_key] for it in items], float)
    den = np.array([it[den_key] for it in items], float)
    n = len(items)
    dsum = float(den.sum())
    if n == 0 or dsum <= 0:
        return (None, None, None, n, dsum, np.array([])) if return_dist else (None, None, None, n, dsum)
    point = float(num.sum() / dsum)
    rng = np.random.default_rng(seed)
    bs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        d = den[idx].sum()
        bs[b] = (num[idx].sum() / d) if d > 0 else np.nan
    bs = bs[~np.isnan(bs)]
    res = (point, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), n, dsum)
    return (res + (bs,)) if return_dist else res


def cell_report(items, phi_rel_rule="point", d_both_floor=D_BOTH_FLOOR):
    """One (sub-task, regime, press) cell: shares + CIs + the two rule flags + a one-sided bootstrap p-value
    for the phi_dir claim (used by Holm). NOT_EVALUABLE if pooled D_both is below the floor."""
    dsum = float(np.sum([it["D_both"] for it in items]))
    out = {"n_items": len(items), "D_both_sum": dsum,
           "D_both_mean": dsum / len(items) if items else 0.0}
    if dsum <= d_both_floor * max(1, len(items)):
        out["status"] = "NOT_EVALUABLE (pooled D_both below floor; shares undefined)"
        return out
    *pdir, bs = paired_share_ci(items, "phi_dir", return_dist=True)
    prel = paired_share_ci(items, "phi_rel")
    pint = paired_share_ci(items, "interaction")
    out["phi_dir_share (point, lo95, hi95, n, D_both_sum)"] = tuple(pdir)
    out["phi_rel_share (point, lo95, hi95, n, D_both_sum)"] = prel
    out["interaction_share (point, lo95, hi95, n, D_both_sum)"] = pint
    out["answer_read_path_claim_allowed (lo95 phi_dir_share >= 0.5)"] = bool(pdir[1] is not None and pdir[1] >= PHI_DIR_CLAIM_MIN)
    # one-sided bootstrap p-value for H0: phi_dir_share < 0.5 (fraction of resamples at or below 0.5)
    out["phi_dir_claim_pvalue"] = float(np.mean(bs <= PHI_DIR_CLAIM_MIN)) if len(bs) else None
    rel_stat = {"point": prel[0], "lower": prel[1], "upper": prel[2]}[phi_rel_rule]
    out["q_position_analysis_required (phi_rel_share %s >= 0.2)" % phi_rel_rule] = bool(rel_stat is not None and rel_stat >= PHI_REL_QPOS_MIN)
    out["items_min_met (>= %d)" % ITEMS_PER_FAMILY_MIN] = len(items) >= ITEMS_PER_FAMILY_MIN
    return out


def holm_claims(cells: dict, alpha=0.05):
    """Holm over the answer-read-path claim family (global_rules.multiplicity): one-sided bootstrap p-values
    per EVALUABLE cell for H0 phi_dir_share < 0.5; a claim survives Holm iff p_(k) <= alpha/(m-k+1) for it and
    every smaller p-value. Returns {cell_key: holm_allowed_bool}."""
    pv = {k: v["phi_dir_claim_pvalue"] for k, v in cells.items()
          if "status" not in v and v.get("phi_dir_claim_pvalue") is not None}
    m = len(pv)
    order = sorted(pv, key=lambda k: pv[k])
    allowed, still = {}, True
    for i, k in enumerate(order):
        thr = alpha / (m - i)
        still = still and (pv[k] <= thr)
        allowed[k] = bool(still)
    return allowed


# ====================================================================== hand-wired 2-layer CPU circuits
class _Iddentity(torch.nn.Module):
    def forward(self, x):
        return x


class _Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class _ReadoutNorm(torch.nn.Module):
    """Saturating readout: replaces the readout channel by tanh(gain*(x - theta)), leaving the rest. The
    tanh bounds the logit so that KL(full || masked) SATURATES: once a path's secret is gone the broken
    state is the same whether one or both paths were removed. This is what lets the SUM-with-threshold
    circuit express a genuine AND (synergy: D_both ~ D_ans ~ D_q) vs OR (redundancy: D_ans ~ D_q ~ 0)."""
    def __init__(self, ch, theta, gain):
        super().__init__()
        self.ch, self.theta, self.gain = ch, theta, gain

    def forward(self, x):
        x = x.clone()
        x[..., self.ch] = torch.tanh(self.gain * (x[..., self.ch] - self.theta))
        return x


class _Rotary(torch.nn.Module):
    """Identity RoPE: cos=1, sin=0 -> apply_rotary_pos_emb returns q, k unchanged. Emits head_dim D."""
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x, position_ids):
        T = position_ids.shape[-1]
        cos = torch.ones(1, T, self.head_dim, dtype=x.dtype, device=x.device)
        sin = torch.zeros(1, T, self.head_dim, dtype=x.dtype, device=x.device)
        return cos, sin


def _lin(w, b=None):
    d_out, d_in = w.shape
    m = torch.nn.Linear(d_in, d_out, bias=b is not None)
    with torch.no_grad():
        m.weight.copy_(w)
        if b is not None:
            m.bias.copy_(b)
    return m.double()


def build_circuit(kind: str, boundary: str = "scored"):
    """A minimal 2-layer, 2-head (KV=2, no GQA) fp64 transformer with STRUCTURALLY known relay structure.
    Context has 2 positions: col0 = sink (kept; value 0), col1 = secret (evicted). The eviction gate keeps
    the sink and evicts the secret (as real presses keep sinks). Tail (T=4): row0 = relay-prep Q row,
    row1 = last template row (scored, predicts a0), rows 2-3 = answer-token rows.
      Layer 1 (head0): row0 reads the secret from col1 into a carry channel (relay prep); masking row0's
        context read (D_q) kills the relay. Other rows attend the sink (bias), picking up nothing.
      Layer 2 (head0 = DIRECT): the scored/answer rows read the secret from context col1 directly;
        (head1 = RELAY): the scored/answer rows read row0's carried secret. o_proj SUMS both heads into the
        readout channel, so masking one path leaves a 0 in the sum (no softmax renormalisation across paths).
      Readout: logit_A = alpha*(readout - theta), logit_B = 0 -> p(A) = sigmoid(alpha*(readout - theta)).
    Circuit = (direct head gain, relay head gain, theta):
      direct:      dir=1, rel=0, theta=0.5*M  (only the direct path carries the secret)
      relay:       dir=0, rel=1, theta=0.5*M
      redundant:   dir=1, rel=1, theta=0.5*M  (either path alone saturates the readout: removing one ~ 0 damage)
      synergistic: dir=1, rel=1, theta=1.5*M  (both paths needed to cross the threshold: removing either ~ full damage)
    Ground-truth labels are structural, not tuned. `boundary` makes the circuit CONSISTENT with the gate's
    answer/Q partition: the answer-PRODUCING rows carry C_PROD only on rows that are answer rows under
    `boundary` (>= n_q-1 for 'scored', >= n_q for 'token'); the relay-prep row0 is always a Q row strictly
    before them. So the circuits classify correctly under whichever boundary the gate uses."""
    cfg = {"direct": (1.0, 0.0, 0.5), "relay": (0.0, 1.0, 0.5),
           "redundant": (1.0, 1.0, 0.5), "synergistic": (1.0, 1.0, 1.5)}
    dir_g, rel_g, theta_f = cfg[kind]
    H = KV = 2
    D = 4
    hid = H * D                                           # 8
    V = 2
    BIG = 30.0
    M = 1.0
    GAIN = 20.0                                           # readout tanh gain (saturates the broken state)
    BETA = 15.0                                           # logit scale: sigmoid(+/-BETA) ~ 1 / 0
    theta = theta_f * M

    # hidden channel layout (hid=8): we only actively use a few; projections pick them per layer
    C_PROD, C_QREL, C_SEC, C_READ = 0, 1, 2, 3            # markers in the hidden/residual stream

    class Cfg:
        num_attention_heads = H
        num_key_value_heads = KV
        head_dim = D
        hidden_size = hid
        vocab_size = V

    # --- tail embeddings (token id = row index) -------------------------------------------------------
    # n_q = 2: row0 = relay-prep Q row, row1 = last template row (scored), rows 2-3 = answer tokens.
    # The answer-PRODUCING marker C_PROD goes on rows that are ANSWER rows under `boundary`:
    #   scored -> rows >= n_q-1 = {1,2,3};  token -> rows >= n_q = {2,3}. row0 is always a Q row.
    n_q = 2
    b_prod = (n_q - 1) if boundary == "scored" else n_q
    emb = torch.zeros(4, hid, dtype=torch.float64)
    emb[0, C_QREL] = 1.0                                  # row0 relay-prep + relay-source address (always Q)
    for r in range(b_prod, 4):
        emb[r, C_PROD] = 1.0                             # answer-producing rows (consistent with boundary)
    embed = torch.nn.Embedding(4, hid).double()
    with torch.no_grad():
        embed.weight.copy_(emb)

    # --- per-head direction helpers (head h occupies dims [h*D:(h+1)*D]) ------------------------------
    def head_dir(h, d):
        v = torch.zeros(H * D, dtype=torch.float64)
        v[h * D + d] = 1.0
        return v

    # ================= Layer 1: head0 relay-prep; head1 idle =================
    # q_proj1: head0 query = BIG*e_ctx for row0 (from C_QREL) + BIG*e_sink bias for all rows
    e_ctx0 = 0                                            # head0 dim 0 addresses context secret key
    e_sink0 = 1                                           # head0 dim 1 addresses sink key
    q1 = torch.zeros(H * D, hid, dtype=torch.float64)
    q1[0 * D + e_ctx0, C_QREL] = BIG                      # row0 -> secret
    q1b = torch.zeros(H * D, dtype=torch.float64)
    q1b[0 * D + e_sink0] = 0.5 * BIG                      # every row has a sink pull (loses to secret for row0)
    k1 = torch.zeros(H * D, hid, dtype=torch.float64)     # tail keys irrelevant in L1 (queries point at context)
    v1 = torch.zeros(H * D, hid, dtype=torch.float64)     # tail values 0 in L1
    # o_proj1: head0 output dim e_ctx0 (what it read from the secret value) -> C_SEC carry
    o1 = torch.zeros(hid, H * D, dtype=torch.float64)
    o1[C_SEC, 0 * D + e_ctx0] = 1.0

    # context cache for L1: col0 sink, col1 secret
    k1_ctx = torch.zeros(1, KV, 2, D, dtype=torch.float64)
    v1_ctx = torch.zeros(1, KV, 2, D, dtype=torch.float64)
    k1_ctx[0, 0, 1, e_ctx0] = BIG                         # secret key (head0)
    k1_ctx[0, 0, 0, e_sink0] = BIG                        # sink key (head0)
    v1_ctx[0, 0, 1, e_ctx0] = M                           # secret value (head0) -> read into e_ctx0 -> C_SEC
    # head1 context: give a finite sink so softmax is defined; values 0 (idle)
    k1_ctx[0, 1, 0, 0] = BIG

    # ================= Layer 2: head0 DIRECT, head1 RELAY =================
    e_ctx2 = 0                                            # head0 dim 0 addresses context secret key (direct)
    e_sink2 = 1                                           # head0 dim 1 addresses sink
    e_qrel = 0                                            # head1 dim 0 addresses row0 (relay source)
    q2 = torch.zeros(H * D, hid, dtype=torch.float64)
    q2[0 * D + e_ctx2, C_PROD] = BIG                      # answer rows -> context secret (direct head)
    q2[1 * D + e_qrel, C_PROD] = BIG                      # answer rows -> row0 (relay head)
    q2b = torch.zeros(H * D, dtype=torch.float64)
    q2b[0 * D + e_sink2] = 0.5 * BIG                      # direct head sink pull (fallback when secret evicted)
    # tail keys L2: row0 (C_QREL) is the relay source for head1
    k2 = torch.zeros(H * D, hid, dtype=torch.float64)
    k2[1 * D + e_qrel, C_QREL] = BIG                      # row0 head1 key
    # tail values L2: row0 carries the secret (C_SEC) -> relay head reads it into e_qrel
    v2 = torch.zeros(H * D, hid, dtype=torch.float64)
    v2[1 * D + e_qrel, C_SEC] = rel_g                     # relay delivery magnitude
    # o_proj2: SUM direct (head0 e_ctx2) and relay (head1 e_qrel) into C_READ
    o2 = torch.zeros(hid, H * D, dtype=torch.float64)
    o2[C_READ, 0 * D + e_ctx2] = 1.0
    o2[C_READ, 1 * D + e_qrel] = 1.0

    k2_ctx = torch.zeros(1, KV, 2, D, dtype=torch.float64)
    v2_ctx = torch.zeros(1, KV, 2, D, dtype=torch.float64)
    k2_ctx[0, 0, 1, e_ctx2] = BIG                         # secret key (direct head0)
    k2_ctx[0, 0, 0, e_sink2] = BIG                        # sink key (direct head0)
    v2_ctx[0, 0, 1, e_ctx2] = dir_g * M                   # secret value (direct delivery magnitude)
    k2_ctx[0, 1, 0, 0] = 0.1                              # head1 context sink (tiny; row0 tail key BIG dominates)

    # --- readout: norm does tanh(GAIN*(C_READ - theta)); lm_head: logit_A = BETA*normed, logit_B = 0 ----
    lm_w = torch.zeros(V, hid, dtype=torch.float64)
    lm_w[0, C_READ] = BETA
    lm_head = _lin(lm_w)
    readout_norm = _ReadoutNorm(C_READ, theta, GAIN)

    def mk_attn(q, qb, k, v, o):
        a = torch.nn.Module()
        a.q_proj = _lin(q, qb)
        a.k_proj = _lin(k)
        a.v_proj = _lin(v)
        a.o_proj = _lin(o)
        return a

    def mk_layer(attn):
        L = torch.nn.Module()
        L.input_layernorm = _Iddentity()
        L.post_attention_layernorm = _Iddentity()
        L.self_attn = attn
        L.mlp = _Zero()
        return L

    layer1 = mk_layer(mk_attn(q1, q1b, k1, v1, o1))
    layer2 = mk_layer(mk_attn(q2, q2b, k2, v2, o2))
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([layer1, layer2])
    inner.embed_tokens = embed
    inner.rotary_emb = _Rotary(D)
    inner.norm = readout_norm
    model = torch.nn.Module()
    model.model = inner
    model.lm_head = lm_head
    model.config = Cfg()

    from stark.oracle.replay import Cache
    cache = Cache([k1_ctx, k2_ctx], [v1_ctx, v2_ctx], 2)
    tail_ids = torch.tensor([[0, 1, 2, 3]])
    # gate [L, KV, S]: keep col0 (sink), evict col1 (secret)
    gate = torch.zeros(2, KV, 2, dtype=torch.float32)
    gate[:, :, 1] = float("-inf")
    return model, cache, tail_ids, n_q, gate


def run_circuit(kind: str, R=None, boundary="scored"):
    model, cache, tail_ids, n_q, gate = build_circuit(kind, boundary)
    RR = R if R is not None else RelayReplay(model)
    s = damage_split(RR, cache, tail_ids, gate, n_q, boundary)
    db = s["D_both"] if s["D_both"] > 1e-12 else 1e-12
    s["phi_dir_share"] = s["phi_dir"] / db
    s["phi_rel_share"] = s["phi_rel"] / db
    s["interaction_share"] = s["interaction"] / db
    s["label"] = classify(s["phi_dir_share"], s["phi_rel_share"], s["interaction_share"])
    return s


def validate_circuits(boundary="scored"):
    """Run all four circuits through RelayReplay + classify. Returns (ok, details)."""
    out = {}
    ok = True
    for kind in ("direct", "relay", "redundant", "synergistic"):
        model, *_ = build_circuit(kind, boundary)
        RR = RelayReplay(model)
        s = run_circuit(kind, RR, boundary)
        correct = (s["label"] == kind)
        ok = ok and correct
        out[kind] = {"expected": kind, "got": s["label"], "correct": correct,
                     "phi_dir_share": round(s["phi_dir_share"], 4),
                     "phi_rel_share": round(s["phi_rel_share"], 4),
                     "interaction_share": round(s["interaction_share"], 4),
                     "D_ans": s["D_ans"], "D_q": s["D_q"], "D_both": s["D_both"]}
    return ok, out


# ====================================================================== real-item path (GPU, half B)
def task_orders_B(pool_dir, length):
    """Half B of pool G (reserved slices are separate files, so automatically excluded). Same rng(0)
    per-task permutation order g1b.task_orders uses on half A."""
    import pandas as pd
    df = pd.read_parquet(os.path.join(pool_dir, f"G_{length}_B.parquet"))
    orders = {}
    for task, g in df.groupby("task"):
        idx = np.array(sorted(g.index))
        orders[task] = idx[np.random.default_rng(0).permutation(len(idx))].tolist()
    return df, orders


def _press_cells(c, names):
    cells = {k: v for k, v in c.cells.items() if k in names}
    missing = [n for n in names if n not in cells]
    if missing:
        raise KeyError(f"unknown press cell(s) {missing}; available: {sorted(c.cells)}")
    return cells


def evaluate_item_relay(c, row, presses, boundaries=("scored", "token")):
    """Per regime x press x boundary: D_ans/D_q/D_both + Shapley. Reuses g1b's pipeline (A_full), the
    certified full prefill, press_keepset and gate_from_keep."""
    from stark.oracle import g1b
    tf, tok = c.tf, c.tok
    R = RelayReplay(c.model)
    cells = _press_cells(c, presses)
    rec = {"task": row.task, "item_regimes": {}}
    for regime in ("question_hidden", "question_visible"):
        t_reg = time.time()
        strings = g1b.regime_strings(row, regime)
        ctx, q = g1b.segments(tf, tok, row, regime)
        ctx, q = ctx.cuda(), q.cuda()
        S, n_q = ctx.shape[1], q.shape[1]
        mnt = int(row.max_new_tokens)
        ans_full, _, a_full, pre = g1b.b1_generate(c.pipe, c.rec, None, strings, mnt)
        if not (torch.equal(pre["context_ids"].cpu(), ctx.cpu()) and torch.equal(pre["questions_ids"][0].cpu(), q.cpu())):
            raise RuntimeError(f"segment helper != KVPress preprocess ({regime})")
        tail = torch.cat([q, a_full.to(q.device)], 1)
        with torch.no_grad(), tf.harness_sdpa():
            full_cache = R.prefill(ctx)
        rr = {"S": S, "n_q": n_q, "n_ans": int(a_full.shape[1]),
              "score_full": g1b.ruler_score(ans_full, list(row.answer), row.task), "presses": {}}
        for name, cell in cells.items():
            cache, keep = tf.press_keepset(c.model, tok, cell["make"](S), ctx)
            gate = tf.gate_from_keep(keep)
            pr = {"keep_frac": float(keep.float().mean()),
                  "boundaries": damage_all_boundaries(R, full_cache, tail, gate, n_q, boundaries)}
            rr["presses"][name] = pr
            del cache
            torch.cuda.empty_cache()
        rr["seconds"] = round(time.time() - t_reg, 1)
        rec["item_regimes"][regime] = rr
        del full_cache
    return rec


def _dump_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def run_shard(a):
    from stark.oracle import g1b
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ns = argparse.Namespace(tier=2, model=a.model, kvpress=a.kvpress)
    c = g1b.setup(ns)
    presses = a.press.split(",")
    df, orders = task_orders_B(a.pools, a.length)
    tasks = sorted(orders) if not a.tasks else a.tasks.split(",")
    mine = tasks[a.shard::a.nshards]
    out = a.out
    for d in ("screen", "items"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for task in mine:
            found = 0
            for idx in orders[task]:
                if found >= a.quota:
                    break
                r0w = df.loc[idx]
                sf = os.path.join(out, "screen", f"{task}_{idx}.json")
                if os.path.exists(sf):
                    scr = json.load(open(sf))
                else:
                    scr = g1b.screen_item(c, r0w)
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
                rec = evaluate_item_relay(c, r0w, presses)
                rec["item"] = int(idx)
                rec["seconds"] = round(time.time() - t0, 1)
                _dump_atomic(rec, f)
                print(json.dumps({"item": int(idx), "task": task, "s": rec["seconds"]}), flush=True)


# ====================================================================== aggregate / verdict
TASK_FAMILY = {  # RULER sub-task -> family (proposal; part of family definition, flagged)
    "niah_single_1": "niah", "niah_single_2": "niah", "niah_single_3": "niah",
    "niah_multikey_1": "niah", "niah_multikey_2": "niah", "niah_multikey_3": "niah",
    "niah_multivalue": "niah", "niah_multiquery": "niah",
    "vt": "multihop", "cwe": "aggregation", "fwe": "aggregation", "qa_1": "qa", "qa_2": "qa",
}


def aggregate(a):
    # [OWNER] open values, all signed in a flagged commit BEFORE the run (global_rules.default_event / unset);
    # until every one is supplied the decision AND the pilot are withheld (UNEVALUABLE).
    owner_missing = [k for k, v in (("decision_press", a.decision_press), ("answer_boundary", a.answer_boundary),
                                    ("phi_rel_rule", a.phi_rel_rule), ("multiplicity_signed", a.multiplicity_signed),
                                    ("family_map_approved", a.family_map_approved),
                                    ("d_both_floor", a.d_both_floor)) if v is None]
    boundary = a.answer_boundary or "scored"
    phi_rel_rule = a.phi_rel_rule or "point"
    multiplicity = a.multiplicity          # 'holm' or 'none_descriptive' (global_rules.multiplicity is Holm)
    floor = float(a.d_both_floor) if a.d_both_floor is not None else D_BOTH_FLOOR

    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "items", "item_*.json")))]
    presses = a.press.split(",")

    # circuit validation (always run; VOID if any misclassified) -- the gate's instrument check
    circ_ok, circuits = validate_circuits(boundary)

    # collect per (sub-task, regime, press, boundary) the per-item shapley dicts
    cells, fam_counts = {}, {}
    for r in recs:
        task = r["task"]
        fam = TASK_FAMILY.get(task, task)
        for regime, rr in r["item_regimes"].items():
            for press, pr in rr["presses"].items():
                for bnd, s in pr["boundaries"].items():
                    cells.setdefault((task, regime, press, bnd), []).append(s)
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    def cells_for(boundary_sel, press_sel):
        rep = {}
        for (task, regime, press, bnd), items in cells.items():
            if bnd == boundary_sel and press == press_sel:
                rep[f"{task}:{regime}"] = cell_report(items, phi_rel_rule, floor)
        return rep

    out = {"gate": "G3b_relay", "gates_yaml_version": "2.4.5", "spec": "S5 §2.3",
           "n_items": len(recs), "family_counts": fam_counts,
           "owner_values": {"decision_press": a.decision_press, "answer_boundary": a.answer_boundary,
                            "phi_rel_rule": a.phi_rel_rule, "multiplicity": a.multiplicity,
                            "multiplicity_signed": a.multiplicity_signed,
                            "family_map_approved": a.family_map_approved, "d_both_floor": a.d_both_floor},
           "owner_values_missing": owner_missing,
           "circuit_validation": {"all_correct": circ_ok, "boundary": boundary, "circuits": circuits}}

    if not circ_ok:
        out["G3b_verdict"] = "VOID (a validation circuit was misclassified; gates.yaml on_fail)"
    elif owner_missing:
        # withhold the pilot and the decision while any open value is unsigned (no choice-after-results)
        out["G3b_verdict"] = "UNEVALUABLE (owner values unset: %s)" % ", ".join(owner_missing)
    else:
        pilot = {p: {b: cells_for(b, p) for b in ("scored", "token")} for p in presses}
        out["pilot_per_press_per_boundary"] = pilot
        decision = cells_for(boundary, a.decision_press)
        holm = holm_claims(decision) if multiplicity == "holm" else None
        for k, v in decision.items():
            if "status" not in v:
                v["answer_read_path_claim_allowed_HOLM"] = (holm.get(k) if holm is not None else "n/a (multiplicity=%s)" % multiplicity)
        claim_key = ("answer_read_path_claim_allowed_HOLM" if multiplicity == "holm"
                     else "answer_read_path_claim_allowed (lo95 phi_dir_share >= 0.5)")
        n_claim = sum(1 for v in decision.values() if v.get(claim_key) is True)
        n_qpos = sum(1 for v in decision.values()
                     if v.get("q_position_analysis_required (phi_rel_share %s >= 0.2)" % phi_rel_rule))
        fam_ok = bool(fam_counts) and all(v >= ITEMS_PER_FAMILY_MIN for v in fam_counts.values())
        out["decision"] = {"press": a.decision_press, "boundary": boundary, "phi_rel_rule": phi_rel_rule,
                           "multiplicity": multiplicity, "claim_statistic": claim_key,
                           "n_cells": len(decision),
                           "n_evaluable": sum(1 for v in decision.values() if "status" not in v),
                           "n_answer_read_path_claim_allowed": n_claim,
                           "n_q_position_analysis_required": n_qpos,
                           "families_meet_50 (per family)": {k: v >= ITEMS_PER_FAMILY_MIN for k, v in fam_counts.items()},
                           "cells": decision}
        out["G3b_verdict"] = ("INCOMPLETE (a family has < %d context-necessary items)" % ITEMS_PER_FAMILY_MIN
                              if not fam_ok else "VALID (circuits classified; rule applied per cell)")
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "g3b_verdict.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gate", "n_items", "owner_values_missing",
                                          "circuit_validation", "G3b_verdict")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--kvpress", default="/workspace/cshsi/kvpress")
    ap.add_argument("--pools", default="/workspace/cshsi/pools")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--quota", type=int, default=50, help="context-necessary items per task (>= 50/family)")
    ap.add_argument("--press", default=DEFAULT_PRESS, help="comma list of g1b.make_cells keys (reported)")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="results/g3b")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--validate_circuits", action="store_true", help="run only the CPU circuit validation")
    # [OWNER] open values; the DECISION and the PILOT are withheld (UNEVALUABLE) until every one is supplied
    ap.add_argument("--decision_press", default=None, help="[OWNER] press key whose split drives the gate decision")
    ap.add_argument("--answer_boundary", default=None, choices=["scored", "token"], help="[OWNER] answer-row boundary")
    ap.add_argument("--phi_rel_rule", default=None, choices=["point", "upper", "lower"], help="[OWNER] 0.2-trigger stat")
    ap.add_argument("--multiplicity", default="holm", choices=["holm", "none_descriptive"],
                    help="how claims are corrected across cells (global_rules.multiplicity = Holm)")
    ap.add_argument("--multiplicity_signed", default=None,
                    help="[OWNER] approval reference for the multiplicity choice (holm | none_descriptive)")
    ap.add_argument("--family_map_approved", default=None, help="[OWNER] approval reference for the sub-task->family map")
    ap.add_argument("--d_both_floor", default=None,
                    help="[OWNER] D_both floor below which a cell is NOT_EVALUABLE (proposal: tie to G1b tau ~2.6e-3)")
    a = ap.parse_args()
    if a.validate_circuits:
        ok, details = validate_circuits(a.answer_boundary or "scored")
        print(json.dumps({"all_correct": ok, "circuits": details}, indent=1))
    elif a.aggregate:
        aggregate(a)
    else:
        run_shard(a)
