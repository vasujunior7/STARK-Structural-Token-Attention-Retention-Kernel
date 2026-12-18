"""G3_mediation, Axis 2 — the PHASE-0 PILOT (configs/gates.yaml v2.5.1 G3_mediation.phase0_pilot;
S5 §2.4, §2.4a). Organisms + instrument validation + a per-item Rec/power pilot on pool G half A.

This file BUILDS the pilot and is SMOKE-tested only. It does NOT run the Phase-1 decisive held-out test
(that is pool P, Phase 1, run by the lead after the owner signs delta / recovery_floor / r* / bands /
strata / n_source / n_max). Every verdict branch (heads suffice / neurons beyond / diffuse / inconclusive)
is reachable and reported; nothing here can only confirm a neuron effect.

WHAT Rec IS (S5 §2.4). For a context-necessary item under the BEST-RIVAL keep-set (the residual cells:
cwe, fwe, qa_1, qa_2, multikey needles -- the cells where a real residual survives, G4_residual pilot),
let dNLL = teacher-forced answer-token NLL(evicted) - NLL(full). Rec(arm) = fraction of dNLL REMOVED by
RESTORING the arm's units to their full-cache (clean) values at the chosen rows, within a layer band:
    Rec(arm) = (dNLL_evicted - dNLL_restored_arm) / dNLL_evicted.
Rows = the answer rows (Replay.scored boundary) AND the Q rows where G3b flagged relay (phi_rel/D_both >=
0.2, question_hidden) for QA / multikey (G3B_QPOS below, read from results/g3b). Band = 4 layers within
layers <= 25. Arms at matched rank k in {8,16,32,64,128}, k scalars split equally over the band's 4 layers:
  a_heads   : head-output directions (rank-1 principal direction of each head's clean-minus-evicted output,
              fitted on the FIT split; one rank each; k/4 heads per band layer).
  b_neurons : (PRIMARY) unclustered attribution-selected MLP neurons = down_proj input scalars, fixed on
              the FIT split; k/4 neurons per band layer.
  d_pls/pca : same-space PLS / PCA directions of the MLP-hidden delta, fitted per layer on the FIT split
              (whitening declared: per-feature std; PLS target = per-row grad.delta damage proxy). PLS is
              the decision competitor (controls for fan-in); PCA reported, never a max over the two.
  nulls (must fail): random neurons at matched depth; random rotated directions; wrong-context restoration
              (clean acts from another item) -- must give Rec <= wrong_context_restoration_max (0.05).
  ceilings  : per-item oracle top-k neurons (this item's grad.delta); all neurons in the band.
Hubs excluded from every arm (hub list is an owner value; G2 dropped the community arm, DECISION.md).

REUSE OF THE CERTIFIED ORACLE (do NOT modify the correctness path). Restoration is forward_pre_hooks on
`layer.mlp.down_proj` (MLP-hidden = down_proj input) and `layer.self_attn.o_proj` (per-head attn output =
o_proj input), installed around an UNMODIFIED `stark.oracle.replay.Replay.tail(cache, tail, gate)` call.
The gate, softmax, attention, RoPE and the whole tail ladder are Replay's, byte for byte. The hooks only
read / overwrite the two activation tensors. Proofs (test_mediation.py), on a toy and assertable on 8B:
  * empty arm (no units)                 == Replay.tail(cache, tail, gate)   bitwise  (hooks are transparent);
  * full attn restore, ALL band layers extended to every layer, ALL tail rows == Replay.tail(cache,tail,None)
    (restoring every head's output to clean at every layer keeps h clean by induction -> clean logits);
  * hooks are removed after the context exits (the same model object serves press_keepset and B1).
We do NOT claim "all neurons restored == clean": attention still reads the evicted cache, so the all-neuron
ceiling is < 1 (that is the point of the ceiling).

OWNER VALUES (configs/gates.yaml G3_mediation.phase0_pilot / phase1_decisive; all `unset`). The aggregate
WITHHOLDS the gate (UNEVALUABLE) until every one is supplied, exactly as run_g1b.sh / run_g3b.sh / run_g4.sh
refuse an unsigned run. None has a silent default:
  --delta                 equivalence / superiority margin on Rec(b)-Rec(a)        (gates G3_mediation.delta)
  --recovery_floor        floor an arm's 95% lower bound must clear                (recovery_floor)
  --r_star                selection rule value applied to band-ceiling curves (council default 32) (r_star)
  --bands                 band placement, 3 bands of 4 layers <= 25 (e.g. "2-5,10-13,18-21")       (bands)
  --primary_band          the band the headline verdict is read in (S5 R53)        (primary_band)
  --strata                QA vs aggregation (cwe/fwe); needles if non-empty         (strata)
  --primary_stratum       the stratum reported in the primary band (S5 listed-for-owner)
  --power_rule            target power, alpha, effect size -> n_max (TRIGGER RULE)  (power_rule)
  --item_margin_over_fp16_floor  an item counts only if its dNLL exceeds this x floor (council: 3x) (item_margin_over_fp16_floor)
  --n_source              4k fresh-seed / 0.9375 / 16k RULER / LooGLE               (n_source)
  --n_max                 reachable n (signed before the decision meeting)         (n_max)
  --null_failure_criterion  when a null counts as failing (e.g. Rec null 95% upper < floor)         (null_failure_criterion)
The pilot's JOB (not a verdict): show the organisms classify, measure per-item Rec variance for a power/n
estimate, and report the arm Rec on a few real residual items descriptively.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import time

import numpy as np
import torch

from stark.oracle.replay import Replay

# ---------------------------------------------------------------------------------------------------------
# Signed (pre-declared, fixed here before any pool-G Rec number) design constants.
K_GRID = (8, 16, 32, 64, 128)                 # gates.yaml k_grid; curves secondary, r* decisional
WRONG_CONTEXT_MAX = 0.05                       # gates.yaml phase0_pilot.wrong_context_restoration_max
N_BAND_LAYERS = 4                              # S5 §2.4: bands of 4 layers each
BOOT_B = 10_000
BOOT_SEED = 0
# Best rival per RULER sub-task at 0.875 (results/g4/g4_verdict.json residual_table; G4_residual pilot,
# half A; b* chosen on dNLL_mean). The residual cells (a real residual survives) are cwe, fwe, qa_1, qa_2
# and the multikey needles; single needles are near floor. Signed map so the pilot uses the SAME keep-set
# that G4 found as the best rival; every arm restores under that keep-set.
BEST_RIVAL = {
    "cwe": "kvzip_plus_0.875/masked_nonuniform", "fwe": "lukv_ea_0.875/masked_nonuniform",
    "qa_1": "kvzip_plus_0.875/masked_nonuniform", "qa_2": "kvzip_0.875/masked_nonuniform",
    "niah_multikey_2": "kvzip_plus_0.875/masked_nonuniform",
    "niah_multikey_3": "kvzip_0.875/masked_nonuniform",
}
# G3b relay: (task, regime) where phi_rel/D_both >= 0.2 (question_hidden) so restoration must ALSO run at Q
# rows (results/g3b/g3b_verdict.json, press ea_0.875, boundary scored). QA + multikey needles in hidden.
G3B_QPOS_HIDDEN = {"qa_1", "qa_2", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
                   "niah_multiquery", "niah_single_2", "vt"}
STRATA = {"cwe": "aggregation", "fwe": "aggregation", "qa_1": "qa", "qa_2": "qa",
          "niah_multikey_2": "niah", "niah_multikey_3": "niah"}


# ====================================================================== rows to restore
def restore_rows_mask(T: int, n_q: int, task: str, regime: str) -> torch.Tensor:
    """bool[T] True on the rows we restore. Answer rows = Replay.scored boundary (rows >= n_q-1). Add the Q
    rows (rows < n_q-1) where G3b flagged relay for this (task, regime)."""
    m = torch.zeros(T, dtype=torch.bool)
    m[n_q - 1:] = True                                               # answer (scored) rows
    if regime == "question_hidden" and task in G3B_QPOS_HIDDEN:
        m[:] = True                                                  # relay: restore Q rows too
    return m


# ====================================================================== restoration hooks (reuse Replay.tail)
class Restorer:
    """forward_pre_hooks on down_proj (MLP-hidden) and o_proj (per-head attn output) of the band layers.
    Three modes, selected per call:
      record : stash the input tensor of each hooked module (clean or evicted capture);
      grad   : add a leaf zero tensor (requires_grad) to each input and stash it, so the answer NLL can be
               back-propagated to per-unit attributions WITHOUT touching Replay;
      restore: overwrite selected units/directions at the restore rows with clean values.
    `Replay.tail` is called UNCHANGED; the certified attention/softmax/gate path is reused byte for byte."""

    def __init__(self, R: Replay, band_layers, rows_mask: torch.Tensor):
        self.R, self.band, self.rows = R, list(band_layers), rows_mask
        self.layers = R.layers
        self.handles = []
        self.mode = None
        self.store = {}                    # (li, 'mlp'|'attn') -> tensor
        self.plan = None                   # restore plan: dict (li,'mlp'/'attn') -> callable(x_rows)->x_rows

    def _register(self):
        for li in self.band:
            layer = self.layers[li]
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._hook(li, "mlp")))
            self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._hook(li, "attn")))

    def _unregister(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, li, kind):
        rows = self.rows
        def pre(mod, args):
            x = args[0]
            if self.mode == "record":
                self.store[(li, kind)] = x[0, rows].detach().float().clone()
                return None
            if self.mode == "grad":
                leaf = torch.zeros(int(rows.sum()), x.shape[-1], dtype=x.dtype, device=x.device,
                                   requires_grad=True)
                self.store[(li, kind)] = leaf
                x = x.clone()
                x[0, rows] = x[0, rows] + leaf
                return (x,) + args[1:]
            if self.mode == "restore":
                fn = self.plan.get((li, kind))
                if fn is None:
                    return None
                x = x.clone()
                x[0, rows] = fn(x[0, rows].float()).to(x.dtype)
                return (x,) + args[1:]
            return None
        return pre


@contextlib.contextmanager
def _mode(rst: Restorer, mode, plan=None):
    """Register the band hooks, run the operation in `mode`, remove the hooks. Hooks live ONLY for the
    duration of this block, so a stale hook can never leak onto the shared model (serves press_keepset/B1)."""
    rst.mode, rst.plan, rst.store = mode, plan, {}
    rst._register()
    try:
        yield rst
    finally:
        rst._unregister()
        rst.mode, rst.plan = None, None


# ====================================================================== per-item captures / NLL
@torch.no_grad()
def _nll_scored(R, cache, tail, gate, n_q, a_ids):
    l = Replay.tail(R, cache, tail, gate)
    return float(Replay.nll(Replay.scored(l, n_q), a_ids)), l


def capture_acts(R, rst: Restorer, cache, tail, gate):
    """Record mlp-hidden and per-head attn inputs at the restore rows, under `gate` (clean=None, ev=gate)."""
    with _mode(rst, "record"):
        Replay.tail(R, cache, tail, gate)
        return {k: v for k, v in rst.store.items()}


def attributions(R, rst: Restorer, cache, tail, gate, n_q, a_ids):
    """grad of the EVICTED answer NLL w.r.t. the mlp-hidden and attn inputs at the restore rows (a leaf is
    added inside the hook). Returns {(li,kind): grad [rows, dim]}. One forward + one backward."""
    with _mode(rst, "grad"):
        l = Replay.tail(R, cache, tail, gate)
        loss = Replay.nll(Replay.scored(l, n_q), a_ids)
        leaves = [(k, v) for k, v in rst.store.items()]
        grads = torch.autograd.grad(loss, [v for _, v in leaves])
    out = {k: g.detach().float() for (k, _), g in zip(leaves, grads)}
    # fp16 numerics guard. Non-finite attributions are ALWAYS a failure. An all-zero MLP attribution makes the
    # NEURON top-k arbitrary (the primary arm selects from it), so it is a failure too. Attn attributions MAY be
    # legitimately zero where attention is inert (e.g. the organism's inert layers 1-3), so a zero attn block is
    # allowed -- its head delta is then also zero, so restoring it is a no-op and cannot corrupt selection.
    nonfinite = [str(k) for k, g in out.items() if not torch.isfinite(g).all()]
    if nonfinite:
        raise FloatingPointError(f"non-finite attributions: {nonfinite}")
    mlp_zero = [str(k) for k, g in out.items() if k[1] == "mlp" and float(g.abs().sum()) == 0.0]
    if mlp_zero:
        raise FloatingPointError(f"all-zero MLP attribution (neuron top-k would be arbitrary): {mlp_zero}")
    return out


# ====================================================================== arm fitting (on the FIT split)
def _whiten(X):
    """Per-feature std whitening (declared). Returns (Xw, std)."""
    std = X.std(0, keepdim=True).clamp_min(1e-8)
    return X / std, std


def _topk_svd(X, k):
    """Top-k right singular vectors (rows) of X [N, D], as orthonormal [k, D] (fp32). This is the PCA arm."""
    if X.shape[0] == 0 or k == 0:
        return torch.zeros(0, X.shape[1])
    k = min(k, X.shape[1], X.shape[0])
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    return Vh[:k]


def _pls1(X, y, k):
    """Genuine PLS1 (NIPALS with deflation), sign-aware. X [N, D] (whitened), y [N] or [N,1] target. Returns
    the k weight vectors orthonormalised to an [k', D] projection basis (k' <= k). The first direction is the
    normalised X^T y covariance (so the SIGN of y is used, unlike SVD(y*X) which squares it); each subsequent
    direction is fitted on the X- and y-deflated residual. Orthonormalised (QR) because the restoration plan
    projects onto U.T @ U and so needs an orthonormal basis; this is the standard PLS X-weight subspace."""
    X0 = X.clone().to(torch.float64)
    yv = y.reshape(-1).clone().to(torch.float64)
    yv = yv - yv.mean()                                          # centre y (PLS1 convention)
    W = []
    for _ in range(min(k, X.shape[1], max(X.shape[0], 1))):
        w = X0.t() @ yv                                         # covariance direction (sign-aware)
        nw = float(w.norm())
        if nw < 1e-10:
            break
        w = w / nw
        t = X0 @ w                                             # scores
        tt = float((t * t).sum())
        if tt < 1e-12:
            break
        p = (X0.t() @ t) / tt                                  # X loadings
        X0 = X0 - torch.outer(t, p)                            # deflate X
        yv = yv - ((t @ yv) / tt) * t                          # deflate y
        W.append(w)
    if not W:
        return torch.zeros(0, X.shape[1])
    Wm = torch.stack(W, 0)                                     # [k', D]
    Q, _ = torch.linalg.qr(Wm.t())                            # orthonormal basis of the weight span
    return Q.t().to(torch.float32)


def fit_arms(fit_items, band_layers, k, H, D, I, hubs=None):
    """fit_items: list of dicts with 'clean','ev' (acts), 'grad' (attributions). Returns ArmSpec for rank k.
    Neuron / head selection use the SAME signal (|grad.delta|). PLS target = per-row grad.delta damage proxy.
    PCA/PLS whitened (declared). Hubs (set of (li, neuron)) excluded from the neuron arm and the directions'
    coordinates."""
    kpl = max(1, k // len(band_layers))
    hubs = hubs or set()
    spec = {"k": k, "kpl": kpl, "band": list(band_layers), "neurons": {}, "heads": {}, "pls": {}, "pca": {}}
    for li in band_layers:
        # ---- stack mlp-hidden deltas and grads over fit rows
        dm = torch.cat([it["clean"][(li, "mlp")] - it["ev"][(li, "mlp")] for it in fit_items], 0)    # [N, I]
        gm = torch.cat([it["grad"][(li, "mlp")] for it in fit_items], 0)                              # [N, I]
        da = torch.cat([it["clean"][(li, "attn")] - it["ev"][(li, "attn")] for it in fit_items], 0)   # [N, Hd]
        ga = torch.cat([it["grad"][(li, "attn")] for it in fit_items], 0)                             # [N, Hd]
        # ---- neurons: top-kpl by summed (grad.delta)^2, hubs excluded
        score_n = (gm * dm).pow(2).sum(0)                                                             # [I]
        for (hl, j) in hubs:
            if hl == li:
                score_n[j] = -1.0
        spec["neurons"][li] = torch.topk(score_n, min(kpl, I)).indices.tolist()
        # ---- heads: top-kpl heads by summed (grad.delta)^2 over the head block; dir = rank-1 SVD of its delta
        sc_h = (ga * da).pow(2).reshape(da.shape[0], H, D).sum(0).sum(-1)                              # [H]
        heads = torch.topk(sc_h, min(kpl, H)).indices.tolist()
        hd = {}
        for h in heads:
            blk = da[:, h * D:(h + 1) * D]
            u = _topk_svd(blk, 1)
            hd[h] = (u[0] if u.shape[0] else torch.zeros(D)).tolist()
        spec["heads"][li] = hd
        # ---- PLS / PCA directions in whitened mlp-hidden space. PCA = top-k variance; PLS = genuine PLS1 of
        # the whitened delta against the per-row damage proxy y (sign-aware, deflated -- NOT SVD(y*Xw)).
        Xw, std = _whiten(dm)
        y = (gm * dm).sum(-1)                                                                          # per-row damage proxy [N]
        spec["pca"][li] = {"U": _topk_svd(Xw, kpl).tolist(), "std": std[0].tolist()}
        spec["pls"][li] = {"U": _pls1(Xw, y, kpl).tolist(), "std": std[0].tolist()}
    return spec


# ====================================================================== restore plans (ArmSpec -> hooks)
def _plan_neurons(spec, clean, idx_by_layer, band):
    plan = {}
    for li in band:
        cl = clean[(li, "mlp")]
        idx = torch.tensor(idx_by_layer[li], dtype=torch.long, device=cl.device)
        def fn(xr, idx=idx, cl=cl):
            idx = idx.to(xr.device); cl = cl.to(xr.device)
            xr = xr.clone(); xr[:, idx] = cl[:, idx]; return xr
        plan[(li, "mlp")] = fn
    return plan


def _plan_wrong_neurons(spec, wrong_clean, idx_by_layer, band):
    """Wrong-context null: restore the SELECTED neurons to ANOTHER item's clean activation, averaged over the
    donor's rows and broadcast onto this item's rows. Row-count-safe (the donor and the scored item have
    different restore-row counts in general -- qa restores all rows, needles only the answer rows), and the
    SAME semantics as the organism distractor (a mean over donors), so the organism null validates the real
    null. A correctly specified arm must give Rec ~ 0 here (unrelated values)."""
    plan = {}
    for li in band:
        cl = wrong_clean[(li, "mlp")]
        mean_row = cl.mean(0, keepdim=True)                          # [1, I] donor mean activation
        idx = torch.tensor(idx_by_layer[li], dtype=torch.long, device=cl.device)
        def fn(xr, idx=idx, mean_row=mean_row):
            idx = idx.to(xr.device); mr = mean_row.to(xr.device)
            xr = xr.clone(); xr[:, idx] = mr[:, idx].expand(xr.shape[0], -1); return xr
        plan[(li, "mlp")] = fn
    return plan


def _plan_dirs(spec, clean, key, band):
    plan = {}
    for li in band:
        d = spec[key][li]
        cl = clean[(li, "mlp")]
        U = torch.tensor(d["U"], dtype=torch.float32, device=cl.device)
        std = torch.tensor(d["std"], dtype=torch.float32, device=cl.device)
        def fn(xr, U=U, std=std, cl=cl):
            if U.shape[0] == 0:
                return xr
            U = U.to(xr.device); std = std.to(xr.device); cl = cl.to(xr.device)
            delta = (cl - xr) / std                                   # whitened delta toward clean
            coeff = delta @ U.T                                      # [rows, k]
            return xr + (coeff @ U) * std                            # add the restored component back
        plan[(li, "mlp")] = fn
    return plan


def _plan_heads(spec, clean, D, band):
    plan = {}
    for li in band:
        cl = clean[(li, "attn")]
        hd = spec["heads"][li]
        def fn(xr, hd=hd, cl=cl, D=D):
            xr = xr.clone()
            for h, u in hd.items():
                u = torch.tensor(u, dtype=torch.float32, device=xr.device)
                sl = slice(h * D, (h + 1) * D)
                delta = cl[:, sl] - xr[:, sl]
                xr[:, sl] = xr[:, sl] + (delta @ u)[:, None] * u[None, :]
            return xr
        plan[(li, "attn")] = fn
    return plan


def _plan_full_attn(clean, band):
    """Restore the ENTIRE attn output to clean (used only by the reuse proof: == Replay.tail(None))."""
    return {(li, "attn"): (lambda xr, cl=clean[(li, "attn")]: cl.clone()) for li in band}


def _plan_all_neurons(clean, band):
    return {(li, "mlp"): (lambda xr, cl=clean[(li, "mlp")]: cl.clone()) for li in band}


# ====================================================================== Rec for one item, all arms
def rec_item(R, rst: Restorer, cache, tail, n_q, a_ids, gate, spec, clean, ev, grad, H, D, I,
             wrong_clean=None, seed=0, ceilings_only=False):
    """Rec = (dNLL_ev - dNLL_restored)/dNLL_ev for every arm/null/ceiling. `clean`/`ev` = this item's clean
    and evicted acts; `wrong_clean` = another item's clean acts (wrong-context null). ceilings_only computes
    ONLY the all-neuron and head (full-attn) ceilings -- the carrier verdict needs just these, and they need no
    attributions or arm-fitting, so a memory-light path (e.g. fp32 Qwen on a 32GB GPU) can run without a backward."""
    nll_clean, _ = _nll_scored(R, cache, tail, None, n_q, a_ids)
    nll_ev, _ = _nll_scored(R, cache, tail, gate, n_q, a_ids)
    dnll_ev = nll_ev - nll_clean
    band = spec["band"]

    @torch.no_grad()
    def rec_from_plan(plan):
        with _mode(rst, "restore", plan):
            l = Replay.tail(R, cache, tail, gate)
        nll_r = float(Replay.nll(Replay.scored(l, n_q), a_ids))
        return (dnll_ev - (nll_r - nll_clean)) / dnll_ev if abs(dnll_ev) > 0 else None

    out = {"dNLL_ev": dnll_ev, "nll_clean": nll_clean}
    if ceilings_only:                                                    # carrier-only, no arms/attributions
        out["ceiling_all_neurons"] = rec_from_plan(_plan_all_neurons(clean, band))
        out["ceiling_full_attn"] = rec_from_plan(_plan_full_attn(clean, band))
        return out
    kpl = spec["kpl"]; k = spec["k"]
    rng = np.random.default_rng(seed)
    out["a_heads"] = rec_from_plan(_plan_heads(spec, clean, D, band))
    out["b_neurons"] = rec_from_plan(_plan_neurons(spec, clean, spec["neurons"], band))
    out["d_pls"] = rec_from_plan(_plan_dirs(spec, clean, "pls", band))
    out["d_pca"] = rec_from_plan(_plan_dirs(spec, clean, "pca", band))
    # nulls
    rand_idx = {li: rng.choice(I, size=min(kpl, I), replace=False).tolist() for li in band}
    out["null_random_neurons"] = rec_from_plan(_plan_neurons(spec, clean, rand_idx, band))
    rand_dirs = {}
    for li in band:
        G = torch.linalg.qr(torch.randn(I, kpl, generator=torch.Generator().manual_seed(seed + li)))[0].T
        rand_dirs[li] = {"U": G.tolist(), "std": [1.0] * I}
    rspec = dict(spec); rspec = {**spec, "pca": rand_dirs}
    out["null_random_rotated"] = rec_from_plan(_plan_dirs(rspec, clean, "pca", band))
    if wrong_clean is not None:
        out["null_wrong_context"] = rec_from_plan(_plan_wrong_neurons(spec, wrong_clean, spec["neurons"], band))
    # ceilings
    oracle = {}
    for li in band:
        sc = (grad[(li, "mlp")] * (clean[(li, "mlp")] - ev[(li, "mlp")])).pow(2).sum(0)  # per-item oracle: this item's grad.delta
        oracle[li] = torch.topk(sc, min(kpl, I)).indices.tolist()
    out["ceiling_oracle_topk"] = rec_from_plan(_plan_neurons(spec, clean, oracle, band))
    out["ceiling_all_neurons"] = rec_from_plan(_plan_all_neurons(clean, band))
    out["ceiling_full_attn"] = rec_from_plan(_plan_full_attn(clean, band))   # HEAD ceiling: all heads at FULL
    return out                                                               # rank (vs the rank-1-per-head arm)


# ====================================================================== decision (pure; four branches)
def _boot_ci(vals, B, seed):
    """Vectorised bootstrap of the mean: one (B, n) resample draw. Returns (mean, lo95, hi95, n)."""
    a = np.asarray(vals, float)
    n = len(a)
    if n == 0:
        return None, None, None, 0
    rng = np.random.default_rng(seed)
    bs = a[rng.integers(0, n, size=(B, n))].mean(1)
    return float(a.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), n


def paired_boot(arr, B=BOOT_B, seed=BOOT_SEED):
    return _boot_ci([x for x in arr if x is not None], B, seed)


def paired_diff_boot(x, y, B=BOOT_B, seed=BOOT_SEED):
    """Paired bootstrap of mean(x - y) over items where both present."""
    return _boot_ci([a - b for a, b in zip(x, y) if a is not None and b is not None], B, seed)


def decide(rec_by_arm, delta, recovery_floor):
    """Pure four-branch verdict (gates.yaml G3_mediation.phase1_decisive.decision; E3/R53 forms), on per-item
    Rec arrays. Mutually exclusive by construction. Returns the verdict + the statistics it used. delta and
    recovery_floor MUST be supplied (no default)."""
    a, b = rec_by_arm["a_heads"], rec_by_arm["b_neurons"]
    d = rec_by_arm["d_pls"]
    allneu = rec_by_arm.get("ceiling_all_neurons", [])
    bA = paired_boot(a); bB = paired_boot(b); bD = paired_boot(d); bCeil = paired_boot(allneu)
    dBA = paired_diff_boot(b, a); dBD = paired_diff_boot(b, d)
    pointBA = dBA[0]
    st = {"Rec_a (mean,lo,hi,n)": bA, "Rec_b (mean,lo,hi,n)": bB, "Rec_d_pls (mean,lo,hi,n)": bD,
          "Rec_b_minus_a (mean,lo,hi,n)": dBA, "Rec_b_minus_d (mean,lo,hi,n)": dBD,
          "ceiling_all_neurons (mean,lo,hi,n)": bCeil, "delta": delta, "recovery_floor": recovery_floor}
    # mutual-exclusivity precondition (E3 exclusivity): intervals contain their point estimates
    for nm, bt in (("a", bA), ("b", bB), ("d", bD), ("b-a", dBA)):
        if bt[0] is not None and not (bt[1] - 1e-9 <= bt[0] <= bt[2] + 1e-9):
            st["interval_warning"] = f"{nm}: point outside CI"
    verdict = "inconclusive (not recovered in these bands)"
    if (dBA[1] is not None and dBA[1] > 0 and dBD[1] is not None and dBD[1] > 0
            and pointBA is not None and pointBA >= delta and bB[1] is not None and bB[1] >= recovery_floor):
        verdict = "neurons_beyond_heads_and_pls"
    elif (dBA[2] is not None and dBA[2] < delta and bA[1] is not None and bA[1] >= recovery_floor):
        verdict = "heads_suffice"
    elif all(bt[2] is not None and bt[2] < recovery_floor for bt in (bA, bB, bD)):
        verdict = ("diffuse" if (bCeil[1] is not None and bCeil[1] >= recovery_floor)
                   else "inconclusive (not recovered in these bands)")
    st["verdict"] = verdict
    return st


# ====================================================================== organism classification (per-contrast)
def organism_label(rec_by_arm, recovery_floor):
    """Pre-declared PER-CONTRAST predicates matching the spec's literal organism labels (S5 §2.4b; gates
    phase0_pilot.tests). This is the instrument's self-classification used by the VOID rule; the four-way
    `decide()` verdict is reported ALONGSIDE (it can differ -- e.g. a correctly fitted PLS may tie the neuron
    arm on an integrator, which is 'inconclusive' in the four-way rule but 'neurons beyond heads' per the
    pairwise organism contrast). 'Must O2 also beat PLS?' is an OPEN owner decision, listed, never silently
    resolved and never fixed by detuning PLS."""
    a, b, d = rec_by_arm["a_heads"], rec_by_arm["b_neurons"], rec_by_arm["d_pls"]
    ceil = rec_by_arm.get("ceiling_all_neurons", [])
    bA, bB, bD, bC = paired_boot(a), paired_boot(b), paired_boot(d), paired_boot(ceil)
    dBA, dAB = paired_diff_boot(b, a), paired_diff_boot(a, b)
    dDA, dDB = paired_diff_boot(d, a), paired_diff_boot(d, b)
    low = lambda bt: bt[1]
    up = lambda bt: bt[2]
    labels = []
    # heads suffice: head arm >= floor AND neurons do not beat heads
    if low(bA) is not None and low(bA) >= recovery_floor and up(dBA) is not None and up(dBA) <= 0 + 1e-9:
        labels.append("heads suffice")
    # neurons beyond heads: neuron arm beats heads (lower CI of b-a > 0)
    if low(dBA) is not None and low(dBA) > 0:
        labels.append("neurons beyond heads")
    # pls recovers a rotated direction that neurons and heads miss
    if (low(bD) is not None and low(bD) >= recovery_floor and low(dDA) is not None and low(dDA) > 0
            and low(dDB) is not None and low(dDB) > 0):
        labels.append("pls recovers")
    # not sparse / diffuse: low-rank arms below floor, all-neuron ceiling above it
    if all(up(x) is not None and up(x) < recovery_floor for x in (bA, bB, bD)) \
            and low(bC) is not None and low(bC) >= recovery_floor:
        labels.append("not sparse")
    return labels, {"Rec_a": bA, "Rec_b": bB, "Rec_d_pls": bD, "ceiling_all": bC,
                    "b_minus_a": dBA, "d_minus_a": dDA, "d_minus_b": dDB}


# ====================================================================== real-item shard (pool G half A)
def _dump_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def ensure_best_rival_cells(c, kvpress):
    """g1b.make_cells does NOT include every G4-residual best rival: kvzip_plus (a G4 arm built in rivals.py)
    is a best rival for cwe/qa_1/niah_multikey_2 but is absent from make_cells. Rather than EDIT make_cells
    (which would re-touch the already-PASSED G1b gate and its hard-coded cell lists), build any missing
    best-rival cell IN MEMORY here from the SAME kvpress registry and budget make_cells uses, flagged
    `added_for_mediation=True`. The keep-set only defines which cache cells the gate evicts; it does not touch
    the certified oracle. If the registry lacks the press, this raises loudly (no silent fallback)."""
    import copy as _copy
    from stark.oracle import g1b
    missing = [k for k in set(BEST_RIVAL.values()) if k not in c.cells]
    if not missing:
        return []
    reg = g1b._registry(kvpress)
    added = []
    for key in missing:
        fam, mode = key.split("/")
        name, budget = fam.rsplit("_", 1)                 # 'kvzip_plus_0.875' -> ('kvzip_plus', '0.875')
        cr = float(budget)
        if name not in reg:
            raise KeyError(f"best-rival press '{name}' (for cell {key}) not in kvpress registry {sorted(reg)}")
        def mk(S, name=name, cr=cr):
            p = _copy.deepcopy(reg[name]); p.compression_ratio = cr; return p
        c.cells[key] = {"keep_set": fam, "budget_mode": mode, "make": mk, "declared": False,
                        "added_for_mediation": True}
        added.append(key)
    return added


def best_rival_cell(c, task):
    """The press that is the best rival for `task` (BEST_RIVAL), as the eviction keep-set. Call
    ensure_best_rival_cells(c, kvpress) once after setup so kvzip_plus and friends are present."""
    key = BEST_RIVAL.get(task)
    if key is None:
        raise KeyError(f"no best rival recorded for task {task} (residual cells only)")
    cell = c.cells.get(key)
    if cell is None:
        raise KeyError(f"best-rival cell {key} not in c.cells; call ensure_best_rival_cells first "
                       f"(have {sorted(c.cells)})")
    return key, cell


def item_band_capture(c, row, band_layers, want_grad=True):
    """Capture clean & evicted band acts (and attributions) for one item under its best-rival keep-set.
    Reuses g1b's certified full prefill, press_keepset and gate_from_keep. question_hidden regime only."""
    from stark.oracle import g1b
    tf, tok = c.tf, c.tok
    R = c.R
    regime = "question_hidden"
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
    T = tail.shape[1]
    key, cell = best_rival_cell(c, row.task)
    with torch.no_grad(), tf.harness_sdpa():
        full_cache = R.prefill(ctx)
    cache_ev, keep = tf.press_keepset(c.model, tok, cell["make"](S), ctx)   # for the gate only
    gate = tf.gate_from_keep(keep).to(ctx.device)
    rows = restore_rows_mask(T, n_q, row.task, regime).to(ctx.device)
    rst = Restorer(R, band_layers, rows)
    with torch.no_grad():
        clean = capture_acts(R, rst, full_cache, tail, None)
        ev = capture_acts(R, rst, full_cache, tail, gate)
    grad = attributions(R, rst, full_cache, tail, gate, n_q, a_ids) if want_grad else None
    return {"task": row.task, "regime": regime, "S": S, "n_q": n_q, "T": T,
            "best_rival": key, "score_full": g1b.ruler_score(ans_full, list(row.answer), row.task),
            "n_restore_rows": int(rows.sum())}, dict(full_cache=full_cache, tail=tail, a_ids=a_ids,
            gate=gate, clean=clean, ev=ev, grad=grad, n_q=n_q, rows=rows, task=row.task)


# ====================================================================== aggregate / verdict
OWNER_REQUIRED = ("delta", "recovery_floor", "r_star", "bands", "primary_band", "strata", "primary_stratum",
                  "power_rule", "fp16_floor", "item_margin_over_fp16_floor", "n_source", "n_max",
                  "null_failure_criterion")


def _dnll_floor(a):
    """Signed item floor: an item counts only if |dNLL_ev| > item_margin_over_fp16_floor * fp16_floor. Both
    are owner values (the fp16 floor is G4_residual's measured floor; the margin is council 3x). Returns None
    if either is unset -- the aggregate then reports all items and flags that the floor was NOT applied."""
    if a.fp16_floor is None or a.item_margin_over_fp16_floor is None:
        return None
    return a.item_margin_over_fp16_floor * a.fp16_floor


def power_estimate(rec_arrays, power_rule):
    """Per-item Rec variance -> a crude n for a target. power_rule is an owner value; without it we report the
    measured spread only and leave n unset (the pilot measures, the owner's rule turns it into n_max)."""
    out = {}
    for arm, arr in rec_arrays.items():
        a = np.asarray([x for x in arr if x is not None], float)
        if len(a) >= 2:
            out[arm] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "n_items": len(a)}
    return {"per_arm_spread": out,
            "n_estimate": ("UNEVALUABLE (power_rule unset: target power/alpha/effect size)"
                           if not power_rule else "apply the signed power_rule to the per-arm sd above")}


def aggregate(a):
    from stark.paths import organisms as ORG
    owner = {k: getattr(a, k) for k in OWNER_REQUIRED}
    missing = [k for k, v in owner.items() if v is None]

    # organisms ALWAYS run (instrument validation; VOID if any misclassified). Owner floor needed to classify;
    # if unset we still run them descriptively and report the labels, but the gate stays UNEVALUABLE.
    floor = a.recovery_floor if a.recovery_floor is not None else ORG.ORGANISM_FLOOR
    delta = a.delta if a.delta is not None else ORG.ORGANISM_DELTA
    org = ORG.run_multiseed(floor, n_seeds=5)                 # reproducibility: every organism on every seed
    org_ok = org["all_classified_correctly_every_seed"]
    broken_ok = org["broken_control_fails_every_seed"]
    out = {"gate": "G3_mediation (Axis 2 phase-0 pilot)", "gates_yaml_version": "2.5.1", "spec": "S5 §2.4",
           "owner_values": owner, "owner_values_missing": missing,
           "organisms": org, "organism_floor_used": floor, "organism_delta_used": delta}

    # real-item Rec (descriptive) if shards wrote any
    recs_all = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "rec", "item_*.json")))]
    floor_thr = _dnll_floor(a)
    if floor_thr is not None:
        recs = [r for r in recs_all if abs(r["rec"].get("dNLL_ev", 0.0)) > floor_thr]
    else:
        recs = recs_all
    out["item_floor"] = {"threshold": floor_thr, "applied": floor_thr is not None,
                         "n_items_total": len(recs_all), "n_items_surviving_floor": len(recs),
                         "note": ("items with |dNLL_ev| <= margin*fp16_floor dropped (small-denominator Rec is "
                                  "unstable)" if floor_thr is not None
                                  else "NOT applied: fp16_floor/item_margin_over_fp16_floor unset; all items shown")}
    if recs:
        arms = ["a_heads", "b_neurons", "d_pls", "d_pca", "null_random_neurons", "null_random_rotated",
                "null_wrong_context", "ceiling_oracle_topk", "ceiling_all_neurons"]
        by_stratum = {}
        for r in recs:
            by_stratum.setdefault(STRATA.get(r["task"], r["task"]), []).append(r)
        desc = {}
        for strat, rs in by_stratum.items():
            rec_arrays = {arm: [r["rec"].get(arm) for r in rs] for arm in arms}
            desc[strat] = {"n_items": len(rs),
                           "Rec": {arm: paired_boot(rec_arrays[arm]) for arm in arms},
                           "power": power_estimate({k: rec_arrays[k] for k in ("a_heads", "b_neurons", "d_pls")},
                                                   a.power_rule),
                           "decide (DESCRIPTIVE, not a verdict)": (decide(rec_arrays, delta, floor)
                                                                   if a.delta is not None else "owner delta/floor unset")}
        out["real_items_descriptive"] = {"k": a.k, "by_stratum": desc,
                                         "note": "descriptive only; the pilot does not decide. Rows restored = answer "
                                                 "rows + G3b-flagged Q rows; arms fit on a disjoint fit split."}

    # ordered verdict: organisms VOID first, then owner UNEVALUABLE, then PROCEED/descriptive
    if not org_ok:
        out["G3_pilot_verdict"] = "VOID (an organism or planted case was misclassified on >=1 seed; gates.yaml phase0_pilot.outcomes.void)"
    elif not broken_ok:
        out["G3_pilot_verdict"] = "VOID (the broken-instrument control did NOT misclassify on >=1 seed: validation cannot fail)"
    elif missing:
        out["G3_pilot_verdict"] = "UNEVALUABLE (owner values unset: %s)" % ", ".join(missing)
    else:
        out["G3_pilot_verdict"] = ("PILOT VALID (organisms classified every seed; broken control fails every seed; "
                                   "owner values signed) -> proceed to the Phase-1 decisive test on pool P, IF n_max reachable")
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "g3_verdict.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gate", "owner_values_missing", "G3_pilot_verdict")}
                     | {"organisms_ok_every_seed": org_ok, "broken_control_fails_every_seed": broken_ok}, indent=1))


# ====================================================================== real-item run (fit split + read split)
def run_shard(a):
    """Fit arms on the FIT tasks/items, read Rec on the READ tasks/items (disjoint). One process, GPU. The
    fit items are screened context-necessary items NOT in the read set (S5: arms fixed on pool G; here on a
    disjoint half-A fit split). Smoke uses 1 read item/task + a small fit set; full uses the signed splits."""
    from stark.oracle import g1b
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ns = argparse.Namespace(tier=2, model=a.model, kvpress=a.kvpress, model_dtype=a.model_dtype)
    c = g1b.setup(ns)
    if a.rival_override:                                          # e.g. fwe=kvzip_plus_0.875/masked_nonuniform
        for kv in a.rival_override.split(","):                    # (lukv has no budget curve for non-Llama models)
            t, cell = kv.split("=")
            BEST_RIVAL[t] = cell
        print(json.dumps({"rival_override": a.rival_override}), flush=True)
    added = ensure_best_rival_cells(c, a.kvpress)                 # kvzip_plus etc. not in g1b.make_cells
    if added:
        print(json.dumps({"added_for_mediation_cells": added}), flush=True)
    band = [int(x) for x in a.band.split(",")]
    k_grid = [int(x) for x in a.k_grid.split(",")] if a.k_grid else [a.k]
    r_star = a.r_star if (a.r_star is not None and a.r_star in k_grid) else k_grid[0]
    excluded = excluded_indices(a.exclude_from.split(",")) if a.exclude_from else set()
    if excluded:
        print(json.dumps({"excluded_prior_items": len(excluded)}), flush=True)   # disjointness (pre-registered confirmation)
    df, orders = read_pool(a.pools, a.length, a.half, a.pool)
    read_tasks = (a.tasks.split(",") if a.tasks else sorted(BEST_RIVAL))
    out = a.out
    os.makedirs(os.path.join(out, "rec"), exist_ok=True)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for task in read_tasks:
            if task not in orders:
                print(json.dumps({"skip": task, "reason": "not in pool"}), flush=True); continue
            need = a.quota + max(a.fit_quota, 1) + 1                  # read + fit + 1 leave-one-out margin
            cn = []
            for idx in orders[task]:                                  # screen LAZILY, stop once we have enough
                if idx in excluded:                                   # disjointness: skip items used in prior runs
                    continue
                if _is_cn(c, df.loc[idx]):
                    cn.append(idx)
                    if len(cn) >= need:
                        break
            if len(cn) < 2:
                print(json.dumps({"skip": task, "reason": f"<2 context-necessary ({len(cn)})"}), flush=True); continue
            fit_idx = cn[a.quota:a.quota + max(a.fit_quota, 1)]       # disjoint fit items (after the read ones)
            read_idx = cn[:a.quota]
            fit_items = []
            if not a.ceilings_only:                                  # ceilings need no fitted arms / fit split
                for idx in fit_idx:
                    _, cap = item_band_capture(c, df.loc[idx], band, want_grad=True)
                    fit_items.append(_light(cap))
            I = c.R.m.config.intermediate_size
            for ri, idx in enumerate(read_idx):
                t0 = time.time()
                meta, cap = item_band_capture(c, df.loc[idx], band, want_grad=not a.ceilings_only)
                rec_by_k = {}
                if a.ceilings_only:                                                    # carrier-only, no backward
                    rc = rec_item(c.R, _rst(c, cap, band), cap["full_cache"], cap["tail"], cap["n_q"],
                                  cap["a_ids"], cap["gate"], {"band": band}, cap["clean"], cap["ev"], None,
                                  c.R.H, c.R.D, I, ceilings_only=True)
                    for k in k_grid:
                        rec_by_k[str(k)] = rc                                          # ceilings are k-independent
                else:
                    use_fit = fit_items or [_light(_other(c, df, cn, idx, band))]
                    wrong = use_fit[0]["clean"]
                    for k in k_grid:                                                   # k-scan: refit+rescore per k
                        spec = fit_arms(use_fit, band, k, c.R.H, c.R.D, I, hubs=set())
                        rec_by_k[str(k)] = rec_item(c.R, _rst(c, cap, band), cap["full_cache"], cap["tail"],
                                                    cap["n_q"], cap["a_ids"], cap["gate"], spec, cap["clean"],
                                                    cap["ev"], cap["grad"], c.R.H, c.R.D, I, wrong_clean=wrong, seed=idx)
                meta["rec_by_k"] = rec_by_k
                meta["rec"] = rec_by_k[str(r_star)]                                    # primary at r*
                meta["k"], meta["r_star"], meta["k_grid"] = r_star, r_star, k_grid
                meta["seconds"] = round(time.time() - t0, 1)
                meta["item"] = int(idx)
                _dump_atomic(meta, os.path.join(out, "rec", f"item_{idx}.json"))
                rec = meta["rec"]
                print(json.dumps({"item": int(idx), "task": task, "r_star": r_star, "dNLL_ev": rec["dNLL_ev"],
                                  "Rec_a": rec.get("a_heads"), "Rec_b": rec.get("b_neurons"),
                                  "ceil_allneu": rec.get("ceiling_all_neurons"), "ceil_head": rec.get("ceiling_full_attn"),
                                  "s": meta["seconds"]}), flush=True)


def _rst(c, cap, band):
    return Restorer(c.R, band, cap["rows"])


def _light(cap):
    return {"clean": cap["clean"], "ev": cap["ev"], "grad": cap["grad"]}


def _other(c, df, cn, idx, band):
    other = next((j for j in cn if j != idx), idx)
    _, cap = item_band_capture(c, df.loc[other], band, want_grad=True)
    return cap


def _is_cn(c, row):
    from stark.oracle import g1b
    scr = g1b.screen_item(c, row)
    return scr["context_necessary"]


def excluded_indices(dirs):
    """Item indices already used in prior runs (disjointness for a pre-registered confirmation): parse
    item_<idx>.json filenames under each dir's rec/ and band_*/rec/. Returns a set of ints."""
    import re
    ex = set()
    for d in dirs:
        if not d:
            continue
        for f in glob.glob(os.path.join(d, "**", "item_*.json"), recursive=True):
            m = re.search(r"item_(\d+)\.json$", os.path.basename(f))
            if m:
                ex.add(int(m.group(1)))
    return ex


def read_pool(pool_dir, length, half, pool="G"):
    import pandas as pd
    fn = f"P_reserved_{length}.parquet" if pool == "P" else f"G_{length}_{half}.parquet"
    df = pd.read_parquet(os.path.join(pool_dir, fn))
    orders = {}
    for task, g in df.groupby("task"):
        idx = np.array(sorted(g.index))
        orders[task] = idx[np.random.default_rng(0).permutation(len(idx))].tolist()
    return df, orders


# ====================================================================== cli
def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--model_dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                    help="bf16/fp32 for bf16-native models that overflow fp16 (e.g. Qwen)")
    ap.add_argument("--kvpress", default="/workspace/cshsi/kvpress")
    ap.add_argument("--pools", default="/workspace/cshsi/pools")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--half", default="A", choices=["A", "B"])
    ap.add_argument("--pool", default="G", choices=["G", "P"], help="G_{len}_{half} or P_reserved_{len} (Phase-1)")
    ap.add_argument("--band", default="18,19,20,21", help="4 band layers (<=25), comma list")
    ap.add_argument("--k", type=int, default=32, help="matched rank (k scalars split over the 4 band layers)")
    ap.add_argument("--k_grid", default="", help="comma k-scan, e.g. 16,32,64,128 (empty -> single --k)")
    ap.add_argument("--quota", type=int, default=1, help="context-necessary READ items per task")
    ap.add_argument("--fit_quota", type=int, default=2, help="disjoint FIT items per task")
    ap.add_argument("--tasks", default="", help="read tasks (default: the residual cells)")
    ap.add_argument("--exclude_from", default="", help="comma result dirs; skip their item_<idx> (disjointness)")
    ap.add_argument("--rival_override", default="", help="task=cellkey,... override BEST_RIVAL (e.g. non-Llama)")
    ap.add_argument("--ceilings_only", action="store_true", help="compute only all-neuron + head ceilings (carrier verdict), no arms/attributions -> memory-light (fp32 on 32GB)")
    ap.add_argument("--out", default="results/g3")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--organisms_only", action="store_true", help="run the CPU organism validation only")
    # [OWNER] open values; the gate is UNEVALUABLE until every one is supplied (no silent default)
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--recovery_floor", type=float, default=None)
    ap.add_argument("--r_star", type=int, default=None)
    ap.add_argument("--bands", default=None, help="3 bands of 4 layers <=25, e.g. 2-5,10-13,18-21")
    ap.add_argument("--primary_band", default=None)
    ap.add_argument("--strata", default=None)
    ap.add_argument("--primary_stratum", default=None)
    ap.add_argument("--power_rule", default=None, help="target power, alpha, effect size (trigger rule)")
    ap.add_argument("--fp16_floor", type=float, default=None, help="G4_residual measured fp16 floor (owner value)")
    ap.add_argument("--item_margin_over_fp16_floor", type=float, default=None)
    ap.add_argument("--n_source", default=None)
    ap.add_argument("--n_max", type=int, default=None)
    ap.add_argument("--null_failure_criterion", default=None)
    return ap


if __name__ == "__main__":
    a = build_argparser().parse_args()
    if a.organisms_only:
        from stark.paths import organisms as ORG
        res = ORG.run_multiseed(ORG.ORGANISM_FLOOR, n_seeds=5)
        os.makedirs("results/g3", exist_ok=True)
        json.dump(res, open("results/g3/organism_validation.json", "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("n_seeds", "all_classified_correctly_every_seed",
                                              "broken_control_fails_every_seed",
                                              "wrong_context_all_le_max_every_seed",
                                              "per_organism_pass_rate")}, indent=1))
    elif a.aggregate:
        aggregate(a)
    else:
        run_shard(a)
