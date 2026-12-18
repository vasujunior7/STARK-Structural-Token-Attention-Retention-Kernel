"""G3_mediation organisms (configs/gates.yaml v2.5.1 G3_mediation.phase0_pilot; S5 §2.4b). The HEART of
the pilot: hand-wired small fp64 Llama-shaped models with KNOWN ground truth. If any organism or planted
case is misclassified, the pilot aggregate emits VOID and no Axis-2 reading is reported.

Every organism runs through the SAME pipeline as the 8B real items (stark.paths.mediation: the restoration
hooks, fit_arms, rec_item, organism_label). The arms are FIT on a disjoint fit split and READ on held-out
items -- handing an arm its ground-truth units would validate arithmetic only (advisor). CPU + fp64 (the
torch fp64 softmax defect is CUDA-only, so CPU is the correct place; same reasoning as test_relay.py).

Architecture (one band = 4 layers; dimensions exceed the k grid so matched rank is meaningful): H=32 heads,
head_dim D=15 (head space H*D=480), hidden_size=512, intermediate I=512, L=4, 2-token vocab. The mechanism
lives in layer 0; layers 1-3 are inert (pass the residual through). A context of 4 columns: col0 = sink
(kept), col1 = SECRET (evicted by the gate, as real presses keep sinks and evict content), col2/3 filler.
Answer-row queries attend the secret column (reading each head's secret value); evicting it makes them
attend the sink (value 0), so the per-head output delta = the head's secret value. o_proj (identity) places
the head outputs on residual coords 0..479; up_proj (a per-organism MIXING map) turns the head-space source
s into the hidden delta delta; down_proj writes (u.hidden) to a readout coord that lm_head reads, with u =
the hidden delta direction (so Rec tracks the restored ENERGY, not a sign-dependent sum). SCALE/BASE are
auto-calibrated per item to the linear-softplus regime (clean gap +2, evicted gap -10, swing 12) so Rec is
approximately the restored fraction; the predicates use fractions only and are scale-robust.

Ground truth (head-space source s x hidden mixing), and the pre-declared organism label (the spec's literal
wording; the four-way decide() verdict is reported ALONGSIDE in mediation.aggregate and may differ -- e.g. a
correctly fitted PLS can tie the neuron arm on an integrator, which is 'inconclusive' in the four-way rule
but 'neurons beyond heads' per the pairwise organism contrast; 'must O2 also beat PLS?' is an OPEN owner
decision, listed, never resolved by detuning PLS):
  O1 head_sparse   : s on ONE head; delta DENSE (rotated).   head arm (1 head) recovers; neurons miss     -> heads suffice
  O2 integrator    : s over ALL heads; delta on ONE neuron.  neuron arm (1) recovers; heads (8/32) partial -> neurons beyond heads
  O3 diffuse       : s all heads, high-rank; delta dense high-rank. no rank-32 arm recovers; all-neuron
                     ceiling recovers                                                                      -> not sparse
  planted rank-1   : s all heads (heads miss); delta ONE fixed ROTATED dir. PLS(1) recovers; neurons/heads
                     miss                                                                                  -> pls recovers
  planted rank-16  : s all heads; delta in a fixed 16-dim subspace. PLS(k>=16) recovers; neurons/heads miss -> pls recovers
  neuron_sparse    : s all heads (heads miss); delta on 8 fixed neuron axes. neuron arm recovers; heads miss -> neurons beyond heads
Controls that MUST make the validation fail (advisor): a BROKEN instrument (restore toward the EVICTED
values -> Rec == 0 everywhere) must drop the expected positive labels; an a<->b arm-label SWAP must flip at
least one organism. Wrong-context restoration (clean acts from another item) <= 0.05 is checked as a null.
"""
from __future__ import annotations

import zlib

import numpy as np
import torch

from stark.oracle.replay import Cache, Replay
from stark.paths.relay import _Iddentity, _Rotary, _lin
from stark.paths import mediation as MED

# ---- pre-declared (fixed here before any organism Rec is seen) ------------------------------------------
ORGANISM_FLOOR = 0.5          # Rec floor separating "recovers" (~1) from "misses/partial" (<~0.3)
ORGANISM_DELTA = 0.1          # margin for the pairwise contrasts
N_ITEMS = 8                   # per organism family (first half fit, second half read)
BAND = [0, 1, 2, 3]
K = 32                        # matched rank (8 units per band layer)
H, D, HID, I, V = 32, 15, 512, 512, 2
HEADSP = H * D                # 480
ALPHA, BETA, READOUT = 480, 481, 482   # residual coords: answer marker, question marker, readout
N_Q, M_ANS = 2, 4             # tail = 2 question rows + 4 answer rows
L_INERT, L_TOT = 3, 4         # 1 mechanism layer + 3 inert layers
BIGK = 10.0                   # context key / query magnitude (softmax saturates on the secret)
EXPECTED = {"O1_head_sparse": "heads suffice", "O2_integrator": "neurons beyond heads",
            "O3_diffuse": "not sparse", "planted_rank1": "pls recovers",
            "planted_rank16": "pls recovers", "neuron_sparse": "neurons beyond heads"}


# ====================================================================== linear organism MLP (exposes down_proj)
class LinMLP(torch.nn.Module):
    """hidden = up_proj(y); out = down_proj(hidden). The restoration hooks need `down_proj` (MLP-hidden =
    its input) and `up_proj`; a gated SiLU is not needed for an organism (advisor)."""
    def __init__(self, up, down):
        super().__init__()
        self.up_proj = up
        self.down_proj = down

    def forward(self, y):
        return self.down_proj(self.up_proj(y))


def _attn_module(q, k, v, o):
    a = torch.nn.Module()
    a.q_proj, a.k_proj, a.v_proj, a.o_proj = q, k, v, o
    return a


def _layer(attn, mlp):
    ly = torch.nn.Module()
    ly.input_layernorm = _Iddentity()
    ly.post_attention_layernorm = _Iddentity()
    ly.self_attn = attn
    ly.mlp = mlp
    return ly


class _Cfg:
    num_attention_heads, num_key_value_heads, head_dim, hidden_size, vocab_size, intermediate_size = \
        H, H, D, HID, V, I


# ====================================================================== per-organism structure
def _structure(kind, rng):
    """Shared across a family: returns (head_weight[H], M_list[len(BAND)] each [I,HEADSP], fixed_dir,
    base_s[HEADSP]). The mechanism spans ALL band layers (as a real MLP signal does): layer 0 reads the
    secret into the residual delta Delta_r; EVERY band layer's MLP maps the residual head coords -> that
    layer's hidden delta via M_l, and writes u_l.hidden_l to the readout coord. k is split equally over the 4
    layers (gates.yaml), so a rank-R signal is captured only if each layer carries <= k/4 of it. `fixed_dir`
    organisms vary only the MAGNITUDE of a fixed head source (rank-1 structures the head/PLS arm must recover
    stay consistent to fit); the others draw the head source randomly per item, so the hidden delta spans the
    organism's prescribed subspace, not a single point (and a same-family activation is uninformative -> the
    wrong-context null draws from an unrelated item)."""
    nb = len(BAND)
    hw = torch.ones(H, dtype=torch.float64)
    base_s = torch.from_numpy(rng.standard_normal(HEADSP)).double()
    fixed_dir = kind in ("O1_head_sparse", "planted_rank1")

    def dense():
        W = torch.from_numpy(rng.standard_normal((I, HEADSP))).double()
        return W / W.norm(dim=1, keepdim=True).clamp_min(1e-9)

    if kind == "O1_head_sparse":
        hw = torch.zeros(H); hw[0] = 1.0                   # secret on ONE head: head arm (rank-1) recovers
        M_list = [dense() for _ in BAND]                   # dense hidden -> axis-aligned neurons miss
    elif kind == "O2_integrator":
        M_list = []
        for li in range(nb):
            M = torch.zeros(I, HEADSP, dtype=torch.float64)
            M[5 + li] = 1.0 / np.sqrt(HEADSP)              # all heads -> ONE neuron axis in this layer
            M_list.append(M)
    elif kind == "O3_diffuse":
        M_list = []                                        # near-isometry per layer; high-rank image
        for _ in BAND:
            W = torch.from_numpy(rng.standard_normal((I, HEADSP))).double()
            M_list.append(W / (W.norm() / np.sqrt(I)))
    elif kind == "planted_rank1":
        M_list = []
        for _ in BAND:
            u0 = torch.from_numpy(rng.standard_normal(I)).double(); u0 /= u0.norm()  # one fixed rotated dir
            row = torch.from_numpy(np.abs(rng.standard_normal(HEADSP))).double()     # POSITIVE: monotone partial
            M_list.append(torch.outer(u0, row))            # rank-1 per layer; PLS(1/layer) recovers
        base_s = torch.from_numpy(np.abs(rng.standard_normal(HEADSP))).double()
    elif kind == "planted_rank16":
        M_list = []                                        # 4 hidden dims/layer x 4 layers = 16-dim total
        for _ in BAND:
            B4 = torch.from_numpy(rng.standard_normal((I, 4))).double()
            Wc = torch.from_numpy(rng.standard_normal((4, HEADSP))).double()
            M_list.append(B4 @ Wc)                         # PLS (8/layer >= 4) recovers; neurons/heads miss
    elif kind == "neuron_sparse":
        M_list = []                                        # 2 fixed neuron axes/layer: neuron arm recovers
        for _ in BAND:
            axes = list(rng.choice(I, size=2, replace=False))
            M = torch.zeros(I, HEADSP, dtype=torch.float64)
            Wc = torch.from_numpy(rng.standard_normal((2, HEADSP))).double()
            for r, j in enumerate(axes):
                M[j] = Wc[r]
            M_list.append(M)
    else:
        raise ValueError(kind)
    return hw, M_list, fixed_dir, base_s


def build_item(kind, struct, item_seed, force_random_s=False):
    """One fp64 model + context cache + tail + gate + restore-rows mask, with per-item noise. Layer 0 carries
    the attention mechanism (secret read -> residual delta); every band layer has an MLP reading the residual
    head coords into its hidden delta, writing u_l.hidden_l to the readout coord. The readout accumulates over
    layers; lm_head reads it. SCALE/BASE auto-calibrated to the linear-softplus regime so Rec ~ restored
    fraction. force_random_s overrides a fixed-direction family's source with a random secret -- the SAME
    model reading a DIFFERENT context: the wrong-context null (its activations do not recover this item)."""
    rng = np.random.default_rng(item_seed)
    hw, M_list, fixed_dir, base_s = struct
    if fixed_dir and not force_random_s:
        s = base_s * (1.0 + 0.3 * rng.standard_normal())             # magnitude varies, direction fixed
    else:
        s = torch.from_numpy(rng.standard_normal(HEADSP)).double()
    secret = (s.reshape(H, D)) * hw[:, None]                         # per-head secret value (zero where hw=0)

    # ---- layer 0 attention: answer rows read the secret column; question rows read the sink
    q0 = torch.zeros(HEADSP, HID, dtype=torch.float64)
    for h in range(H):
        q0[h * D + 0, ALPHA] = BIGK                        # answer rows -> query dim0 -> secret key
        q0[h * D + 1, BETA] = BIGK                         # question rows -> query dim1 -> sink key
    o0 = torch.zeros(HID, HEADSP, dtype=torch.float64)
    for i in range(HEADSP):
        o0[i, i] = 1.0                                     # identity: head outputs -> residual coords 0..479
    attn0 = _attn_module(_lin(q0), _lin(torch.zeros(HEADSP, HID)), _lin(torch.zeros(HEADSP, HID)), _lin(o0))

    def mlp_for(li):
        up_w = torch.zeros(I, HID, dtype=torch.float64)
        up_w[:, :HEADSP] = M_list[li]                      # read head coords only (markers/readout ignored)
        return LinMLP(_lin(up_w), _lin(torch.zeros(HID, I)))   # down_proj set after calibration

    def inert_attn():
        return _attn_module(_lin(torch.zeros(HEADSP, HID)), _lin(torch.zeros(HEADSP, HID)),
                            _lin(torch.zeros(HEADSP, HID)), _lin(torch.zeros(HID, HEADSP)))

    layers = [_layer(attn0, mlp_for(0))]
    for li in range(1, L_TOT):
        layers.append(_layer(inert_attn(), mlp_for(li)))   # inert attention; ACTIVE mlp mechanism

    emb = torch.zeros(V, HID, dtype=torch.float64)
    emb[0, ALPHA] = 1.0                                    # token 0 = answer marker
    emb[1, BETA] = 1.0                                     # token 1 = question marker
    embed = torch.nn.Embedding(V, HID).double()
    with torch.no_grad():
        embed.weight.copy_(emb)
    lm = _lin(torch.zeros(V, HID), torch.zeros(V))

    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList(layers)
    inner.embed_tokens = embed
    inner.rotary_emb = _Rotary(D)
    inner.norm = _Iddentity()
    model = torch.nn.Module()
    model.model = inner
    model.lm_head = lm
    model.config = _Cfg()
    for p in model.parameters():                           # attributions grad only the injected leaf, not params
        p.requires_grad_(False)

    # ---- context cache: col0 sink, col1 secret (evicted), col2/3 filler
    S = 4
    kc = torch.zeros(1, H, S, D, dtype=torch.float64)
    vc = torch.zeros(1, H, S, D, dtype=torch.float64)
    kc[0, :, 1, 0] = BIGK                                  # secret key (dim0)
    kc[0, :, 0, 1] = BIGK                                  # sink key (dim1)
    for h in range(H):
        vc[0, h, 1, :] = secret[h]                         # secret value per head
    keys = [kc] + [torch.zeros(1, H, S, D, dtype=torch.float64) for _ in range(L_TOT - 1)]
    vals = [vc] + [torch.zeros(1, H, S, D, dtype=torch.float64) for _ in range(L_TOT - 1)]
    for li in range(1, L_TOT):
        keys[li][0, :, 0, 0] = BIGK                        # inert layers need a finite sink key
    cache0 = Cache(keys, vals, S)

    tail = torch.tensor([[1] * N_Q + [0] * M_ANS])         # question rows then answer rows
    n_q = N_Q
    gate = torch.zeros(L_TOT, H, S, dtype=torch.float32)
    gate[:, :, 1] = float("-inf")                          # evict the secret column
    rows = torch.zeros(tail.shape[1], dtype=torch.bool)
    rows[n_q - 1:] = True                                  # answer (scored) rows

    # ---- calibrate per-layer down_proj (u_l = hidden delta dir) and lm_head (linear-softplus regime)
    R = Replay(model)
    rst = MED.Restorer(R, BAND, rows)
    with torch.no_grad():
        clean = MED.capture_acts(R, rst, cache0, tail, None)
        ev = MED.capture_acts(R, rst, cache0, tail, gate)
    sum_clean, sum_ev = 0.0, 0.0
    for li in BAND:
        delta = (clean[(li, "mlp")] - ev[(li, "mlp")]).mean(0)
        u = (delta / max(float(delta.norm()), 1e-12)).double()
        down_w = torch.zeros(HID, I, dtype=torch.float64)
        down_w[READOUT] = u                                # each layer writes u_l.hidden_l to the readout coord
        with torch.no_grad():
            model.model.layers[li].mlp.down_proj.weight.copy_(down_w)
        sum_clean += float((u * clean[(li, "mlp")].mean(0)).sum())
        sum_ev += float((u * ev[(li, "mlp")].mean(0)).sum())
    swing = sum_clean - sum_ev
    SCALE = 12.0 / swing if abs(swing) > 1e-9 else 1.0
    BASE = -10.0 - SCALE * sum_ev                          # gap_ev = -10, gap_clean = +2
    lm_w = torch.zeros(V, HID, dtype=torch.float64)
    lm_w[0, READOUT] = SCALE
    lm_b = torch.zeros(V, dtype=torch.float64); lm_b[0] = BASE
    with torch.no_grad():
        model.lm_head.weight.copy_(lm_w)
        model.lm_head.bias.copy_(lm_b)
    return {"model": model, "R": R, "cache": cache0, "tail": tail, "n_q": n_q, "gate": gate, "rows": rows,
            "a_ids": tail[0, n_q:]}


# ====================================================================== capture + Rec for one family
def _capture(item, want_grad=True):
    R, rst = item["R"], MED.Restorer(item["R"], BAND, item["rows"])
    with torch.no_grad():
        clean = MED.capture_acts(R, rst, item["cache"], item["tail"], None)
        ev = MED.capture_acts(R, rst, item["cache"], item["tail"], item["gate"])
    grad = MED.attributions(R, rst, item["cache"], item["tail"], item["gate"], item["n_q"], item["a_ids"]) \
        if want_grad else None
    return {"clean": clean, "ev": ev, "grad": grad, "item": item}


def _seed(kind, seed_salt):
    """Stable, process-independent base seed for an organism family (zlib.crc32, NOT builtin hash() which is
    salted per process by PYTHONHASHSEED and made the earlier pass non-reproducible). seed_salt sweeps seeds."""
    return int(zlib.crc32(kind.encode()) ^ ((seed_salt * 2654435761) & 0xFFFFFFFF))


def run_organism(kind, floor=ORGANISM_FLOOR, k=K, n_items=N_ITEMS, restore_to_evicted=False, swap_ab=False,
                 seed_salt=0):
    """Build a seeded family, fit arms on the fit half, read Rec on the held-out half, classify. Returns
    (labels, stats, rec_arrays). restore_to_evicted = the BROKEN instrument (Rec == 0); swap_ab swaps the
    head/neuron arms before classification. seed_salt selects an independent draw (reproducibility sweep)."""
    base = _seed(kind, seed_salt)
    rng = np.random.default_rng(base)
    struct = _structure(kind, rng)
    items = [build_item(kind, struct, item_seed=base * 100 + i) for i in range(n_items)]
    caps = [_capture(it) for it in items]
    nf = n_items // 2
    fit = [{"clean": c["clean"], "ev": c["ev"], "grad": c["grad"]} for c in caps[:nf]]
    spec = MED.fit_arms(fit, BAND, k, H, D, I, hubs=set())
    # wrong-context null: "activations from another item" = THIS organism's SAME model reading a DIFFERENT
    # (random) secret. Different items carry different secrets, so the donor's activations should not recover
    # this item (Rec ~ 0). We average several independent donors to damp the variance of a low-rank toy signal.
    dclean = [_capture(build_item(kind, struct, item_seed=base * 100 + 50000 + j, force_random_s=True),
                       want_grad=False)["clean"] for j in range(8)]
    distractor = {kk: torch.stack([dc[kk] for dc in dclean]).mean(0) for kk in dclean[0]}
    arms = ["a_heads", "b_neurons", "d_pls", "d_pca", "null_random_neurons", "null_random_rotated",
            "null_wrong_context", "ceiling_oracle_topk", "ceiling_all_neurons"]
    rec_arrays = {a: [] for a in arms}
    for ci, c in enumerate(caps[nf:]):
        it = c["item"]
        rst = MED.Restorer(it["R"], BAND, it["rows"])
        clean_for_restore = c["ev"] if restore_to_evicted else c["clean"]
        rec = MED.rec_item(it["R"], rst, it["cache"], it["tail"], it["n_q"], it["a_ids"], it["gate"], spec,
                           clean_for_restore, c["ev"], c["grad"], H, D, I, wrong_clean=distractor, seed=ci)
        for a in arms:
            rec_arrays[a].append(rec.get(a))
    if swap_ab:
        rec_arrays = dict(rec_arrays)
        rec_arrays["a_heads"], rec_arrays["b_neurons"] = rec_arrays["b_neurons"], rec_arrays["a_heads"]
    labels, stats = MED.organism_label(rec_arrays, floor)
    return labels, stats, rec_arrays


# ====================================================================== drive all organisms + controls
def run_all_organisms(floor=ORGANISM_FLOOR, seed_salt=0):
    out = {"floor": floor, "k": K, "seed_salt": seed_salt, "organisms": {}}
    all_ok, all_exact = True, True
    for kind, expected in EXPECTED.items():
        labels, stats, rec = run_organism(kind, floor, seed_salt=seed_salt)
        ok = expected in labels                             # expected label present (VOID rule)
        exact = (set(labels) == {expected})                # no extra labels (disclosed, not used for VOID)
        all_ok = all_ok and ok
        all_exact = all_exact and exact
        wrong = float(np.nanmean([x for x in rec["null_wrong_context"] if x is not None])) \
            if any(x is not None for x in rec["null_wrong_context"]) else None
        # four-way decide() verdict reported ALONGSIDE the per-contrast labels (may differ by design; docstring)
        dec = MED.decide(rec, ORGANISM_DELTA, floor)["verdict"]
        out["organisms"][kind] = {
            "expected": expected, "labels": labels, "ok": ok, "exact": exact, "decide_verdict": dec,
            "Rec": {a: _m(rec[a]) for a in ("a_heads", "b_neurons", "d_pls", "d_pca", "ceiling_all_neurons")},
            # wrong-context null is ONE-SIDED: it falsifies only if wrong restoration RECOVERS (Rec exceeds the
            # max). A negative Rec (wrong values HURT) is the strongest clean-null evidence, not a failure -- so
            # the test is `wrong <= max`, not `abs(wrong) <= max` (gate value: wrong_context_restoration_MAX).
            "nulls": {"random_neurons": _m(rec["null_random_neurons"]),
                      "random_rotated": _m(rec["null_random_rotated"]),
                      "wrong_context": wrong,
                      "wrong_context_le_max": (wrong is not None and wrong <= MED.WRONG_CONTEXT_MAX)},
            "b_minus_a (mean,lo,hi,n)": stats["b_minus_a"]}
    out["all_classified_correctly"] = all_ok
    out["all_exact_match"] = all_exact                      # DISCLOSED: stricter than the VOID rule
    if not all_exact:
        out["exact_match_note"] = ("some organisms carry an extra (non-contradictory) label beyond the expected "
                                   "one; the predicates are mutually exclusive on b-a so this is not a "
                                   "cross-axis error, but it is disclosed rather than silently accepted")
    # NOTE (open validation item): no organism currently SEPARATES PCA from PLS (planted_rank* recover a clean
    # low-rank subspace both PCA and PLS span). d_pca is reported per organism for inspection; a dedicated
    # PCA!=PLS organism (high-variance irrelevant direction vs low-variance damage direction) is deferred to
    # the Phase-1 instrument checklist. Real PLS1 (deflation, sign-aware) is now used, not SVD(y*Xw).

    # ---- broken-instrument control (restore toward EVICTED -> Rec == 0): the positive labels must DROP
    broken_misclassifies = False
    broken = {}
    for kind in ("O1_head_sparse", "O2_integrator"):
        labels, _, _ = run_organism(kind, floor, restore_to_evicted=True, seed_salt=seed_salt)
        dropped = EXPECTED[kind] not in labels
        broken[kind] = {"labels": labels, "expected_dropped": dropped}
        broken_misclassifies = broken_misclassifies or dropped
    # ---- swapped-arm control (a<->b): at least one organism's expected label must flip
    swap = {}
    swap_flips = False
    for kind in ("O1_head_sparse", "O2_integrator", "neuron_sparse"):
        labels, _, _ = run_organism(kind, floor, swap_ab=True, seed_salt=seed_salt)
        flipped = EXPECTED[kind] not in labels
        swap[kind] = {"labels": labels, "expected_flipped": flipped}
        swap_flips = swap_flips or flipped
    out["broken_instrument_control"] = broken
    out["swapped_arm_control"] = swap
    out["broken_instrument_control_misclassifies"] = broken_misclassifies and swap_flips
    out["wrong_context_all_le_max"] = all(v["nulls"]["wrong_context_le_max"] for v in out["organisms"].values())
    return out


def run_multiseed(floor=ORGANISM_FLOOR, n_seeds=5):
    """Run the whole organism validation across n_seeds independent draws (reproducibility: a single lucky
    seed is not evidence). Reports per-seed pass and the AND across seeds -- the gate trusts the instrument
    only if every organism classifies on every seed and the broken control fails on every seed."""
    seeds = []
    per_org = {k: [] for k in EXPECTED}
    all_ok_all, broken_all, wrong_all = True, True, True
    for s in range(n_seeds):
        r = run_all_organisms(floor, seed_salt=s)
        seeds.append({"seed_salt": s, "all_classified_correctly": r["all_classified_correctly"],
                      "all_exact_match": r["all_exact_match"],
                      "broken_control_fails": r["broken_instrument_control_misclassifies"],
                      "wrong_context_all_le_max": r["wrong_context_all_le_max"],
                      "per_organism_ok": {k: v["ok"] for k, v in r["organisms"].items()}})
        for k, v in r["organisms"].items():
            per_org[k].append(v["ok"])
        all_ok_all = all_ok_all and r["all_classified_correctly"]
        broken_all = broken_all and r["broken_instrument_control_misclassifies"]
        wrong_all = wrong_all and r["wrong_context_all_le_max"]
    return {"n_seeds": n_seeds, "floor": floor,
            "all_classified_correctly_every_seed": all_ok_all,
            "broken_control_fails_every_seed": broken_all,
            "wrong_context_all_le_max_every_seed": wrong_all,
            "per_organism_pass_rate": {k: f"{sum(v)}/{len(v)}" for k, v in per_org.items()},
            "last_seed_detail": run_all_organisms(floor, seed_salt=n_seeds - 1), "seeds": seeds}


def _m(arr):
    a = [x for x in arr if x is not None]
    return round(float(np.mean(a)), 4) if a else None


if __name__ == "__main__":
    import json
    res = run_multiseed(ORGANISM_FLOOR, n_seeds=5)
    print(json.dumps({k: res[k] for k in ("n_seeds", "all_classified_correctly_every_seed",
                                          "broken_control_fails_every_seed",
                                          "wrong_context_all_le_max_every_seed",
                                          "per_organism_pass_rate")}, indent=1))
