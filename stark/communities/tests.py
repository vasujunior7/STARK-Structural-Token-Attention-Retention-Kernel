"""Necessity, sufficiency and layer necessity of a neuron set at ONE predicting position (Goodfire method, re-implemented).

Source (goodfire-ai/neuron-communities @ f0fc9db, MIT):
  * unit: SwiGLU product entering mlp.down_proj, act(gate(x)) * up(x)                          (tail.py:284-287)
  * intervention only at the target (predicting) row; context K/V frozen clean                 (tail.py:11-16, 232-249)
  * KL(clean || intervened) of the next-token distribution, fp32                               (necessity.py:54-55)
  * whole necessity: zero ALL members (all member layers)                                      (necessity.py:28-58)
  * sub-spans: every contiguous [a, b] of the SORTED MEMBER-LAYER list; non-member layers in between stay clean
      only : in L[a..b] keep members + the layer's hub, zero the rest  (sufficiency, <= tau_S)  (subspan.py:102-117)
      off  : in L[a..b] keep the hubs only                            (layer necessity, >= tau_L)
  * span-local necessity: zero only the members inside L[a..b]                                (span_local.py:125-137)
  * certified pair (paper's coverage world): whole nec >= tau_N (pre-filter, aggregate.py:73) AND some sub-span with
    span-local nec >= tau_N, only <= tau_S, off >= tau_L                                       (span_local.py:182-184)

Our engine (`PositionReplay`): one HF forward over tokens[:pos] fills the context K/V (post-RoPE, the model's own cache);
every intervention row then replays all layers for the single token at `pos` against that frozen cache (attention
scores / softmax / value mixing in fp32, projections and MLPs in model dtype). Rows are batched.

Ablation = replacement h <- m * h + (1 - m) * donor at the predicting row, computed live (composes with interventions in
lower layers). The donor rule is a REQUIRED argument: ZeroDonor reproduces the source; ActivationDonor carries the
predicting-row activations of a donor prompt (resample ablation). Which donor prompt (the rule) is unset for G2.
Raw KLs are returned for every row; thresholds are applied only in `certify`, where they are required arguments.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from stark.communities.release import Unit


# ---------------------------------------------------------------------------------------------------------------------
# donors
class ZeroDonor:
    name = "zero"

    def value(self, layer: int):
        return None                                      # None = zero


@dataclass
class ActivationDonor:
    """Resample ablation: replacement values = the donor prompt's activations at its predicting row (per layer)."""
    acts: dict                                           # layer -> (d_mlp,) tensor
    name: str = "resample"
    donor_id: str = ""

    def value(self, layer: int):
        return self.acts[layer]


# ---------------------------------------------------------------------------------------------------------------------
def _cache_kv(cache, i):
    if hasattr(cache, "layers"):                         # transformers >= 4.5x DynamicCache
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


class PositionReplay:
    """Frozen clean context for the prediction made at token index `pos` of `input_ids` (the logits that predict token
    pos+1). Context = tokens[:pos]; the replayed row is tokens[pos]."""

    @torch.no_grad()
    def __init__(self, model, input_ids: torch.Tensor, pos: int):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        self._rope = apply_rotary_pos_emb
        self.model, self.m = model, model.model
        cfg = model.config
        self.H, self.KV = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.G = self.H // self.KV
        self.layers = list(self.m.layers)
        self.n_layers = len(self.layers)
        self.d_mlp = cfg.intermediate_size
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.acc = torch.float64 if self.dtype == torch.float64 else torch.float32    # attention accumulation dtype
        ids = input_ids.reshape(1, -1).to(self.dev)
        assert 1 <= pos < ids.shape[1], "pos needs at least one context token"
        self.pos, self.token = int(pos), ids[:, pos]
        out = self.m(input_ids=ids[:, :pos], use_cache=True)
        self.K, self.V = [], []
        for i in range(self.n_layers):
            k, v = _cache_kv(out.past_key_values, i)
            self.K.append(k.to(self.acc)); self.V.append(v.to(self.acc))     # (1, KV, S, D)
        del out
        pid = torch.tensor([[self.pos]], device=self.dev)
        x0 = self.m.embed_tokens(self.token.view(1, 1))
        self.cos, self.sin = self.m.rotary_emb(x0, pid)
        acts = {}
        self.clean_logits = self._step(1, None, None, capture=acts)[0]
        self.clean_acts = {l: a[0] for l, a in acts.items()}        # layer -> (d_mlp,) model dtype
        self.clean_lp = torch.log_softmax(self.clean_logits, -1)
        self.clean_p = self.clean_lp.exp()

    # one batched single-row pass ---------------------------------------------------------------------------------
    def _step(self, B, masks, donors, capture=None):
        """masks: {layer: (B, d_mlp) bool keep-mask} or None; donors: {layer: (d_mlp,) tensor or None (zero)}."""
        x = self.m.embed_tokens(self.token.view(1, 1)).expand(B, 1, -1).contiguous()
        scale = self.D ** -0.5
        for l, layer in enumerate(self.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(B, 1, self.H, self.D).transpose(1, 2)
            k = a.k_proj(h).view(B, 1, self.KV, self.D).transpose(1, 2)
            v = a.v_proj(h).view(B, 1, self.KV, self.D).transpose(1, 2)
            q, k = self._rope(q, k, self.cos, self.sin)
            qg = q.to(self.acc).reshape(B, self.KV, self.G, self.D)
            # rows folded into the matmul M dimension (KV-batched bmm), so the shared context K/V is never expanded
            qf = qg.permute(1, 0, 2, 3).reshape(self.KV, B * self.G, self.D)
            s_ctx = torch.bmm(qf, self.K[l][0].transpose(-1, -2)).view(self.KV, B, self.G, -1).permute(1, 0, 2, 3) * scale
            s_self = (qg * k.to(self.acc).reshape(B, self.KV, 1, self.D)).sum(-1, keepdim=True) * scale
            w = torch.softmax(torch.cat([s_ctx, s_self], -1), -1)                       # (B, KV, G, S+1)
            wf = w[..., :-1].permute(1, 0, 2, 3).reshape(self.KV, B * self.G, -1)
            o_ctx = torch.bmm(wf, self.V[l][0]).view(self.KV, B, self.G, self.D).permute(1, 0, 2, 3)
            o = o_ctx + w[..., -1:] * v.to(self.acc).reshape(B, self.KV, 1, self.D)
            x = x + a.o_proj(o.reshape(B, 1, self.H * self.D).to(self.dtype))
            mlp = layer.mlp
            hm = layer.post_attention_layernorm(x)
            act = mlp.act_fn(mlp.gate_proj(hm)) * mlp.up_proj(hm)                      # (B, 1, d_mlp)
            if capture is not None:
                capture[l] = act[:, 0].detach().clone()
            if masks is not None and l in masks:
                keep = masks[l].to(self.dev).unsqueeze(1)
                dv = donors.get(l) if donors else None
                repl = torch.zeros_like(act) if dv is None else dv.to(act.dtype).view(1, 1, -1).expand_as(act)
                act = torch.where(keep, act, repl)
            x = x + mlp.down_proj(act)
        return self.model.lm_head(self.m.norm(x))[:, 0].to(self.acc)

    @torch.no_grad()
    def kl_rows(self, rows: list[dict], donor, hubs: dict, chunk: int = 128) -> np.ndarray:
        """rows: dicts with 'op' in {'ablate', 'keep_only'}, 'layers' (list), and 'neurons' {layer: [idx]} (members to
        ablate, or members to keep besides the hubs). Returns KL(clean || row) per row (fp32)."""
        out = np.empty(len(rows), np.float32)
        dev = self.dev
        for c0 in range(0, len(rows), chunk):
            batch = rows[c0:c0 + chunk]; B = len(batch)
            # per layer: rows emptied (keep_only), (row, idx) set True (kept members + hubs), (row, idx) set False
            ko: dict[int, list] = {}; on_r: dict[int, list] = {}; on_n: dict[int, list] = {}
            off_r: dict[int, list] = {}; off_n: dict[int, list] = {}
            for r, row in enumerate(batch):
                op = row["op"]
                if op not in ("ablate", "keep_only"):
                    raise ValueError(op)
                for l in row["layers"]:
                    idx = list(row["neurons"].get(l, []))
                    if op == "ablate":
                        off_r.setdefault(l, []).extend([r] * len(idx)); off_n.setdefault(l, []).extend(idx)
                    else:
                        if l in hubs:
                            idx = idx + [hubs[l]]
                        ko.setdefault(l, []).append(r)
                        on_r.setdefault(l, []).extend([r] * len(idx)); on_n.setdefault(l, []).extend(idx)
            masks: dict[int, torch.Tensor] = {}
            for l in set(ko) | set(off_r):
                m = torch.ones(B, self.d_mlp, dtype=torch.bool, device=dev)
                if l in ko:
                    m[torch.tensor(ko[l], device=dev)] = False
                    if on_r[l]:
                        m[torch.tensor(on_r[l], device=dev), torch.tensor(on_n[l], device=dev)] = True
                if off_r.get(l):
                    m[torch.tensor(off_r[l], device=dev), torch.tensor(off_n[l], device=dev)] = False
                masks[l] = m
            donors = {l: donor.value(l) for l in masks}
            lp = torch.log_softmax(self._step(B, masks, donors), -1)
            out[c0:c0 + B] = (self.clean_p * (self.clean_lp - lp)).sum(-1).cpu().numpy()
        return out


# ---------------------------------------------------------------------------------------------------------------------
def subspans(n_layers: int) -> list[tuple[int, int]]:
    return [(a, b) for a in range(n_layers) for b in range(a, n_layers)]


def whole_necessity_row(u: Unit) -> dict:
    return {"op": "ablate", "layers": u.layers, "neurons": u.by_layer()}


def subspan_rows(u: Unit, a: int, b: int) -> list[dict]:
    L = u.layers[a:b + 1]; byl = u.by_layer(); mem = {l: byl[l] for l in L}
    return [{"op": "ablate", "layers": L, "neurons": mem, "test": "nec_span"},
            {"op": "keep_only", "layers": L, "neurons": mem, "test": "only"},
            {"op": "keep_only", "layers": L, "neurons": {}, "test": "off"}]


def run_unit_tests(rp: PositionReplay, units: list[Unit], *, donor, hubs: dict, subspan_if_whole_nec_ge: float | None,
                   max_span_layers: int, chunk: int = 128) -> list[dict]:
    """The three tests (plus span-local necessity) for each unit at rp's position. Returns raw KL records:
      {unit, kind, cls, test: 'nec_whole' | 'nec_span' | 'only' | 'off', a, b, lo, hi, kl}
    Sub-span rows are computed only for units with whole necessity >= `subspan_if_whole_nec_ge` (None = all units; the
    source computes them only for necessary pairs, i.e. 0.7) and at most `max_span_layers` member layers (source: 24).
    Both are required so the run records them; neither is a G2 threshold."""
    hubs = {int(k): int(v) for k, v in hubs.items()}
    recs = []
    whole = rp.kl_rows([whole_necessity_row(u) for u in units], donor, hubs, chunk)
    rows, meta = [], []
    for u, kl in zip(units, whole):
        recs.append({"unit": u.id, "kind": u.kind, "cls": u.cls, "test": "nec_whole", "a": -1, "b": -1,
                     "lo": u.layers[0], "hi": u.layers[-1], "kl": float(kl)})
        if len(u.layers) > max_span_layers:
            continue
        if subspan_if_whole_nec_ge is not None and not kl >= subspan_if_whole_nec_ge:
            continue
        for a, b in subspans(len(u.layers)):
            for row in subspan_rows(u, a, b):
                rows.append(row); meta.append((u, a, b, row["test"]))
    kls = rp.kl_rows(rows, donor, hubs, chunk) if rows else []
    for (u, a, b, t), kl in zip(meta, kls):
        recs.append({"unit": u.id, "kind": u.kind, "cls": u.cls, "test": t, "a": a, "b": b,
                     "lo": u.layers[a], "hi": u.layers[b], "kl": float(kl)})
    return recs


def certify(recs: list[dict], *, tau_nec: float, tau_suff: float, tau_layer: float, necessity: str) -> dict:
    """Apply thresholds to raw records of ONE position. necessity:
      'source_span_local' : whole nec >= tau_nec AND some sub-span with span-local nec >= tau_nec, only <= tau_suff,
                            off >= tau_layer   (the paper's coverage numbers; span_local.py)
      'source_whole'      : whole nec >= tau_nec AND some sub-span with only <= tau_suff, off >= tau_layer (aggregate.py)
    Returns {unit_id: {'certified': bool, 'span': (lo, hi) widest certified or None, 'nec_whole': kl}}.
    A unit whose sub-spans were not computed counts as not certified (recorded as 'subspans_computed': False)."""
    for name, v in (("tau_nec", tau_nec), ("tau_suff", tau_suff), ("tau_layer", tau_layer)):
        if v is None:
            raise ValueError(f"{name} is required")
    if necessity not in ("source_span_local", "source_whole"):
        raise ValueError(necessity)
    by: dict[str, dict] = {}
    for r in recs:
        d = by.setdefault(r["unit"], {"spans": {}, "nec_whole": None})
        if r["test"] == "nec_whole":
            d["nec_whole"] = r["kl"]
        else:
            d["spans"].setdefault((r["a"], r["b"], r["lo"], r["hi"]), {})[r["test"]] = r["kl"]
    out = {}
    for uid, d in by.items():
        ok_whole = d["nec_whole"] is not None and d["nec_whole"] >= tau_nec
        best = None
        for (a, b, lo, hi), t in d["spans"].items():
            ok = t.get("only", np.inf) <= tau_suff and t.get("off", -np.inf) >= tau_layer
            if necessity == "source_span_local":
                ok = ok and t.get("nec_span", -np.inf) >= tau_nec
            if ok and (best is None or (b - a) > (best[1] - best[0])):
                best = (a, b, lo, hi)
        out[uid] = {"certified": bool(ok_whole and best is not None), "span": (best[2], best[3]) if best else None,
                    "nec_whole": d["nec_whole"], "subspans_computed": bool(d["spans"])}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# reference path for validation: full HF forward with a down_proj pre-hook at the predicting row only
@torch.no_grad()
def naive_kl(model, input_ids: torch.Tensor, pos: int, row: dict, hubs: dict, donor) -> tuple[float, torch.Tensor]:
    """Same intervention as PositionReplay.kl_rows([row]) but via a full forward over tokens[:pos+1] with forward
    pre-hooks on mlp.down_proj editing only row `pos`. Returns (KL(clean || intervened), clean logits)."""
    dev = next(model.parameters()).device
    ids = input_ids.reshape(1, -1)[:, :pos + 1].to(dev)
    acc = torch.float64 if next(model.parameters()).dtype == torch.float64 else torch.float32
    clean = model(input_ids=ids).logits[0, -1].to(acc)
    handles = []
    for l in row["layers"]:
        d_mlp = model.config.intermediate_size
        keep = torch.ones(d_mlp, dtype=torch.bool, device=dev)
        idx = row["neurons"].get(l, [])
        if row["op"] == "ablate":
            keep[idx] = False
        else:
            keep[:] = False; keep[idx] = True
            if l in hubs:
                keep[hubs[l]] = True
        dv = donor.value(l)

        def hook(_m, args, keep=keep, dv=dv):
            h = args[0].clone()
            rep = torch.zeros_like(h[0, pos]) if dv is None else dv.to(h.dtype)
            h[0, pos] = torch.where(keep, h[0, pos], rep)
            return (h,)
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        inter = model(input_ids=ids).logits[0, -1].to(acc)
    finally:
        for h in handles:
            h.remove()
    lp0, lp1 = torch.log_softmax(clean, -1), torch.log_softmax(inter, -1)
    return float((lp0.exp() * (lp0 - lp1)).sum()), clean
