"""B3 oracle core: tail replay of a Llama model under per-(layer, KV-head, position) cache gates.

Conventions (S5 §2.1; RD §4.1):
  * context C = the cached prefix (positions 0..S-1), prefilled ONCE by the real HF forward (harness K/V);
  * tail = question/template rows + the teacher-forced answer, replayed under the gate at every layer;
  * a gate is an additive log-gate on attention logits over context keys, shape [L, KV, S]:
      0 = keep, -inf = evict (equivalent to eviction with renormalisation), log(beta) in between;
  * scored rows = the rows that predict the answer tokens (last question row .. a_{m-1});
  * damage D(M) = mean over scored rows of KL(p_full || p_M) (fp32); NLL is the answer NLL.
First-order map: g_e = dNLL/dlog_gate_e at gate 0; predicted damage of evicting e = -g_e (to first order
in beta: removing e is delta beta = -1, and dNLL/dbeta = dNLL/dlog_beta at beta = 1).
Attention scores, softmax and value mixing are computed in fp32; projections and MLPs in model dtype.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Cache:
    keys: list      # per layer [1, KV, S, D] (post-RoPE), model dtype
    values: list    # per layer [1, KV, S, D]
    length: int     # S


class Replay:
    def __init__(self, model):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        self.model = model
        self.m = model.model
        self.layers = list(self.m.layers)
        cfg = model.config
        self.H = cfg.num_attention_heads
        self.KV = cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or (cfg.hidden_size // self.H)
        self.G = self.H // self.KV
        self.L = len(self.layers)
        self.scaling = self.D ** -0.5
        self.rope = apply_rotary_pos_emb
        self.dtype = next(model.parameters()).dtype
        # accumulation dtype for attention: fp32 normally, fp64 when the model itself is fp64 (G1b tier 1)
        self.acc = torch.float64 if self.dtype == torch.float64 else torch.float32

    # ------------------------------------------------------------------ prefill (harness K/V)
    @torch.no_grad()
    def prefill(self, ctx_ids: torch.Tensor) -> Cache:
        out = self.model(ctx_ids, use_cache=True)
        pkv = out.past_key_values
        if hasattr(pkv, "layers"):
            ks = [l.keys for l in pkv.layers]
            vs = [l.values for l in pkv.layers]
        else:  # older cache API
            ks, vs = list(pkv.key_cache), list(pkv.value_cache)
        return Cache(ks, vs, ctx_ids.shape[1])

    @torch.no_grad()
    def prefill_manual(self, ctx_ids: torch.Tensor) -> Cache:
        """Diagnostic: build the context K/V with the SAME manual fp32-attention path that full() uses
        (instead of HF's fp16 SDPA prefill), to separate precision effects from logic errors."""
        S = ctx_ids.shape[1]
        dev = ctx_ids.device
        pos = torch.arange(S, device=dev)[None]
        h = self.m.embed_tokens(ctx_ids)
        cos, sin = self.m.rotary_emb(h, position_ids=pos)
        causal = torch.triu(torch.full((S, S), float("-inf"), device=dev), diagonal=1)
        ks, vs = [], []
        for layer in self.layers:
            x = layer.input_layernorm(h)
            a = layer.self_attn
            q = a.q_proj(x).view(1, S, self.H, self.D).transpose(1, 2)
            k = a.k_proj(x).view(1, S, self.KV, self.D).transpose(1, 2)
            v = a.v_proj(x).view(1, S, self.KV, self.D).transpose(1, 2)
            q, k = self.rope(q, k, cos, sin)
            ks.append(k); vs.append(v)
            Kh, Vh = k.repeat_interleave(self.G, 1), v.repeat_interleave(self.G, 1)
            out = torch.empty(1, self.H, S, self.D, device=dev, dtype=self.acc)
            for h0 in range(0, self.H, 4):
                s = (q[:, h0:h0 + 4].to(self.acc) @ Kh[:, h0:h0 + 4].to(self.acc).transpose(-1, -2)) * self.scaling + causal
                out[:, h0:h0 + 4] = torch.softmax(s, -1) @ Vh[:, h0:h0 + 4].to(self.acc)
                del s
            o = out.to(x.dtype).transpose(1, 2).reshape(1, S, self.H * self.D)
            h = h + a.o_proj(o)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return Cache(ks, vs, S)

    # ------------------------------------------------------------------ one attention block
    def _attn(self, layer, x, cos, sin, kc, vc, gate_l, causal_tail, q_len):
        a = layer.self_attn
        B, T, _ = x.shape
        q = a.q_proj(x).view(B, T, self.H, self.D).transpose(1, 2)
        k = a.k_proj(x).view(B, T, self.KV, self.D).transpose(1, 2)
        v = a.v_proj(x).view(B, T, self.KV, self.D).transpose(1, 2)
        q, k = self.rope(q, k, cos, sin)
        K = torch.cat([kc, k], dim=2) if kc is not None else k
        V = torch.cat([vc, v], dim=2) if vc is not None else v
        Kh = K.repeat_interleave(self.G, dim=1).to(self.acc)
        Vh = V.repeat_interleave(self.G, dim=1).to(self.acc)
        s = (q.to(self.acc) @ Kh.transpose(-1, -2)) * self.scaling          # [B, H, T, S+T]
        S = 0 if kc is None else kc.shape[2]
        s = s + causal_tail                                             # -inf above the diagonal (tail part)
        if gate_l is not None and S > 0:
            g = gate_l.repeat_interleave(self.G, dim=0)                 # [H, S]
            s[..., :S] = s[..., :S] + g[None, :, None, :]
        p = torch.softmax(s, dim=-1)
        o = (p @ Vh).to(x.dtype).transpose(1, 2).reshape(B, T, self.H * self.D)
        return a.o_proj(o), p

    # ------------------------------------------------------------------ tail replay
    def tail(self, cache: Cache, tail_ids: torch.Tensor, gate: torch.Tensor | None = None,
             return_probs: bool = False):
        """Replay the tail under `gate` ([L, KV, S] additive log-gate or None). Returns logits [T, V] fp32."""
        S, T = cache.length, tail_ids.shape[1]
        dev = tail_ids.device
        pos = torch.arange(S, S + T, device=dev)[None]
        h = self.m.embed_tokens(tail_ids)
        cos, sin = self.m.rotary_emb(h, position_ids=pos)
        causal = torch.zeros(T, S + T, device=dev)
        causal[:, S:] = torch.triu(torch.full((T, T), float("-inf"), device=dev), diagonal=1)
        probs = []
        for li, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            o, p = self._attn(layer, x, cos, sin, cache.keys[li], cache.values[li],
                              None if gate is None else gate[li], causal, T)
            if return_probs:
                probs.append(p.detach())
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(self.m.norm(h)).to(self.acc)[0]
        return (logits, probs) if return_probs else logits

    # ------------------------------------------------------------------ naive full recomputation (G1)
    def full(self, ctx_ids: torch.Tensor, tail_ids: torch.Tensor, gate: torch.Tensor | None = None):
        """Recompute EVERYTHING (context rows too) in one pass with the manual attention; the gate applies
        only to tail queries reading context keys. Must agree with tail() on the scored rows (G1)."""
        ids = torch.cat([ctx_ids, tail_ids], dim=1)
        S, T = ctx_ids.shape[1], tail_ids.shape[1]
        N = S + T
        dev = ids.device
        pos = torch.arange(N, device=dev)[None]
        h = self.m.embed_tokens(ids)
        cos, sin = self.m.rotary_emb(h, position_ids=pos)
        causal = torch.triu(torch.full((N, N), float("-inf"), device=dev), diagonal=1)
        for li, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            a = layer.self_attn
            q = a.q_proj(x).view(1, N, self.H, self.D).transpose(1, 2)
            k = a.k_proj(x).view(1, N, self.KV, self.D).transpose(1, 2)
            v = a.v_proj(x).view(1, N, self.KV, self.D).transpose(1, 2)
            q, k = self.rope(q, k, cos, sin)
            Kh, Vh = k.repeat_interleave(self.G, 1), v.repeat_interleave(self.G, 1)
            out = torch.empty(1, self.H, N, self.D, device=dev, dtype=self.acc)
            for h0 in range(0, self.H, 4):                               # chunk heads to bound memory
                s = (q[:, h0:h0 + 4].to(self.acc) @ Kh[:, h0:h0 + 4].to(self.acc).transpose(-1, -2)) * self.scaling + causal
                if gate is not None:
                    g = gate[li].repeat_interleave(self.G, 0)[h0:h0 + 4]  # [4, S]
                    s[:, :, S:, :S] = s[:, :, S:, :S] + g[None, :, None, :]
                out[:, h0:h0 + 4] = torch.softmax(s, -1) @ Vh[:, h0:h0 + 4].to(self.acc)
                del s
            o = out.to(x.dtype).transpose(1, 2).reshape(1, N, self.H * self.D)
            h = h + a.o_proj(o)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.model.lm_head(self.m.norm(h[:, S:])).to(self.acc)[0]

    # ------------------------------------------------------------------ damage, NLL, first-order map
    @staticmethod
    def scored(logits: torch.Tensor, n_q: int) -> torch.Tensor:
        """Rows predicting the answer: last question row .. second-to-last answer row."""
        return logits[n_q - 1:-1]

    @staticmethod
    def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
        lp, lq = F.log_softmax(p_logits, -1), F.log_softmax(q_logits, -1)
        return (lp.exp() * (lp - lq)).sum(-1).mean()

    @staticmethod
    def nll(logits_scored: torch.Tensor, answer_ids: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits_scored, answer_ids)

    def first_order(self, cache: Cache, tail_ids: torch.Tensor, n_q: int) -> torch.Tensor:
        """g = dNLL/dlog_gate at gate 0, shape [L, KV, S]. Predicted damage of evicting e = -g_e."""
        gate = torch.zeros(self.L, self.KV, cache.length, device=tail_ids.device, requires_grad=True)
        logits = self.tail(cache, tail_ids, gate)
        loss = self.nll(self.scored(logits, n_q), tail_ids[0, n_q:])
        (g,) = torch.autograd.grad(loss, gate)
        return g.detach()

    @torch.no_grad()
    def attn_value_baseline(self, cache: Cache, tail_ids: torch.Tensor, n_q: int) -> torch.Tensor:
        """attention x ||W_O v||: sum over the group's query heads and scored rows of
        p[h, row, e] * ||W_O^h v_e||. Shape [L, KV, S]."""
        _, probs = self.tail(cache, tail_ids, None, return_probs=True)
        S = cache.length
        out = torch.zeros(self.L, self.KV, S, device=tail_ids.device)
        for li, layer in enumerate(self.layers):
            W = layer.self_attn.o_proj.weight.float()                     # [hidden, H*D]
            p = probs[li][0, :, n_q - 1:-1, :S]                           # [H, rows, S]
            v = cache.values[li][0].float()                               # [KV, S, D]
            for h in range(self.H):
                vh = v[h // self.G]                                       # [S, D]
                wov = (vh @ W[:, h * self.D:(h + 1) * self.D].T).norm(dim=-1)  # [S]
                out[li, h // self.G] += p[h].sum(0) * wov
        return out
