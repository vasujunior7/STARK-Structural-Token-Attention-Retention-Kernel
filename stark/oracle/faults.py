"""Planted faults for gate G1b (configs/gates.yaml: G1b_oracle_equals_harness.planted_faults F1-F6 and
anchor.common_mode_faults_must_fail F7-F8; S5 §2.1-§2.2). Each fault MUST make G1b fail.

The correct oracle is `stark.oracle.replay.Replay` and is not modified here. `FaultyReplay(model, fault=...)`
re-implements `Replay.tail` once (same ops, same order) with one switch per fault, so that each fault is a
minimal, isolated deviation:

  F1  question/template/answer-prefix rows read full-prefill K/V: the gate is applied only to tail rows
      >= n_q (answer rows); rows < n_q (Q) attend to the context unmasked, so their hidden states and K/V
      equal the clean (unmasked) run at every layer. Needs n_q.
  F2  single-row replays with earlier tail rows frozen: each tail row t is replayed alone under the gate,
      while the K/V of tail rows 0..t-1 are taken from the CLEAN (ungated) tail run at every layer.
  F3  tail starts at layer 1: the gate of layer 0 is ignored (layer-0 tail output = clean layer-0 output).
  F4  split_layer = 8: the gate of layers 0..7 is ignored (mask applied from layer `split_layer` on).
  F5  position ids re-indexed in this pipeline only: tail positions start at the compressed length
      n_kept instead of the original length S (context K/V keep their original RoPE positions).
      n_kept = round(mean over (layer, KV head) of the number of kept entries, gate > -inf); exact for a
      uniform physical press; override with `compressed_len=`. No-op when nothing is evicted.
  F6  mask applied to the wrong query heads: query head h reads the gate of KV head h % KV instead of
      h // G (G = H / KV). On Llama-3.1-8B (H=32, KV=8, G=4) this is exactly "h % 8 instead of h // 4".

Common-mode helpers (they affect B3 and B1-TF alike; only the anchor can catch them):
  F7  `split_segments(..., fault="F7")`: the answer prefix is put into the compressed segment C.
  F8  `scored_rows(..., shift=1)` / `scored_targets(...)`: the scored rows are shifted by one.

`FaultyReplay(model, fault=None)` reproduces `Replay.tail` bit for bit (asserted in test_faults.py);
`FaultyReplay.full` is the correct naive recomputation (faults are on the replay side only).
"""
from __future__ import annotations

import torch

from stark.oracle.replay import Cache, Replay

FAULTS = ("F1", "F2", "F3", "F4", "F5", "F6")


class FaultyReplay(Replay):
    def __init__(self, model, fault: str | None = None, n_q: int | None = None, split_layer: int = 8,
                 compressed_len: int | None = None):
        super().__init__(model)
        if fault is not None and fault not in FAULTS:
            raise ValueError(f"fault must be one of {FAULTS} or None, got {fault!r}")
        self.fault = fault
        self.n_q = n_q                       # F1: number of Q rows (question/template/answer prefix)
        self.split_layer = split_layer       # F4
        self.compressed_len = compressed_len  # F5 override of n_kept

    # ------------------------------------------------------------------ fault switches
    def _effective_gate(self, gate):
        """F3 / F4: drop the gate of the lowest layers (out-of-place; the caller's gate is not touched)."""
        if gate is None or self.fault not in ("F3", "F4"):
            return gate
        k = 1 if self.fault == "F3" else self.split_layer
        return torch.cat([torch.zeros_like(gate[:k]), gate[k:]], 0)

    def _start_pos(self, cache: Cache, gate) -> int:
        """F5: tail positions start at the compressed length instead of S."""
        if self.fault != "F5" or gate is None:
            return cache.length
        if self.compressed_len is not None:
            return int(self.compressed_len)
        kept = torch.isfinite(gate).sum().item() if gate.dtype.is_floating_point else gate.sum().item()
        return int(round(kept / (gate.shape[0] * gate.shape[1])))

    def _head_gate(self, gate_l):
        """[KV, S] -> [H, S]. Correct: head h reads KV head h // G. F6: head h reads KV head h % KV."""
        if self.fault == "F6":
            idx = torch.arange(self.H, device=gate_l.device) % self.KV
            return gate_l[idx]
        return gate_l.repeat_interleave(self.G, dim=0)

    def _additive(self, gate_l, causal, S, T, n_q):
        """Fold the gate into the additive mask passed to Replay._attn (gate_l=None there).
        Correct: every tail row reads the gated context. F1: only rows >= n_q do. Returns [H, T, S+T]."""
        # in the accumulation dtype: s + (0 + g) == (s + 0) + g bit for bit, as in Replay._attn
        g = self._head_gate(gate_l).to(self.acc)                          # [H, S]
        m = causal.to(self.acc).expand(self.H, T, S + T).clone()
        r0 = n_q if self.fault == "F1" else 0
        m[:, r0:, :S] = m[:, r0:, :S] + g[:, None, :]
        return m

    # ------------------------------------------------------------------ faulty tail replay
    def tail(self, cache: Cache, tail_ids: torch.Tensor, gate: torch.Tensor | None = None,
             return_probs: bool = False, n_q: int | None = None):
        n_q = self.n_q if n_q is None else n_q
        if self.fault == "F1" and n_q is None:
            raise ValueError("F1 needs n_q (number of question/template/answer-prefix rows)")
        if self.fault == "F2":
            if return_probs:
                raise NotImplementedError("F2 replays rows one at a time; return_probs is not supported")
            return self._tail_f2(cache, tail_ids, gate)
        gate = self._effective_gate(gate)
        S, T = cache.length, tail_ids.shape[1]
        dev = tail_ids.device
        p0 = self._start_pos(cache, gate)
        pos = torch.arange(p0, p0 + T, device=dev)[None]                  # correct: arange(S, S + T)
        h = self.m.embed_tokens(tail_ids)
        cos, sin = self.m.rotary_emb(h, position_ids=pos)
        causal = torch.zeros(T, S + T, device=dev)
        causal[:, S:] = torch.triu(torch.full((T, T), float("-inf"), device=dev), diagonal=1)
        probs = []
        for li, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            if gate is None or S == 0:
                mask = causal
            else:
                mask = self._additive(gate[li], causal, S, T, n_q)
            o, p = self._attn(layer, x, cos, sin, cache.keys[li], cache.values[li], None, mask, T)
            if return_probs:
                probs.append(p.detach())
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(self.m.norm(h)).to(self.acc)[0]
        return (logits, probs) if return_probs else logits

    # ------------------------------------------------------------------ F2
    @torch.no_grad()
    def clean_tail_kv(self, cache: Cache, tail_ids: torch.Tensor):
        """Per-layer post-RoPE K/V of the tail rows in the CLEAN (ungated) replay ([1, KV, T, D] each)."""
        S, T = cache.length, tail_ids.shape[1]
        dev = tail_ids.device
        pos = torch.arange(S, S + T, device=dev)[None]
        h = self.m.embed_tokens(tail_ids)
        cos, sin = self.m.rotary_emb(h, position_ids=pos)
        causal = torch.zeros(T, S + T, device=dev)
        causal[:, S:] = torch.triu(torch.full((T, T), float("-inf"), device=dev), diagonal=1)
        ks, vs = [], []
        for li, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            a = layer.self_attn
            k = a.k_proj(x).view(1, T, self.KV, self.D).transpose(1, 2)
            v = a.v_proj(x).view(1, T, self.KV, self.D).transpose(1, 2)
            _, k = self.rope(k, k, cos, sin)
            ks.append(k); vs.append(v)
            o, _ = Replay._attn(self, layer, x, cos, sin, cache.keys[li], cache.values[li], None, causal, T)
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return ks, vs

    def _tail_f2(self, cache: Cache, tail_ids: torch.Tensor, gate):
        """Row t is replayed alone with the CORRECT Replay.tail on a cache extended by the clean K/V of tail
        rows < t (never gated); its position S + t follows from the extended cache length."""
        if gate is None:
            return Replay.tail(self, cache, tail_ids, None)
        S, T = cache.length, tail_ids.shape[1]
        ck, cv = self.clean_tail_kv(cache, tail_ids)
        rows = []
        for t in range(T):
            ext = Cache([torch.cat([cache.keys[l], ck[l][:, :, :t]], 2) for l in range(self.L)],
                        [torch.cat([cache.values[l], cv[l][:, :, :t]], 2) for l in range(self.L)], S + t)
            g = torch.cat([gate, torch.zeros(*gate.shape[:2], t, device=gate.device, dtype=gate.dtype)], 2)
            rows.append(Replay.tail(self, ext, tail_ids[:, t:t + 1], g))
        return torch.cat(rows, 0)


# ---------------------------------------------------------------------- F7: segment split helper
def split_segments(ctx_ids: torch.Tensor, q_ids: torch.Tensor, prefix_ids: torch.Tensor, ans_ids: torch.Tensor,
                   fault: str | None = None):
    """Build the (compressed context, tail, n_q) split shared by B3 and B1-TF. All inputs are [1, n] token ids:
    ctx_ids = C (compressed segment; in the question-visible regime it already holds the question),
    q_ids = question / chat-template rows fed after compression (may be empty), prefix_ids = answer prefix,
    ans_ids = the teacher-forced answer A.

    Correct: C = ctx_ids; tail = q_ids + prefix_ids + ans_ids; n_q = len(q_ids) + len(prefix_ids).
    F7 (common-mode fault): the answer prefix is appended to the compressed segment:
        C' = ctx_ids + prefix_ids; tail' = q_ids + ans_ids; n_q' = len(q_ids).
      If q_ids is non-empty (question-hidden regime) the token order changes (prefix before the question).
      If q_ids is empty (question-visible regime) the order is preserved and the effect is that the prefix
      rows are no longer recomputed under the mask (and become evictable); the LAST prefix token is then kept
      in the tail so that the row predicting a_0 still exists (n_q' = 1).
    Returns (ctx, tail, n_q)."""
    if fault not in (None, "F7"):
        raise ValueError(f"fault must be None or 'F7', got {fault!r}")
    nq, npf = q_ids.shape[1], prefix_ids.shape[1]
    if fault is None:
        return ctx_ids, torch.cat([q_ids, prefix_ids, ans_ids], 1), nq + npf
    # never return the correct split under fault="F7" (a planted fault that silently does nothing is void)
    if npf == 0:
        raise ValueError("F7 needs a non-empty answer prefix")
    if nq > 0:
        return torch.cat([ctx_ids, prefix_ids], 1), torch.cat([q_ids, ans_ids], 1), nq
    if npf < 2:
        raise ValueError("F7 with empty q_ids needs an answer prefix of >= 2 tokens (the last one stays in the tail)")
    return (torch.cat([ctx_ids, prefix_ids[:, :-1]], 1),
            torch.cat([prefix_ids[:, -1:], ans_ids], 1), 1)


# ---------------------------------------------------------------------- F8: shifted scored rows
def scored_rows(logits: torch.Tensor, n_q: int, shift: int = 0) -> torch.Tensor:
    """Correct (shift=0) = Replay.scored: rows n_q-1 .. T-2, row n_q-1+i predicts answer token a_i.
    F8: shift=+1 takes rows n_q .. T-1 (row n_q-1+i+1 is paired with a_i: each row is scored against the
    token it has already seen as input; the last row is the one after the answer); shift=-1 takes rows
    n_q-2 .. T-3. Same number of rows; the targets stay `tail_ids[0, n_q:]` (see scored_targets)."""
    T = logits.shape[0]
    a, b = n_q - 1 + shift, T - 1 + shift
    if a < 0 or b > T:
        raise ValueError(f"shift {shift} leaves the tail (n_q={n_q}, T={T})")
    return logits[a:b]


def scored_targets(tail_ids: torch.Tensor, n_q: int) -> torch.Tensor:
    """Answer targets a_0..a_{m-1} (unchanged by F8: the fault is in which rows are paired with them)."""
    return tail_ids[0, n_q:]
