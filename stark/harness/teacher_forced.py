"""B1-TF: the harness's teacher-forced pass through KVPress's own compressed cache (S5 §2.1-§2.2, gate G1b).

B1-TF is the harness side of G1b (oracle == harness). It runs a KVPress press on the context exactly as
KVPress's pipeline does, returns the cache KVPress produced plus the keep mask over the ORIGINAL
full-prefill positions, and teacher-forces the tail (Q = question + chat-template suffix + answer prefix,
then A = the teacher-forced answer) through that cache with the pipeline's own position ids.

Findings in the KVPress source (editable install, commit 6cf5e324, /workspace/cshsi/kvpress) and the
installed transformers 5.2.0, with the lines read:

(1) Context/question split and chat template (question-hidden regime).
    kvpress/pipeline.py:139-171 (`preprocess`): with a chat template, the context is wrapped as one user
    turn `apply_chat_template([{"role": "user", "content": context + separator}],
    add_generation_prompt=True)` and split at the separator (:145-152). The context ids are the part
    BEFORE the separator (for Llama-3.1 this includes BOS, the default system header "Cutting Knowledge
    Date ... Today Date ..." and the user header). The question is tokenised separately as
    `question + question_suffix + answer_prefix` (:156), where question_suffix =
    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n" (:155). Both use
    add_special_tokens=False (:159-162); the context is truncated to max_context_length (:165-169).
    Question-visible regime: evaluation/evaluate.py:360-363 sets context = context + question and
    question = "" (the tail is then only question_suffix + answer_prefix).
    `encode_like_pipeline` below calls KVPress's own `preprocess`, so the token sequence is the
    pipeline's by construction.

(2) Position ids of the question/answer after compression.
    kvpress/pipeline.py:208 `context_length = context_ids.shape[1]` (the ORIGINAL, uncompressed length),
    and generate_answer uses `position_ids = arange(context_length, context_length + len(question))`
    (:293-295) for the one-shot question forward and `position_ids[:, -1:] + 1 + i` for each decoded
    token (:305, :318). So positions continue from the original context length S, not from the
    compressed length. `cache_position` is NOT passed, so transformers derives it from the compressed
    cache length (modeling_llama.py:400-403, `past_seen_tokens = past_key_values.get_seq_length()`);
    it only shapes the causal mask, whose key length is the compressed length + T. Exceptions (out of
    scope here, `press_keepset` refuses them): RestoreKVPress (pipeline.py:226-227) and
    KeyRerotationPress / FinchPress(rerotate_keys) (:237-238) use the compressed length; DecodingPress /
    PrefillDecodingPress / DMSPress compress during decoding (:229-233).
    Prefill call: `self.model.model(input_ids=context_ids, past_key_values=cache)` inside
    `with press(self.model)` (pipeline.py:215-221), with a fresh DynamicCache (:211-212), no lm head.

(3) Recovering the keep set.
    Pruning presses: BasePress.forward_hook (kvpress/presses/base_press.py:139-162) runs after each
    attention layer's forward during prefill (`is_prefilling`, :37-40, :145), calls `compress` on the
    layer's full K/V and REPLACES cache_layer.keys/values with the result (:159-160). ScorerPress keeps
    `compute_n_kept(S, r) = max(1, int(S * (1 - r)))` entries per (layer, KV head) (utils.py:137;
    scorer_press.py:95) and gathers them in top-k SCORE order, not position order (scorer_press.py:96-101),
    so the compressed cache is a permutation of a subset. We register our own forward hook on every
    self_attn BEFORE entering the press context (PyTorch runs hooks in registration order, so ours runs
    before the press's), snapshot the full pre-compression K/V of the prefill, and after the prefill
    recover, per (layer, KV head), the original position of every compressed row by exact row matching
    (nearest row in fp32, then a bitwise equality check of both K and V; duplicates or unmatched rows
    raise). This needs no press-specific code and works for wrappers.
    Masking presses: AdaKVPress (adakv_press.py:54-81), LUKVPress (lukv_press.py:122-196),
    DuoAttentionPress (duo_attention_press.py:101-115) and KVzipPress (kvzip_press.py:364-400) keep the
    full K/V and store `module.masked_key_indices = (batch_idx, kv_head_idx, seq_idx)` ON THE ATTENTION
    MODULE (adakv:80, lukv:194, duo:115, kvzip:400). KVzip sets them only after the `with` body exits
    (kvzip_press.py:132-143, compress_post). The attention patch (attention_patch.py:145-164, applied to
    every attention backend at `import kvpress`, kvpress/__init__.py:56) then, on every non-prefill
    forward, overwrites the cached keys at those indices with a per-KV-group "fake key" whose logit is
    driven very negative (search_hyperplane, attention_patch.py:35-75), i.e. masking by underflow, not by
    an exact -inf. It WRITES the fake keys in place into the key tensor returned by the cache update
    (attention_patch.py:163-164), which in transformers 5.2 is the cache's own newly concatenated tensor
    (cache_utils.py DynamicLayer.update: `self.keys = torch.cat(...)`; return self.keys).
    Any forward whose query length equals its key length (a prefill) RESETS
    module.masked_key_indices to None (attention_patch.py:147-149).
    Consequences implemented here: `press_keepset` snapshots every layer's masked_key_indices right
    after the press context exits, stores them ON THE RETURNED CACHE (attribute
    `stark_masked_key_indices`) and clears the modules; the b1_tf functions install them from the cache
    for the duration of the pass and clear them afterwards (so a stale mask from another item or press can
    never leak in, and a prefill run in between cannot erase them). Masked indices are expressed in the
    cache's row coordinates and mapped back through the row matching (identity for masking presses).

Cache immutability: each b1_tf call runs on a shallow copy of the cache (new DynamicCache / layer
objects pointing at the same K/V tensors). DynamicLayer.update rebinds `keys` on the copy to a new
concatenated tensor, and the fake-key writes go into that new tensor, so the original tensors are never
touched. The tests check this with a checksum.

Harness numerics (stark/harness/kvpress_eval.py): fp16 weights, attn_implementation="sdpa",
transformers' use_gqa_in_sdpa patched to return False, and an EFFICIENT_ATTENTION-only SDPA context.
`ensure_harness_env()` applies the patch (idempotent) and imports kvpress (attention patch); every
forward here runs inside `harness_sdpa()`. The model must be loaded by hub id
("meta-llama/Llama-3.1-8B-Instruct"): LU-KV looks its budget curve up by config.name_or_path
(lukv_press.py:96-111) and KVzip loads its tokenizer from it (kvzip_press.py:99).
"""
from __future__ import annotations

import contextlib
import copy
from types import SimpleNamespace

import torch

_ENV_READY = False


# ---------------------------------------------------------------------------------------------- environment
def ensure_harness_env() -> None:
    """Import kvpress (installs its attention patch) and patch use_gqa_in_sdpa -> False, as kvpress_eval does."""
    global _ENV_READY
    if _ENV_READY:
        return
    import kvpress  # noqa: F401  (kvpress/__init__.py:56 patch_attention_functions())
    import transformers.integrations.sdpa_attention as sa
    sa.use_gqa_in_sdpa = lambda *a, **k: False
    _ENV_READY = True


def harness_sdpa():
    """EFFICIENT_ATTENTION-only SDPA context (a silent math fallback raises), as in kvpress_eval.py:61."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])


def _text_model(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def _attn_modules(model):
    return [layer.self_attn for layer in _text_model(model).layers]


# ---------------------------------------------------------------------------------------------- tokenisation
def encode_like_pipeline(tokenizer, context: str, question: str, answer_prefix: str = "",
                         max_context_length: int | None = None, regime: str = "question_hidden"):
    """(ctx_ids [1, S], q_ids [1, n_q]) exactly as KVPressTextGenerationPipeline.preprocess builds them
    (pipeline.py:139-171). regime='question_visible' first moves the question into the context
    (evaluate.py:360-363)."""
    from kvpress.pipeline import KVPressTextGenerationPipeline
    if regime == "question_visible":
        context, question = context + question, ""
    elif regime != "question_hidden":
        raise ValueError(regime)
    if max_context_length is None:  # pipeline.py:94-95
        max_context_length = min(tokenizer.model_max_length, int(1e10))
    out = KVPressTextGenerationPipeline.preprocess(SimpleNamespace(tokenizer=tokenizer), context, [question],
                                                   answer_prefix or "", max_context_length)
    return out["context_ids"], out["questions_ids"][0]


# ---------------------------------------------------------------------------------------------- keep set
def _refuse_unsupported(press) -> None:
    from kvpress.presses.decoding_press import DecodingPress
    from kvpress.presses.dms_press import DMSPress
    from kvpress.presses.finch_press import FinchPress
    from kvpress.presses.key_rerotation_press import KeyRerotationPress
    from kvpress.presses.prefill_decoding_press import PrefillDecodingPress
    from kvpress.presses.restorekv_press import RestoreKVPress
    bad = (DecodingPress, PrefillDecodingPress, DMSPress, RestoreKVPress, KeyRerotationPress, FinchPress)
    if isinstance(press, bad):
        raise NotImplementedError(
            f"{type(press).__name__}: not a prefill-only subset press at original positions "
            "(pipeline.py:226-238); B3 may not label it (S5 §2.1)")


def _match_rows(k0, v0, k1, v1):
    """Original row index of every row of (k1, v1) within (k0, v0); exact (bitwise) match required.
    k0, v0: [S, D]; k1, v1: [S1, D]. Returns LongTensor [S1]."""
    a, b = k1.float(), k0.float()
    d = (b * b).sum(-1)[None, :] - 2.0 * (a @ b.T)                       # ||b||^2 - 2 a.b  (argmin = nearest)
    idx = d.argmin(-1)
    ok = (k0[idx] == k1).all(-1) & (v0[idx] == v1).all(-1)
    if not bool(ok.all()):                                               # near-ties in fp32: exact search
        for r in (~ok).nonzero().flatten().tolist():
            hit = ((k0 == k1[r]).all(-1) & (v0 == v1[r]).all(-1)).nonzero().flatten()
            if hit.numel() == 0:
                raise RuntimeError("compressed cache row matches no full-prefill row: the press does not keep "
                                   "a subset of full-prefill entries (B3 may not label it, S5 §2.1)")
            idx[r] = hit[0]
    if idx.unique().numel() != idx.numel():
        raise RuntimeError("two compressed rows map to the same full-prefill position")
    return idx


@torch.no_grad()
def press_keepset(model, tokenizer, press, ctx_ids):
    """Run `press` on the context exactly as KVPress's pipeline does (question-hidden regime: context
    compressed BEFORE the question). Return the compressed cache object KVPress produced and the keep mask
    [L, KV, S] (bool, True = kept) over the ORIGINAL full-prefill positions 0..S-1.

    Handles pruning presses (cache rows physically removed; recovered by exact row matching against the
    pre-compression snapshot) and masking presses (module.masked_key_indices; carried on the returned
    cache as `stark_masked_key_indices`). `tokenizer` is unused (kept for the interface; KVPress's own
    presses get what they need from the model)."""
    from transformers import DynamicCache
    from kvpress.presses.base_press import is_prefilling
    ensure_harness_env()
    if press is not None:
        _refuse_unsupported(press)
    mods = _attn_modules(model)
    L = len(mods)
    S = ctx_ids.shape[1]
    ctx_ids = ctx_ids.to(model.device)

    pre = [None] * L

    def snap(module, args, kwargs, output):                              # runs BEFORE the press's hook
        hs = kwargs["hidden_states"]
        if pre[module.layer_idx] is None and is_prefilling(kwargs["cache_position"], hs.shape[1]):
            layer = kwargs["past_key_values"].layers[module.layer_idx]
            pre[module.layer_idx] = (layer.keys.clone(), layer.values.clone())

    for m in mods:                                                       # no stale state from earlier calls
        m.masked_key_indices = None
    handles = [m.register_forward_hook(snap, with_kwargs=True) for m in mods]
    cache = DynamicCache()                                               # pipeline.py:211-212
    try:
        with harness_sdpa():
            ctx = press(model) if press is not None else contextlib.nullcontext()   # pipeline.py:215-216
            with ctx:
                try:
                    model.model(input_ids=ctx_ids, past_key_values=cache)            # pipeline.py:218-221
                finally:
                    for h in handles:                                    # before KVzip's post-pass forwards
                        h.remove()
    finally:
        for h in handles:
            h.remove()
    masked = [getattr(m, "masked_key_indices", None) for m in mods]      # KVzip sets these after the body
    for m in mods:
        m.masked_key_indices = None

    KV = pre[0][0].shape[1]
    keep = torch.zeros(L, KV, S, dtype=torch.bool, device=ctx_ids.device)
    for li in range(L):
        if pre[li] is None:
            raise RuntimeError(f"layer {li}: no prefill snapshot")
        k0, v0 = pre[li]
        k1, v1 = cache.layers[li].keys, cache.layers[li].values
        if k0.shape[2] != S:
            raise RuntimeError(f"layer {li}: prefill length {k0.shape[2]} != S={S}")
        if k1.shape[2] > S:
            raise RuntimeError(f"layer {li}: cache grew to {k1.shape[2]} > S={S}")
        if k1.shape == k0.shape and torch.equal(k1, k0) and torch.equal(v1, v0):
            rowpos = torch.arange(S, device=k0.device).expand(KV, S)      # untouched: identity
        else:
            rowpos = torch.stack([_match_rows(k0[0, h], v0[0, h], k1[0, h], v1[0, h]) for h in range(KV)])
        keep[li].scatter_(1, rowpos, True)
        mk = masked[li]
        if mk is not None and mk[-1].numel() > 0:
            b, h, s = (t.to(k0.device) for t in mk)
            if bool((b != 0).any()):
                raise RuntimeError("batch size 1 only")
            if bool((s >= k1.shape[2]).any()):
                raise RuntimeError(f"layer {li}: masked index beyond the cache length")
            keep[li, h, rowpos[h, s]] = False
    del pre
    cache.stark_masked_key_indices = masked
    cache.stark_n_ctx = S
    return cache, keep


def gate_from_keep(keep: torch.BoolTensor) -> torch.Tensor:
    """[L, KV, S] float32 additive gate for Replay.tail: 0 where kept, -inf where evicted."""
    g = torch.zeros(keep.shape, dtype=torch.float32, device=keep.device)
    return g.masked_fill_(~keep.bool(), float("-inf"))


# ---------------------------------------------------------------------------------------------- B1-TF
def _shallow_copy(cache):
    """New cache / layer objects pointing at the same K/V tensors (update() rebinds, never writes in place)."""
    c = copy.copy(cache)
    c.layers = [copy.copy(layer) for layer in cache.layers]
    return c


@contextlib.contextmanager
def _installed_masks(model, cache):
    mods = _attn_modules(model)
    masked = getattr(cache, "stark_masked_key_indices", None) or [None] * len(mods)
    try:
        for m, mk in zip(mods, masked):
            m.masked_key_indices = mk
        yield
    finally:
        for m in mods:
            m.masked_key_indices = None


def _positions(n_ctx, T, device):
    return torch.arange(n_ctx, n_ctx + T, device=device).unsqueeze(0)     # pipeline.py:293-295


@torch.no_grad()
def b1_tf_logits(model, cache, tail_ids, n_ctx) -> torch.Tensor:
    """Teacher-forced pass of tail_ids through the compressed `cache` with the harness's own position ids
    (positions continue from n_ctx, the ORIGINAL context length, as KVPress does). One forward over the
    whole tail, called as generate_answer calls it (pipeline.py:298-303) but keeping all logits.
    Returns logits [T, V] float32. `cache` is not modified."""
    ensure_harness_env()
    tail_ids = tail_ids.to(model.device)
    c = _shallow_copy(cache)
    with _installed_masks(model, cache), harness_sdpa():
        out = model(input_ids=tail_ids, past_key_values=c, position_ids=_positions(n_ctx, tail_ids.shape[1],
                                                                                    model.device))
    return out.logits[0].float()


@torch.no_grad()
def b1_tf_logits_tokenwise(model, cache, tail_ids, n_ctx) -> torch.Tensor:
    """Same computation token by token (one forward per tail token, as the decode loop at
    pipeline.py:312-321 does). Used to calibrate G1b's tau. Returns logits [T, V] float32."""
    ensure_harness_env()
    tail_ids = tail_ids.to(model.device)
    T = tail_ids.shape[1]
    pos = _positions(n_ctx, T, model.device)
    c = _shallow_copy(cache)
    rows = []
    with _installed_masks(model, cache), harness_sdpa():
        for i in range(T):
            out = model(input_ids=tail_ids[:, i:i + 1], past_key_values=c, position_ids=pos[:, i:i + 1])
            rows.append(out.logits[0, -1].float())
    return torch.stack(rows)


def cache_checksum(cache) -> tuple:
    """(per-layer lengths, float64 sum of all keys and values): used to check a cache was not mutated."""
    lens = tuple(int(layer.keys.shape[2]) for layer in cache.layers)
    s = sum(float(layer.keys.double().sum()) + float(layer.values.double().sum()) for layer in cache.layers)
    return lens, s
