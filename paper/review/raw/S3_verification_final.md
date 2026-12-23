No GPU access: everything below was checked from source code, documentation and released data only. No number in this file is a GPU measurement.

# S3 feasibility audit: final verification (closes `S3_verification_partial.json`)

Date: 2026-11-21. Branch `research/interp-kv-eviction`. In-project AI verification, not peer review. Time-boxed to about 40 minutes.

Inputs:
- `research/review/raw/S3_feasibility.md` (the audit) and `S3_verification_partial.json`: 68 claims, with "source" and "skeptic" verdicts from earlier checkers.
- `research/EXPERIMENTAL_PLAN.md` ("plan"), `research/ARCHITECTURE.md` ("arch"), `configs/gates.yaml`.
- `research/review/S2_REFEREE_REPORT.md` and `raw/S2_verification_full.json`.

## Labels

| Label | Meaning |
|---|---|
| [code file:line] | I opened that line this session. |
| [code, prior checker] | Taken from a verdict in the partial JSON. I did not re-open it. |
| [data] | I computed it from released files this session. |
| [data, prior checker] | A released-data count from an earlier verdict. I did not re-run it. |
| [est] | My arithmetic; the inputs are shown. |
| [unverified] | A hardware or other input taken from memory. |
| [agent] | Read by a KVPress sub-checker I delegated this session. I re-opened its key lines; they are listed in §1. |

Scripts I wrote are in Git-Bash `/tmp/s3final_scripts/` (`arith.py`, `id_ranges.py`), run with `python -I`.

## Local source copies

| Name used below | Location | Version |
|---|---|---|
| kvp/ | `/tmp/kvp/kvpress-main` | v0.5.5 (`pyproject.toml:3`). An earlier checker found it byte-identical to upstream 6cf5e324be. |
| nc/ | `/tmp/s3audit_gf/neuron_communities` | Goodfire code, unpinned HEAD copy |
| hf/ | `venv/Lib/site-packages/transformers` | 5.9.0 (`__init__.py:21`) |
| pt@v2.13.0, pt@v2.14.0 | `/tmp/s3final_src/` | `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp`, fetched today from GitHub raw |

## Sources that failed or were not fetched

- `pytorch/.ci/manywheel/build_cuda.sh` at v2.14.0: HTTP 404. So "torch 2.14.x cu126 wheels contain sm_70" is not verified by me. It is a prior checker's reading of the CI build table, and no binary has been inspected.
- `meta-llama/Llama-3.1-8B` config: HTTP 401 for a prior checker. Shapes come from the brief and from mirrors.
- My `id_ranges.py` found 0 prompt ids in `index.json`. This is a parse miss (a different field format), not a finding, so the corpus split in D11 uses the 39 local community files only.
- Not fetched: the V100 datasheet; upstream KVPress (the agent used the local copy); the Goodfire release-export code (not in the repo).

---

## 0. Run-deciding verdicts at a glance

| Claim | Final verdict | One line |
|---|---|---|
| K3, K8, K9 (SDPA + GQA on sm_70) | Holds, wider than stated | torch 2.5–2.13: the mem-efficient kernel rejects 32 vs 8 heads. HF's maskless path then falls silently to the fp32 math kernel, and unchunked prefill fails with out-of-memory (OOM) above about 6–7.5k tokens. Fix: fp16 load, plus `use_gqa_in_sdpa` patched to return False, plus an EFFICIENT-only assertion and a memory-slope check. |
| K4 | Order wrong, consequence right | On sm_70 the effective order is efficient → math. The math kernel is on by default, so any input mem-efficient rejects runs on math with no warning. |
| M3, M5, M7 (attribution memory) | Fits after edits | 4k main path ≈ 17.2 GB with fp16 + patch, ≈ 22–24 GB on the math path. The crosscheck must be capped or removed, and the shipped bf16 loader must become fp16. |
| C5, C6 (census) | CPU only, bigger | ≈ 70–100 GB RAM with 10 workers. ≈ 45–540 core-h per run (est). Needs Linux with the fork start method. |
| D3, D4, D9, D10 (released prompts) | G2a can run, after a rule change | 95% of prompts are ≈ 44-token cuts. G2a must be paired fp16 vs fp32 on identical inputs, and G2b paired Instruct vs base-fp16, both by a flagged gates commit, plus a 5% exact-context control. It can then be decided in week 1, and a pass covers contexts of 121 tokens or fewer only. |
| T1, T2, T3 (oracle) | Throughput holds in fp16; the noise floor is the real risk | Under G1b each variant recomputes all m question/template/answer rows. That cuts the batching gain (≈ 63–94/s at m = 64) but keeps 1M knockouts at ≈ 3–9 V100-h in fp16, or ≈ 15–33 h with an fp32 tail. |
| P4 | Partly | The model's SDPA forward is safe in fp16. The fp16 q·k inside scorers, eager attention and Goodfire's step path is not. |
| E1 | Constants exact; headroom premise unmeasured | 16,060,522,496 B of weights and 131,072 B/token of KV are exact. "≈ 33 GB usable" holds only on a dedicated, idle card. |

---

## 1. The 17 claims with fewer than two verdicts

### D11 — partly. Reconstruction is all-or-nothing per corpus.

**Evidence**
- [code nc-root/scripts/run_pipeline.sh] Seeds and sizes:
  - `SEED=${SEED:-2}` (:41) and `HELDOUT_SEED=${HELDOUT_SEED:-3}` (:42).
  - Prompts per corpus: 5,000,000, 2,500,000 and 2,500,000 (:38-40).
- [code run_pipeline.sh] The tokens stage passes `--hf-dataset ... --hf-config ... --n-docs --seed --model` and no revision (:59, :61, :63).
- [code run_pipeline.sh] Sampling is `nc sample ... --n ... --seed "$seed"` (:72). Combine concatenates fineweb, then wiki, then finemath (:89-90).
- [code nc/data/tokens.py] Streaming and shuffle:
  - `load_dataset(a.hf_dataset, a.hf_config, split=a.split, streaming=True)` (:55), with no revision argument.
  - `ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)` (:56), buffer default 20,000 (:43).
  - `--min-chars` default 200 (:40) and `if len(text) < a.min_chars: continue` (:79).
- [code nc/data/manifest.py] The sample stage:
  - `valid = (counts - 1).clip(min=0)` (:36) and `total = int(valid.sum())` (:37);
  - `flat = np.sort(rng.choice(total, size=a.n, replace=False))` (:40);
  - `np.searchsorted(doc_start, flat, ...)` (:43) and `rng.permutation(a.n)` (:46).
  - So the draw depends on the exact total number of positions in the corpus. If one document's token count or order differs, `total` changes and the corpus's whole manifest is re-randomised.
- [data] The 1,906 ids in the 39 local files fall into [0, 5M), [5M, 7.5M) and [7.5M, 10M) as 675 / 792 / 439, with none ≥ 10M. This is consistent with ids indexing the combined held-out manifest in fineweb → wiki → finemath order. It is an inference, not proof.

**Corrected claim.** Exact source contexts are reconstructible on CPU only if the tokens stage reproduces every document's token count and order for a corpus. If it does not, that corpus's (row, position) map is fully re-randomised, so there are no partial matches.
- Neither the dataset revision nor the datasets or tokenizer versions are pinned.
- If ids index the pre-dedup combined manifest (an inference), the id → (document, position) map needs only the held-out tokens and sample stages plus the combine offsets. heldout-dedup only decides which ids were kept.

**Mitigation**
- Not on the critical path, because G2a is redesigned (D10).
- If wanted, pilot on wiki first. `wikimedia/wikipedia 20231101.en` is a dated dump config, so it is plausibly the most stable (inference). Its ids are 5,000,000–7,499,999 under the inference above.
- CPU cost: streaming plus tokenising ≈ 1.5M documents ≈ 1–3 core-h [est; assumes 2–7 ms per document, unverified], plus download.

**Smoke test (CPU)**
```python
r = match_rate(corpus="wiki")
# share of released ids in [5M, 7.5M) whose t equals the tail of
# decode(BOS + reconstructed prefix) and whose x equals the next token
assert r >= 0.99
```
A rate near 0 means the manifest was re-randomised.

### T3 — confirmed in premise (code); magnitude unverifiable without a GPU

**Evidence**
- [code nc/tail.py:19] "matches `ModelTail` values bit for bit". The claim was made with the bf16 loader at :37 (`dtype=torch.bfloat16`) on the source's GPUs.
- [code nc/tail.py:271-277] The step path forms `torch.matmul(q, context.keys[index].transpose(-1, -2)) * scale + context_bias` in model dtype, then `.float()` softmax, then `.to(hidden.dtype)` before the sum over S.
- ModelTail runs HF's attention implementation. On V100 that is SDPA math (fp32 upcast) or mem-efficient (fp32 accumulators). This is a [code, prior checker] reading of the K/P verdicts.
- So in fp16 on a V100 the two paths round differently, and bitwise agreement cannot be assumed.
- gates.yaml:32 sets an absolute `replay_kl_abs_diff_max: 1.0e-3`. That is unrelated to the size of single-entry knockout KLs.
- Under referee item (a) (G1b), the replay recomputes m question/template/answer rows. The floor must therefore be measured at that tail shape and batch shape, not at Goodfire's single-row shape.

**Corrected claim.** G1, G1b and G3 need a measured per-context floor:

τ = KL(clean ‖ keep-all replay), at the exact G1b tail shape (m rows, batch B, fp16).

- Entries with knockout KL < 3τ cannot be ranked. G1's Spearman ≥ 0.7 must be computed only above that, and the fraction below must be reported.
- S2's G1b already asks that planted fault F1 reach ≥ 10τ on needle-lost items, and that tier 2 be redone in fp32 otherwise.

**Mitigation.** Pre-register the "fraction below floor" rule that triggers the fp32 tail (T4). If batch shapes differ, keep them identical between the clean and the masked runs.

**Smoke test**
```python
tau = kl(clean, replay(keep=ALL, m=m, B=B))
ko = replay.knockout(sample_entries(n=2000, stratified=True))
assert tau <= 0.1 * median(ko)                                  # fails if the floor dominates
assert abs(kl(replay(keep=ALL, B=1)) - kl(replay(keep=ALL, B=64))) <= tau
```

### L1 — partly (second verdict; agrees with the source lens)

**Evidence**
- [code hf/integrations/sdpa_attention.py:37] `return _is_torch_greater_or_equal_than_2_5 and attention_mask is None`. At :58-62 there is a mask → `repeat_kv`, otherwise `{"enable_gqa": True}`.
- [code pt@v2.13.0 sdp_utils.cpp:1019] `check_batch_size_and_num_heads_dense<false /*supports_grouped_query_attention=*/>`, inside `can_use_mem_efficient_attention` (:972).
- [code pt@v2.14.0 sdp_utils.cpp:1146-1155] `constexpr bool supports_gqa = true;` on non-ROCm builds, inside `can_use_mem_efficient_attention` (:1098).
- The fp32 upcast in the math kernel and its ≈ 9 B per element are [code, prior checker].

**Corrected claim.** With the fix, prefill peaks (formula is a slightly conservative upper bound):

| Context | Unchunked | 4k chunks |
|---|---|---|
| 4k | ≈ 17.1–17.3 GB | — |
| 8k | ≈ 18.1–18.5 GB | ≈ 17.6–17.9 GB |
| 16k | ≈ 20.2–20.9 GB | ≈ 18.7–19.1 GB |
| 32k | ≈ 24.3–25.8 GB | ≈ 21.1–21.5 GB |

Without the fix, on torch 2.5–2.13 only:
- 4k ≈ 22–24 GB;
- 8k, 16k and 32k OOM when unchunked; the unchunked limit is about 6–7.5k tokens.
- Chunked prefill without the fix works only because chunks after the first carry a mask.
- On torch ≥ 2.14 (code), the unpatched path would use mem-efficient with native GQA.

**Mitigation.** Patch at every length. Use the memory-slope assertion (§4, S1b); it works on every torch version.

**Smoke test.** Patched peaks ≤ 18e9 / 19e9 / 22e9 / 27e9 B at 4k / 8k / 16k / 32k, plus the slope test in S1b.

### L2 — partly (second verdict; agrees)

**Evidence.** As in the source lens:
- [code, prior checker] kvp/pipeline.py:218 (`self.model.model(...)`) and :298-303 (`logits_to_keep=1`).
- HF `logits_to_keep` default 0 keeps all positions.
- Calibration helpers `duo_attention_press.py:175` and `expected_attention_with_stats.py:231` run the full CausalLM.

I add the G1b consequence. B1's teacher-forced pass (B1-TF), which anchors G1b, must project only the m answer rows (`logits_to_keep=m`). A full-context projection is 4.2 GB at 16k and 8.4 GB at 32k, and up to 5× that if upcast for a loss.

**Corrected claim.** Source lens text stands, plus one sentence: the B1-TF pass must use `logits_to_keep` = number of answer rows.

**Mitigation.** Use `model.model(...)` or `logits_to_keep` in the harness, the oracle and B1-TF. Before any reuse at 16k/32k, retire `engine/model_wrapper.py:89`, which makes a full-model call [code, prior checker].

**Smoke test**
```python
seen = []
model.lm_head.register_forward_hook(lambda m, i, o: seen.append(o.shape[-2]))
run(stage)   # for each of harness, oracle and B1-TF
assert max(seen) <= n_targets
```

### L3 — partly [agent]

Nothing in a score-only press materialises an O(S²) tensor, runs a backward or needs eager attention. Hooks run per layer after attention, so their temporaries do not stack across layers.

[agent est] Worst-case extra at 32k over the patched prefill peak:

| Press | Extra at 32k | Source |
|---|---|---|
| NonCausalAttention | ≈ 2.1 GB | non_causal:89-91 |
| CAM (decode time) | ≈ 1.6 GB | cam:345-347 |
| Expected Attention | ≈ 1.3 GB | expected_attention_press.py:71-80, 148-151 |
| SnapKV / PyramidKV | ≈ 1.1 GB | snapkv:108-113 |
| CAP | ≈ 1 GB | cap:259-260 |
| KeyDiff | ≈ 0.2 GB | |
| Knorm, StreamingLLM, QFilter | < 0.1 GB | |

So these presses peak at ≤ 23 GB at 16k and ≤ 28 GB at 32k.

Exceptions:
- **KVComposePress** sets `config._attn_implementation = "eager"` for the whole context prefill. I opened kvcompose_press.py:401-402 and :422. That is ≈ 258·S² B per layer (agent est), so it OOMs well before 16k, with a maximum S of about 5–7k.
- **ObservedAttention:** see L9.
- **Fake compression:** AdaKV, CriticalAdaKV, DuoAttention, LU-KV, FastKVzip and KVzip set `masked_key_indices`, so resident memory never shrinks. I opened lukv_press.py `compress`: `module.masked_key_indices = (...)`, and it asserts non-eager.

**Corrected claim.** Every score-only press fits at 16k/32k with the fix (worst case +2.1 GB). KVCompose and ObservedAttention do not. Six presses save no memory and must be reported as "memory not saved".

**Mitigation.** Exclude KVCompose, or cap it at S ≤ 5k.

**Smoke test**
```python
for P in presses:
    reset_peak()
    pipe(ctx32k, press=P(0.5))
    assert torch.cuda.max_memory_allocated() < prefill_peak_32k + 2.5e9, P
```

### L4 — confirmed [agent; I opened kvzip_press.py:55, :196, :304-308, :361]

**Evidence**
- `chunk_size: int = 2048` (:55).
- Each chunk is a full 32-layer `model.model(input_ids=repeat_ids, past_key_values=self._cache)` (:196).
- The hook trims back to `keys[:, :, : self.context_length]` (:361).
- The weights are `torch.matmul(queries, keys) / math.sqrt(head_dim)`, then `nn.functional.softmax(attn_weights, dim=-1)` with no dtype argument (:306-308), so they stay fp16.
- Per tensor: (1, 8, 4, ≈ 2,073, ≈ 4,125) × 2 B ≈ 0.55 GB [agent est].

**Correction.** The softmax input and output are alive together, so the transient is ≈ 1.1 GB. With `kvzip_plus_normalization` there is a +1.08 GB einsum (:318, agent).

**Mitigation.** None needed.

**Smoke test**
```python
assert w.dtype == torch.float16 and w.shape[:3] == (1, 8, 4)
```

### L5 — partly [agent]

**Evidence.** The replay carries a mask (q ≠ kv), so `use_gqa_in_sdpa` returns False and the expanded K/V are built for one layer at a time. There is no `last_keys`-style retention, and `score_val` is (32, 1, 8, S) fp16, 17 MB at 32k.

**Corrected claim.** KVzip's peak is the patched prefill's: 20.2–20.9 GB at 16k and 24.3–25.8 GB at 32k. The replay itself is ≈ 19.3 / 21.8 GB [agent est]. "≈ 27 GB at 32k" is too high.
- `compress_post` only masks, so the full cache stays resident during decode and no memory is saved.
- The KVzip prefill itself needs the 6.1 fix.

**Mitigation.** None for memory beyond the 6.1 fix. Report KVzip as "memory not saved".

**Smoke test**
```python
reset_peak(); pipe(ctx32k, press=KVzipPress(0.5))
assert torch.cuda.max_memory_allocated() < 26.5e9
```

### L6 — confirmed (second verdict; I could not refute it)

**Evidence**
- [code kvp/presses/kvgrad_press.py:29-31] `self.last_keys = torch.cat([self.keys, key_states], dim=-2)`; the cache keys are detached at :47.
- [code kvgrad_press.py:150] Scoring runs under `torch.inference_mode(False), torch.enable_grad(), frozen_parameters(model)`.
- [code kvgrad_press.py:169-181] Replay is `model.model(inputs_embeds=inputs_embeds, past_key_values=cache, use_cache=False)`, then `Phi.backward()`.
- [code kvp/attention_patch.py:184-194] An explicit causal mask is added for sdpa when `attention_mask is None and 1 < q < kv`.
- [code hf sdpa_attention.py:58-60] When a mask is present, `repeat_kv` runs.
- The mem-efficient backward saving key/value is [code, prior checker] (derivatives.yaml).

**Claim stands.** Saved expanded K/V take 2 × (S + q) × 4,096 × 2 B per layer, ≈ 512 KiB/token over 32 layers.

**Mitigation.** See L7: per-layer checkpointing or group folding, and KVgrad at ≤ 16k only.

**Smoke test.** The per-`_score_chunk` peak slope must be < 256 KiB per context token. The predicted value is ≈ 600 KiB, so this test fails today, as intended.

### L7 — partly [agent]

**Corrected claim.**
- Memory at 16k ≈ 16.06 + 2.15 + 8.74 + 1.09 (`last_keys`) + 0.30 (mask) + 0.34 (grad K/V) + ≈ 2.0 ≈ 30.7 GB. That is marginal against ≈ 33 GB [unverified usable].
- 32k ≈ 43 GB → OOM.
- Compute ≈ 3.5× one prefill for the scoring at 16k (≈ 4.3× at 32k). That is 4.5–5.3× including the prefill, so "3–6×" is plausible [agent est].

**Mitigation [agent est]**
- Per-layer `checkpoint(use_reentrant=False)`, with `last_keys` freed after the hook: 32k ≈ 22–25 GB, at ≈ 6.8× compute.
- Or fold the query groups into the sequence dimension, which cuts saved K/V 4×.
- Otherwise run KVgrad at ≤ 16k only.

**Smoke test**
```python
reset_peak(); pipe(ctx16k, press=KVgradPress(0.5))
assert torch.cuda.max_memory_allocated() < 29.5e9   # fails if the omitted terms are real
```

### L9 — refuted [agent; I opened the lines below]

**Evidence**
- observed_attention_press.py:43 `assert attentions is not None, 'Set attn_implementation="eager" ...'`; :44 `scores = attentions.sum(2)`.
- `attentions` is `output[1]` of the current layer (base_press.py:150).
- evaluation/evaluate.py:382-383 forces `attn_implementation = "eager"`.
- HF modeling_llama.py:316 `hidden_states, _ = self.self_attn(` discards each layer's weights. All 32 matrices are never alive at once.

**Corrected claim.** Only one layer's (1, 32, S, S) matrix is alive at a time. With the fp32 softmax the transient is ≈ 258·S² B per layer [agent est]:
- 4k ≈ 4.3 GB → peak ≈ 21.5 GB, fits;
- 8k ≈ 17.3 GB → ≈ 34.5 GB, OOM;
- maximum S ≈ 7.5k.

H2O is therefore limited to about 4–7k, not impossible.

**Mitigation.** Run ObservedAttention at ≤ 4k only, score from a SnapKV-style window, or chunk the query rows [agent].

**Smoke test**
```python
reset_peak(); pipe(ctx4k, press=ObservedAttentionPress(0.5))
assert torch.cuda.max_memory_allocated() < 23e9
```

### L10 — partly

Memory figures below are [est, `arith.py`]. They reuse the M7/E1 per-token coefficients: 131 KB of unused DynamicCache, 28.7 KB h0 capture, 86 KB MLP transient and 16 KB repeat_kv per token, plus 2 × 31 × 4,096 B per token for the precompute copies.

**Oracle prefill and precompute (fix applied)**

| Context | Peak |
|---|---|
| 8k | ≈ 18.2 GB |
| 16k | ≈ 20.4 GB |
| 32k | ≈ 24.7 GB |

Without the fix, ModelTail and trunk prefills above about 7k fall to the math kernel and OOM. ModelTail "mirrors `LlamaModel.forward` exactly (same `create_causal_mask` ...)" ([code nc/tail.py:7-8]). For unpadded inputs HF drops that mask (K6, confirmed by both lenses), which sends the call down the enable_gqa path.

**Batched replays under G1b** (m rows per variant, fp16 scores ≈ 10 B per element)

| m (rows per variant) | B (variants) | 16k | 32k |
|---|---|---|---|
| 16 | 32 | ≈ 20.9 GB | ≈ 25.7 GB |
| 64 | 16 | ≈ 23.6 GB | ≈ 31.1 GB (tight) |
| 64 | 8 | — | ≈ 25.7 GB |

**First-order map (one backward, m = 64)**

| Path | 16k | 32k |
|---|---|---|
| HF-SDPA path (takes L6's saved-expanded-K/V profile) | ≈ 31.1 GB, marginal (upper bound: it counts fp32 probabilities, which a mem-efficient backward does not save) | ≈ 46 GB, OOM |
| Grouped-matmul step path (no repeat_kv) | ≈ 22.5 GB | ≈ 28.9 GB |

**Corrected claim.**
- The oracle fits at 16k with batches of 16–32, and at 32k with B ≤ 8 at m = 64, if three conditions hold: the SDPA fix; no per-variant K/V copies; the first-order backward on a grouped-matmul path.
- arch B3 already caps oracle contexts at ≤ 8k ("V100: contexts ≤ 8k"), where everything fits with ≥ 9 GB of margin.
- The Goodfire main path fits at 4k (M3).
- Fork B: no code exists, so it is unverifiable.

**Smoke test**
```python
reset_peak(); replay.precompute(ctx16k)
assert torch.cuda.max_memory_allocated() < 22e9
replay.knockout(batch(B=16, m=64))
assert torch.cuda.max_memory_allocated() < 25e9
```

### B1 — partly. The sums hold; the total mixes in the optional item; per-sample times are unverifiable.

**Evidence [data, from plan lines]**
- Capacity: 3 × 18 × 168 × 0.5 = 4,536 and 4 cards = 6,048 (plan:275-276). Shared = 2,268 (plan:277: ≈ 2,300).
- Phase sums: 150 + 250 + 650 + 600 = 1,650, but 300 + 600 + 1,300 + 1,300 = 3,500. The plan's 3,700 (plan:302) adds the optional 14B (plan:301) to the upper bound only. Consistent totals are 1,650–3,500 without the 14B and 1,750–3,700 with it.
- RULER-4k: 3.5–6.5 h / 6,500 samples = 1.94–3.6 s per sample (plan:287).
- RULER-16k: 3–6 h / 1,300 samples = 8.3–16.6 s per sample (plan:289).
- 1M knockouts at 25 / 50 per s = 11.1 / 5.6 h (plan:291).
- S3's 2.3–2.8 s and 8–10 s rest on 40–60 TFLOPS [unverified]. RULER-16k runs at all only with the SDPA fix (L1).

**Mitigation.** State the total as 1,650–3,500 V100-h, plus 100–200 optional. Replace the unit costs with smoke-test timings.

**Smoke test (patched)**
```python
# time 20 RULER-4k and 20 RULER-16k samples
assert s4k <= 3.6 and s16k <= 16.6   # the plan's own upper unit costs
```

### B2 — partly. The direction is right; the size is ≈ 130–580 h, not 300–600.

**Evidence [data, plan lines]**
- §4.1: reported cells use 6,500 samples (plan:121).
- §8.4 / §9.3 ask for full-size RULER-16k for ≈ 12 methods × 2 budgets (plan:224-226, :299).
- The unit table prices RULER-16k only at 1,300 samples (plan:289).
- The plan shows no derivation of 650–1,300, so "priced at sweep size" is an inference from the missing unit.

**Arithmetic [est]**

| Item | V100-h |
|---|---|
| Full-size 16k cell (5 × 3–6 h) | 15–30 |
| 24 such cells | 360–720 |
| 24 full-size triples (4k + 16k + LongBench) | 564–1,116 |
| Sweep (100 runs × 0.7–1.3 h × 1.2–1.3) | 84–169 |
| Replay/gradient multipliers (+20–50% of the triples) | added |
| Controls | 20–40 |
| **Phase 2 total** | **≈ 781–1,883** |

Against the plan's 650–1,300, that is under-priced by ≈ 131–583 h.

**Mitigation.** Cut 6 (§5).

**Tripwire (fails if the problem is present).** In the rebuilt budget table:
```python
assert all(c.samples == 6500 and c.cost == 5 * unit_16k
           for c in phase2_full_size_16k_cells)
```

### B3 — partly. Arithmetic re-derived; "exact" means mathematically exact, not bit-exact.

**Evidence [est, `arith.py`]**
- Two forwards cost 4 × 32 × 218,112,000 FLOP per token = 27.9 GFLOP/token.
- At P = 2,048 that is 57.2 TFLOP per target → 0.95–1.43 s at 40–60 TFLOPS [unverified].
- Totals: 53–79 V100-h for 200k targets and 132–199 for 500k (S3's 50–195 holds).
- [code nc/tail.py:206] `context_valid = positions < target_positions.unsqueeze(1)` already exists. Precompute builds per-row K/V, so sharing needs keys broadcast as (1, kv, S, hd).

**Prefix-shared cost at 10 targets per document [est]**

| Document length | 200k targets | 500k targets |
|---|---|---|
| ≈ 2k tokens | 5.3–7.9 V100-h | 13–20 V100-h |
| ≈ 4k tokens | 10.6–15.9 V100-h | 26–40 V100-h |

Step replays add < 1 h. "≈ 6–40" holds, with the lower end needing ≈ 2k-token documents.

**Corrected claim.** Prefix sharing is exact under causal masking up to floating-point differences from GEMM shape.

**Smoke test (100 targets, P ≈ 2k)**
```python
assert same_top5_rate(shared, per_target) >= 0.99
assert median_rel_diff(abs_hg) <= 1e-2
```

### B4 — partly. The cost direction is right; the proposed method measures a different quantity.

**Evidence**
- The plan's quantity is a target-row masked replay over clean frozen K/V:
  - [code arch:247] "context-necessary: D(∅) ≥ 0.7";
  - [code arch:279] "B3: KL ≥ 0.7 when distant context masked";
  - plan:313-314, :321 "one masked replay per candidate position".
- A banded causal forward differs in two ways:
  1. It changes every intermediate position, so relay paths are cut too.
  2. Its receptive field grows by ≈ Δ per layer (≈ 32·Δ after 32 layers), so distant context is not removed [est, from the mask algebra].

**Exact cheap alternative, using existing machinery.** Per document, run one trunk and one precompute: 114 TFLOP for 4k tokens, ≈ 1.9–2.9 s. Then run batched single-row step replays with banded `context_valid` (positions ≥ t − Δ and < t). [est]:
- 10M candidate positions ≈ 2,441 four-thousand-token documents.
- Precompute ≈ 1.3–1.9 V100-h; replays at 64 rows per batch ≈ 19–24 ms per batch ≈ 0.8–1.0 h.
- Total ≈ 2–3 V100-h, the same order as S3's 2–4, but measuring the plan's own D(∅).

**Smoke test (3 documents)**
```python
assert max(abs(KL_batched_rows - KL_explicit_per_position_masked)) <= 1e-3
# Planted contrast: the banded forward should differ from the explicit replay,
# which shows the test can fail.
```

### B5 — unverifiable (no staffing data); GPU side confirmed

**Evidence**
- Phase 0 deliverables: plan:75 and the arch §7 table. Blocks B0, B1, B3, B4 (released only), B5 (pilot), B2 (core) and B7 (gates); gates G0–G8.
- Referee additions: G1b (fp64 tier plus planted faults F1–F6), G3b (hand-wired relay circuits), Rec_h with G3-heads, two LU-KV + EA cells, and the gates rewrite.
- No document I read states person-weeks.
- GPU need for weeks 1–5 is ≈ 90–240 V100-h [est, §5]. Capacity is 3 × 5 × 168 × 0.5 = 1,260 V100-h, so it uses ≤ 19%.

**Corrected claim.** GPU hours do not bind Phase 0. Whether the calendar binds depends on engineering staff, which is not stated anywhere. The referee items add engineering more than GPU time.

**Mitigation.** Track the engineering items on the chain explicitly: B3 segments, B1-TF, and the restore/Rec_h/G3b variants. Cut per §5.1 if a date slips.

**Tripwire.**
```python
assert g1b_decided_by_end_of_week(3)
# if it fails, week 5's buffer is consumed and G6 moves past week 7
```

### B6 — partly. Rebuilt in §5.

Programme ≈ 1,750–4,070 V100-h without cut 6, and ≈ 1,535–3,640 with it, plus 100–200 for the optional 14B [est]. Three dedicated cards (4,536) fit even at the upper bracket with cut 6. Three shared cards (≈ 2,268) fit only near the lower bracket.

**Mitigation.** Apply cut 6, and confirm dedicated vs shared cards with the cluster owner.

**Tripwire.**
```python
assert rebuilt_total(smoke_report_json) <= capacity[card_mode]   # 4,536 dedicated, ≈ 2,268 shared
```

---

## 2. Reconciled "partly/partly" claims

| Claim | Final version | Evidence |
|---|---|---|
| **K3** | The CUDA mem-efficient gate rejects 32 vs 8 heads in every release 2.5.0–2.13.0. 2.14.0 is the first to admit GQA (non-ROCm). Whether a 2.14.x wheel has sm_70 kernels is unverified by me (build_cuda.sh 404). | [code pt@v2.13.0:1019 in `can_use_mem_efficient_attention` :972]; [code pt@v2.14.0:1146-1155 `supports_gqa = true`, in :1098]; earlier tags [code, prior checker] |
| **K4** | On sm_70 the effective order is efficient → math. Flash and cuDNN fail sm80+ gates, cuDNN-first applies only to sm90/sm100-class GPUs, and math is on by default. So any input mem-efficient rejects runs on math silently; the only trace is opt-in API-usage logging. | [code, prior checker] Context.h / `priority_order`; K1/K2 both-lens confirmed |
| **K8** | torch 2.5–2.13 with HF ≥ 4.54 (KVPress pins ≥ 4.56,<5.3, kvp/pyproject.toml:16; venv 5.9.0): batch-1 unpadded prefill, including KVPress's single `model.model` call, runs the fp32 math kernel (≈ 9 B per head·q·k element; 13 B on 2.5.0). 4k fits (≈ 22–24 GB, slow). Unchunked prefill OOMs above ≈ 6–7.5k, so **8k fails too**. S3's "2.1 GB at 8k, fits" was wrong in both arithmetic and dtype. | [code hf sdpa_attention.py:37, :58-62]; upcast [code, prior checker] |
| **K9** | Version-independent fix, in four parts (below). Pinning torch 2.14.x+cu126 is an alternative only after `'sm_70' in torch.cuda.get_arch_list()` passes on the box. An explicit mask is not equivalent: HF drops 2D all-ones masks, and chunk 1 and decode steps carry none. | [code hf sdpa_attention.py:58 `if not use_gqa_in_sdpa(attention_mask, key):`, looked up at call time] |
| **M3** | One 4,096-token row at batch 1 fits on every path: ≈ 17.2 GB with fp16 + patch; ≈ 22 GB (torch 2.6–2.13) or ≈ 24 GB (2.5) on math. The shipped bf16 loader lands on math even with the patch. The phases run in sequence, so the peak is the trunk forward, not the sum. Three or more equal-length unpadded 4k rows on math → OOM. | [code nc/tail.py:37 bf16]; rest [code, prior checker] |
| **M5** | The naive crosscheck cannot run at 4,096 tokens on any path. It OOMs from ≈ 1.3–1.4k tokens on the shipped stack, and from ≈ 2.6–3.0k with fp16 + patch. Cap at ≤ 2k only with fp16 + patch (≈ 28.5 GB at 2,048), otherwise ≤ 1.2k or off, with a skip branch and the empty-list guard (attribution.py:221). The deterministic check row means an OOM recurs on every restart. | [code, prior checker] attribution.py:164-187, :207, :214-221 |
| **M7** | In fp16 with the crosscheck capped or off, the 49,152-token default peaks at ≈ 29–30.5 GB. There are two equal peaks: the precompute K/V (12.48 GB), and the trunk's unused DynamicCache (6.44) + h0 (1.41) + MLP transients (≈ 4.2). That fits a dedicated card with ≈ 3 GB margin. Use `--forward-token-budget` 16–24k (≈ 20.6–22.8 GB, ≈ 0–4% slower). As shipped (bf16) it OOMs at any budget, and `--kv-budget-gb` undercounts K/V 2×. | [code, prior checker] |
| **C5** | At the defaults (10 workers; Linux, Python 3.11–3.13 with fork), census RAM ≈ 70–100 GB ≈ w × 9.9 GB + main 1–14 GB, dominated by result pickling. It grows above ≈ 2–4M kept prompts (≈ 87 GB at 4M). Host sizes: 128 GB for 10 workers, ≤ 8 workers on 96 GB, ≤ 5 on 64 GB, ≈ 12–15 GB with 1 worker. Python 3.14/forkserver or spawn raises NameError. | [code, prior checker; coefficients measured on one laptop] |
| **C6** | CPU-only; the plan's V100-h line is a category error. Per census run ≈ 45–130 core-h at 0.7 s per 2M-slot sweep, and up to ≈ 170–540 core-h at the measured laptop rates (×3.2 from 2M to 5M slots). Wall time ≈ 10–65 h on 10 workers, because of the serial per-tile fold and z pass. Leiden < 1 CPU-h only with `--gammas 64,256,1024`. | [code, prior checker; laptop timings not re-run] |
| **D3** | 95.3% of 148,052 listings (95.0% of distinct ids) are left cuts of BOS + prefix to ≤ 200 characters or 120 tokens: median 44 Llama-3 tokens, retrieval 56. The ≈ 5% uncut prompts are complete prefixes at early positions of documents of at least 200 characters (the tokens stage skips shorter ones). They are not short documents. | [data, prior checker]; [code nc/data/tokens.py:40, :79] |
| **D4** | Feed [BOS]+t verbatim and read the last position. Never append x, which is the corpus next token: empty at a document end, U+FFFD for byte fragments, equal to the released top-1 in ≈ 69% of prompts. Position is then right, but context is short for ≈ 95% of rows. | [data, prior checker] |
| **D9** | G2a as written (absolute ≥ 80% in fp16, gates.yaml:36-40) cannot blame fp16 for a failure, because 95% of inputs are ≈ 45-token truncations of bf16 source prefixes of up to 4,096 tokens. The ≈ 5% exact-context subset (≈ 7,004 listings over 1,666 communities, median 25 tokens) is a truncation-free control for short contexts only. A pass certifies ≤ 121-token contexts. G2b inherits the same confound: its absolute 60% rule (gates.yaml:42-47) must also be paired, Instruct-fp16 against base-fp16 per prompt on identical inputs. G2a already produces the base-fp16 arm, so this costs no extra GPU time. | [data, prior checker]; gates.yaml |
| **D10** | Run two arms, fp16 and fp32, on identical inputs, with a **paired** per-prompt rule (flip counts with a CI, not an unpaired "−5 points"). Commit it as a flagged gates change before any G2a number (gates.yaml:6-7). The fp32 arm plausibly fits one card for ≤ 121-token prompts (32.12 GB of weights vs ≈ 34.09 GB visible [unverified]); assert free memory, else layer-split. Cost ≈ 1.1–3 h fp16 + ≈ 3.5–4.5 h fp32. G2a can be decided in week 1. | [est, prior checkers] |
| **T1** | S3's unbatched numbers are a best case at m = 16 rows. Under G1b the replay recomputes all m question/template/answer rows. At m = 64, unbatched fp16 ≈ 26–34/s at full depth and ≈ 44–57/s at mean depth; an fp32 tail (arch:267) ≈ 8–17/s. The plan's 25–50/s holds only for an fp16 tail. | [est `arith.py`; 40–60 TFLOPS, 650–800 GB/s, 3–5 ms overhead, all unverified] |
| **T2** | Batching pays only without per-variant K/V copies. At m = 16 the fused bound is ≈ 240–360/s at mean depth, ≈ 120–215/s on the eager/step path (prior checkers). Under G1b (m ≈ 64) replays are compute-bound from B ≈ 2–3: batched fp16 ≈ 63–94/s mean depth (≈ 3–4.4 V100-h per 1M), fp32 tail ≈ 16–19/s (≈ 15–18 h). 1M knockouts sample ≈ 0.05–0.16% of each context's 2.1M entries, so sampling design dominates. | [est `arith.py`] |
| **P4** | The model's SDPA forward needs no logit guard: both reachable sm_70 kernels form logits in fp32. Raw q·k is formed in fp16 in HF eager, in KVPress scorers (SnapKV, KVzip, Expected Attention, CAM, DropKV) and in Goodfire's step path. Overflow comes at \|q·k\| ≥ 65,520 (post-scale ≈ 5,791) and gives a NaN row. The Expected Attention covariance overflows much earlier (mean-square centred query > 65,504/S). Add finite-score assertions. | [code nc/tail.py:271-272]; [code kvp kvzip_press.py:306]; rest [code, prior checker] |
| **E1** | Weights 16,060,522,496 B and KV 131,072 B/token are exact. 32 GiB = 34.36 GB, and PyTorch sees ≈ 34.09 GB [unverified]. Headroom after weights ≈ 16–17.5 GB on a dedicated idle card. The plan's 14 GB is conservative by 2–3 GB (≈ 2.4 GB GB/GiB mixing plus an unstated reserve). The real threats are a co-tenant holding ≥ 5 GB (plan:15-17 suggests shared cards) or a load without an explicit dtype. | [est, prior checkers] |

The four parts of the K9 fix:
1. Load the model in fp16 explicitly.
2. In every process, set `transformers.integrations.sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False`. This routes every call through `repeat_kv` + mem-efficient, with a transient of 0.27 GB per layer at 16k and 0.54 GB at 32k.
3. Assert under `sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])`.
4. Assert the memory slope (§4, S1b).

---

## 3. Reduced critical path, weeks 1–5

### 3.1 Dependencies, checked one by one

| Question | Answer | Basis |
|---|---|---|
| Does G2 (G2a/G2b) need G0? | **No.** G2 uses Goodfire `Trunk`/`CachedTail` on ≤ 121-token released prompts and no KVPress code. It needs B0 (fp16 loader, SDPA patch) and the flagged gates commit. | [code nc/tail.py]; D3/D4 |
| Does G1 need G0? | **No.** It is a teacher-forced KL test of B3's own replay against naive recompute. It needs B0. | gates.yaml:30 |
| Does G1b need B1 / G0? | **Needs B1 code (hard).** Its anchor is B1's own pruned teacher-forced pass (B1-TF), and its keep-sets are B1's. It needs the G0 cells of the presses it uses (full cache, EA, SnapKV) to pass, or the anchor certifies a broken harness. | S2 M01 fix; S2 JSON F1–F6 |
| Does G3 need G1b? | **G3-matter: yes.** Restoration KL on baseline failures is measured by the oracle. A frozen-question oracle understates exactly those failures (S2 M01). **G3-read: no** (attribution share). Decide both together, after G1b. | S2 risk 2 |
| Does G3 need G0? | **Yes, for the (press, budget) pairs used.** Under G1b, keep-sets and failure sets come from B1's pruned teacher-forced pass. | S2 M01, M14 |
| Does G3 need G2b? | **Yes, for a binding G3.** S2 M04 requires G3 to be "decided on the dictionary Phase 2 will load (checked by hash)". On Instruct with the released dictionary that means G2b passes under its paired rule (§2, D9). Otherwise G3 is diagnostic, and the binding G3 waits for Phase 1 discovery. | S2 M04 |
| Do gated numbers need the owner? | **Yes.** gates.yaml:5 and :10 mark the thresholds `draft-unconfirmed`. The owner's sign-off on the week-1 flagged commit must precede the first gated number. | gates.yaml:5-7, :10 |
| Should G3 run on base first (S3's reorder)? | **No, now.** Base needs separate B1 failure sets on a model with no G0 anchor (leaderboard cells are Instruct). G2b is decided in week 2, before G3 is ready, so Instruct can go first. Base runs only as a diagnostic if G2b < 0.30. | gates.yaml:11; S3 Q8 |
| Does G3b need G1b? | **Yes.** Relay goes through question/template rows, which only the segment-aware (G1b) replay recomputes under the mask. G3b must precede any FunctionSet build (Phase 1). | S2 M02 |
| Can G0 run in parallel with B3/B4? | **Yes.** They share no code, only B0's environment fix, and they run on separate cards. G0's 50-sample fp16-vs-fp32 check needs a 2-card window. KVPress needs its own pinned env (transformers ≥ 4.56,<5.3), with the patch target re-grepped there. | kvp/pyproject.toml:16 |
| "G0 blocks everything" | gates.yaml:27 ("nothing else proceeds") and plan:381 must be relaxed for G1 and G2 by a flagged commit before any gated number. | gates.yaml:6-7 |

### 3.2 Week by week

Cards A, B and C, with an optional D, plus a CPU host. "Eng" means engineering. Hours are [est].

**Week 1**
- **A:**
  - Days 1–2: B0 step 0.0, all §4 assertions. Decide the environment: torch version, `use_gqa_in_sdpa` patch, fp16 loader. Measure prefill peaks, fp16 activation maxima and knockouts/s at 8k.
  - Days 3–5: B3 CacheReplay built with the G1b segment design from the start. Segments: sinks / maskable context / tail recomputed under the mask / teacher-forced answer; B1 position ids; per-(layer, KV-group) masks.
- **B:** G2a fp16 arm (base, BOS+t, ≈ 148k listings, ≈ 1.1–3 h), then the fp32 arm on one card if the free-memory assertion passes (≈ 3.5–4.5 h).
- **C:**
  - KVPress v0.5.5 environment.
  - LU-KV curve pre-fetched, with sha256 and shape (99, 32, 8) checked, and `name_or_path` checked.
  - B1 skeleton including the B1-TF pass.
  - G0 cells: full cache, SnapKV 0.5 hidden.
- **D (optional):** G0 KVzip 0.875 (2–3× cost).
- **A+B, days 4–5:** 2-card window of ≈ half a day: G0's 50-sample fp16-vs-fp32 check (sets G0's tolerance) and the fp32 gradient reference for S3b.
- **CPU/eng:**
  - Day 1–2: flagged `gates.yaml` commit, signed off by the owner, before any gated number. Contents:
    - G2a paired rule, with the exact-context subset reported separately;
    - G2b paired Instruct-vs-base-fp16 rule on identical prompts, with pass / inconclusive / fail zones;
    - G1b tiers and F1–F6;
    - G3 split into G3-read and G3-matter, halves A/B frozen by hash, F, Δ and nulls fixed on A, decided on B;
    - G3 denominator = all neurons, sinks excluded; nulls = shuffled dictionary and size-matched same-layer, same-frequency random neurons;
    - Rec_h and G3-heads; G3b;
    - G0 at nine cells, with bounded per-sub-task tolerance (S2 M22): the six plan cells, LU-KV + EA at 0.75 and 0.875, and EA 0.875 (45.13 per S2; not verified by me). EA 0.875 anchors G1b's needle-lost stratum.
    - Failure-set pairs without a G0 anchor rely on press-level validation only: KVzip 0.75, KeyDiff 0.875, SnapKV 0.75/0.875 (G0 has SnapKV only at 0.5).
  - G1b tier 1: fp64 tiny-Llama replay ≡ harness to ≤ 1e-10, with F1–F6 injected (CPU).
  - Hand-wired relay / direct / redundant / synergistic circuits for G3b.
  - Download the 1,941-file dictionary and hash it.
  - Freeze the 300 oracle contexts and the halves A/B by hash.
- **Gates decided:** G2a (end of week 1).

**Week 2**
- **A:** G1. Replay vs naive recompute (≤ 1e-3). τ at the G1b tail shape (T3). First-order vs exact knockouts on entries ≥ 3τ, on ≈ 50 contexts. If too many entries fall below the floor, take the pre-registered fp32-tail decision.
- **B:** G2b (Instruct fp16, same prompts, ≈ 1.1–3 h), paired per prompt against week 1's base-fp16 arm → decision by zones. Then B5 pilot code: value-side read-path attribution at the predicting position, also per head/KV group for Rec_h.
- **C:** G0 cells 3–9: EA 0.75, EA 0.875, KeyDiff 0.75, SnapKV 0.5 visible, KVzip 0.875 (if no D), LU-KV + EA 0.75 (95.06) and 0.875 (91.83). Total ≈ 35–72 V100-h for nine cells.
- **D:** start the B1 keep-set runs on the 300 contexts.
- **Gates decided:** G1, G2b, G0.

**Week 3**
- **A:** G1b tier 2 (8B, fp16).
  - Anchor: B1-TF fed B1's greedy tokens reproduces B1's generation logits row by row.
  - Oracle vs B1-TF on B1 keep-sets.
  - F1–F6 must each fail, with F1 KL ≥ 10τ on needle-lost items (niah_single_3 / niah_multikey_3 failures of EA at 0.75/0.875).
- **B:** B5 pilot on half A (Instruct; base only if G2b < 0.30). Long-range attribution shares; fix F and Δ on A; null draws re-aggregated on CPU.
- **C:** B1 keep-sets and failure sets from B1-TF for 5 presses (EA, SnapKV, KVzip, KeyDiff, LU-KV + EA) × 2 budgets on the 300 contexts. Only presses whose G0 cell passed.
- **Gates decided:** G1b.

**Week 4**
- **A (+D):** on held-out half B:
  - G3-matter: Rec_f restore of the top-10% communities vs nulls on the failures;
  - Rec_h per KV group and head;
  - G3b factorial (direct vs relay, Shapley split; method fixed on A).
  - Restore replays ≈ 0.9–3.2M at m ≈ 64: ≈ 3–14 V100-h at mean depth, which assumes the pruned-run tail states are cached per failure set. Without caching every replay runs full depth: ≈ 5–34 V100-h.
- **B:** G3-read on half B against the nulls. G3-heads (CPU): nested cross-validated incremental R² of communities given heads; a head-anchored dictionary and the shuffled dictionary must fail it.
- **C:** exact-knockout labels at 300 contexts (≈ 1M, ≈ 3–9 h fp16). Optional: start the LU-KV × EA allocation × ranking factorial (S2: 30–50 V100-h, Phase 1).
- **Gates decided:** G3b and G3. G3 is binding if it ran on Instruct with the hash-checked released dictionary and G2b passed under its paired rule; otherwise it is diagnostic.

**Week 5**
- **A:** reruns for any gate whose CI is inconclusive, using only the pre-registered reserve contexts for half B. Then, if G3 passed, the first Behavior-Preserving re-implementation runs.
- **B:** if G3 passed, B5 read-path analysis extended to the full 300 contexts. If G2b < 0.30, the base-model diagnostic G3.
- **C:** if G3 passed, G4 re-specified against LU-KV + EA (question hidden, 0.75). Otherwise C2-only work: rank agreement of baseline scores with the oracle.
- **D (optional):** LU-KV × EA allocation × ranking factorial.
- If G3 passes:
  - start the Behavior-Preserving re-implementation (G6 in weeks 6–7);
  - re-specify G4/G5 against LU-KV + EA (fork A is withdrawn as specified, S2 M14).
- If G2b < 0.30: census/Leiden dry run on a Linux fork host with 128 GB RAM, for Phase 1 targeted discovery.
- G7 and G8 leave Phase 0.
- **Gates decided:** G3 confirmation, only if inconclusive.

### 3.3 Path length

The critical chain is: B0 (days 1–2) → B3 with the segment design (week 1) → G1 (week 2) → [B1-TF + G0 cells] → G1b (week 3) → G3/G3b on half B (week 4).

G2 runs alongside and is off the critical chain. Slack is week 5. The engineering items on the chain are B3 with segments, B1-TF and the restore/Rec_h/G3b replay variants. If one person builds them, the week-3 G1b date is the date most at risk [est].

---

## 4. Smoke-test assertions, step 0.0

Each assertion below fails when the named problem is present. "Planted" names a fault that must make it fail.

**S1. Silent SDPA math-kernel fallback**

S1a. Environment and backend:
```python
import torch, transformers
from torch.nn.attention import sdpa_kernel, SDPBackend
assert next(model.parameters()).dtype == torch.float16
assert 'sm_70' in torch.cuda.get_arch_list()
log(torch.__version__, torch.version.cuda, transformers.__version__,
    torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed())
with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
    model.model(input_ids=ids[:, :8192])   # raises "No available kernel" on any math fallback
```
Planted: unpatched on torch < 2.14 must raise.

S1b. Memory slope. This works on every torch version, including 2.14, where S1a is vacuous:
```python
def peak(S):
    torch.cuda.reset_peak_memory_stats()
    model.model(input_ids=ids[:, :S])
    return torch.cuda.max_memory_allocated()

assert peak(8192) - peak(4096) < 2.0e9   # patched ≈ 1.0–1.2 GB; math path ≥ 15 GB or OOM
```

S1c. Spy test. Wrap `F.scaled_dot_product_attention` during an 8k KVPress pipeline call:
```python
assert all(k.shape[1] == q.shape[1] and q.dtype == torch.float16 for q, k in calls)
# drop the head-count part only if torch >= 2.14 and S1b passes
```

**S2. fp16 overflow**

S2a. Hooks on every decoder-layer output, every `down_proj` input and output, and the logits:
```python
assert torch.isfinite(t).all() and t.abs().max() < 32752   # 2x headroom below 65,504
```
Run over the 50 smoke samples at 4k–32k. Planted: a forward hook that writes 40,000 into one element of layer 16's output must trip the assertion. Scaling the embeddings may not cross the threshold.

S2b. Scorer finiteness. Wrap `ScorerPress.score` for SnapKV, KVzip, Expected Attention (covariance included), DropKV, CAM and KeyDiff:
```python
assert torch.isfinite(scores).all()
```
Run at 4k, 16k and 32k (P4).

S2c. fp16 vs fp32 in the 2-card window. Answer-position KL and greedy agreement must clear pre-registered thresholds. That pair then sets G0's tolerance, with an upper bound.

**S3. Attribution gradient underflow** (same rows; fp32 reference from the 2-card window)
```python
uf = ((g16 == 0) & (g32.abs() > 0)).float().mean()
assert uf < 0.01
assert same_top5_rate(abs(h16 * g16), abs(h32 * g32)) >= 0.95   # pre-register
```
Planted: multiply the loss by 2**-24 before backward.

**S4. OOM thresholds** (predicted values in brackets)

Free memory:
```python
assert torch.cuda.mem_get_info()[0] >= 33e9   # before load; detects a co-tenant (E1)
```

Patched prefill:
```python
assert peak(4096) <= 18e9 and peak(16384) <= 22e9 and peak(32768) <= 27e9
```

Goodfire attribution, 4k, fp16 + patch, crosscheck capped:
```python
assert peak <= 20e9   # [17.2 GB]
assert crosscheck_cap <= (2048 if efficient_path else 1200)
```
Planted: uncapped 4,096-token crosscheck must OOM.

`--forward-token-budget 24576`:
```python
assert peak <= 24e9   # [22.8 GB]
```

G2a fp32 arm on one card:
```python
assert torch.cuda.mem_get_info()[0] >= 1.5e9   # after loading fp32 weights
```

lm_head positions (L2):
```python
assert max(seen) <= n_targets
```

Presses:
- each score-only press: `assert peak < prefill_peak_32k + 2.5e9` (L3);
- KVzip 32k: `assert peak < 26.5e9`;
- KVgrad 16k: `assert peak < 29.5e9`, and never schedule KVgrad at 32k single-card;
- ObservedAttention: 4k only (`peak < 23e9`);
- KVCompose: excluded.

LU-KV:
```python
assert model.config.name_or_path == "meta-llama/Llama-3.1-8B-Instruct"
assert sha256(curve) == PINNED and curve.shape == (99, 32, 8)
```

Census host:
```python
assert multiprocessing.get_start_method() == "fork" and sys.version_info < (3, 14)
assert psutil.virtual_memory().total >= workers * 10e9 + 15e9
```

**S5. Oracle–harness mismatch (G1b)**

Tier 1, CPU fp64 tiny Llama:
```python
assert abs(KL_oracle - KL_B1TF) <= 1e-10   # random keep-sets
```

Tier 2, 8B fp16.

Anchor:
```python
assert max_abs(logits_B1TF(B1_greedy_tokens) - logits_B1_generation) <= tau_logit
```

Agreement:
```python
assert KL(B1TF || oracle(keep=B1_keepset)) <= max(1e-3, 3 * tau)   # per item
```

Noise floor (T3):
```python
assert tau <= 0.1 * median(single_entry_KL)
assert abs(kl_B1 - kl_B64) <= tau
```

Planted faults F1–F6, from `S2_verification_full.json`. Each must produce KL ≥ 10τ on needle-lost items:

| Fault | What is planted |
|---|---|
| F1 | question/template/answer-prefix rows read full-prefill K/V |
| F2 | single-row replay with earlier tail rows frozen |
| F3 | tail starts at layer 1 |
| F4 | split_layer = 8 on a keep-set that evicts only layers 0–7 |
| F5 | tail position ids restarted at the compressed length in B3 only |
| F6 | mask applied to the wrong query heads (h % 8 instead of h // 4) |

---

## 5. Cuts, reorderings and the revised compute bracket

### 5.1 Cuts and reorderings

1. Decide G2a/G2b in weeks 1–2, in parallel with G0. This needs the owner-signed flagged gates commit: paired G2a and G2b rules, G2b zones, and G0's "nothing else proceeds" relaxed for G1/G2.
2. Build B3 segment-aware from day 3, rather than retrofitting single-row `CachedTail`. G1b then reuses it.
3. Drop "G3 on base first" (S3). Run G3 on Instruct, binding only after G2b passes its paired rule under the dictionary hash. Base is diagnostic only if G2b < 0.30.
4. G0 grows to nine cells: + LU-KV + EA at 0.75 and 0.875, and + EA 0.875 as the G1b needle-lost anchor. No new code is needed: `LUKVPress` exists at kvp/presses/lukv_press.py and is registered in `evaluate_registry.py:111`. Its curve is fetched at run time with `requests.get`, so pre-fetch and hash it.
5. Run G3b in the same week-4 replay sweep as G3, and before any FunctionSet.
6. Move G4/G5 after G3 and re-specify them against LU-KV + EA. Run G6 in weeks 6–7, only if G3 passes. Take G7/G8 out of Phase 0.
7. Use an fp16 oracle tail with fp32 softmax and KL. Switch to an fp32 tail only on the pre-registered floor rule (T3).
8. Before Phase 1:
   - fp16 loader;
   - crosscheck cap or removal;
   - prefix-shared harvest (B3);
   - screening by batched target-row banded replays (B4 corrected), not a banded forward;
   - census on a Linux/fork host with workers sized to RAM.
9. Phase 2: full-size RULER-16k only for the top ~3 methods (S3 cut 6). Net saving ≈ 216–432 V100-h at plan unit costs [est]: gross 270–540, minus 54–108 for 1,300-sample runs of the rest.
10. Exclude KVComposePress, and ObservedAttention above 4k. Report KVgrad at ≤ 16k only. Label the six fake-compression presses "memory not saved".

### 5.2 Phase 0 (weeks 1–5), V100-h — all estimates

| Item | V100-h (est) |
|---|---|
| B0 smoke test | 4–8 |
| G0: 9 cells (8 × 3.5–6.5 + KVzip 7–19.5) + fp16/fp32 window 1–2 | 36–74 |
| G2a both arms + G2b | 6–11 |
| G1 development + ≈ 50 contexts | 3–6 |
| G1b (S2 estimate) | 5–10 |
| Oracle labels, 1M knockouts, m ≈ 64, fp16 | 3–9 |
| B5 pilot attribution | 2–5 |
| G3 / G3b / Rec_h / null restore replays (3–14 with tail states cached per failure set; up to 34 at full depth) | 3–34 |
| **Sum** | **≈ 62–157** |
| **With a 1.5× rerun factor** | **≈ 90–240** |
| fp32-tail contingency | +15–35 |

G6 is excluded from this table (weeks 6–7). Capacity in weeks 1–5 is 1,260 V100-h for 3 cards at 50%, so Phase 0 uses ≤ 19%.

### 5.3 Programme, V100-h — all estimates

| Phase | Low | High | Basis |
|---|---|---|---|
| 0 | 90 | 240 | above (fp32 contingency listed separately) |
| 1 | 280 | 650 | plan 250–600 + 30–50 LU-KV × EA factorial. Per-model discovery ≈ 35–150 (screening 2–3, prefix-shared harvest 11–41, graph 0 GPU, causal tests 20–100), against the plan's 50–200 |
| 2 | 781 | 1,883 | B2; with cut 6: 565–1,451 |
| 3 | 600 | 1,300 | plan, not re-derived. Its six-method full-size RULER-16k alone is 180–360 if run at 6,500 samples, so the low end is likely optimistic |
| **Total** | **≈ 1,750** | **≈ 4,070** | without cut 6 |
| **Total with cut 6** | **≈ 1,535** | **≈ 3,640** | |
| Optional 14B | +100 | +200 | |

Against capacity:
- 3 dedicated cards (4,536) fit at the upper bracket with cut 6, plus the 14B (3,840).
- 4 dedicated cards (6,048) fit with margin.
- 3 shared cards (≈ 2,268) fit only near the lower bracket. They also need the second model's full-size RULER-16k trimmed, or the ICLR fallback (plan:84-87).

Unpriced fp32 contingencies:
- fp32 oracle tail: +10–30 V100-h per 1M knockouts.
- fp32 attribution tail: ≈ +5–10 per model with prefix sharing, since only the step part runs fp32.
- An fp32 G0 arm beyond 50 samples needs 2 cards per run.

### 5.4 CPU and host RAM for the graph build — estimates, not in weeks 1–5

| Item | Estimate |
|---|---|
| Per census run | ≈ 45–540 core-h. The low end assumes 0.7 s per 2M-slot sweep; the high end uses the one laptop's measured rates [prior checker, not re-run]. |
| Wall time | ≈ 10–65 h on 10 workers |
| Runs needed | ≥ 3 (200k, 500k, second model) → ≈ 135–1,620 core-h |
| Leiden | < 1 CPU-h with `--gammas 64,256,1024` |
| RAM | ≈ 70–100 GB at 10 workers (128 GB host); ≤ 8 workers on 96 GB; ≤ 5 on 64 GB (≈ 2× wall); ≈ 12–15 GB with 1 worker |
| Platform | Linux, Python 3.11–3.13, fork start method |
| Optional D11 reconstruction | ≈ 1–3 core-h of tokenisation per 1.5M documents [est], plus download |

First action: time one real census tile, and replace these brackets with that measurement.
