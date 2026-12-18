# Stage 3 — Bottlenecks and feasibility on 3–4 × V100 32 GB

Date: 2026-11-21. **No GPU was available to the reviewers: every number here is from source
code, documentation, released data or arithmetic, never a measurement.** Labels: **[code]**
file:line read; **[data]** computed from released files; **[est]** estimate with arithmetic;
**[lead]** re-checked by the lead in this session.

## How this was produced

| Step | Output |
|---|---|
| Feasibility audit (one agent) | `raw/S3_feasibility.md` |
| Verification workflow: 68 claims extracted, two independent checkers each (*source* — read the primary code/data; *skeptic* — try to refute); stopped at the owner's request after 106 checker runs | `raw/S3_verification_partial.json` (no claim refuted; 41 confirmed, 64 "partly" verdicts) |
| One agent: finished the 17 unfinished claims, reconciled the "partly" verdicts on run-deciding claims, built the critical path | `raw/S3_verification_final.md` |
| Lead spot-check of the most consequential claim | below |

## 1. The finding that decides what runs: silent attention-kernel fallback

**Claim:** on a V100 with PyTorch 2.5–2.13 and current HF transformers, a maskless prefill of a
grouped-query model (Llama-3.1-8B: 32 query heads, 8 KV heads) silently runs SDPA's *math*
kernel, which materialises the full attention matrix. Unchunked prefill then runs out of memory
above roughly 6–7.5k tokens, so even the 8k oracle contexts fail [est].

**Re-checked by the lead [lead][code]:**
- HF `transformers` 5.9.0 (installed in this repo's `venv`), `integrations/sdpa_attention.py:28-37`:
  `use_gqa_in_sdpa` returns `_is_torch_greater_or_equal_than_2_5 and attention_mask is None`;
  lines 59-62: when it is true HF skips `repeat_kv` and passes `enable_gqa=True`.
- PyTorch v2.8.0 `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp`: the flash backend sets
  `backend_supports_grouped_query_attention = true` (line 706-710), but
  `can_use_mem_efficient_attention` checks
  `check_batch_size_and_num_heads_dense<false /*supports_grouped_query_attention=*/>` (line 778).
  Flash requires sm80+, so on sm_70 only the memory-efficient and math kernels exist, and the
  memory-efficient kernel rejects unequal head counts.
- The agent reports the same restriction at `sdp_utils.cpp:1019` in v2.13.0 and that v2.14.0
  accepts it (lines 1146-1155); whether 2.14 wheels still support sm_70 is **unverified** (the
  PyTorch build script returned 404).

**Fix:** load in fp16; monkey-patch `transformers.integrations.sdpa_attention.use_gqa_in_sdpa` to
return `False` so HF expands K/V with `repeat_kv` (transient cost ≈ 2 × S × 4,096 × 2 bytes per
layer [est]); assert the efficient backend.

**Smoke-test assertions that must fail if the problem is present:**
1. Run the prefill inside an *efficient-only* SDPA backend context: it raises if SDPA would fall
   back to math.
2. Memory slope: `peak(8k) − peak(4k) < 2 GB`. The math kernel's quadratic score tensor makes the
   difference several GB.
3. An SDPA call spy that records `enable_gqa` and the chosen backend on every layer.

## 2. Other run-deciding claims (reconciled)

| Claim | Verdict | Corrected statement | Consequence |
|---|---|---|---|
| fp16 guards in HF Llama | confirmed [code] | RMSNorm upcasts to fp32; eager softmax in fp32; SiLU·up, `down_proj` and the residual stream stay fp16 with no guard | Smoke test: finite activations, max |activation| below 32,752; finite scorer outputs |
| Goodfire attribution memory | partly → corrected [code][est] | Backward runs only through the target row against frozen prefix K/V. Fits **only after** switching Goodfire's loader from bf16 to fp16 and capping or removing its full-sequence crosscheck: ≈ 17.2 GB at 4k; ≈ 29–30.5 GB at the default 49k-token sub-batch | Lower the sub-batch; cap the crosscheck; fp16 gradient-underflow test (< 1% vs fp32, top-5 agreement) |
| Graph build (census) | confirmed CPU-only [code] | ≈ 70–100 GB host RAM with 10 workers; ≈ 45–540 core-hours per run; needs Linux `fork` | Needs a ≥ 128 GB Linux host; 0 V100-hours (the plan's "5–20 V100-h" was a category error) |
| Released community prompts | confirmed [data] | ≈ 95% are cut to their last ≈ 44 tokens; the prompt is field `t`, and `x` is the next corpus token, not the target. The source's tests ran on full prefixes up to 4,096 tokens | **G2a as written confounds fp16 with truncation.** Proposed: G2a = paired fp16 vs fp32 on the same truncated prompts; G2b = paired Instruct vs base (both fp16). A pass then covers contexts of ≤ 121 tokens only. This is a **gate change**: flagged commit, owner sign-off |
| Oracle throughput | partly [est] | Under G1b each variant re-runs every question/template/answer row (m rows). At m = 64 in fp16: ≈ 44–57 variants/s unbatched, ≈ 63–94/s batched; ≈ 8–19/s with an fp32 tail | 1M single-entry knockouts ≈ 3–6 V100-h in fp16 [est]; the fp16 noise floor must be measured at this shape |
| `ObservedAttentionPress` (H2O-style) | **refuted** [code]: only one layer's attention matrix is alive at a time, but it still runs out of memory from ≈ 8k | Short contexts only |
| `KVComposePress` | partly | Runs out of memory below 16k | Drop from 16k tables |
| KVzip (KVPress) | confirmed [code] | Extra memory ≈ one 2,048-token chunk, not 2× the cache; fits at 16k, ≈ 27 GB at 32k with the fix | Keep |
| KVgrad (KVPress) | confirmed [code] | Forward + backward per 256-token chunk against the read-only cache; fits narrowly at 16k (≈ 29 GB), not at 32k | 16k only |
| Six presses save no memory | partly [code] | Mask-based presses evaluate selection quality at full memory | Report them under "masked" only |
| Context-necessary screening by banded forward | partly | Measures the wrong quantity | Use the masked replay as planned |

## 3. Reduced critical path (weeks 1–5)

Dependencies checked: G2 does not need G0; G1b needs the harness (B1); G3-matter needs G1b and
G0; a binding G3 needs G2b. The fourth card, if available, takes reruns and the fp32 arms.

| Week | Card A | Card B | Card C | Decided |
|---|---|---|---|---|
| 1 | Smoke test (§1 assertions), then the segment-aware oracle (question/template/answer replayed under the mask) | G2a both arms (fp16 vs fp32, paired, released prompts) | KVPress environment, harness B1, first G0 cells | gates commit lands first; **G2a** |
| 2 | G1 (replay vs naive recomputation) and the fp16 noise floor | G2b (Instruct vs base, paired) | G0: nine cells incl. LU-KV + EA at 0.75 / 0.875 and EA 0.875, with sub-task scores | **G1, G2b, G0** |
| 3 | G1b with planted faults F1–F6 (frozen question K/V, single-row tail, layer-0 skip, split layer, shifted positions, wrong query-head mapping) | Read-path pilot on half A (flagging, Δ, nulls fixed here) | Harness failure sets (items each baseline fails, from B1 itself) | **G1b** |
| 4 | On held-out half B: G3-matter, head-level restoration (Rec_h), G3b relay split | G3-read with nulls (shuffled dictionary, matched random neurons, head-anchored dictionary) | spare / reruns | **G3, G3b, G3-heads** |
| 5 | Buffer and reruns. If G3 passes: G4 against LU-KV + EA and the Behavior-Preserving re-implementation | | | decision meeting |

Cuts and reorderings: G6, G7, G8 leave Phase 0; full-size RULER-16k only for the top ≈ 3
methods; `ObservedAttentionPress` and `KVComposePress` limited to short contexts; the census runs
on a CPU host in parallel with weeks 1–3.

## 4. Compute (all estimates)

| Item | V100-hours |
|---|---|
| Phase 0 | ≈ 90–240 (≤ 19% of 3-card capacity) |
| Whole programme | ≈ 1,750–4,070; ≈ 1,535–3,640 with the RULER-16k cut |
| Optional 14B on two cards | + 100–200 |
| Graph build | 0 GPU; ≈ 135–1,620 CPU core-hours over ≥ 3 runs on a ≥ 128 GB host |

Capacity: 3 dedicated cards × 18 weeks at 50% ≈ 4,536 V100-h; half-available ≈ 2,268. The
programme fits dedicated cards; on shared cards it fits only near the low end, and the priority
list in `EXPERIMENTAL_PLAN.md` §2 applies.

## 5. Top feasibility risks

1. **Silent math-kernel fallback** — would invalidate memory and latency results and block 8k+.
   Fix and assertion in §1.
2. **G2a cannot isolate fp16 as written** — released prompts are truncated; paired-arm redesign
   needs a flagged gate change.
3. **Calendar, not GPU-hours, binds Phase 0** — five weeks for harness, oracle, equivalence
   gate, two transfer gates, held-out G3 with nulls and the head arm is tight; nulls and controls
   must not be what gets cut when it slips.
4. **Host RAM** for the census (≥ 128 GB Linux host) — not yet confirmed to exist.
5. **Unverified:** sm_70 support in PyTorch ≥ 2.14 wheels; the fp16 noise floor of single-entry
   KLs; all throughput figures.
