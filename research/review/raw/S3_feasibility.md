**No GPU access from this machine: this is a paper audit from code and documentation. No number below is a measurement.**

# S3 — Feasibility audit (ML systems): the STARK v2 plan on 3–4 × V100 32 GB

Date: 2026-11-20. Audited: `research/EXPERIMENTAL_PLAN.md` (§0, §2, §9), `research/ARCHITECTURE.md` (B0–B7),
`research/RECOMMENDED_DIRECTION.md` §6 (gates G0–G8). Time-boxed review (~25 min budget, overran slightly).

## Labels

- **[code: path:line]**: read in source fetched in this session. Prefixes:
  - `nc/` = goodfire-ai/neuron-communities `neuron_communities/` at HEAD (fetched 2026-11-20); `nc-root/` = the repo root.
  - `hf/` = huggingface/transformers `src/transformers/` at `main` (fetched 2026-11-20) unless a tag is given.
  - `pt@<ref>` = pytorch/pytorch `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` at that ref.
  - `kvp/` = the local KVPress copy `/tmp/kvp/kvpress-main/kvpress/` (extracted 2026-11-16; commit not recorded in the copy).
- **[data: URL]**: released Goodfire data loaded this session. **[plan: file:line]**: this repo's plan docs.
- **[est]**: my estimate, arithmetic shown.
- **[unverified]**: from memory, not checked this session. Treat it as a hypothesis for the smoke test.

## Sources

**Loaded.**
- Goodfire: the full repo tree (GitHub API), and `tail.py`, `config.py`, `cli.py`, `harvest/{attribution,world}.py`,
  `graph/{census,leiden,hubs,merge}.py`, `eval/{necessity,subspan,span_local,stats,assignments}.py`,
  `data/{manifest,tokens,io,heldout,combine,dedup}.py`, `scripts/run_pipeline.sh`, `README.md`, `pyproject.toml`.
- Released data: `index.json` plus 39 community files (all 34 "retrieval"-class communities, and one each of topic,
  grammar, calibration, lexical and formatting).
- transformers `main`: `models/llama/modeling_llama.py`, `integrations/sdpa_attention.py`, `masking_utils.py`,
  `utils/generic.py`; and `integrations/sdpa_attention.py` at tag v4.56.0.
- PyTorch `sdp_utils.cpp` at main, v2.5.0, v2.7.0, v2.8.0, v2.9.0 and v2.10.0; `sdp_utils_cpp.h` at v2.8.0.
- KVPress (local copy): `pipeline.py`, `attention_patch.py`, `presses/kvzip_press.py`, `presses/kvgrad_press.py`.

**Failed or not fetched.**
- `pytorch/.ci/manywheel/build_cuda.sh` returned HTTP 404. So I could **not** check which current PyTorch wheels still
  ship sm_70 kernels.
- Not fetched: the NVIDIA V100 datasheet. Its peak figures used below are [unverified]: 125 TFLOPS fp16 tensor core
  (SXM2; PCIe 112), 15.7 TFLOPS fp32, 900 GB/s HBM2.
- Not fetched: Sun et al. 2024, "Massive Activations in LLMs".
- The reference-lookup MCP server failed to connect. It was not needed.

**Scratch files**, all outside the repo: downloads in `/tmp/s3audit_{gf,rel,hf}`; parsing scripts in `/tmp/s3audit_scripts`.

**Constants** [est, from the shapes in the brief]:
- Per-layer parameters: q 4096² + k,v 2×4096×1024 + o 4096² + MLP 3×4096×14336 = 218.1 M.
- 32 layers = 6.98 B. Embedding and untied lm_head are 0.525 B each. Total 8.03 B parameters, so the fp16 weights take
  **16.06 GB (14.96 GiB)**.
- KV cache per token = 2×32×8×128×2 B = **131,072 B**.
- A "32 GB" V100 has 32 GiB = 34.4 GB. I take ≈ 33 GB as usable.
- The plan's "≈ 14 GB left after weights" mixes GB and GiB. The real headroom is ≈ 17 GB. The error is in the plan's
  favour.

---

## 0. Answers at a glance

| Q | Answer (one line) | Label |
|---|---|---|
| 1 | RMSNorm upcasts to fp32 and eager attention runs softmax in fp32. The SiLU·up product, the MLP `down_proj` output and the residual stream stay in fp16 with no guard, and that is where "massive activations" would overflow. The risk is unknown for Llama-3.1-8B and must be measured per layer in the smoke test. | code + unverified |
| 2 | The backward runs only through the target row (CachedTail, frozen prefix K/V). One 4,096-token document peaks at ≈ 17–20 GB, so it fits. The built-in full-sequence **crosscheck OOMs** above ≈ 2.3k tokens and must be capped. The default 49,152-token sub-batch is tight (≈ 29 GB). No gradient checkpointing is needed; the batch can be reduced with flags. | code + est |
| 3 | `census.py` is **CPU-only**: dense 14,336² count and float64 null accumulators per layer-pair tile, curveball shuffles in 10 worker processes. That needs ≈ 60–90 GB RAM regardless of prompt count, so "50–100 GB" is right for the defaults. The minimum is ≈ 16–20 GB with 1 worker, at ~10× wall time. It uses 0 V100-hours, not 5–20. | code + est |
| 4 | The released prompts are **cut**: 91.5% of 1,906 checked are the last ≤ 200 characters. All of them already passed the source's tests. G2a can run from released data only as a truncated-context re-test, which confounds fp16 with truncation. It needs an fp32 control arm on the same prompts, or a reconstruction of the corpus positions. | data + code |
| 5 | Unbatched replay is ≈ 40–70 knockouts/s at the mean depth, so the plan's 25–50/s is plausible but conservative. Batching 16–64 variants against one shared frozen K/V gives ≈ 150–350/s. The real risk is the fp16 noise floor on tiny single-entry KLs. | est |
| 6 | **On V100, PyTorch ≤ 2.10 with current HF silently uses the math SDPA kernel for unpadded batch-1 prefill (GQA path). That OOMs at 16k and 32k.** Forcing the non-GQA path or chunking fixes it. With mem-efficient attention: ≈ 21 GB at 16k and ≈ 26 GB at 32k. KVzip (KVPress) does not double the cache. KVgrad fits at 16k and OOMs at 32k. Eager-attention presses are limited to about 6–7k. | code + est |
| 7 | The arithmetic is internally consistent: capacity, phase sums and most unit costs check out. It is most likely wrong on full-size RULER-16k cells (priced at 1,300 samples, reported at 6,500), on the Goodfire harvest as written (≈ 3–5× the budget), and on graph construction (CPU, not GPU). My re-estimate is ≈ 1,800–4,200 V100-h. | est |
| 8 | Decouple G2 from G0/G1, and run G3 first on the **base** model with released communities. Three cards in parallel reach a provisional G2 at end of week 2 and G3 at end of week 4. Move G7/G8 out of Phase 0 and put G6 after G3. | est |

---

## Q1. fp16 on Llama-3.1-8B: overflow/NaN risks and HF mitigations

**What HF does in fp16, from code (transformers `main`):**

| Component | Precision in HF | Source |
|---|---|---|
| RMSNorm | input upcast to fp32; variance, rsqrt and normalisation in fp32; cast back to fp16 **before** the weight multiply | [code: hf/models/llama/modeling_llama.py:62-67] |
| MLP | `down_proj(act_fn(gate_proj(x)) * up_proj(x))` entirely in the model dtype; no upcast, no clamp | [code: hf/models/llama/modeling_llama.py:163-165] |
| Eager attention | QKᵀ matmul in fp16, scaled **after** the matmul; mask added; softmax with `dtype=torch.float32`, cast back | [code: hf/models/llama/modeling_llama.py:193-197] |
| SDPA attention | HF passes q, k, v straight to `F.scaled_dot_product_attention`; no upcast in the wrapper; precision is the kernel's | [code: hf/integrations/sdpa_attention.py:182-191] |
| KVPress fake-key search | upcast to fp32 to avoid fp16 overflow; rescaled into fp16 range | [code: kvp/attention_patch.py:60-73] |
| Goodfire replay | softmax in fp32 (`.float()`), mask constant `finfo(dtype).min` (−65,504 in fp16); the self slot keeps every row finite; KL computed after `.float()` | [code: nc/tail.py:253-257, 275-277, 332, 336-339] |

**Risk points, ranked:**

1. **Residual stream and MLP output** carry no fp16 guard. Llama-family models write "massive activations" (single
   residual dimensions orders of magnitude above the rest, on BOS or delimiter tokens) through the early-layer MLPs.
   - The reported magnitudes for Llama-2-class models are in the hundreds to low thousands. That is inside fp16 range
     (65,504). [unverified: Sun et al. 2024, not fetched]
   - The exposed values are the elementwise product SiLU(gate)·up at the responsible neurons, and the `down_proj` output.
   - RMSNorm is **not** the risk, since it upcasts. But its input must already be finite.
   - Not measured for Llama-3.1-8B.
   - fp16 inference of Llama-3-8B on T4/V100-class GPUs is common practice without widely reported NaNs.
     [unverified]
2. **Attention logits.** In eager mode the raw q·k (before the 1/√128 scale) would need to exceed 65,504, that is a
   post-scale logit above ≈ 5,790. Not a realistic regime. [est]
   - In SDPA the mem-efficient kernel accumulates in fp32. [unverified]
   - A different problem with SDPA on V100 is memory, not precision (Q6).
3. **Gradients (attribution backward).** Goodfire stores |h·g| in fp32 because "gradient products underflow fp16"
   [code: nc/harvest/attribution.py:16; nc/harvest/world.py:6-7]. The gradient itself is computed in the model dtype.
   - The top-5 per layer are by construction the largest products, so fp16 underflow is unlikely to change membership.
     [est]
   - Overflow in the backward of a log-prob is not expected. [est]
   - The plan's "loss scaling" is probably unnecessary. Verify by comparing fp16 and fp32 top-5 sets on ~100 prompts.
4. **Reduced-precision GEMM reductions.** PyTorch's `allow_fp16_reduced_precision_reduction` is on by default, which
   lets cuBLAS reduce in fp16 in some GEMMs. Set it off for the fp16-vs-fp32 comparisons. [unverified]
5. **Goodfire code hard-codes bf16.** `load_model(..., dtype=torch.bfloat16)` [code: nc/tail.py:35-39]. On V100, bf16 is
   emulated (plan §0), so this must be changed to fp16. The K/V byte count assumes 2 bytes, which also holds for fp16
   [code: nc/tail.py:42-46].

**Mitigations if the smoke test finds overflow:**
- Upcast the residual add and `down_proj` output to fp32 in the offending layers via hooks.
- Keep fp16 weights but run the first k layers in fp32. One layer in fp32 is 0.87 GB, so a few layers fit.
- Use fp32 on two cards as the reference.
- Clamping (T5-style) changes the model. Avoid it.

**Smoke-test addition.** Over 50 prompts at 4k and 16k, in fp16 against fp32, log:
- per-layer max |residual|, max |SiLU(gate)·up|, max |q·k|;
- inf/NaN counts;
- logit KL and greedy-answer agreement (already in step 0.0 item 3).

---

## Q2. Goodfire attribution backward at 4k: what is backpropagated, peak memory, batch

**What the code does** [code: nc/harvest/attribution.py:8-13, 125-162]:
1. One **no-grad** full trunk forward over the prefix captures resid_post at layer 0 and the layer-0 neurons
   (`model.model(...)`, :125-136).
2. `CachedTail(split_layer=0).precompute` runs a **second full-prefix forward** over layers 1–31 and captures K/V at
   every tail layer [code: nc/tail.py:162-230].
3. One grad-enabled **single-row** `step_logits` at the target position reads the frozen context K/V
   [code: nc/tail.py:232-290].
4. `torch.autograd.grad` gives dL/dh for all layers at once.

So the backward goes **only through the target row**, not through the prefix. "Memory is that of a single-token row,
whatever the prefix length" [code: nc/harvest/attribution.py:12-13].

Two facts the plan misses:
- **Each target pays two full-prefix forwards.** Targets are separate rows, each with its own prefix `d[:p+1]`
  [code: nc/harvest/attribution.py:113-114]. Prompts are full document prefixes up to the target
  [code: nc/data/manifest.py:3-5], and documents are truncated at 4,096 tokens [code: nc/data/tokens.py:41;
  nc-root/scripts/run_pipeline.sh:58].
- **A naive full-sequence forward+backward runs once per sub-batch** as a crosscheck
  [code: nc/harvest/attribution.py:164-187, 207-210]. It backpropagates through every position and every layer.

**Peak memory, one 4,096-token document, batch 1, fp16** [est]:

| Item | Size | Basis |
|---|---|---|
| Weights | 16.06 GB | 8.03e9 × 2 B |
| Trunk forward | KV cache 0.54 GB + MLP transient 0.35 GB | `model.model()` builds a DynamicCache because `use_cache` defaults from config [code: hf/models/llama/modeling_llama.py:356, 374-375; hf/utils/generic.py:1106-1134]; MLP transient 3 × 4096 × 14336 × 2 B |
| Attention transient | ≈ 0 with mem-efficient; **≈ 2.1 GB if the math kernel is used** (Q6) | 2 × 32 × 4096² × 2 B |
| `precompute` K/V | 0.52 GB captured + 0.52 GB RoPE'd copies | 31 × 4096 × 2048 × 2 B, twice [code: nc/tail.py:181-219] |
| Single-row grad step | < 0.2 GB | 31 layers of one-row activations |
| **Peak, main path** | **≈ 17–20 GB → fits** | |
| **Naive crosscheck at 4,096** | ≈ 26.7 GB saved activations + 3.8 GB returned gradients + 16 GB weights ≈ **46 GB → OOM** | see the tally below |

**Crosscheck tally** [est], saved for backward per token per layer:
- two RMSNorms: 2 × (fp32 copy 16 KB + fp16 output 8 KB) = 48 KB;
- q/k/v input: 8 KB;
- SDPA q, k, v, out: ≈ 20 KB;
- o_proj input: 8 KB;
- MLP: input 8 KB + SiLU input, SiLU output, up output and product, 4 × 28 KB.

That totals ≈ 204 KB, or 6.5 MB per token over 32 layers. The returned gradients cover all positions:
32 × S × 14,336 × 2 B. The largest prefix the check survives is ≈ 2.3k tokens with mem-efficient attention, and
≈ 1.6k if the math kernel is used, since its saved probabilities add 32 × S² × 2 B per layer.

**Default sub-batching** [code: nc/harvest/attribution.py:57-58, 98-112]: `--forward-token-budget 49152`,
`--kv-budget-gb 8`.
- At 49,152 tokens the binding cost is the precompute K/V: captured plus RoPE'd = 2 × 49,152 × 31 × 4,096 B = 12.5 GB.
- Peak ≈ 16.1 + 12.5 + 0.4 (resid) ≈ **29 GB**, against ≈ 33 GB usable. It fits on paper with little margin for
  fragmentation. [est]
- Set `--forward-token-budget` to 16k–24k. Throughput barely changes, because ≥ 2k-token forwards are already
  compute-bound.

**Answers:**
- Gradient checkpointing is **not** needed for the main path.
- The crosscheck must be capped. A one-line change at `attribution.py:207`: pick the check row among prefixes ≤ 2k
  tokens, or disable it. Then check fp16 against fp32 offline.
- The batch can be reduced with the two flags above.

**Cost consequence (feeds Q7)** [est]:
- Per target, 2 prefix forwards ≈ 2 × 2 × 6.98e9 × P FLOPs = 27.9 GFLOP × P.
- At a mean prefix P = 2k: 56 TFLOP, ≈ 0.9–1.4 s at 40–60 TFLOPS achieved.
- 200k targets ≈ 50–78 V100-h; 500k ≈ 125–195 V100-h. The plan budgets 15–50.
- **Fix: share the prefix across targets of one document.** Run one trunk and one precompute per document, then batch
  the single-row replays with per-row `context_valid = positions < t`.
- This is exact, because K/V at positions < t do not depend on later tokens (causal). The `context_valid` mechanism
  already exists [code: nc/tail.py:205-208].
- With ~10 targets per document, the harvest falls to ≈ 6–40 V100-h, and the plan's bracket becomes plausible.

---

## Q3. Graph construction memory (`graph/census.py`)

**What it holds** [code]:
- **CPU only**: numpy, scipy.sparse and multiprocessing; no torch import [code: nc/graph/census.py:28-37]. The
  pipeline labels it CPU [code: nc-root/scripts/run_pipeline.sh:105-111].
- One tile per (layer A ≤ layer B) pair over `LAYER_TILE = (0, 29)` gives **465 tiles**
  [code: nc/config.py:33; nc/graph/census.py:52-55].
- The kept rows of the two layers are stacked into one CSR (int32 indices) [code: nc/graph/census.py:58-66, 175-188].
- **Observed counts are dense**: `(S.T @ S).toarray()` on a diagonal tile, `(Sa.T @ Sb).toarray()` on a cross tile.
  That is 14,336 × 14,336 float32 = **0.82 GB** [code: nc/graph/census.py:69-75, 192].
- **Null**: 20 curveball replicates of the binary prompt × neuron matrix (every row keeps its count, every column its
  frequency) [code: nc/graph/census.py:84-119; nc/config.py:30].
  - They run in a `Pool` of `--workers` processes, default 10 [code: nc/graph/census.py:144-145, 194-199;
    nc-root/scripts/run_pipeline.sh:46].
  - Each worker accumulates **float64** sum and sum of squares, 1.64 GB each, plus temporaries
    [code: nc/graph/census.py:122-132].
- The main process accumulates float64 `total`/`total_sq` and computes mean, std and z in float64
  [code: nc/graph/census.py:196-204].

**Estimate for 200k–500k prompts × 30 layers × top-5** [est]:
- The sparse inputs are tiny: n × 10 slots × 4 B = 8–20 MB per tile. **Memory does not depend on the prompt count.**
  It is set by the dense d×d arrays.
- Per worker: tot + tot_sq (3.3 GB) + Cn (0.82) + `Cn.astype(float64)**2` temporaries (3.3), so ≈ 5–7.5 GB. Add
  3.3 GB of pickled results in flight on return.
- Main process: C + total + total_sq + an incoming result + z temporaries, so ≈ 8–11 GB.
- With 10 workers that is **≈ 60–90 GB host RAM**. The plan's "50–100 GB" is **correct for the defaults**.
- **Minimum feasible**: `--workers 1`, ≈ 16–20 GB, at ~10× the wall time per tile. Patching the accumulators to
  float32 (counts to int32/int64) roughly halves every figure.
- **VRAM: none.** The plan's "5–20 V100-h" for graph construction is a category error. It should be CPU-hours.

**Time** [est]:
- One replicate = 20 curveball sweeps over 2–5 M slots (stable argsort plus lexsort per sweep, ≈ 0.7–1.5 s), plus a
  sparse product and float64 accumulation (≈ 3–5 s). That is ≈ 15–40 s.
- 465 tiles × 20 replicates ≈ **40–110 CPU core-hours**: ≈ 4–11 wall-hours on 10 workers, or ≈ 40–110 on 1.
- Leiden (CPM, igraph + leidenalg [code: nc/graph/leiden.py:59-69]) at 3 gammas, instead of the 15-gamma default
  [code: nc/config.py:35], on a graph this thin: "< 1 CPU-h" is plausible.

**Statistical caveat** (not memory, but it decides whether discovery yields anything) [est]:
- `C_MIN = 5`, `Z_STORE = 6` and `CPM_EDGE_Z = 8` [code: nc/config.py:28-34] were set for 10 M training prompts
  [code: nc-root/scripts/run_pipeline.sh:38-40].
- The median released community explains 102 prompts (index.json, below). At 500k prompts the same community would
  co-occur in ≈ 102 × 0.05 ≈ 5 prompts, right at `C_MIN`.
- Targeted (context-necessary) sampling enriches the relevant communities, but the graph is ~20× thinner than the
  source's. Expect few and small communities. Pre-register what counts as a usable yield.

---

## Q4. Released community prompts: full or truncated? Can G2a run from released data?

**Released data** [data: https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/index.json and
`.../communities/<id>.json`]:
- **index.json**: 1,941 communities.
  - Stats: `coverage_any` 10.3%, `prompts_explained` 406,762.
  - Classes: calibration 786, lexical 661, formatting 211, grammar 201, topic 48, **retrieval 34**.
  - `layer_min` is concentrated in layers 21–29.
  - The per-community `example` has fields `prompt, cut, next, base, ablated`. **`cut: true` in 1,842 / 1,941.** The
    prompt length is ≤ 200 characters (median 200).
- **communities/<id>.json** ("format": "compact-v2"): up to 100 prompts per community.
  - Fields: `id`, `t` (text), `x`, `c` (present = 1 when cut), `f` (following text), `n`/`s`/`l` (necessity,
    sufficiency and layer-necessity KL), `b`/`a`/`o` (top-3 base, ablated and "only" predictions as indices into a
    per-file `tokens` table).
  - **`x` is the corpus next token, not the target.** The prompt is `t` alone, and the target position is the last
    token of `t`. Evidence from 20 prompts in each of two files:
    - `f` starts with `x` in 40/40.
    - The model's top-1 prediction `tokens[b[0][0]]` equals `x` in 20/20 for 224285, a recall community with
      p ≈ 0.98, but only 7/20 for 228121, a grammar community.
    - The index example has the matching `next` field.
    - A run on `t`+`x` would test the wrong position.
  - No document or position field. Ids are opaque, e.g. `p6255851`; the largest seen is 8,863,068. That is consistent
    with an index into a 10 M-prompt manifest; the default evaluation split is held-out
    [code: nc-root/scripts/run_pipeline.sh:38-44]. This reading is an inference.
- My parse of 39 files (all 34 retrieval-class plus one of each other class), 1,906 prompts:
  - **1,744 (91.5%) cut.** Cut `t` is 109–200 characters, median 200. Uncut `t` has median 76 characters: these are
    short documents.
  - **All 1,906 pass all three thresholds** (n ≥ 0.7, s ≤ 0.2, l ≥ 0.7; min n = 0.702). The prompts were selected on
    passing.
  - Σ min(100, n_prompts) over the index = **148,052** listed prompts. [est, from index.json]

**The source tests ran on full prefixes:**
- Prompt = document prefix up to and including the target [code: nc/data/manifest.py:3-5].
- Documents are up to 4,096 tokens [code: nc/data/tokens.py:41].
- Necessity and subspan re-run the full prefix (`world.toks_kept(p)` → `Trunk.clean` → `model.model(...)`)
  [code: nc/eval/necessity.py:104-110; nc/eval/subspan.py:91-95; nc/tail.py:316-333].
- `CONTEXT_TOKENS = 64` is used only for dedup windows, not to truncate prompts
  [code: nc/config.py:20; nc/data/dedup.py:33; nc/data/heldout.py:30].

**Consequence for G2a:**
- It *can* run from released data, but only on ≈ 40–50-token suffixes. 200 characters ≈ 40–50 Llama-3 tokens. [est]
- Two confounds:
  - **Truncation.** The model state differs from the source's. This hits hardest exactly on context-reading
    ("retrieval") communities.
  - **Selection.** Every listed prompt passed, so even a same-precision re-test will pass less than 100%: regression to
    the mean near the 0.7 / 0.2 thresholds.
- A G2a failure would therefore not show that "fp16 is unsafe".

**Fix (cheap)** [est]:
- Run a 2-arm test on the *same* truncated prompts: fp16 against fp32. fp32 needs 2 cards; use a stratified subset of
  ≈ 20–40k prompts.
- Define G2a's pass relative to the fp32 arm, e.g. fp16 pass rate ≥ fp32 pass rate − 5 points.
- Use the released `b` top-3 to tag "context-preserved" prompts: truncated top-1 = released top-1, |Δp| ≤ 0.1. Report
  G2a on that subset too.
- Cost: ≈ 148k prompts × (one ~45-token forward + ~3 single-row tail replays) at ≈ 30–60 ms each ≈ **1.5–3 V100-h**
  for the fp16 arm.
- **Exact source conditions need the original corpus positions.** They are reconstructible in principle, on CPU only:
  re-run the `tokens`, `sample`, `dedup`, `heldout-dedup` and `combine` stages with the published corpora, document
  counts and seeds [code: nc-root/scripts/run_pipeline.sh:35-41, 57-92], then map ids to (document, position).
  - Every reconstructed prompt can be validated by string-matching the released `t` against the tail of the
    reconstructed prefix, and `x` against the next corpus token.
  - Even without a reconstruction, re-tokenising the cut `t` may not reproduce the original token boundaries at its
    start. Use agreement of the model's top-1 with the released `b` as the per-prompt check.
  - Risk: dataset revisions are not pinned [code: nc-root/scripts/run_pipeline.sh:59-64], and the token stage uses
    streaming shuffle with a buffer [code: nc/data/tokens.py:55-56], so the reconstruction may drift.
- G2b (Instruct) inherits the same caveat.

---

## Q5. Oracle throughput: single-entry knockouts at 8k, 16 target tokens, cached-prefix replay

**Set-up.**
- Prefill the 8k context once and keep its K/V: 8,192 × 131,072 B = 1.07 GB.
- A knockout removes entry (i, ℓ, g). Only target-token computation at layers ≥ ℓ changes, so the replay starts at ℓ
  from the cached clean target hidden states (16 × 4,096 × 2 B per layer, negligible) and runs layers ℓ..31 plus
  lm_head for the 16 target tokens.

**FLOPs per replay** [est]:
- Linear: 2 × 16 × 218.1 M = 6.98 GFLOP per layer. lm_head: 2 × 16 × 0.525 B = 16.8 GFLOP.
- Attention: (QKᵀ + AV) = 2 × 2 × 16 × 8,192 × 4,096 = 2.15 GFLOP per layer.
- Full depth (ℓ = 0): 32 × 9.13 + 16.8 ≈ **309 GFLOP**. Mean depth (ℓ uniform, 16.5 layers): ≈ **167 GFLOP**.

**Memory traffic per replay, unbatched** [est]:
- Weights 436 MB per layer + KV 33.5 MB per layer (8,192 × 4,096 B) + lm_head 1.05 GB.
- Full depth ≈ 16.1 GB, about 20 ms at ~800 GB/s achieved. Mean depth ≈ 8.8 GB, about 11 ms.
- Add ≈ 3–5 ms of kernel-launch overhead: 32 layers × ~12 kernels × ~10 µs.
- Result: **≈ 40 replays/s at full depth and ≈ 60–70/s at the mean depth.** The plan's **25–50/s is plausible**, and
  conservative for an unbatched implementation.

**Batching that makes it fast** [est]:
- Put B variants in one replay that shares the frozen context K/V. Each variant's knockout is an additive −inf bias on
  one key of one KV group at one layer; no K/V copies.
- Arithmetic intensity ≈ 16·B FLOP/byte of weights. The V100 ridge is ≈ 125e12 / 900e9 ≈ 139 [unverified spec], so
  replays are compute-bound from B ≈ 9.
- At 40–60 TFLOPS achieved: ≈ 2.8–4.2 ms per variant at mean depth (**≈ 240–360/s**), ≈ 5–8 ms at full depth
  (≈ 130–190/s).
- Group the variants by layer ℓ so each batch starts at one layer.
- Memory per batch at B = 64: scores 64 × 32 × 16 × 8,192 × 2 B = 0.54 GB, plus the fp32 softmax copy 1.07 GB, per
  layer, transient. That fits.
- 1 M knockouts ≈ **1–2 V100-h batched**, against the plan's 6–12 h.

**Caveats:**
1. **fp16 noise floor.** Single-entry KLs are often tiny. Measure the KL of an empty-mask replay against the clean
   logits, using the same batch shape. Batched and unbatched kernels are not bitwise equal.
   - Goodfire's bit-for-bit claim (`step_logits` vs `ModelTail`) [code: nc/tail.py:18-19] was made in bf16 on their
     hardware.
   - G1's Spearman ≥ 0.7 is meaningless if the effects being ranked sit below the floor.
2. **If G1 or G2a force an fp32 tail**, the V100's fp32 peak (15.7 TFLOPS, no tensor cores [unverified spec]) makes
   replays ≈ 5–8× slower, ≈ 30–60/s batched.
3. Entries per 8k context = 8,192 × 32 × 8 = 2.1 M, so "1 M knockouts" is a sample. The sampling design (stratified by
   layer and distance) matters more than throughput.

---

## Q6. Context limits: prefill, chunking, last-position logits, KVzip, KVgrad; which baselines OOM

### 6.1 Critical V100 finding: SDPA silently falls back to the math kernel on the GQA path

**The chain of facts** [code]:
1. **Flash attention needs sm80–sm121.** The V100 is sm70 [code: pt@main:493-538].
2. **The mem-efficient kernel runs on sm50–sm121** [code: pt@main:550-598], with fp16/fp32 only below sm80
   [code: pt@main:1251-1252, 1329-1333].
3. **The mem-efficient kernel rejects GQA** (unequal q/kv head counts) in every release checked:
   `check_batch_size_and_num_heads_dense<false /*supports_grouped_query_attention=*/>` at
   [code: pt@v2.5.0:709; pt@v2.7.0:761; pt@v2.8.0:778; pt@v2.9.0:830; pt@v2.10.0:875]. GQA support exists only on
   `main` [code: pt@main:1300-1301]; I did not determine the first release that has it.
   - The template body confirms it: with `supports_gqa = false`, unequal head counts (32 q vs. 8 kv) `return false`
     [code: pytorch v2.8.0 `aten/src/ATen/native/transformers/sdp_utils_cpp.h`:376-429, esp. 411-412 and 416-428].
4. **Backend priority is cuDNN → flash → efficient → math** [code: pt@main:1336-1376].
5. **HF passes `enable_gqa=True` whenever no attention mask is passed**:
   - [code: hf/integrations/sdpa_attention.py:42-51, 118-120] on main;
   - [code: hf@v4.56.0 integrations/sdpa_attention.py:29-40] for torch ≥ 2.5;
   - the v4.56.0 comment itself notes that with a mask "it will fall back to the math kernel".
6. **HF drops the mask** for unpadded inputs when q_len == kv_len (prefill) or q_len == 1 (decode)
   [code: hf/masking_utils.py:252-292].
7. **KVPress prefills the whole context in one unchunked call**, `self.model.model(input_ids=context_ids, ...)`
   [code: kvp/pipeline.py:211-221].

**Consequence** [est, from the code chain above]. On a V100 with any PyTorch from 2.5 to 2.10, batch-1 KVPress prefill
runs SDPA's **math** kernel. That kernel materialises (1, 32, S, S) scores and probabilities:
- 2 × 32 × S² B each;
- 2.1 GB at 8k (× ~2 with probabilities);
- **17.2 GB at 16k → OOM**;
- **68.7 GB at 32k → OOM**.

It is also slow. Nothing warns. This contradicts the plan's "16k expected to fit; 32k possible with chunked prefill"
unless it is fixed.

**Fixes** (any one):
- Monkey-patch `transformers.integrations.sdpa_attention.use_gqa_in_sdpa` to return False. HF then uses `repeat_kv`,
  which costs 2 × S × 4,096 × 2 B per layer transient (0.27 GB at 16k, 0.54 GB at 32k), and the mem-efficient
  kernel.
- Or pass an explicit mask. Chunked prefill always has one, because q_len ≠ kv_len.
- In the smoke test, run under `torch.nn.attention.sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])` so a fallback
  **errors**, and record `torch.__version__`, the transformers version and `torch.cuda.get_arch_list()`.

Whether current PyTorch wheels still include sm_70 is unknown: the source check failed, see Sources.
Do not set `TRANSFORMERS_SDPA_FORCE_GQA` [code: hf/integrations/sdpa_attention.py:43-44]: it forces the bad path.

### 6.2 Peak memory, batch 1, fp16, mem-efficient kernel, no full-vocab logits [est]

Formula: weights 16.06 GB + KV (131 KB × S) + per-layer transient ≈ 150 KB × S_chunk + `repeat_kv` 16 KB × S.
- The 150 KB per token is the MLP's three 28 KB tensors plus residual and norm copies, including the fp32 RMSNorm
  temporaries.
- The `repeat_kv` term applies only with the fix above.

| Context | Unchunked | Chunked (4k chunks) | If the math fallback is not fixed |
|---|---|---|---|
| 4k | ≈ 17.2 GB | — | ≈ 19 GB |
| 8k | ≈ 18.5 GB | ≈ 17.8 GB | ≈ 23–27 GB (fits, slow) |
| 16k | ≈ 21 GB (plan: 22–28 ✓, slightly conservative) | ≈ 19 GB | **OOM** (≥ 34 GB) |
| 32k | ≈ 26 GB (fits) | ≈ 21.5 GB | **OOM** |

**Logits.** KVPress computes logits only for question and answer tokens (`logits_to_keep=1`)
[code: kvp/pipeline.py:298-302], and prefill uses the base model without lm_head [code: kvp/pipeline.py:218-221].
- A full `CausalLM` forward over the context would add S × 128,256 × 2 B: 4.2 GB at 16k, 8.4 GB at 32k, and double
  that if upcast for a loss.
- Our own oracle and harness code must use `model.model(...)` or `logits_to_keep`
  [code: hf/models/llama/modeling_llama.py:439, 470].

### 6.3 Methods that need extra memory [est unless marked]

| Method | Mechanism | 16k | 32k |
|---|---|---|---|
| Score-only presses (SnapKV, Expected Attention, KeyDiff, Knorm, TOVA, StreamingLLM, PyramidKV, …) | one prefill + small score tensors (not checked press by press) | fits (with the 6.1 fix) | fits (with the fix) |
| **KVzip (KVPress)** | replays the context in 2,048-token chunks [code: kvp/presses/kvzip_press.py:47-55, 177-203]; after each layer the cache is reset to the original context [code: kvp/presses/kvzip_press.py:147-176, 361]; explicit cross-attention weights (1, 8, 4, ~2.1k, ~4.2k) ≈ 0.56 GB fp16 [code: kvp/presses/kvzip_press.py:286-308] | fits: extra ≈ one chunk, **not 2× cache** | fits (≈ 27 GB) |
| **KVgrad (KVPress)** | forward + backward per 256-token chunk against the read-only full cache, `use_cache=False` [code: kvp/presses/kvgrad_press.py:109-116, 150, 166-181] — not a backward over the whole context. The replay has a mask (q_len ≠ kv_len), so HF uses `repeat_kv` and SDPA **saves the expanded context K/V for backward**: 2 × S × 4,096 × 2 B per layer | ≈ 16.1 + 2.15 + 8.6 (saved K/V) + ≈ 2 (chunk activations) ≈ **29 GB, fits narrowly** | ≈ **40 GB → OOM**; needs 2 cards (layer split) or a GQA-aware kernel |
| ObservedAttentionPress (H2O), KVComposePress (temporarily) | eager attention [plan: EXPERIMENTAL_PLAN.md:23]: fp16 scores + masked copy + fp32 softmax ≈ 8 B × 32 × S² per layer, transient [code: hf/models/llama/modeling_llama.py:193-197] | **OOM** | OOM |
| ↳ at 4k / 8k | 4.3 GB / 17.2 GB transient | 4k fits; **8k ≈ 35 GB, OOM**; limit ≈ 6–7k | |
| Goodfire attribution | main path fits at 4k; crosscheck OOM above ≈ 2.3k (Q2) | n/a (≤ 4k docs) | n/a |
| Oracle B3 | prefill + batched 16-token replays (Q5) | fits with batch ≈ 16–32 | fits with small batches |
| Behavior-Preserving KV / fork B | no code to read | not assessed | not assessed |

I did not check whether KVPress's ObservedAttention retains every layer's attention matrix
(`output_attentions=True`). If it does, all 32 matrices are held at once and it OOMs already at 4k
(32 × 1.07 GB ≈ 34 GB). Check this.

---

## Q7. Compute budget vs. 18 weeks

**Internally consistent** [est, re-derived]:
- **Capacity:**
  - 3 cards × 18 weeks × 168 h × 0.5 = 4,536.
  - 4 cards = 6,048.
  - Shared = 2,268.
  - All match [plan: EXPERIMENTAL_PLAN.md:273-277].
- **Phase sums:** 150 + 250 + 650 + 600 = 1,650, and 300 + 600 + 1,300 + 1,300 + 200 (optional 14B) = 3,700. Both
  match [plan: EXPERIMENTAL_PLAN.md:293-302].
- **RULER-4k per sample, 2–3.5 s:**
  - Prefill 2 × 6.98e9 × 4,096 + causal attention 2 × 4,096² × 4,096 × 32 ≈ 57 + 4.4 TFLOP ≈ 1.0–1.5 s at 40–60 TFLOPS.
  - Decoding ≈ 50 tokens × ≈ 25 ms.
  - Total ≈ 2.3–2.8 s. ✓
- **RULER-16k, 1,300 samples = 3–6 h, i.e. 8.3–16.6 s per sample:**
  - Prefill ≈ 229 + 70 TFLOP ≈ 6–8 s (mem-efficient attention on V100 is slower than the GEMMs).
  - Decoding ≈ 2 s.
  - Total ≈ 8–10 s. ✓
- **The 1 M-knockout unit** matches 25–50/s. Batched it is ≈ 5× cheaper (Q5).

**Where it is most likely wrong** [est]:

1. **Full-size RULER-16k cells are priced at the sweep size.**
   - §4.1 says reported cells use 6,500 samples [plan: EXPERIMENTAL_PLAN.md:121], and §8.4 asks for full-size RULER-16k
     at two budgets for the main methods [plan: EXPERIMENTAL_PLAN.md:224-226]. §9.2 prices RULER-16k only at 1,300
     samples [plan: EXPERIMENTAL_PLAN.md:289].
   - A full-size 16k cell is 5 × 3–6 = **15–30 V100-h**. 12 methods × 2 budgets = 24 cells, so **360–720 h for
     RULER-16k alone**.
   - Re-derived Phase 2:
     - sweep 100 runs × 0.7–1.3 h, × 1.2–1.3 for replay methods ≈ 90–170;
     - full-size cells 24 × (3.5–6.5 + 15–30 + 5–10) = 564–1,116;
     - replay- and gradient-method multipliers (KVzip ≈ 2×; KVgrad ≈ 3–6× at 16k) ≈ +20–50%;
     - controls ≈ 20–40.
   - Total ≈ **800–1,900 h, against the plan's 650–1,300.**
2. **Goodfire harvest as written: ≈ 50–195 V100-h per model, against 15–50** (Q2). The prefix-sharing fix brings it to
   ≈ 6–40.
3. **Graph construction: 0 GPU-h.** It is ≈ 40–110 CPU core-hours and 60–90 GB RAM (Q3). It must be scheduled on a
   CPU host with that RAM.
4. **Context-necessary screening is over-priced.** "One masked replay per candidate position" (10–30 V100-h) can be
   replaced by **two forwards per document**: full causal, and banded causal with width Δ. The banded mask reproduces
   the masked-distant-context computation at every layer for every position at once.
   - Cost ≈ 2 × 57 TFLOP per 4k document ≈ 2–3 s.
   - 10 M candidate positions (≈ 2.5–5k documents) ≈ **2–4 V100-h**.
   - Banded masks go through mem-efficient SDPA with an explicit mask.
5. **fp32 contingencies are unpriced.** Any stage that G0's fp16-vs-fp32 check or G2a pushes to fp32 needs 2 cards and
   runs ≈ 5–8× slower.
6. **Calendar, not V100-hours, binds Phase 0.** Weeks 1–5 ask for B0, B1, B2-core, B3, B4-released, the B5 pilot, B7
   gates and the Behavior-Preserving re-implementation. Phase 0's 150–300 V100-h is plausible. Its engineering load is
   not.

**Re-estimate:**
- ≈ 1,800–4,200 V100-h, plus 100–200 for the optional 14B.
- 3 dedicated cards (4,536): it fits only if Phase 2 lands near its lower half.
- 3 shared cards (≈ 2,300): it does not fit unless full-size RULER-16k is limited to the top ~3 methods, with the rest
  at 1,300 samples. That saves ≈ 250–500 h.

---

## Q8. Reduced critical path to the G2 (transfer) and G3 (concentration) decisions

### Dependencies (what G2 and G3 actually need)

**G2a and G2b need:**
- B0 (fp16 model loads);
- the released-dictionary loader;
- Goodfire's target-only community ablations (`Trunk`/`CachedTail`) [code: nc/tail.py:293-333], switched to fp16.

They do **not** need the harness (B1), G0 or the KV oracle (B3/G1). They can start in week 1.

**G3 needs:**
- (i) a community set;
- (ii) B3 replay with `restore()` and per-(layer, group) masks, and G1's correctness check;
- (iii) the B5 pilot (value-side read-path attribution, long-range share);
- (iv) baseline keep-sets from KVPress `score()` outputs, with no generation.

It needs G0 only in the weak sense that the keep-sets should come from presses whose G0 cell passed.

**De-risking reorder:** run G3 first on the **base** model with the **released** communities. That is the dictionary's
native model, so the programme-level falsification test does not wait for G2b. Repeat on Instruct after G2b passes.
If G2b < 30%, the Instruct version waits for targeted discovery in Phase 1.

### Week-by-week, 3 cards (A, B, C) plus a CPU host

fp32 reference runs need two cards; batch them into one window.

| Week | Card A | Card B | Card C | CPU host |
|---|---|---|---|---|
| 1 | **B0 smoke test** (days 1–2): SDPA backend assertion and the GQA patch (Q6); prefill peak at 4k–32k; fp16 activation stats (Q1); Goodfire replay and attribution at 4k with the crosscheck capped (Q2); knockouts/s at 8k (Q5). Then start B3 `CacheReplay`. | G2a set-up: fp16 loader patch (`tail.py:37`); tokenise the released `t` only (the target is its last token; `x` is the next corpus token); fp16 base run over ≈ 148k prompts (≈ 2–3 h). | KVPress pinned; B1 skeleton; first G0 cell (full cache, RULER-4k). | Download all 1,941 community files (≈ 80 MB [est]); unit tests for B3 on a 2-layer Llama config. |
| 1 (days 4–5) | **A+B jointly:** one fp32 window for G0's 50-sample fp16-vs-fp32 check *and* G2a's fp32 arm (≈ 20–40k stratified prompts). | ↑ | G0 cells continue. | |
| 2 | B3 + **G1**: replay vs. naive recompute (KL diff < 1e-3); fp16 noise floor; first-order map vs. sampled exact knockouts on ≈ 50 contexts. | **G2a decision** (relative to the fp32 arm, with the context-preserved subset); then **G2b** (Instruct, fp16, same prompts) → **G2b decision by end of week 2**. | G0 cells 2–6 (≈ 25–50 V100-h, about 1–2 card-days) → **G0 decision**. | If G2b < 30% looks likely: start targeted-discovery prep (tokens corpus). |
| 3 | Oracle on ≈ 120 contexts (**base model**), RULER-4k needle and aggregation sub-tasks plus plain documents ≤ 8k: first-order maps and stratified exact knockouts. | **B5 pilot** on base: value-side read-path attribution from context entries to released community neurons; long-range share; context dependence. | B2 keep-sets (Expected Attention, SnapKV, KVzip, KeyDiff at R = 0.75 / 0.875) on the oracle contexts; G4 realised-attention keep-sets. | |
| 4 | **A+B: G3 on base.** (i) Share of long-range attribution in the top-10% communities; (ii) Rec_f restore on the baselines' failures → **provisional G3 decision, end of week 4**. | ↑ | **G4** (routing ceiling, question hidden, 75% removed). | Census and Leiden dry run on a small world if discovery is coming. |
| 5 | G3 confirmation on 300 contexts; on Instruct if G2b passed. | ↑ | G5 pilot **only if** G3 and G4 pass. | |
| 6–7 | G6 after the Behavior-Preserving re-implementation (only if G3 passed). | | | |

### What to cut or reorder

1. **Move G2a and G2b to weeks 1–2**, in parallel with G0. They share no code with the harness or the KV oracle.
2. **Run G3 on base first**, and decide provisionally on ≈ 120 contexts (confirm on 300). This needs the Q4 caveat
   fixed: G2a relative to fp32.
3. **G0 gates end-task claims, not the analysis gates.** The plan says "G0 blocks everything"
   [plan: EXPERIMENTAL_PLAN.md:381]. Relax that for G1–G3, which are teacher-forced KL measurements.
4. **Take G7 and G8 (H6, H8) out of Phase 0.** No fork decision depends on them; defer them to Phase 1 or drop them.
   Run **G6 after G3**: it needs the Behavior-Preserving re-implementation, the largest engineering item in Phase 0.
5. **Code changes before any Phase 1 discovery:**
   - fp16 loader;
   - crosscheck cap;
   - prefix sharing in the harvest;
   - banded-mask screening;
   - census `--workers` sized to RAM, or float32 accumulators.
6. **Phase 2:** full-size RULER-16k only for the top ~3 methods; the rest at 1,300 samples (Q7).
7. **Pre-register G3's denominator.**
   - The released dictionary explains 10.3% of prompts, and only 34 of 1,941 communities are retrieval-class
     [data: index.json].
   - "Share of long-range attribution carried by the top 10% of communities" must state whether the denominator is all
     long-range attribution or only the part attributable to *any* community.
   - Otherwise G3 can fail on dictionary coverage rather than on the hypothesis.

---

## Top feasibility risks (ranked)

1. **Silent math-kernel SDPA on V100** (Q6). With PyTorch 2.5–2.10 and current HF, unpadded batch-1 prefill takes the
   GQA path, which OOMs at 16k and 32k and is slow at 8k. The plan's context limits hold only with the fix (force
   `repeat_kv` or chunk), and the smoke test must assert the backend.
2. **G2a cannot isolate fp16 as designed** (Q4). The released prompts are ≤ 200-character suffixes of ≤ 4,096-token
   prefixes, and every one already passed. It needs an fp32 arm and a relative criterion, or a CPU-only reconstruction
   of the corpus positions.
3. **Budget and discovery yield** (Q2, Q3, Q7).
   - Phase 2 under-prices full-size RULER-16k by ≈ 300–600 h.
   - The Goodfire harvest as written costs ≈ 3–5× its budget; prefix sharing is required.
   - Graph construction is a 60–90 GB-RAM CPU job.
   - At 200k–500k prompts the co-occurrence graph is ~20× thinner than the source's, so targeted discovery may yield
     few communities.
