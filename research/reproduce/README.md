# Reproducing the results behind the research reports

This folder maps every **scripted** claim in the research reports to the code that reproduces it, the
exact command, where it runs, what it costs, and the output to expect. Claims that rest on reading
papers, code or released files without a script are listed separately at the end, so it is clear what
this folder does *not* reproduce.

Reports covered: `research/PUBLICATION_STRATEGY.md`, `research/review/FINAL_SUMMARY.md`,
`research/review/S1_…S5_*.md`, `research/KV_CACHE_SOTA.md`, `research/GOODFIRE_ANALYSIS.md`,
`research/NOTES.md`, `configs/gates.yaml`, `configs/data_pools.yaml`.

**Where to run.** Everything runs on the GPU server (`/workspace/cshsi/stark`, isolated venv from
`setup_env.sh`). The CPU checks also run on any machine with Python 3.10+ and internet access.

**One command:** `bash research/reproduce/reproduce_all.sh cheap|gpu|all`, run from the repo root.
- `cheap`: CPU and network checks, a few minutes.
- `gpu`: environment, smoke test, fp16-vs-fp32, oracle dev test and G0. About 1–2 days on 3 V100s, mostly the two KVzip cells.
- `all`: `cheap`, then the data pools, then `gpu`.

Every check below has a **failure control**: a planted fault the check must catch. A check passes only
if its real comparison passes *and* its control fires.

## 1. Claims and how to reproduce them

| # | Claim (where it appears) | Code | Command | Runs on / cost | Expected output |
|---|---|---|---|---|---|
| 1 | **Public leaderboard cells** (KV_CACHE_SOTA §3, gates.yaml G0, FINAL_SUMMARY risk 1). 13 cells: full cache 95.69; EA 75.94 / 45.13; LU-KV + EA 95.06 / 91.83; KVzip 92.80 / 74.37; KVzip+ 93.35 / 74.16; DuoAttention 73.20 / 26.50; DuoAttention on-the-fly 93.71; SnapKV 0.50 hidden 69.66. Plus sub-task values (e.g. LU-KV + EA 0.875: niah_single_3 92.6, cwe 83.26) | `research/review/checks/recompute_leaderboard_cells.py` | `python -I research/review/checks/recompute_leaderboard_cells.py --assert` | CPU, network, ~2 min | `MISMATCHES: []`, `planted control caught: True`, exit 0. Output kept in `recompute_leaderboard_cells.out.txt` (HF Space commit e81fc403a5) |
| 2 | **Goodfire release facts** (GOODFIRE_ANALYSIS, S5 §2.4b, FINAL_SUMMARY risk 3). 1,941 communities; 34 retrieval; coverage 10.3 / 8.7 / 3.3%; copy units 180900 (L23–27, 7 neurons, 135 prompts) and 224555 (main span L17–23, 24 neurons, 43 prompts); 1,842 of 1,941 example prompts cut; base model | `research/reproduce/check_goodfire_index.py` | `python -I research/reproduce/check_goodfire_index.py` | CPU, network, <1 min | every line `OK`, control caught, exit 0 |
| 3 | **Thresholds unchanged unless flagged** (NOTES Stage 5, FINAL_SUMMARY fix 4). All 30 numeric thresholds of gates v1 are unchanged (20) or kept in `retired:` (10) | `research/review/checks/check_gate_thresholds.py` | `python -I research/review/checks/check_gate_thresholds.py .` | CPU, seconds | `unflagged changes: 0`, `CONTROL silent change caught: True` |
| 4 | **Plan documents agree** (NOTES Stage 5). Phase 0 table identical in four places; 8-baseline table; no priority wording; gate names; lead resolutions applied; every added number found in a source | `research/review/checks/check_s5_docs.py` | `python -I research/review/checks/check_s5_docs.py . 7ceba72` | CPU, seconds | `23 checks, 0 failing` (16 checks + 7 controls) |
| 5 | **B0 smoke test on V100** (results/smoke). Efficient attention only; no GQA in SDPA; 8k − 4k memory 1.51 GB; prefill peak 16.48 / 21.00 / 27.04 GB at 4k / 16k / 32k (32k **fails** its 27.0 GB bound); activations finite (max 324). Controls: math kernel fails A1 and OOMs at 8k; unpatched HF gets "No available kernel" | `stark/env/smoke.py`, `run_smoke.sh` | `bash run_smoke.sh` | 1 V100 (≥ 30 GB free), ~5 min | `results/smoke/smoke_report*.json`; same assertion pattern |
| 6 | **fp16 = fp32** (G0 tolerance, NOTES). Same 50 RULER-4k items: 93.47 vs 93.47, 50/50 identical answers → G0 tolerance ±1.0 | `run_fp16_fp32.sh`, `research/reproduce/compare_fp16_fp32.py` | `bash run_fp16_fp32.sh && python research/reproduce/compare_fp16_fp32.py` | fp16 1 V100, fp32 2 V100s, ~10 min | `difference 0.0`, `identical_answers 50/50`, `g0_tolerance 1.0` |
| 7 | **G0 PASS** (results/g0, gates.yaml G0_harness). All 9 leaderboard cells on V100 fp16 within 0.15 points; LU-KV + EA floors met; planted fault (question-visible cell vs hidden reference, 19.21 points off) flagged | `stark/harness/kvpress_eval.py`, `run_g0_v3.sh`, `stark/analysis/g0_check.py` | `bash run_g0_v3.sh && python -m stark.analysis.g0_check --results results/g0 --fp16-fp32-diff 0.0` | up to 6 V100s; ~3–5 h per cell, ~15 h per KVzip cell | `results/g0/g0_check.json` with `"g0_verdict": "PASS"` and the 9 cells in `results/g0/*/metrics.json` |
| 8 | **Oracle works** (results/oracle, NOTES). One synthetic 2k needle prompt; a development test, not a gate. Replay vs HF KL 2.5e-7; replay vs naive recomputation 6.1e-6 (G1 threshold 1e-3); first-order vs 200 exact knockouts Spearman 0.79; baseline 0.02; sign-flip −0.79 | `stark/oracle/replay.py`, `stark/oracle/devtest.py`, `run_oracle_dev.sh` | `bash run_oracle_dev.sh` | 1 V100, ~2 min | `results/oracle/devtest_2k.json`; values match up to GPU nondeterminism |
| 9 | **Data pools** (configs/data_pools.yaml). RULER pools G (seed 1001; 4k / 8k / 16k), D (2002), P reserved (4004 at 4k, 3003 at 16k); 13 tasks × 500 items; disjoint QA question ranges; no context or question overlap; planted duplicate caught; sha256 of every file | `research/reproduce/make_pools.sh`, `stark/harness/build_pools.py` | `bash research/reproduce/make_pools.sh` | server CPU, ~2–3 h | `MANIFEST.json`: 6,500 items per length, `overlap_check_pass: true`, `planted_duplicate_caught: true` |

## 2. Software and data pins

| Item | Version |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct`, snapshot 0e9e39f249a16976918f6564b8830bc894c89659 (gated: needs a Hugging Face token with access) |
| PyTorch / CUDA | 2.6.0+cu124 (supports sm_70 / V100) |
| transformers / kvpress | 5.2.0 / 0.5.5, repo commit 6cf5e324be90ea9cedce66e843699b6dc655c0bd |
| Full environment | `requirements.lock.txt`; `setup_env.sh` builds it |
| RULER | NVIDIA/RULER commit db43f92ff634bbce1c33d1fb15858aec4bba509a |
| KVPress leaderboard data | HF Space `nvidia/kvpress-leaderboard`, commit e81fc403a5 |
| Goodfire release | `static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/index.json` |
| V100 fixes | SDPA `use_gqa_in_sdpa → False`; efficient-only SDPA; fp16 (`stark/harness/kvpress_eval.py`) |

## 3. Not reproduced by a script

Each of these was checked once, by reading a source; there is no script for it.
- **Literature and novelty claims** (S1, NOVELTY_AUDIT). They come from reading papers; the access label for each is in the reports.
- **DuoAttention gate ties** (57 groups exactly 1.0; 234 of 256 ≥ 0.5) and the **LU-KV curve shapes**. Checked by a council agent from the released files (S4 App. D).
- **The SDPA fallback in the PyTorch source** (S3 §1). The lead read the source; item 5's control reproduces the effect on a V100.
- **Venue dates and acceptance rates** (PUBLICATION_STRATEGY). Web sources, not code.
- **Judgements:** the council's novelty score (4/10) and the odds. Not data, so nothing to reproduce.

## 4. Sealed data

G0's per-item predictions on pool P stay on the server, with only their sha256 recorded (G0 carve-out,
`configs/data_pools.yaml`). Re-running item 7 regenerates them. Only the aggregate `metrics.json` files
are in git.
