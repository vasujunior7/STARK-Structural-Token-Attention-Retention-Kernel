#!/bin/bash
# Reproduce every scripted result behind the research reports, in order. Run on the GPU server from the
# repo root (see README.md for what each step reproduces, its expected output and its cost).
#   bash research/reproduce/reproduce_all.sh [cheap|gpu|all]
#   cheap = CPU/network checks only (minutes); gpu = smoke, fp16/fp32, oracle dev test, G0 (~1-2 days on
#   3 V100s, dominated by the two KVzip cells); all = cheap + pools + gpu.
set -e
MODE=${1:-cheap}
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
R=research/reproduce
step() { echo; echo "=== $*"; }

if [ "$MODE" = cheap ] || [ "$MODE" = all ]; then
  step "1. KVPress leaderboard cells recomputed from raw metrics.json (13 cells, asserted)"
  python -I research/review/checks/recompute_leaderboard_cells.py --assert
  step "2. Goodfire release facts (1,941 communities, 34 retrieval, copy units, coverage)"
  python -I $R/check_goodfire_index.py
  step "3. Gate thresholds: every v1 threshold unchanged or retired in the current gates.yaml"
  python -I research/review/checks/check_gate_thresholds.py "$ROOT"
  step "4. Plan-document consistency (Phase 0 table, baselines, wording, gate names, provenance)"
  python -I research/review/checks/check_s5_docs.py "$ROOT" 7ceba72
fi

if [ "$MODE" = all ]; then
  step "5. Data pools G / D / P-reserved (CPU, ~2-3 h)"
  bash $R/make_pools.sh
fi

if [ "$MODE" = gpu ] || [ "$MODE" = all ]; then
  step "6. Environment (isolated venv: torch 2.6.0+cu124, transformers 5.2.0, kvpress 0.5.5)"
  [ -d .venv ] || bash setup_env.sh
  . .venv/bin/activate
  [ -d /workspace/cshsi/kvpress ] || git clone -q https://github.com/NVIDIA/kvpress.git /workspace/cshsi/kvpress
  git -C /workspace/cshsi/kvpress checkout -q 6cf5e324be90ea9cedce66e843699b6dc655c0bd
  python -m pip install -q -e "/workspace/cshsi/kvpress[eval]"
  step "7. B0 smoke test + its two failure controls"
  bash run_smoke.sh
  step "8. fp16 vs fp32 on 50 RULER-4k items"
  bash run_fp16_fp32.sh && python $R/compare_fp16_fp32.py --root results/fp16_fp32
  step "9. Oracle development test (replay vs HF, replay vs naive, first-order vs exact knockouts)"
  bash run_oracle_dev.sh
  step "10. G0: nine leaderboard cells on V100 fp16, then the verdict"
  bash run_g0_v3.sh
  python -m stark.analysis.g0_check --results results/g0 --fp16-fp32-diff 0.0
fi
echo; echo "REPRODUCE_${MODE^^}_DONE"
