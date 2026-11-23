#!/bin/bash
# G1b_oracle_equals_harness (configs/gates.yaml v2.4.2). Runs on the GPU server only.
#   MODE=smoke  (default): tier 1 on 2 items + tier 2 on 1 context-necessary item of 3 tasks -> results/g1b_smoke
#   MODE=full : tier 1 (1 item per task) + tier 2 (16 context-necessary items per task, 13 tasks) -> results/g1b
#               The full run waits for the owner's values: anchor tolerance (R45) and the context-necessary
#               definition, plus tau rows and the fault-precondition reading. Without ANCHOR_KL_MAX / ANCHOR_ARGMAX_MIN /
#               CN_APPROVED / TAU_ROWS / FAULT_READING the aggregate is UNEVALUABLE.
# Shards over free GPUs with stark/env/wait_gpu.sh (one shard per GPU; tier-2 shards split the 13 tasks).
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
MODE=${MODE:-smoke}
if [ "$MODE" = smoke ]; then
  OUT=results/g1b_smoke; T2ARGS="--tasks niah_single_3,niah_multikey_3,qa_1 --quota 1"; T1ARGS="--tasks niah_single_3,qa_1 --tier1_per_task 1"
  N=${NSHARDS:-1}
else
  for v in ANCHOR_KL_MAX ANCHOR_KL_MAX_TIER1 ANCHOR_ARGMAX_MIN CN_APPROVED TAU_ROWS FAULT_READING; do
    if [ -z "${!v}" ]; then echo "MODE=full refuses to start: owner value $v is unset (R45: anchor tolerance before the run)"; exit 2; fi
  done
  OUT=results/g1b; T2ARGS=""; T1ARGS="--tier1_per_task 1"
  N=${NSHARDS:-4}
fi
mkdir -p logs/g1b
stark/env/wait_gpu.sh 10 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.oracle.g1b --tier 1 $T1ARGS --out $OUT \
  > logs/g1b/${MODE}_tier1.log 2>&1 &
sleep 60
for s in $(seq 0 $((N-1))); do
  stark/env/wait_gpu.sh 26 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.oracle.g1b --tier 2 $T2ARGS \
    --shard $s --nshards $N --out $OUT > logs/g1b/${MODE}_tier2_shard$s.log 2>&1 &
  sleep 150
done
wait
AGG=""
[ -n "$ANCHOR_KL_MAX" ] && AGG="$AGG --anchor_kl_max $ANCHOR_KL_MAX"
[ -n "$ANCHOR_KL_MAX_TIER1" ] && AGG="$AGG --anchor_kl_max_tier1 $ANCHOR_KL_MAX_TIER1"
[ -n "$ANCHOR_ARGMAX_MIN" ] && AGG="$AGG --anchor_argmax_min $ANCHOR_ARGMAX_MIN"
[ -n "$CN_APPROVED" ] && AGG="$AGG --cn_definition_approved $CN_APPROVED"
[ -n "$TAU_ROWS" ] && AGG="$AGG --tau_rows $TAU_ROWS"
[ -n "$FAULT_READING" ] && AGG="$AGG --fault_reading_approved $FAULT_READING"
python -m stark.oracle.g1b --aggregate --out $OUT $AGG > logs/g1b/${MODE}_aggregate.log 2>&1
echo G1B_${MODE}_DONE
