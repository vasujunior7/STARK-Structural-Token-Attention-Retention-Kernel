#!/bin/bash
# G3b_relay (configs/gates.yaml v2.4.5 G3b_relay; S5 §2.3). Runs on the GPU server only.
#   MODE=smoke (default): CPU circuit validation + 3 half-B context-necessary items (one needle, one QA,
#                         one aggregation) through the full relay split -> results/g3b_smoke
#   MODE=full : >= 50 context-necessary items per family (quota per task) over half B, all 13 tasks,
#               sharded over free GPUs -> results/g3b ; --aggregate writes results/g3b/g3b_verdict.json
# The owner must sign the open values BEFORE the run it governs (global_rules.default_event / unset). MODE=full
# REFUSES to start unless all are set (as run_g1b.sh refuses without its owner values); the pilot and the
# decision are then withheld by --aggregate until they are supplied:
#   DECISION_PRESS       the press key whose split drives the decision (e.g. ea_0.875/masked_nonuniform)
#   ANSWER_BOUNDARY      scored | token    (is the last template row n_q-1 an answer or a Q position)
#   PHI_REL_RULE         point | upper | lower   (statistic the phi_rel >= 0.2 trigger reads)
#   MULTIPLICITY_SIGNED  approval ref for MULTIPLICITY (holm | none_descriptive; global_rules = Holm)
#   FAMILY_MAP_APPROVED  approval ref for the sub-task->family map
#   D_BOTH_FLOOR         D_both floor for NOT_EVALUABLE cells (proposal: tie to G1b tau ~2.6e-3)
# PRESS (comma list, reported for every entry) defaults to the three strong presses.
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
MODE=${MODE:-smoke}
PRESS=${PRESS:-ea_0.875/masked_nonuniform,lukv_ea_0.875/masked_nonuniform,kvzip_0.875/masked_nonuniform}
mkdir -p logs/g3b

# CPU circuit validation first (fp64; the fp64 softmax bug is CUDA-only, so CPU is the right place).
python -m stark.paths.relay --validate_circuits > logs/g3b/${MODE}_circuits.log 2>&1
echo "circuit validation -> logs/g3b/${MODE}_circuits.log"

if [ "$MODE" = smoke ]; then
  OUT=results/g3b_smoke
  ARGS="--tasks niah_single_3,qa_1,cwe --quota 1 --press $PRESS"
  N=${NSHARDS:-1}
else
  for v in DECISION_PRESS ANSWER_BOUNDARY PHI_REL_RULE MULTIPLICITY_SIGNED FAMILY_MAP_APPROVED D_BOTH_FLOOR; do
    if [ -z "${!v}" ]; then echo "MODE=full refuses to start: owner value $v is unset (sign the open values before the run)"; exit 2; fi
  done
  OUT=results/g3b
  ARGS="--quota ${QUOTA:-50} --press $PRESS"
  N=${NSHARDS:-4}
fi

for s in $(seq 0 $((N-1))); do
  stark/env/wait_gpu.sh 31 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.paths.relay $ARGS \
    --shard $s --nshards $N --out $OUT > logs/g3b/${MODE}_shard$s.log 2>&1 &
  sleep 120
done
wait

AGG="--press $PRESS"
[ -n "$DECISION_PRESS" ]      && AGG="$AGG --decision_press $DECISION_PRESS"
[ -n "$ANSWER_BOUNDARY" ]     && AGG="$AGG --answer_boundary $ANSWER_BOUNDARY"
[ -n "$PHI_REL_RULE" ]        && AGG="$AGG --phi_rel_rule $PHI_REL_RULE"
[ -n "$MULTIPLICITY" ]        && AGG="$AGG --multiplicity $MULTIPLICITY"
[ -n "$MULTIPLICITY_SIGNED" ] && AGG="$AGG --multiplicity_signed $MULTIPLICITY_SIGNED"
[ -n "$FAMILY_MAP_APPROVED" ] && AGG="$AGG --family_map_approved $FAMILY_MAP_APPROVED"
[ -n "$D_BOTH_FLOOR" ]        && AGG="$AGG --d_both_floor $D_BOTH_FLOOR"
python -m stark.paths.relay --aggregate --out $OUT $AGG > logs/g3b/${MODE}_aggregate.log 2>&1
echo "G3B_${MODE}_DONE -> $OUT/g3b_verdict.json"
