#!/bin/bash
# G4_residual, Axis 1: the rival-repair pilot + Step 0 (configs/gates.yaml v2.5.0 G4_residual; S5 §2.3b).
# Runs on the GPU server only.
#   MODE=smoke (default): CPU step0 toy validation + ~3 pool-G HALF-A context-necessary items (one needle,
#                         one QA, one aggregation) through the four rival arms and the Step 0 search ->
#                         results/g4_smoke. Owner values are passed EXPLICITLY and labelled UNSIGNED so the
#                         residual table and the recovery classification are exercised; they are NOT a sign-off.
#   MODE=full : four rival arms at 0.75 and 0.875 + Step 0, >= 50 context-necessary items per task over the
#               chosen half, sharded over free GPUs -> results/g4 ; --aggregate writes results/g4/g4_verdict.json.
# MODE=full REFUSES to start until the owner has signed the open values (global_rules.unset / default_event),
# exactly as run_g1b.sh / run_g3b.sh refuse:
#   BEST_RIVAL_RULE      dNLL_mean | task_score | kl_mean   (best rival per sub-task x budget; G4_residual.best_rival_selection_rule)
#   RESIDUAL_ENDPOINT    dNLL | task_score                  (residual unit; G4_residual.venue_trigger.residual_endpoint_and_floor)
#   FP16_FLOOR           float in the residual unit         (measured fp16 floor, week 2; same owner value)
#   SEARCH_PROCEDURE     firstorder_topk | firstorder_refine (Step 0 search; G4_residual.step0.search_procedure)
#   RECOVERABLE_SHARE    float in (0,1]                     (share the search must recover; G4_residual.step0.recoverable_share)
#   VENUE_TRIGGER_SIGNED approval ref for the venue-trigger reading (G4_residual.venue_trigger; the trigger RULES
#                        are a separate flagged gates commit before week 3 -- this is only the sign-off reference)
# HALF (A|B) selects the pool-G half (R56: b* on half A, residual read on half B); SELECT_OUT optionally points
# the aggregate at the half-A items for best-rival selection while --out holds the half-B items.
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
MODE=${MODE:-smoke}
HALF=${HALF:-A}
mkdir -p logs/g4

# CPU step0 structural toy validation first (no GPU; must classify recoverable vs budget-limited or the gate is VOID).
python -m stark.baselines.step0 --validate_toy > logs/g4/${MODE}_step0_toy.log 2>&1
echo "step0 CPU toy validation -> logs/g4/${MODE}_step0_toy.log"

if [ "$MODE" = smoke ]; then
  OUT=results/g4_smoke
  RVARGS="--tasks niah_single_3,qa_1,cwe --quota 1 --half $HALF"
  S0ARGS="--tasks niah_single_3,qa_1,cwe --quota 1 --half $HALF"
  N=${NSHARDS:-1}
  # SMOKE, UNSIGNED owner values (so the aggregate produces numbers; NOT a sign-off):
  BEST_RIVAL_RULE=${BEST_RIVAL_RULE:-dNLL_mean}
  RESIDUAL_ENDPOINT=${RESIDUAL_ENDPOINT:-dNLL}
  FP16_FLOOR=${FP16_FLOOR:-1e-3}
  SEARCH_PROCEDURE=${SEARCH_PROCEDURE:-firstorder_refine}
  RECOVERABLE_SHARE=${RECOVERABLE_SHARE:-0.9}
else
  for v in BEST_RIVAL_RULE RESIDUAL_ENDPOINT FP16_FLOOR SEARCH_PROCEDURE RECOVERABLE_SHARE VENUE_TRIGGER_SIGNED; do
    if [ -z "${!v}" ]; then echo "MODE=full refuses to start: owner value $v is unset (sign the open values before the run)"; exit 2; fi
  done
  OUT=results/g4
  RVARGS="--quota ${QUOTA:-50} --half $HALF --budgets ${BUDGETS:-0.75,0.875}"
  S0ARGS="--quota ${QUOTA:-50} --half $HALF ${STEP0_TASKS:+--tasks $STEP0_TASKS}"
  N=${NSHARDS:-4}
fi
RVOUT=$OUT/rivals
S0OUT=$OUT/step0

# ---- rivals shards (four arms + the AdaKV-EA anchor) ----
for s in $(seq 0 $((N-1))); do
  stark/env/wait_gpu.sh 31 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.baselines.rivals $RVARGS \
    --shard $s --nshards $N --out $RVOUT > logs/g4/${MODE}_rivals_shard$s.log 2>&1 &
  sleep 120
done
wait
# ---- step0 shards (needs the search procedure; refuses without it) ----
for s in $(seq 0 $((N-1))); do
  stark/env/wait_gpu.sh 31 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.baselines.step0 $S0ARGS \
    --search_procedure $SEARCH_PROCEDURE --shard $s --nshards $N --out $S0OUT \
    > logs/g4/${MODE}_step0_shard$s.log 2>&1 &
  sleep 120
done
wait

# ---- aggregate (owner values applied; residual + classification withheld if any is unset) ----
RVAGG="--out $RVOUT --half $HALF"
[ -n "$BEST_RIVAL_RULE" ]   && RVAGG="$RVAGG --best_rival_rule $BEST_RIVAL_RULE"
[ -n "$RESIDUAL_ENDPOINT" ] && RVAGG="$RVAGG --residual_endpoint $RESIDUAL_ENDPOINT"
[ -n "$FP16_FLOOR" ]        && RVAGG="$RVAGG --fp16_floor $FP16_FLOOR"
[ -n "$SELECT_OUT" ]        && RVAGG="$RVAGG --select_out $SELECT_OUT"
python -m stark.baselines.rivals --aggregate $RVAGG > logs/g4/${MODE}_rivals_aggregate.log 2>&1

S0AGG="--out $S0OUT"
[ -n "$SEARCH_PROCEDURE" ]  && S0AGG="$S0AGG --search_procedure $SEARCH_PROCEDURE"
[ -n "$RECOVERABLE_SHARE" ] && S0AGG="$S0AGG --recoverable_share $RECOVERABLE_SHARE"
python -m stark.baselines.step0 --aggregate $S0AGG > logs/g4/${MODE}_step0_aggregate.log 2>&1

# ---- merge into results/g4[_smoke]/g4_verdict.json ----
python - "$OUT" "$MODE" "$VENUE_TRIGGER_SIGNED" <<'PY' > logs/g4/${MODE}_merge.log 2>&1
import json, os, sys
out, mode, vts = sys.argv[1], sys.argv[2], (sys.argv[3] or None)
def load(p):
    try: return json.load(open(p))
    except Exception as e: return {"error": f"{type(e).__name__}: {e}", "path": p}
rv = load(os.path.join(out, "rivals", "g4_rivals_verdict.json"))
s0 = load(os.path.join(out, "step0", "g4_step0_verdict.json"))
verdict = {"gate": "G4_residual", "gates_yaml_version": "2.5.0", "spec": "S5 §2.3b", "mode": mode,
           "venue_trigger_signed": vts,
           "rivals_verdict": rv.get("G4_residual_verdict"), "step0_verdict": s0.get("step0_verdict"),
           "rivals": rv, "step0": s0,
           "owner_values_missing": sorted(set(rv.get("owner_values_missing", []))
                                          | set("step0:" + x for x in s0.get("owner_values_missing", []))
                                          | (set() if vts else {"venue_trigger_signed"}))}
json.dump(verdict, open(os.path.join(out, "g4_verdict.json"), "w"), indent=1)
print(json.dumps({k: verdict[k] for k in ("gate", "mode", "rivals_verdict", "step0_verdict",
                                          "owner_values_missing")}, indent=1))
PY
cat logs/g4/${MODE}_merge.log
echo "G4_${MODE}_DONE -> $OUT/g4_verdict.json"
