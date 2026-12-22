#!/bin/bash
# G3_mediation PHASE-1 DECISIVE test on pool P (gates.yaml v2.5.2 phase1_owner_values_2026_11_24; S5 §2.4,
# phase1_decisive). Server only. Runs AFTER the owner has signed the values (they are in gates.yaml, flagged).
# Design (signed): strata aggregation(cwe,fwe)+qa(qa_1,qa_2) [needles dropped]; n_max 30/stratum = 15/task;
# fit split 6/task (disjoint); bands 2-5 / 10-13 / 18-21; primary_band 18-21 gets the full k-scan
# {16,32,64,128}, the two secondary bands run at r*=32 only (the k-scan is read only in the primary cell).
# Pooled dNLL-weighted Rec + item floor 0.05 + winsorise are applied by stark.paths.phase1_decide (post-run).
#
# Sharding: each band is one process; pin to free GPUs (args) or let wait_gpu pick. Example:
#   GPUS="4 1 3" bash run_g3_phase1.sh         # band 18-21 -> gpu4, 2-5 -> gpu1, 10-13 -> gpu3
# After all three finish:
#   python -m stark.paths.phase1_decide --root results/g3_phase1 --delta 0.05 --recovery_floor 0.10 \
#       --item_dnll_floor 0.05 --winsor -0.5,1.5 --r_star 32 --k_grid 16,32,64,128 \
#       --primary_band 18-21 --primary_stratum aggregation --strata aggregation,qa
set -u
cd /workspace/cshsi/stark && . .venv/bin/activate
export HF_HOME=/tmp/cshsi_hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
mkdir -p logs/g3 results/g3_phase1
T=${TASKS:-cwe,fwe,qa_1,qa_2}
QUOTA=${QUOTA:-15}; FITQ=${FITQ:-6}; LEN=${LEN:-4096}
OUT=results/g3_phase1
GPUS=(${GPUS:-})          # optional explicit GPU ids, one per band (18-21, 2-5, 10-13)
BANDS=("18,19,20,21:16,32,64,128" "2,3,4,5:32" "10,11,12,13:32")
i=0
for spec in "${BANDS[@]}"; do
  band="${spec%%:*}"; kg="${spec##*:}"; tag=$(echo "$band" | tr ',' '-')
  if [ "${#GPUS[@]}" -gt 0 ]; then
    dev="env CUDA_VISIBLE_DEVICES=${GPUS[$i]}"
  else
    dev="stark/env/wait_gpu.sh ${GB:-22} env CUDA_VISIBLE_DEVICES={GPU}"
  fi
  $dev python -m stark.paths.mediation --tasks "$T" --quota "$QUOTA" --fit_quota "$FITQ" \
      --k_grid "$kg" --r_star 32 --half A --pool P --length "$LEN" --band "$band" \
      --out "$OUT/band_$tag" > "logs/g3/phase1_band_$tag.log" 2>&1 &
  echo "launched band $band (k_grid $kg) -> ${GPUS[$i]:-auto}  PID=$!"
  i=$((i+1)); sleep 90
done
wait
echo "G3_PHASE1_DONE -> $OUT (now run stark.paths.phase1_decide)"
