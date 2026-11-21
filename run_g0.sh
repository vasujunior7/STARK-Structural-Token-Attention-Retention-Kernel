#!/bin/bash
# G0_harness (configs/gates.yaml v2.4.1): nine KVPress leaderboard cells, RULER-4k, Llama-3.1-8B-Instruct,
# V100 fp16 + SDPA (efficient only, GQA patch). At most MAXJ concurrent jobs on the shared host.
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
OUT=/workspace/cshsi/stark/results/g0
mkdir -p $OUT logs/g0
MAXJ=${MAXJ:-3}
M=meta-llama/Llama-3.1-8B-Instruct
# name | press | ratio | extra flags   (slowest first)
CELLS=(
 "kvzip_0.875|kvzip|0.875|"
 "kvzip_plus_0.875|kvzip_plus|0.875|"
 "no_press|no_press|0.0|"
 "snapkv_0.50_hidden|snapkv|0.5|"
 "snapkv_0.50_visible|snapkv|0.5|--query_aware"
 "expected_attention_0.75|expected_attention|0.75|"
 "expected_attention_0.875|expected_attention|0.875|"
 "lukv_ea_0.75|lukv|0.75|"
 "lukv_ea_0.875|lukv|0.875|"
)
for c in "${CELLS[@]}"; do
  IFS='|' read -r NAME PRESS RATIO EXTRA <<< "$c"
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 60; done
  echo "$(date -u +%FT%TZ) queue $NAME"
  ( stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.harness.kvpress_eval \
      --kvpress /workspace/cshsi/kvpress -- --dataset ruler --data_dir 4096 --model $M \
      --press_name $PRESS --compression_ratio $RATIO $EXTRA --output_dir $OUT --device cuda:0 \
      > logs/g0/$NAME.log 2>&1; echo "$(date -u +%FT%TZ) $NAME EXIT=$?" ) &
  sleep 240   # let the job load the model before the next one reads nvidia-smi
done
wait
# seal per-item outputs (G0 carve-out): hash every predictions.csv
find $OUT -name predictions.csv -exec sha256sum {} \; > $OUT/SEALED_predictions.sha256
echo G0_ALL_DONE
