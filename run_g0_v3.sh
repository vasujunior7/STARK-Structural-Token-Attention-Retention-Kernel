#!/bin/bash
# G0 queue v3 (fixed completion check): skip finished cells (metrics.json present), reserve memory per job, retry failed
# cells up to 3 rounds; success is judged by metrics.json, not by exit codes. At most MAXJ of our
# evaluation processes run at once on the shared host.
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token) STARK_RESERVE_GB=${STARK_RESERVE_GB:-27}
cd /workspace/cshsi/stark && . .venv/bin/activate
OUT=/workspace/cshsi/stark/results/g0
mkdir -p $OUT logs/g0
MAXJ=${MAXJ:-3}
M=meta-llama/Llama-3.1-8B-Instruct
CELLS=(
 "kvzip_0.875|kvzip|0.875||kvzip__0.88"
 "kvzip_plus_0.875|kvzip_plus|0.875||kvzip_plus__0.88"
 "no_press|no_press|0.0||no_press__0.00"
 "snapkv_0.50_hidden|snapkv|0.5||snapkv__0.50"
 "snapkv_0.50_visible|snapkv|0.5|--query_aware|snapkv__0.50__query_aware"
 "expected_attention_0.75|expected_attention|0.75||expected_attention__0.75"
 "expected_attention_0.875|expected_attention|0.875||expected_attention__0.88"
 "lukv_ea_0.75|lukv|0.75||lukv__0.75"
 "lukv_ea_0.875|lukv|0.875||lukv__0.88"
)
running() { pgrep -u cshsi -f "stark.harness.kvpress_eval" | wc -l; }
done_cell() { ls "$OUT/ruler__4096__meta-llama--Llama-3.1-8B-Instruct__$1"/metrics.json "$OUT/ruler__4096__meta-llama--Llama-3.1-8B-Instruct__$1"/*/metrics.json 2>/dev/null | grep -q .; }  # KVPress writes into a numbered subdir when the dir already exists
for round in 1 2 3; do
  for c in "${CELLS[@]}"; do
    IFS='|' read -r NAME PRESS RATIO EXTRA DIR <<< "$c"
    done_cell "$DIR" && continue
    pgrep -u cshsi -f -- "--press_name $PRESS --compression_ratio $RATIO $EXTRA" >/dev/null && continue  # already running
    while [ "$(running)" -ge "$MAXJ" ]; do sleep 120; done
    echo "$(date -u +%FT%TZ) round $round launch $NAME"
    ( stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.harness.kvpress_eval \
        --kvpress /workspace/cshsi/kvpress -- --dataset ruler --data_dir 4096 --model $M \
        --press_name $PRESS --compression_ratio $RATIO $EXTRA --output_dir $OUT --device cuda:0 \
        > logs/g0/$NAME.r$round.log 2>&1
      if done_cell "$DIR"; then echo "$(date -u +%FT%TZ) $NAME DONE"; else echo "$(date -u +%FT%TZ) $NAME FAILED (round $round)"; fi ) &
    sleep 240
  done
  while [ "$(running)" -gt 0 ]; do sleep 300; done
  all=1; for c in "${CELLS[@]}"; do IFS='|' read -r _ _ _ _ DIR <<< "$c"; done_cell "$DIR" || all=0; done
  [ $all = 1 ] && break
done
find $OUT -name predictions.csv -exec sha256sum {} \; > $OUT/SEALED_predictions.sha256
for c in "${CELLS[@]}"; do IFS='|' read -r NAME _ _ _ DIR <<< "$c"; done_cell "$DIR" && echo "FINAL $NAME ok" || echo "FINAL $NAME MISSING"; done
echo G0_ALL_DONE
