#!/bin/bash
# Wait until N GPUs each have at least NEED_GB free, then run the command with {GPUS} -> "i,j,...".
# Usage: stark/env/wait_gpus.sh 2 30 env CUDA_VISIBLE_DEVICES={GPUS} python ...
N=${1:?count}; NEED_GB=${2:?GB}; shift 2
NEED_MIB=$((NEED_GB * 1024))
while true; do
  PICK=$(nvidia-smi --query-gpu=memory.free,index --format=csv,noheader,nounits | tr -d ',' | sort -nr \
         | awk -v need="$NEED_MIB" '$1 >= need {print $2}' | head -"$N" | paste -sd, -)
  if [ "$(echo "$PICK" | tr ',' '\n' | grep -c .)" -ge "$N" ]; then
    echo "$(date -u +%FT%TZ) GPUs $PICK free -> starting"
    CMD=("${@//\{GPUS\}/$PICK}")
    exec "${CMD[@]}"
  fi
  echo "$(date -u +%FT%TZ) waiting for $N GPUs with >= ${NEED_GB} GB free (have: ${PICK:-none})"
  sleep 120
done
