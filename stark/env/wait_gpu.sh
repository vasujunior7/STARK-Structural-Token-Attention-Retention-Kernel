#!/bin/bash
# Wait until a GPU on the shared host has at least NEED_GB free, then run the given command on it.
# Usage: stark/env/wait_gpu.sh 20 python -m stark.env.smoke --model <id> --gpu {GPU}
# {GPU} in the command is replaced by the chosen card index. Polls every 120 s. Never touches busy cards.
NEED_GB=${1:?need GB}; shift
NEED_MIB=$((NEED_GB * 1024))
while true; do
  read -r FREE IDX < <(nvidia-smi --query-gpu=memory.free,index --format=csv,noheader,nounits | sort -nr | head -1 | tr -d ',')
  if [ "${FREE:-0}" -ge "$NEED_MIB" ]; then
    echo "$(date -u +%FT%TZ) GPU $IDX has ${FREE} MiB free -> starting"
    CMD=("${@//\{GPU\}/$IDX}")
    exec "${CMD[@]}"
  fi
  echo "$(date -u +%FT%TZ) waiting: best GPU $IDX has ${FREE} MiB free (< ${NEED_MIB})"
  sleep 120
done
