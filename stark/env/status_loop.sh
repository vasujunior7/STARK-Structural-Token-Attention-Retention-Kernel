#!/bin/bash
# Server-side status writer: refreshes STATUS.txt every 10 minutes, so nothing polls from the local machine.
cd /workspace/cshsi/stark
P=ruler__4096__meta-llama--Llama-3.1-8B-Instruct__
while true; do
  {
    echo "updated $(date -u +%FT%TZ)"
    echo "G0 queue: $(pgrep -u cshsi -f 'bash ./run_g0_v3.sh' >/dev/null && echo RUNNING || echo STOPPED)"
    echo "finished cells:"
    for d in results/g0/${P}*; do
      m=$(ls "$d"/metrics.json "$d"/*/metrics.json 2>/dev/null | head -1)
      [ -n "$m" ] && echo "  $(basename "$d" | sed "s/$P//")"
    done
    echo "running jobs:"
    ps -u cshsi -o etime=,args= | grep "[p]ython -m stark.harness.kvpress_eval" \
      | sed -E 's/--kvpress .* --press_name/  --press_name/; s/--output_dir.*//'
    echo "latest progress:"
    for f in $(ls -t logs/g0/*.log 2>/dev/null | head -4); do
      printf "  %s: " "$(basename "$f" .log)"
      tr '\r' '\n' < "$f" | grep -o 'Running Inference: *[0-9]*%[^]]*]' | tail -1; echo
    done
    echo "queue log (last 6):"; tail -6 g0_v3.log 2>/dev/null
    echo "GPUs:"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  } > STATUS.tmp && mv STATUS.tmp STATUS.txt
  sleep 600
done
