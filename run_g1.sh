#!/bin/bash
# G1 on pool G half A: 4k, 39 items (3 per task), 1,000 sampled knockouts per item, sharded over free GPUs.
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
mkdir -p logs/g1
N=${NSHARDS:-3}
for s in $(seq 0 $((N-1))); do
  stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.oracle.g1 --length 4096 --n 39 \
    --knockouts 1000 --shard $s --nshards $N --out results/g1 > logs/g1/shard$s.log 2>&1 &
  sleep 150
done
wait
python -m stark.oracle.g1 --aggregate --out results/g1 > results/g1_verdict_print.txt 2>&1
echo G1_DONE
