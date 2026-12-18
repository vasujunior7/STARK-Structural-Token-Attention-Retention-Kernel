#!/bin/bash
# G0 fp16-vs-fp32 check (gates.yaml G0_harness.test): full cache, the same 50 RULER-4k items
# (evaluate.py samples with random_state=42), fp16 on one card and fp32 across two cards.
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
OUT16=/workspace/cshsi/stark/results/fp16_fp32/fp16
OUT32=/workspace/cshsi/stark/results/fp16_fp32/fp32
mkdir -p logs/fp16_fp32
COMMON="--dataset ruler --data_dir 4096 --model meta-llama/Llama-3.1-8B-Instruct --press_name no_press --compression_ratio 0.0 --fraction 0.0077"
STARK_RESERVE_GB=27 stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.harness.kvpress_eval \
  --kvpress /workspace/cshsi/kvpress -- $COMMON --output_dir $OUT16 --device cuda:0 > logs/fp16_fp32/fp16.log 2>&1 &
sleep 180
STARK_RESERVE_GB=0 stark/env/wait_gpus.sh 2 30 env CUDA_VISIBLE_DEVICES={GPUS} python -m stark.harness.kvpress_eval \
  --kvpress /workspace/cshsi/kvpress -- $COMMON --output_dir $OUT32 --device auto \
  --model_kwargs '{"dtype": "float32", "attn_implementation": "sdpa"}' > logs/fp16_fp32/fp32.log 2>&1
wait
echo FP16_FP32_DONE
