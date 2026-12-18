#!/bin/bash
# Saved fp32 Qwen oracle check (closes the "no saved fp32 oracle" gap for the exploratory Qwen point).
# fp32 is the clean path (bf16 anchor 1.85 = activation outliers; fp32 anchor ~1e-8 per diag_arch). Single
# forward per prompt, no backward -> fits easily. Thresholds match the project's established soundness criterion
# (anchor_max 1e-2; replay_vs_naive 2.5e-3 = the G1b tau used for Mistral/Yi).
pkill -9 -f "check_model.*Qwen" 2>/dev/null
sleep 2
cd /workspace/cshsi/stark
. .venv/bin/activate
export HF_HOME=/workspace/cshsi/hf2 PIP_CONFIG_FILE=/dev/null NLTK_DATA=/workspace/cshsi/nltk_data
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
echo "using GPU $G for fp32 Qwen oracle check"
exec env CUDA_VISIBLE_DEVICES=$G python -m stark.oracle.check_model \
  --model Qwen/Qwen2.5-7B-Instruct --dtype float32 \
  --anchor_max 1e-2 --replay_naive_max 2.5e-3 \
  --out results/qwen_v2/oracle_check_fp32.json
