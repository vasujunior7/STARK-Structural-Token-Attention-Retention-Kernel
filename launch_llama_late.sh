#!/bin/bash
# DEPTH control: Llama under ea/2048 at a LATE band (25-28 of 32 = 78-91% depth), matching Qwen's late-band
# depth (22-25 of 28 = 79-93%). Tests the one factor the band-18-21 control did not hold fixed:
#   if Llama STAYS neuron-only at late depth -> Qwen's both-high is model-specific;
#   if Llama ALSO goes both-high at late depth -> the both-high is a general late-depth effect (not Qwen-specific).
# Weights + pools_llama2048 already present (no download, no pool build). fp16, ceilings_only (no backward).
pkill -9 -f "run_model_pilot.*llama_ctrl_ea2048_late" 2>/dev/null || true
sleep 2
cd /workspace/cshsi/stark
. .venv/bin/activate
export HF_HOME=/workspace/cshsi/hf2 PIP_CONFIG_FILE=/dev/null NLTK_DATA=/workspace/cshsi/nltk_data
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
echo "using GPU $G for Llama late-band (25-28) ea control"
exec python -m stark.paths.run_model_pilot \
  --model meta-llama/Llama-3.1-8B-Instruct --pools /workspace/cshsi/pools_llama2048 \
  --dtype float16 --ceilings_only --length 2048 \
  --rival_override "cwe=ea_0.875/masked_nonuniform,fwe=ea_0.875/masked_nonuniform" \
  --bands "25,26,27,28" --gpus "$G" --out results/llama_ctrl_ea2048_late \
  --pilot_quota 8 --quota 30 --fit_quota 3
