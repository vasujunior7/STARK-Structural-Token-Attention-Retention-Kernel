#!/bin/bash
# Robust Yi-9B M2 launcher: kill stale procs, then run the per-model driver (band pilot -> curve -> decide).
pkill -9 -f "Yi-1.5-9B" 2>/dev/null
sleep 4
cd /workspace/cshsi/stark
. .venv/bin/activate
export HF_HOME=/workspace/cshsi/hf2 HF_TOKEN=$(cat /workspace/cshsi/.hf/token) NLTK_DATA=/workspace/cshsi/nltk_data
rm -rf results/yi9/pilot results/yi9/band_* 2>/dev/null
exec python -m stark.paths.run_model_pilot \
  --model 01-ai/Yi-1.5-9B-Chat --pools /workspace/cshsi/pools_yi --dtype float16 \
  --bands "12,13,14,15;24,25,26,27;36,37,38,39" --gpus 6,7,4 --out results/yi9
