#!/bin/bash
# Qwen2.5-7B M2 launcher: fp32 (bf16 mangles Qwen's activation outliers -> anchor 1.85; fp32 anchor 1.2e-8),
# ceilings_only (no backward -> fits), 2048 context (4096 fp32 OOMs on 32GB), sequential (fp32 = whole GPU).
pkill -9 -f "Qwen.*mediation" 2>/dev/null
pkill -9 -f "run_model_pilot" 2>/dev/null
sleep 3
cd /workspace/cshsi/stark
. .venv/bin/activate
export HF_HOME=/workspace/cshsi/hf2 PIP_CONFIG_FILE=/dev/null NLTK_DATA=/workspace/cshsi/nltk_data
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 2048 native pool (Qwen tokenizer) if missing
if [ ! -f /workspace/cshsi/pools_qwen2048/P_reserved_2048.parquet ]; then
  R=/workspace/cshsi/RULER/scripts; OUT=/workspace/cshsi/pools_qwen2048/raw
  cd "$R"
  for T in cwe fwe; do
    python data/prepare.py --save_dir "$OUT/P_reserved/2048" --benchmark synthetic --task "$T" \
      --tokenizer_path Qwen/Qwen2.5-7B-Instruct --tokenizer_type hf --max_seq_length 2048 \
      --model_template_type base --num_samples 500 --random_seed 4004
  done
  cd /workspace/cshsi/stark
  python -m stark.harness.build_pools --raw "$OUT" --out /workspace/cshsi/pools_qwen2048
fi
# pick the GPU with the most free memory (need ~30GB for fp32 7B)
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
echo "using GPU $G for fp32 Qwen"
exec python -m stark.paths.run_model_pilot \
  --model Qwen/Qwen2.5-7B-Instruct --pools /workspace/cshsi/pools_qwen2048 \
  --dtype float32 --ceilings_only --length 2048 --sequential \
  --rival_override "cwe=ea_0.875/masked_nonuniform,fwe=ea_0.875/masked_nonuniform" \
  --bands "10,11,12,13;16,17,18,19;22,23,24,25" --gpus "$G" --out results/qwen_v2 \
  --pilot_quota 8 --quota 15 --fit_quota 3
