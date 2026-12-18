#!/bin/bash
# PRESS-CONFOUND CONTROL: Llama-3.1-8B (neuron-dominant under kvzip_plus: 0.39 neu / 0.10 head) run under
# QWEN'S protocol -- ea press on BOTH tasks, 2048 ctx, ceilings_only, band 18-21. Read-out:
#   if Llama STAYS neuron-dominant -> Qwen's both-high (0.71/0.77) is a MODEL property;
#   if Llama ALSO goes both-high   -> it's the weaker ea press / 2048 ctx, and Qwen leaves the model axis.
# Llama is fp16-stable (no need for fp32). Weights were cleaned off the server -> re-download (~15GB, idempotent).
set -e
pkill -9 -f "Llama.*run_model_pilot" 2>/dev/null || true
sleep 2
cd /workspace/cshsi/stark
. .venv/bin/activate
export HF_HOME=/workspace/cshsi/hf2 PIP_CONFIG_FILE=/dev/null NLTK_DATA=/workspace/cshsi/nltk_data
export HF_TOKEN=$(cat /workspace/cshsi/.hf/token) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=meta-llama/Llama-3.1-8B-Instruct

echo "=== [1/3] re-download $MODEL (~15GB, idempotent) ==="
python -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL', allow_patterns=['*.safetensors','*.json','*.model','tokenizer*'])"

if [ ! -f /workspace/cshsi/pools_llama2048/P_reserved_2048.parquet ]; then
  echo "=== [2/3] build Llama-native 2048 pool ==="
  R=/workspace/cshsi/RULER/scripts; OUT=/workspace/cshsi/pools_llama2048/raw
  cd "$R"
  for T in cwe fwe; do
    python data/prepare.py --save_dir "$OUT/P_reserved/2048" --benchmark synthetic --task "$T" \
      --tokenizer_path $MODEL --tokenizer_type hf --max_seq_length 2048 \
      --model_template_type base --num_samples 500 --random_seed 4004
  done
  cd /workspace/cshsi/stark
  python -m stark.harness.build_pools --raw "$OUT" --out /workspace/cshsi/pools_llama2048
else
  echo "=== [2/3] Llama 2048 pool already present ==="
fi

echo "=== [3/3] run the control (fp16, ea both tasks, 2048, ceilings_only, band 18-21) ==="
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
echo "using GPU $G"
exec python -m stark.paths.run_model_pilot \
  --model $MODEL --pools /workspace/cshsi/pools_llama2048 \
  --dtype float16 --ceilings_only --length 2048 \
  --rival_override "cwe=ea_0.875/masked_nonuniform,fwe=ea_0.875/masked_nonuniform" \
  --bands "18,19,20,21" --gpus "$G" --out results/llama_ctrl_ea2048 \
  --pilot_quota 8 --quota 30 --fit_quota 3
