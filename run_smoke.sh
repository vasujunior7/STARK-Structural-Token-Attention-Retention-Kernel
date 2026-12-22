#!/bin/bash
# B0 smoke test + its two failure controls. Weights: ungated mirror (same as meta-llama/Llama-3.1-8B-Instruct).
set -u
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null
cd /workspace/cshsi/stark && . .venv/bin/activate
M=unsloth/Llama-3.1-8B-Instruct
python -c "from huggingface_hub import snapshot_download as s; print(s(\"$M\", allow_patterns=[\"*.json\",\"*.safetensors\",\"tokenizer*\"]))"
stark/env/wait_gpu.sh 30 python -m stark.env.smoke --model $M --gpu {GPU} --out results/smoke; echo "MAIN_EXIT=$?"
stark/env/wait_gpu.sh 30 python -m stark.env.smoke --model $M --gpu {GPU} --out results/smoke --control math --lengths 4096,8192; echo "CONTROL_MATH_EXIT=$?"
stark/env/wait_gpu.sh 30 python -m stark.env.smoke --model $M --gpu {GPU} --out results/smoke --control gqa --lengths 4096,8192; echo "CONTROL_GQA_EXIT=$?"
echo SMOKE_ALL_DONE
