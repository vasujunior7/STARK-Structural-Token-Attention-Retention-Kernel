#!/bin/bash
export HF_HOME=/tmp/cshsi_hf HF_TOKEN=$(cat /workspace/cshsi/.hf/token) PIP_CONFIG_FILE=/dev/null PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/cshsi/stark && . .venv/bin/activate
python -c "import scipy" 2>/dev/null || python -m pip install -q scipy
stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.oracle.devtest --ctx-tokens 2048 --knockouts 200 --out results/oracle/devtest_2k.json
echo "ORACLE_DEV_EXIT=$?"
