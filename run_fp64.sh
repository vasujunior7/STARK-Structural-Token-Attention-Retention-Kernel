#!/bin/bash
export HF_HOME=/tmp/cshsi_hf HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
stark/env/wait_gpu.sh 10 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.oracle.diag_fp64
echo FP64_EXIT=$?
