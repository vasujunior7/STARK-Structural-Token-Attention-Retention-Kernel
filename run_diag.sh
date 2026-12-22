#!/bin/bash
export HF_HOME=/tmp/cshsi_hf HF_TOKEN=$(cat /workspace/cshsi/.hf/token) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/cshsi/stark && . .venv/bin/activate
stark/env/wait_gpu.sh 30 env CUDA_VISIBLE_DEVICES={GPU} python -m stark.oracle.diag_replay
echo DIAG_EXIT=$?
