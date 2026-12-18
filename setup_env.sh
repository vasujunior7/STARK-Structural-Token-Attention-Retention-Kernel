#!/bin/bash
# STARK v2 environment on the shared V100 host (isolated venv; system Python untouched)
set -e
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
cd /workspace/cshsi/stark
rm -rf .venv
python3 -m venv --without-pip .venv
. .venv/bin/activate
curl -s -m 120 https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip-cshsi.py
python /tmp/get-pip-cshsi.py -q
python -m pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -q kvpress datasets pyyaml pytest accelerate
python -m pip freeze > requirements.lock.txt
python -c "import torch,transformers,kvpress,numpy;print('torch',torch.__version__,torch.version.cuda,'cuda',torch.cuda.is_available(),torch.cuda.get_arch_list());print('transformers',transformers.__version__,'numpy',numpy.__version__,'kvpress import OK')"
echo SETUP_DONE
