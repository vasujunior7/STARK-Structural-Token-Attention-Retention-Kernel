#!/bin/bash
# Re-generate the missing RULER 'cwe' task for every pool/length (NLTK punkt_tab could not be installed
# into the world-writable /workspace/nltk_data), then rebuild and re-hash the pools.
set -e
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
export NLTK_DATA=/workspace/cshsi/nltk_data
mkdir -p $NLTK_DATA && chmod 700 /workspace/cshsi/nltk_data
cd /workspace/cshsi/stark && . .venv/bin/activate
while pgrep -u cshsi -f "stark/harness/gen_pools.sh" >/dev/null; do sleep 60; done
python -c "import nltk; [nltk.download(r, download_dir='$NLTK_DATA', quiet=True) for r in ('punkt','punkt_tab')]; nltk.data.find('tokenizers/punkt_tab/english/'); print('punkt_tab ok')"
R=/workspace/cshsi/RULER/scripts; OUT=/workspace/cshsi/pools/raw
cd $R
for spec in "G 1001 4096" "G 1001 8192" "G 1001 16384" "D 2002 4096" "P_reserved 4004 4096" "P_reserved 3003 16384"; do
  set -- $spec
  python data/prepare.py --save_dir $OUT/$1/$3 --benchmark synthetic --task cwe \
    --tokenizer_path meta-llama/Llama-3.1-8B --tokenizer_type hf --max_seq_length $3 \
    --model_template_type base --num_samples 500 --random_seed $2
  echo "cwe $1 $3: $(wc -l < $OUT/$1/$3/cwe/validation.jsonl) lines"
done
cd /workspace/cshsi/stark
rm -f /workspace/cshsi/pools/*.parquet
python -m stark.harness.build_pools --raw $OUT --out /workspace/cshsi/pools
echo CWE_FIX_DONE
