#!/bin/bash
# Regenerate the five essay-haystack NIAH tasks (empty after the first run: NLTK punkt_tab was missing),
# with the private NLTK data dir, for every pool/length; then rebuild, hash and overlap-check the pools.
set -e
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
export NLTK_DATA=/workspace/cshsi/nltk_data
cd /workspace/cshsi/stark && . .venv/bin/activate
R=/workspace/cshsi/RULER/scripts; OUT=/workspace/cshsi/pools/raw
cd $R
for spec in "G 1001 4096" "G 1001 8192" "G 1001 16384" "D 2002 4096" "P_reserved 4004 4096" "P_reserved 3003 16384"; do
  set -- $spec
  for T in niah_single_2 niah_single_3 niah_multikey_1 niah_multiquery niah_multivalue; do
    rm -f $OUT/$1/$3/$T/validation.jsonl
    python data/prepare.py --save_dir $OUT/$1/$3 --benchmark synthetic --task $T \
      --tokenizer_path meta-llama/Llama-3.1-8B --tokenizer_type hf --max_seq_length $3 \
      --model_template_type base --num_samples 500 --random_seed $2
    echo "$1 $3 $T: $(wc -l < $OUT/$1/$3/$T/validation.jsonl) lines"
  done
done
cd /workspace/cshsi/stark
rm -f /workspace/cshsi/pools/*.parquet
python -m stark.harness.build_pools --raw $OUT --out /workspace/cshsi/pools
echo POOLS3_DONE
