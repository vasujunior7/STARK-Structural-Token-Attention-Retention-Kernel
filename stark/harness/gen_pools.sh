#!/bin/bash
# Generate RULER pools G / D / P-reserved with the KVPress leaderboard recipe (kvpress
# evaluation/benchmarks/ruler/generate.sh): RULER synthetic tasks, tokenizer Llama-3.1-8B, base
# template, 500 samples per task -- only the random seed differs (leaderboard default: 42).
# Seeds (lead proposal, recorded in configs/data_pools.yaml): G 1001 (4k/8k/16k), D 2002 (4k),
# P reserved 4004 (4k confirmatory residual cells) and 3003 (16k). CPU only.
set -e
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
cd /workspace/cshsi/stark && . .venv/bin/activate
python -m pip install -q html2text beautifulsoup4 wonderwords nltk tenacity
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
R=/workspace/cshsi/RULER/scripts
cd $R/data/synthetic/json
[ -s squad.json ] || bash download_qa_dataset.sh
[ -d PaulGrahamEssays ] || python download_paulgraham_essay.py
cd $R
TASKS="niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2"
OUT=/workspace/cshsi/pools/raw
gen() {  # pool seed length
  for T in $TASKS; do
    python data/prepare.py --save_dir $OUT/$1/$3 --benchmark synthetic --task $T \
      --tokenizer_path meta-llama/Llama-3.1-8B --tokenizer_type hf --max_seq_length $3 \
      --model_template_type base --num_samples 500 --random_seed $2
  done
}
gen G 1001 4096; gen G 1001 8192; gen G 1001 16384
gen D 2002 4096
gen P_reserved 4004 4096; gen P_reserved 3003 16384
cd /workspace/cshsi/stark
python -m stark.harness.build_pools --raw $OUT --out /workspace/cshsi/pools
echo POOLS_DONE
