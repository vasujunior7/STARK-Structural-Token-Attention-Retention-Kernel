#!/bin/bash
# Pool fixes (2026-11-22): (1) real english_words.json (the clone had a Git LFS pointer), verified by the
# pointer's sha256; (2) regenerate cwe everywhere; (3) regenerate qa_1 / qa_2 with DISJOINT question ranges
# (RULER takes QA questions in order regardless of seed; the leaderboard used 0-499):
#   G 500-999, D 1000-1499, P_reserved 4k 1500-1999, P_reserved 16k 2000-2499;
# (4) rebuild parquet pools, hashes and overlap checks (context + QA-question level).
set -e
export HF_HOME=/tmp/cshsi_hf PIP_CONFIG_FILE=/dev/null HF_TOKEN=$(cat /workspace/cshsi/.hf/token)
export NLTK_DATA=/workspace/cshsi/nltk_data
pkill -u cshsi -f "stark/harness/fix_cwe.sh" || true
cd /workspace/cshsi/stark && . .venv/bin/activate
J=/workspace/cshsi/RULER/scripts/data/synthetic/json
WANT=affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca
if [ "$(sha256sum $J/english_words.json | cut -d' ' -f1)" != "$WANT" ]; then
  curl -sL -m 300 https://media.githubusercontent.com/media/NVIDIA/RULER/main/scripts/data/synthetic/json/english_words.json -o $J/english_words.json.new
  [ "$(sha256sum $J/english_words.json.new | cut -d' ' -f1)" = "$WANT" ] || { echo "english_words.json sha256 MISMATCH"; exit 1; }
  mv $J/english_words.json.new $J/english_words.json
fi
echo "english_words.json sha256 ok"
R=/workspace/cshsi/RULER/scripts; OUT=/workspace/cshsi/pools/raw
cd $R
run() {  # pool seed length task num_samples chunk_amount chunk_idx
  rm -f $OUT/$1/$3/$4/validation.jsonl
  python data/prepare.py --save_dir $OUT/$1/$3 --benchmark synthetic --task $4 \
    --tokenizer_path meta-llama/Llama-3.1-8B --tokenizer_type hf --max_seq_length $3 \
    --model_template_type base --num_samples $5 --chunk_amount $6 --chunk_idx $7 --random_seed $2
  echo "$1 $3 $4: $(wc -l < $OUT/$1/$3/$4/validation.jsonl) lines"
}
for spec in "G 1001 4096 1000 2 1" "G 1001 8192 1000 2 1" "G 1001 16384 1000 2 1" "D 2002 4096 1500 3 2" \
            "P_reserved 4004 4096 2000 4 3" "P_reserved 3003 16384 2500 5 4"; do
  set -- $spec
  run $1 $2 $3 cwe 500 1 0
  run $1 $2 $3 qa_1 $4 $5 $6
  run $1 $2 $3 qa_2 $4 $5 $6
done
cd /workspace/cshsi/stark
rm -f /workspace/cshsi/pools/*.parquet
python -m stark.harness.build_pools --raw $OUT --out /workspace/cshsi/pools
echo POOLS2_DONE
