#!/bin/bash
# One-shot, fixed generator for the RULER data pools (configs/data_pools.yaml). Consolidates
# stark/harness/gen_pools.sh + fix_cwe.sh + fix_pools2.sh + fix_pools3.sh:
#   * KVPress leaderboard recipe (kvpress evaluation/benchmarks/ruler/generate.sh): RULER synthetic tasks,
#     Llama-3.1-8B tokenizer, base template, 500 samples per task; only the seed differs (leaderboard: 42);
#   * private NLTK data dir (NLTK refuses world-writable /workspace/nltk_data; without punkt_tab the
#     essay-haystack NIAH tasks and cwe come out empty);
#   * the real english_words.json (a plain clone holds a Git LFS pointer), verified by sha256;
#   * DISJOINT QA question ranges per pool (RULER takes QA questions in order whatever the seed):
#     leaderboard 0-499, G 500-999, D 1000-1499, P_reserved 4k 1500-1999, P_reserved 16k 2000-2499.
# Then builds KVPress-format parquet pools, splits G into A / B / B_reserve_1 / B_reserve_2, hashes every
# file (MANIFEST.json) and checks context- and question-level overlap with planted-duplicate controls.
# Usage (server, CPU only): bash research/reproduce/make_pools.sh [RULER_DIR] [OUT_DIR]
set -e
RULER=${1:-/workspace/cshsi/RULER}; POOLS=${2:-/workspace/cshsi/pools}
export NLTK_DATA=${NLTK_DATA:-$HOME/stark_nltk_data}; mkdir -p "$NLTK_DATA"; chmod 700 "$NLTK_DATA"
[ -d "$RULER" ] || git clone -q https://github.com/NVIDIA/RULER.git "$RULER"
python -m pip install -q html2text beautifulsoup4 wonderwords nltk tenacity pandas pyarrow
python -c "import nltk; [nltk.download(r, download_dir='$NLTK_DATA', quiet=True) for r in ('punkt','punkt_tab')]; nltk.data.find('tokenizers/punkt_tab/english/')"
J=$RULER/scripts/data/synthetic/json
WANT=affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca
if [ "$(sha256sum $J/english_words.json | cut -d' ' -f1)" != "$WANT" ]; then
  curl -sL -m 300 https://media.githubusercontent.com/media/NVIDIA/RULER/main/scripts/data/synthetic/json/english_words.json -o $J/english_words.json
  [ "$(sha256sum $J/english_words.json | cut -d' ' -f1)" = "$WANT" ] || { echo "english_words.json sha256 MISMATCH"; exit 1; }
fi
( cd $J && { [ -s squad.json ] || bash download_qa_dataset.sh; } && { [ -d PaulGrahamEssays ] || python download_paulgraham_essay.py; } )
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RAW=$POOLS/raw
cd $RULER/scripts
NIAH="niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe"
gen() {  # pool seed length qa_num_samples qa_chunk_amount qa_chunk_idx
  for T in $NIAH; do
    python data/prepare.py --save_dir $RAW/$1/$3 --benchmark synthetic --task $T --tokenizer_path meta-llama/Llama-3.1-8B \
      --tokenizer_type hf --max_seq_length $3 --model_template_type base --num_samples 500 --random_seed $2
  done
  for T in qa_1 qa_2; do
    python data/prepare.py --save_dir $RAW/$1/$3 --benchmark synthetic --task $T --tokenizer_path meta-llama/Llama-3.1-8B \
      --tokenizer_type hf --max_seq_length $3 --model_template_type base --num_samples $4 --chunk_amount $5 --chunk_idx $6 --random_seed $2
  done
  for T in $NIAH qa_1 qa_2; do n=$(wc -l < $RAW/$1/$3/$T/validation.jsonl); [ "$n" = 500 ] || { echo "$1 $3 $T has $n items"; exit 1; }; done
}
gen G 1001 4096 1000 2 1; gen G 1001 8192 1000 2 1; gen G 1001 16384 1000 2 1
gen D 2002 4096 1500 3 2
gen P_reserved 4004 4096 2000 4 3; gen P_reserved 3003 16384 2500 5 4
cd $REPO
python -m stark.harness.build_pools --raw $RAW --out $POOLS
echo MAKE_POOLS_DONE
