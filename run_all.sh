#!/bin/bash
# Reproduces the best Kaggle submission (BM25 + fine-tuned dense fusion candidates -> LightGBM LTR).
# Needs a CUDA GPU for the fine-tuning step (~30 min on an NVIDIA L4) and the data in ./data.
# Usage:  bash run_all.sh        -> writes outputs/final_submission.csv
set -euo pipefail
cd "$(dirname "$0")"
export DATA_DIR="${DATA_DIR:-data}"

TAG="ft_all-MiniLM-L6-v2_lr2e-05_ep6_bs128"
MODEL="outputs/${TAG}_best"

# 1) Fine-tune all-MiniLM-L6-v2 (in-batch negatives, 6 epochs, seed 42). Skipped if the checkpoint already exists
#    (e.g. downloaded from the link in README.md).
if [ ! -d "$MODEL" ]; then
    python src/04_finetune.py --epochs 6
fi

# 2) BM25 + dense fusion candidates, LightGBM LambdaRank reranker (trained on the held-out val split), test predictions.
python src/06_ltr.py --mode test --model "$MODEL" --leaves 7 --trees 100 --min_child 50 --drop doclen,titlelen

cp "outputs/ltr_${TAG}_best_submission.csv" outputs/final_submission.csv
echo "Done: outputs/final_submission.csv  (rename to <studentID>_final.csv for Kaggle)"
