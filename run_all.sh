#!/bin/bash
# Reproduces the submitted Kaggle entry: Recall@10 = 0.75969 (public leaderboard).
#
# The submitted system is a reciprocal-rank fusion of TWO complete pipelines that differ
# only in their encoder (mpnet and roberta-large). Each pipeline is BM25 + dense retrieval,
# score fusion, then a LightGBM LambdaRank reranker with lexical-overlap features.
#
# Needs a CUDA GPU and the dataset in ./data.
#   bash run_all.sh        -> writes outputs/final_submission.csv
#
# If the two checkpoints are already present (downloaded from the Google Drive link in
# README.md), the fine-tuning steps are skipped and this takes about 50 minutes.
# Training both encoders from scratch adds roughly 6 hours.
set -euo pipefail
cd "$(dirname "$0")"
export DATA_DIR="${DATA_DIR:-data}"

MPNET="outputs/ft_all-mpnet-base-v2_lr2e-05_ep6_bs32_best"
ROBERTA="outputs/ft_all-roberta-large-v1_lr2e-05_ep6_bs16_best"
DROP="doclen,titlelen,title_cov,title_cov_max,feat_cov"

# ---- 1. Encoders (skipped when the checkpoints already exist) ----
if [ ! -d "$MPNET" ]; then
    echo ">>> fine-tuning all-mpnet-base-v2 (6 epochs, bs 32)"
    python src/04_finetune.py --model sentence-transformers/all-mpnet-base-v2 --epochs 6 --bs 32
fi

if [ ! -d "$ROBERTA" ]; then
    echo ">>> fine-tuning all-roberta-large-v1 (6 epochs, bs 16)"
    python src/04_finetune.py --model sentence-transformers/all-roberta-large-v1 --epochs 6 --bs 16
fi

# ---- 2. Component pipelines ----
# NOTE: the mpnet component uses --max_len 384 and the roberta component the default 256.
# 384 was the better setting for mpnet (see the report, Section 3.3). Both flags are load-bearing:
# changing either produces a different, slightly worse submission.
echo ">>> component 1: mpnet, max_len 384"
python src/16_ltr_lexical_v2.py --mode test --model "$MPNET" --max_len 384 --drop "$DROP"

echo ">>> component 2: roberta-large, max_len 256"
python src/16_ltr_lexical_v2.py --mode test --model "$ROBERTA" --drop "$DROP"

# ---- 3. Rank fusion of the two ----
echo ">>> blending"
python src/18_blend.py --out outputs/final_submission.csv \
    "outputs/ltr_lexical_v2_$(basename "$MPNET")_submission.csv" \
    "outputs/ltr_lexical_v2_$(basename "$ROBERTA")_submission.csv"

echo "Done: outputs/final_submission.csv  (rename to <studentID>_final.csv for Kaggle)"
