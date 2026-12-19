# DATA304 Final Project Fall 2026: Which Product Are These Reviews About?
 
Problem Statement: Given five reviews of one product, retrieve the correct
product from a 50,000-item catalog and return ten ranked candidates per query.
 
**Final Kaggle Recall@10: 0.75969** (public leaderboard).
 
The submitted system is a rank fusion of two complete retrieve-and-rerank pipelines that
differ only in their encoder. Reproducing it means running the pipeline twice, once per
encoder, then blending the two submission files.
 
---
 
## Setup
 
```bash
pip install bm25s PyStemmer sentence-transformers lightgbm torch numpy
```
 
Place the provided dataset in `data/`:
 
```
data/catalog.json
data/train_gold.json
data/test_queries.json
```
 
Or point `DATA_DIR` at it. All scripts read the path from `common.py`, which honours that
environment variable.
 
Random seeds are fixed at 42 throughout (`common.py` seeds Python, NumPy and PyTorch
including CUDA; LightGBM runs with `deterministic=True` and `force_row_wise=True`).
 
---
 
## Reproducing the submitted result
 
### Option A — from the released checkpoints (about 50 minutes on one GPU)
 
Download both checkpoints from
[Google Drive](https://drive.google.com/drive/folders/10dflRlcWyJ3UMXgNxYIfUFQQk_vKhlJz?usp=sharing)
(`mpnet_best.zip` and `roberta_best.zip`) and unzip them into `outputs/`, so that you have:
 
```
outputs/ft_all-mpnet-base-v2_lr2e-05_ep6_bs32_best/
outputs/ft_all-roberta-large-v1_lr2e-05_ep6_bs16_best/
```
 
Then run the two pipelines and blend them:
 
```bash
# Component 1 — mpnet. NOTE: --max_len 384, not the default 256.
python src/16_ltr_lexical_v2.py --mode test \
  --model outputs/ft_all-mpnet-base-v2_lr2e-05_ep6_bs32_best \
  --max_len 384 \
  --drop doclen,titlelen,title_cov,title_cov_max,feat_cov
 
# Component 2 — roberta-large, at the default 256.
python src/16_ltr_lexical_v2.py --mode test \
  --model outputs/ft_all-roberta-large-v1_lr2e-05_ep6_bs16_best \
  --drop doclen,titlelen,title_cov,title_cov_max,feat_cov
 
# Rank fusion of the two.
python src/18_blend.py --out outputs/final_submission.csv \
  outputs/ltr_lexical_v2_ft_all-mpnet-base-v2_lr2e-05_ep6_bs32_best_submission.csv \
  outputs/ltr_lexical_v2_ft_all-roberta-large-v1_lr2e-05_ep6_bs16_best_submission.csv
```
 
`outputs/final_submission.csv` is the submitted file. Rename it to `2024320103_final.csv`
for Kaggle.
 
**Both flags matter.** The mpnet component uses a 384-token document limit and the roberta
component uses the default 256; 384 was the better setting for mpnet (Section 3.3 of the
report). The `--drop` list removes four features that measured near-zero importance. Omitting
either flag produces a different, slightly worse submission.
 
### Option B — from scratch, including encoder training (about 6 hours on one GPU)
 
```bash
python src/04_finetune.py --model sentence-transformers/all-mpnet-base-v2 --epochs 6 --bs 32
python src/04_finetune.py --model sentence-transformers/all-roberta-large-v1 --epochs 6 --bs 16
```
 
These write the two checkpoint directories named above. Then follow Option A's inference and
blend commands.
 
---
 
## Pipeline
 
Each component pipeline has four stages:
 
1. **BM25 retrieval** over `title + store + features + description`, k1=3.0, b=1.0, plus a
   title-only index (k1=1.5, b=0.75) used as a reranker feature.
2. **Dense retrieval** with a contrastively fine-tuned bi-encoder. Each of a query's five
   reviews is embedded separately, then mean-pooled.
3. **Score fusion**, min-max normalised per query over each list's top-K, combined as
   `0.8 x dense + 0.2 x bm25`.
4. **LambdaRank reranking** of the fused top 200, using 15 score-shaped features plus 3
   lexical-overlap features (IDF-weighted title coverage, exact brand match, token-fraction
   brand match). Trained on the 2,000-query held-out split only, so the encoder's inflated
   similarities on its own training queries never reach the ranker.
 
The two pipelines are then fused by reciprocal rank with k=60.
 
---
 
## Source files
 
| File | Purpose |
| --- | --- |
| `common.py` | Data loading, seeding, Recall@10, submission writing |
| `01_explore.py`, `00_check_category.py` | Dataset inspection |
| `02_bm25.py` | BM25 baseline |
| `03_dense.py` | Dense retrieval, zero-shot or fine-tuned |
| `04_finetune.py` | Contrastive fine-tuning (in-batch negatives, optional hard negatives) |
| `05_fusion.py` | BM25 + dense fusion, alpha sweep |
| `06_ltr.py` | LambdaRank reranker, score features only |
| `15/16/17_ltr_*.py` | Reranker with lexical-overlap features (16 is the submitted one) |
| `18_blend.py` | Reciprocal-rank fusion of submission files |
| `07_cases.py` | Case-study extraction from out-of-fold predictions |
| `03c`, `04b`, `04c`, `08`-`14` | Ablations: late fusion, query construction, cross-fit, cross-encoder, category features, feature-level ensembling |
| `outputs/results_log.csv` | Every experiment run during development |
 
Ablation scripts are kept in the repository because the report's results table reports their
numbers; they are not part of the submitted pipeline.
 
---
 
## Model compliance
 
All four encoders used during development (`all-mpnet-base-v2`, `all-roberta-large-v1`,
`all-MiniLM-L6-v2` and `all-distilroberta-v1`) come from the sentence-transformers `all-*`
family, fine-tuned from their respective base models on the same 1B-pair corpus. That corpus's
dataset table was checked and contains no Amazon dataset: its sources are Reddit, Stack
Exchange, S2ORC, WikiAnswers, PAQ, MS MARCO, Yahoo Answers, image captions and similar.

The `multi-qa-*` family was considered and deliberately avoided: it is attractive for this task,
being trained for asymmetric query-to-document retrieval, but its training data includes
Amazon-QA, which the course's Honor Code rules out.
 
---
 
## Verification
 
A fresh clone of this repository, plus the two released checkpoints, was run end to end and
the resulting submission scored **0.75878** against the submitted run's **0.75969**.
 
The two prediction files differ only by reordering among near-tied candidates. Document
embeddings are cached as float16 and GPU matrix operations are not bit-reproducible, so
byte-identical output is not achievable; the pipeline, the flags and the result reproduce.
