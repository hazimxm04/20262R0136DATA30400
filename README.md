# DATA304 Final Project: Which Product Are These Reviews About? (20262R0136DATA30400)

Final method (best Kaggle Recall@10 = **0.65646**):
1. **Dense retrieval**: `sentence-transformers/all-MiniLM-L6-v2` fine-tuned on `train_gold.json` with a symmetric
   in-batch contrastive loss (InfoNCE, scale 20). Each of the 5 reviews of an instance is embedded separately and the
   5 vectors are averaged into one query vector; products are ranked by cosine similarity.
2. **BM25** (bm25s, k1=3.0, b=1.0) over the 5 concatenated reviews vs. title+store+features+description.
3. **Fusion**: min-max normalise both scores over each query's top-200, `0.8*dense + 0.2*BM25`, keep the top 100.
4. **Learning-to-rank**: LightGBM LambdaRank over the 100 candidates (15 features: cosine stats over the 5 reviews,
   BM25 scores, ranks, fused score). It is trained on the 10% hold-out split of `train_gold.json` that the encoder
   never saw. Test-time input is only the provided data.

Rules followed: only the provided dataset is used, no external data, no LLM/API calls. The base encoder's model card
documents its training data (no Amazon data). All seeds are fixed to 42 (`src/common.py`).

## Setup
    pip install -r requirements.txt
Put the four provided files in `./data/`: `catalog.json`, `train_gold.json`, `test_queries.json`,
`category_taxonomy.txt` (not committed). Set `DATA_DIR` to use another folder.

## Reproduce the best submission (single command, needs a CUDA GPU, about 30 min)
    bash run_all.sh
Writes `outputs/final_submission.csv`. Rename it to `<studentID>_final.csv` for Kaggle.
The fine-tuning step is skipped if `outputs/ft_all-MiniLM-L6-v2_lr2e-05_ep6_bs128_best/` exists; a copy of that
checkpoint can be downloaded here: **TODO: add Google Drive link**.
Note: GPU training is not bit-for-bit deterministic across hardware, so scores can differ slightly from 0.65646.

## Scripts
| File | Purpose |
|---|---|
| `src/common.py` | data loading, text cleaning, seeds, Recall@10, train/val split, Kaggle CSV writer |
| `src/01_explore.py` | dataset statistics |
| `src/02_bm25.py` | BM25 baseline (`--mode val|test`) |
| `src/03_dense.py` | zero-shot or fine-tuned dense retrieval |
| `src/04_finetune.py` | contrastive fine-tuning (`--hardneg` = hard-negative ablation) |
| `src/05_fusion.py` | BM25 + dense score fusion, alpha sweep on val |
| `src/06_ltr.py` | LightGBM LambdaRank reranker |

## Results
See [RESULTS.md](RESULTS.md) for all variants and Kaggle scores.
