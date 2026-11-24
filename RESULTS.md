# Results

Recall@10. "Val" is a fixed 10% hold-out of `train_gold.json` (seed 42); "Kaggle" is the public leaderboard score.

| Method | Val R@10 | Kaggle R@10 |
|---|---|---|
| BM25 (k1=3.0, b=1.0, 5 reviews concatenated) | 0.4425 | 0.47406 |
| Dense, zero-shot (all-MiniLM-L6-v2, mean of 5 review embeddings) | 0.3515 | 0.36891 |
| Dense, fine-tuned, in-batch negatives, 3 epochs | 0.587 | 0.59643 |
| + hard negatives (zero-shot ranks 3-32), 3 epochs | 0.539 | not submitted |
| + hard negatives (zero-shot ranks 10-60), 6 epochs | 0.574 | not submitted |
| Dense, fine-tuned, in-batch negatives, 6 epochs | 0.6100 | 0.62251 |
| Fine-tuned dense + BM25 score fusion (alpha = 0.8) | 0.6290 | 0.64850 |
| LightGBM LambdaRank reranker, first try (17 features, 31 leaves; 5-fold CV on val) | 0.5955 | not submitted |
| LightGBM LambdaRank reranker, regularized (15 features, 7 leaves, 100 trees; 5-fold CV on val) | 0.6375 | **0.65646** |

## Notes
- Hard negatives lowered val recall in both settings tried, so the final model uses in-batch negatives only.
- Fusion: min-max normalise BM25 and dense scores over each query's top-200, then `alpha*dense + (1-alpha)*bm25`; alpha chosen on val.
- LTR is trained on the val split only (the fine-tuned encoder never saw those queries). The first try overfit (product-length features ranked highest); dropping `doclen`/`titlelen` and using a smaller model fixed it.
- LTR candidates: top-100 by the fused score (candidate recall@100 = 0.9375 on val).
