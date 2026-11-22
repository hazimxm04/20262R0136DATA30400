# Results (Recall@10)
# results below are based on versions and history results 

| Method | Local val | Kaggle |
|---|---|---|
| BM25 (k1=3, b=1) | 0.4425 | 0.47406 |
| Dense zero-shot (all-MiniLM-L6-v2) | 0.3515 | 0.36891 |
| Dense fine-tuned (in-batch negatives, 3 epochs) | 0.587 | 0.59643 |