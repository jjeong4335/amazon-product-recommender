# MLOps lifecycle on the real Amazon data

Amazon Reviews 2023, Video_Games, 5-core, official timestamp split; 20000 training users sampled (159,809 train / 6,287 valid / 5,675 test rows). Run 2026-12-13T18:32:06+00:00 -> 2026-12-13T18:36:25+00:00 (4.3 min), Python 3.14.8.

Gates: NDCG@10 >= 0.005, coverage >= 0.01, not significantly worse than the champion, mean drop <= 5% of its NDCG@10.

| step | outcome |
|---|---|
| train v1: SASRec, default config, seed 0 | registered v1: validation NDCG@10 0.0081, Recall@10 0.0150, coverage 6.1% (3125 users), 200 s |
| compare and promote (v1) | **promoted** v1 vs champion v (none). all gates passed |
| train v2: routine retrain, seed 1 | registered v2: validation NDCG@10 0.0057, Recall@10 0.0096, coverage 0.1% (3125 users), 36 s |
| compare and promote (v2) | **rejected** v2 vs champion v1. coverage 0.0011 < floor 0.01; paired ΔNDCG@10 -0.0024 [-0.0044, -0.0004]: significantly worse than v1; paired ΔNDCG@10 -0.0024 [-0.0044, -0.0004]: mean drop larger than 5% of the champion's NDCG |
| train v3: gate check, 1 epoch at lr 1e-5 | registered v3: validation NDCG@10 0.0002, Recall@10 0.0005, coverage 26.9% (3125 users), 12 s |
| compare and promote (v3) | **rejected** v3 vs champion v1. ndcg@10 0.0002 < floor 0.005; paired ΔNDCG@10 -0.0079 [-0.0100, -0.0060]: significantly worse than v1; paired ΔNDCG@10 -0.0079 [-0.0100, -0.0060]: mean drop larger than 5% of the champion's NDCG |
| rollback drill | skipped: no previous champion (no challenger was promoted over v1) |
| monitor champion on the test period | champion v1: NDCG@10 0.0051 on 2493 test users (validation 0.0081); PSI item popularity 6.251, ratings 0.014, activity 0.046; unseen items 62.2%; retrain recommended: True (item_popularity_psi 6.251 > 0.2; unseen_item_share 62.2% > 20%; NDCG@10 fell 38% vs validation (> 30%)) |

Registry aliases at the end: champion = v1, challenger = v3, previous = none

Every decision is also written to the model version's tags in the MLflow registry (`mlflow ui --backend-store-uri sqlite:///runs/mlops_real/mlruns.db`).
