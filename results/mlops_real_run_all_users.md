# MLOps lifecycle on the real Amazon data

Amazon Reviews 2023, Video_Games, 5-core, official timestamp split; all training users sampled (736,827 train / 34,510 valid / 43,249 test rows). Run 2026-12-13T18:40:54+00:00 -> 2026-12-13T19:02:01+00:00 (21.1 min), Python 3.14.8.

Gates: NDCG@10 >= 0.005, coverage >= 0.01, not significantly worse than the champion, mean drop <= 5% of its NDCG@10.

| step | outcome |
|---|---|
| train SASRec, default config, seed 0 | registered v1: validation NDCG@10 0.0088, Recall@10 0.0170, coverage 4.3% (5000 users), 493 s |
| compare and promote (v1: SASRec, default config, seed 0) | **promoted** v1 vs champion v (none). all gates passed |
| train routine retrain, seed 1 | registered v2: validation NDCG@10 0.0114, Recall@10 0.0189, coverage 5.9% (5000 users), 669 s |
| compare and promote (v2: routine retrain, seed 1) | **promoted** v2 vs champion v1; paired ΔNDCG@10 +0.0026 [+0.0006, +0.0046]. all gates passed |
| train gate check, 1 epoch at lr 1e-5 | registered v3: validation NDCG@10 0.0002, Recall@10 0.0002, coverage 18.4% (5000 users), 71 s |
| compare and promote (v3: gate check, 1 epoch at lr 1e-5) | **rejected** v3 vs champion v2. ndcg@10 0.0002 < floor 0.005; paired ΔNDCG@10 -0.0112 [-0.0134, -0.0092]: significantly worse than v2; paired ΔNDCG@10 -0.0112 [-0.0134, -0.0092]: mean drop larger than 5% of the champion's NDCG |
| rollback drill | champion v2 -> v1 (drill: verify the previous champion can be restored) |
| monitor champion on the test period | champion v1: NDCG@10 0.0076 on 5000 test users (validation 0.0088); PSI item popularity 6.195, ratings 0.019, activity 0.074; unseen items 60.5%; retrain recommended: True (item_popularity_psi 6.195 > 0.2; unseen_item_share 60.5% > 20%) |

Registry aliases at the end: champion = v1, challenger = v3, previous = none

Every decision is also written to the model version's tags in the MLflow registry (`mlflow ui --backend-store-uri sqlite:///runs/mlops_real[_TAG]/mlruns.db`).
