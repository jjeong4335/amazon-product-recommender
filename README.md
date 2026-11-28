# Amazon Recommender: from baselines to a served, evaluated model

Recommends Video Games from 814K Amazon reviews (Amazon Reviews 2023, 5-core), and shows each model beats the last on the official time-based split, with bootstrap confidence intervals.

> **Status:** stages 1-3 of 6 coded (data, evaluation, models). Results below are TBD until the first run on the real data; every number is generated from `results/*.json`, never typed by hand.

## Stages

| Stage | What | Status |
|---|---|---|
| 1. Data | official splits + metadata loader, Parquet cache, data quality report, cold-start accounting | done (tested on fake files) |
| 2. Evaluation | Recall@10 / NDCG@10, 95% bootstrap CIs, paired bootstrap between models, both official splits | done (tested on fake files) |
| 3. Models | Popular, RecentPopular, ItemKNN, ALS (numpy), LightGBM LambdaRank on RRF-merged candidates | code + tests (ranker verified with a LightGBM stub; real run pending) |
| 4. Serving | FastAPI + PostgreSQL + Docker + CI, p50/p95 latency | planned |
| 5. Docs | README, INTERVIEW.md, DECISIONS.md | planned |
| 6. LLM | natural-language search, personalised re-ranking, grounded reasons | planned |

## Data (Amazon Reviews 2023, Video_Games 5-core)

```bash
bash scripts/download_data.sh                  # official timestamp + last_out splits and item metadata -> data/raw/
python -m recsys.data_quality                  # reports/data_quality_timestamp.md
python -m recsys.data_quality --split last_out
```

Interactions are reviews, not a full purchase history. Item `average_rating` / `rating_number` are never used as features: they were collected in 2023 and include reviews from the test period.

Source: Hou et al. 2024, *Bridging Language and Items for Retrieval and Recommendation* (BLaIR), arXiv:2403.03952, McAuley Lab, UCSD. No license is stated; this is a non-commercial portfolio project and the data are not redistributed.

## Evaluation method

- **Official splits.** `timestamp` (main): one global cut-off, so nothing from the future is in training. `last_out` (comparison): each user's last two interactions are valid/test, which is what many papers report.
- **Cold start.** Valid/test rows whose user or item never appears in the training history are excluded and counted (new users, new items, rows, share).
- **Relevant** = items the user interacted with in the evaluation part and hadn't interacted with before.
- **Tuning on valid, one test run per model.** Settings are picked on valid by NDCG@10; the model is retrained on train + valid and scored on test once.
- **Uncertainty.** 95% bootstrap CIs over users (1,000 resamples, seed 0), and a paired bootstrap on the per-user difference between two models.
- Precision@10 and hit rate are not reported: with leave-one-out each user has one relevant item, so P@10 is capped at 0.1 and hit rate equals Recall@10.

## Results

See [`results/results.md`](results/results.md) (TBD until the first real run).

```bash
python -m recsys.evaluate --split timestamp
python -m recsys.evaluate --split last_out
```

## Tests

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```
