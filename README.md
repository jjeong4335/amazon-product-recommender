# Movie Recommender: from baselines to a served, evaluated model

Recommends movies from 100,000 MovieLens ratings, and proves each model is
better than the last with an evaluation that can't peek at the future.

> **Status:** stage 1 of 4 (models + offline evaluation). Numbers below are
> filled in from `results/results.md` after a real run; nothing is typed by hand.

## Stages

| Stage | What | Status |
|---|---|---|
| 1. Models + evaluation | time split, popular / genre / item-kNN / ALS, Precision/Recall/NDCG/coverage, tuning on validation | ✅ code + tests |
| 2. Learning-to-rank | LightGBM ranker on candidates from ALS + item-kNN (features: scores, popularity, genre match, recency) | planned |
| 3. Service | FastAPI + PostgreSQL + Redis cache, JWT auth, Docker, GitHub Actions CI/CD, AWS; p50/p95 latency under load | planned |
| 4. LLM layer | natural-language requests → embedding search → LLM re-ranking with reasons, evaluated for grounding | planned |

## Evaluation method

- **Global time split** (80 / 10 / 10 by timestamp). Every validation and test rating is later than every training rating; a random split would let the model see the future.
- **Relevant** = rated ≥ 4.0 and not already rated in the training history.
- **Warm users only**; cold-start users in the test slice are counted and reported.
- **Tuning on validation, one test run per model**: each model's settings are picked on validation by NDCG@10, retrained on train + validation, then scored on test once.
- **Metrics**: Precision@10, Recall@10, NDCG@10, Hit rate@10, catalog coverage, ms per user.

## Models

| Model | Idea |
|---|---|
| `popular` | most-liked movies in the training period, same list for everyone |
| `genre_popular` | popularity weighted by the user's liked-genre profile |
| `item_knn` | item-item cosine on the implicit matrix, shrinkage, top-n neighbours ("because you watched X") |
| `als` | implicit-feedback matrix factorisation (Hu, Koren & Volinsky 2008), confidence = 1 + α·rating, exact alternating ridge solves in numpy |

## Results

_Run `python -m recsys.evaluate` to produce `results/results.md`._

## Data (Amazon Reviews 2023, Video_Games 5-core)

```bash
bash scripts/download_data.sh        # official timestamp + last_out splits and item metadata -> data/raw/
python -m recsys.data_quality        # reports/data_quality_timestamp.md
python -m recsys.data_quality --split last_out
```

Interactions are reviews, not a full purchase history. Source: Hou et al. 2024, *Bridging Language and Items for Retrieval and Recommendation* (BLaIR), arXiv:2403.03952, McAuley Lab, UCSD. No license is stated; this is a non-commercial portfolio project and the data are not redistributed.

## Run

```bash
pip install -r requirements.txt
python -m recsys.evaluate          # downloads ml-latest-small on first run (~1 MB)
python -m pytest -q
```

Data: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4). The dataset is downloaded at run time and not redistributed here.
