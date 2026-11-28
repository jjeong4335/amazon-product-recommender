# Amazon Recommender: baselines → two-stage ranker → served API

**What:** recommends video games to Amazon users, from simple popularity up to a LightGBM ranker over ALS / ItemKNN / recency candidates, served by FastAPI + PostgreSQL (pgvector), with a Next.js + TypeScript web app (search, product pages, sign-in, wishlist) tested end to end with Playwright.
**Data:** Amazon Reviews 2023, Video_Games 5-core (94,762 users, 25,612 items, 814,586 reviews), official time-based split.
**Result:** on the leakage-free time split, a plain "most reviewed in the last 180 days" list (NDCG@10 0.0204) beat every personalised model, including the first ranker (0.0139). Redesigning the ranker's candidates around that finding lifted it to 0.0210 (+51%): level with the recency list (paired difference not significant) while covering 91× more of the catalogue, and +0.0112 NDCG@10 over ALS. Every number here is generated from [`results/`](results/).

[![CI](https://github.com/jjeong4335/amazon-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/jjeong4335/amazon-recsys/actions/workflows/ci.yml)

## Architecture

```mermaid
flowchart LR
  A[download_data.sh<br/>official 5-core splits + metadata] --> B[data_amazon.py<br/>normalise, Parquet cache,<br/>cold-start accounting]
  B --> Q[data_quality.py<br/>report]
  B --> C[candidate models<br/>ALS · ItemKNN · RecentPopular]
  C --> D[LightGBM LambdaRank<br/>union of top-100 candidates]
  C --> E[evaluate.py<br/>tune on valid, test once,<br/>bootstrap + paired CIs]
  D --> E
  C --> F[export_serving.py<br/>precompute top-k, neighbours,<br/>cold-start fallback]
  F --> G[(PostgreSQL)]
  G --> H[FastAPI<br/>/recommend /similar /search /health]
```

## Results (test, scored once per model; mean [95% bootstrap CI])

Full tables, paired comparisons and run details: [`results/results.md`](results/results.md).

**`timestamp` split (main).** One global cut-off, so nothing from the future is in training. 56.6% of test rows belong to a user or item never seen in training; they are excluded and counted.

| model | NDCG@10 | Recall@10 |
|---|---|---|
| popular | 0.0035 [0.0027, 0.0043] | 0.0062 |
| item_knn | 0.0064 [0.0053, 0.0074] | 0.0106 |
| als | 0.0098 [0.0085, 0.0112] | 0.0152 |
| ranker, first version (RRF of ALS + ItemKNN, 100 candidates) | 0.0139 [0.0124, 0.0154] | 0.0229 |
| recent_popular (180 days) | 0.0204 [0.0186, 0.0225] | 0.0322 |
| **ranker, current (union of 3 × top 100 + recency features)** | **0.0210 [0.0191, 0.0229]** | **0.0353** |

Paired on the same 10,049 users: ranker − ALS = +0.0112 NDCG@10 [+0.0093, +0.0133]; ranker − recent_popular = +0.0006 [−0.0015, +0.0025], not significant. The ranker matches the recency list's accuracy while personalising: its top 10s cover 5.94% of the catalogue against 0.07% for the single recency list. The most-used features are item popularity and recent popularity.

**`last_out` split (comparison with papers).** Each user's last two reviews are valid/test; other users' later reviews stay in training.

| model | NDCG@10 | Recall@10 |
|---|---|---|
| recent_popular (90 days, chosen on valid) | 0.0073 [0.0068, 0.0078] | 0.0118 |
| popular | 0.0127 [0.0122, 0.0133] | 0.0249 |
| item_knn | 0.0409 [0.0399, 0.0419] | 0.0727 |
| als | 0.0423 [0.0412, 0.0433] | 0.0772 |
| ranker, first version | 0.0499 [0.0487, 0.0509] | 0.0897 |
| **ranker, current** | **0.0502 [0.0490, 0.0513]** | **0.0899** |

Paired on the same 94,693 users, the current ranker beats ALS by +0.0078 NDCG@10 [+0.0072, +0.0085]. Here the candidate redesign changed little (0.0499 → 0.0502): recency carries almost no signal on this split, so the old candidates were already close to the best available.

The two splits disagree: `last_out` lets training see other users' future reviews, so collaborative models score about 4× higher and recency looks useless; `timestamp` is closer to what a live system faces.

### What the first results changed

The first ranker used an RRF merge of ALS + ItemKNN cut to 100 candidates. Only 5.5% of test answers were among them, which caps any ranker, and 87% of training users had no positive candidate at all. [`scripts/candidate_recall.py`](scripts/candidate_recall.py) compared strategies on valid ([`results/candidate_recall_timestamp.json`](results/candidate_recall_timestamp.json)):

| candidates | answers reachable (valid) |
|---|---|
| RRF(ALS, ItemKNN) cut to 100 (first ranker) | 8.3% |
| RecentPopular top 100 alone | 15.9% |
| **union of top 100 from ALS, ItemKNN, RecentPopular (current)** | **23.2%** |

The ranker now uses the union (about 260 items per user) plus recency features (`recent_score`, `recent_rank`). On test the candidate recall rose from 5.5% to 17.1%, and users with no positive candidate fell from 87% to 67% of the training set.

### ALS at Amazon scale

ALS is implemented in numpy (exact alternating ridge solves) so every step can be explained. The first loss computation built the dense users × items matrix: a theoretical 19.4 GB at this size (94,762 × 25,612 × 8 bytes; estimated, never allocated). The loss is now computed from factor Gram matrices plus observed cells only. Peak memory measured on synthetic data of the same size: **0.88 GB** ([`results/bench_als.json`](results/bench_als.json)). Settings and the overfitting check: [`results/als_tuning_timestamp.png`](results/als_tuning_timestamp.png). A batched solve was tried and dropped because it was slower than the per-row loop on the real data (see DECISIONS.md).

## Serving

```bash
docker compose up -d --build                                   # PostgreSQL + API
export DATABASE_URL=postgresql://recsys:recsys@localhost:5432/recsys
python scripts/export_serving.py --model recent_popular        # or als; loads a new model version
curl "localhost:8000/recommend/<user_id>?k=10"
python scripts/latency.py --requests 1000                      # p50 / p95 -> results/latency.json
```

- Recommendations are precomputed offline; a request is one primary-key lookup (`model_version, user_id, rank`).
- Unknown users get the RecentPopular list, labelled `"source": "fallback_cold_start"`.
- Every response carries `model_version`. A new version is loaded and switched to active in one transaction, so readers never see a half-loaded model.
- `/search` has three modes: `keyword` (PostgreSQL full-text search on titles, GIN index), `semantic` (title embeddings in pgvector, HNSW index) and `hybrid` (reciprocal rank fusion of both). See the next section.
- CI runs the API and a schema → load → query test against a real PostgreSQL 16 service.
- Latency (`results/latency.json`): over 1,000 requests to `/recommend` after 50 warm-up requests, 10% of them unknown users, one at a time against the local docker compose stack on an 8-core / 8.6 GB laptop: **p50 2.17 ms, p95 2.88 ms, p99 3.54 ms**. This includes HTTP, FastAPI and one PostgreSQL lookup, not network distance.
- Loaded version v1 (recent_popular): 1,895,240 precomputed recommendations, 512,230 item neighbours, 25,612 items.

## Method

- **Official splits** (`timestamp` main, `last_out` comparison). The data are reviews, not a full purchase history.
- **Relevant** = items reviewed in the evaluation part and not reviewed before.
- **Tuning on valid, one test run per model**; final models are retrained on train + valid.
- **Ranker protocol:** candidate models trained on train; valid users split at random into A (training labels) and B (early stopping and settings); users with no positive candidate are left out of training only, never out of evaluation, and answers are never forced into the candidate set.
- **No leakage from metadata:** item `average_rating` / `rating_number` (collected in 2023) are never loaded; every feature is computed from the training history; "last 180 days" ends at the last training timestamp.
- **Uncertainty:** user-level bootstrap (1,000 resamples) and paired bootstrap for model differences.

Design choices and rejected alternatives: [`DECISIONS.md`](DECISIONS.md). Interview prep: [`INTERVIEW.md`](INTERVIEW.md).

## Run

```bash
pip install -r requirements.txt -r requirements-dev.txt      # macOS + LightGBM: conda install -c conda-forge llvm-openmp
bash scripts/download_data.sh
python -m recsys.data_quality
python -m recsys.evaluate --split timestamp                  # about 30 min on a laptop
python -m recsys.evaluate --split last_out
python -m pytest -q                                          # CI also runs LightGBM, FastAPI and PostgreSQL tests
cd web && npm install && npm run typecheck                   # web app; e2e: npm run e2e (needs the API with demo data)
```

## Limitations

- Reviews ≠ purchases: an interaction means the user reviewed the item.
- Cold start: on the time split most test rows involve a new user or item; they are excluded from the CF evaluation and served the recency fallback.
- Popularity bias: RecentPopular's top 10 covers 0.07% of the catalogue.
- The Video_Games category is mostly hardware in recent reviews: of the 100 products most reviewed in the last 180 days, 83 are accessories, 3 consoles and 5 games. So the strong recency baseline largely predicts which accessories people review next. The site splits its "trending" list into games and hardware (`recsys.data_amazon.item_kind`, from the category path). The evaluated fallback list is unchanged.
- Search queries are built from the metadata, not taken from real users' search logs. Category labels are noisy (an item can fit a sibling category), so precision@10 understates all methods equally.
- Item metadata is a 2023 snapshot; titles and categories are assumed not to change over time.

## Data

Hou et al. 2024, *Bridging Language and Items for Retrieval and Recommendation* (BLaIR), arXiv:2403.03952, McAuley Lab, UCSD. No license is stated; this is a non-commercial portfolio project and the data are not redistributed.
