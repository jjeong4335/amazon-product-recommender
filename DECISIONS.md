# Design Decisions

Each entry records what was chosen, the alternatives rejected, and why. Numbers come from files in `results/`; any number that does not is marked as such.

## Data

**Use Amazon Reviews 2023, Video_Games 5-core**
- Rejected alternatives
  - MovieLens: overused, and lacks review text and scale.
  - Books: 776K users at 5-core, too large for numpy ALS on a laptop.
  - H&M: requires a Kaggle account and has competition-rule constraints.
- Why
  - The 5-core size (94,762 users / 25,612 items / 814,586 interactions) matches figures reported by others, so the loader can be validated against them.
  - Review text makes a later LLM step straightforward.

**The data is reviews, not purchases**
- All documents say "interaction (review)". The word "purchase" is not used.

**Do not read `average_rating` or `rating_number` from the metadata**
- These values were captured in 2023 and already include test-period reviews. Using them as features would leak future information.
- Average ratings are computed directly from training-period reviews.

## Evaluation

**Use both official splits: timestamp (main) and last_out (for comparison with papers)**
- Rejected alternative: a custom 80/10/10 chronological split
  - The official timestamp split has the same property (no future leakage) and is comparable with other results, so a custom split was unnecessary.
- The two splits ranked models differently.
  - On last_out: ALS 0.0423, recent_popular 0.0015.
  - On timestamp: recent_popular scored highest at 0.0204.
  - last_out lets other users' future reviews into training, which favors collaborative filtering. timestamp is closer to real serving conditions, so it is the main split.

**Ground truth = every item newly reviewed in the evaluation period (not only ratings ≥ 4)**
- Matches the official benchmark and the goal of predicting the next item a user interacts with.

**Exclude cold-start, but do not hide it**
- 56.6% of timestamp test rows involve an unseen user or item. Collaborative filtering cannot score them, so they are excluded from evaluation.
- New-user counts, new-item counts and the excluded-row share are always reported alongside results.
- In serving, these users get RecentPopular as a fallback.

**Report both separate and paired confidence intervals**
- Two models' intervals can overlap even when one is consistently better for the same users. Decisions use a paired bootstrap that resamples per-user differences.
- A test (`test_paired_bootstrap_sees_a_consistent_small_gain`) checks this property.

**Drop P@10 and hit rate from results tables**
- Under leave-one-out there is a single target, so P@10 is capped at 0.1 and hit rate equals recall.

## Models

**Implement ALS directly in numpy**
- Rejected alternative: the `implicit` library (faster, but harder to explain internally).
- The first loss computation built the full users × items matrix (theoretically 19.4 GB). It now uses Gram matrices and observed cells only.
  - Peak memory on same-size synthetic data: 0.88 GB (`results/bench_als.json`).
  - 19.4 GB is a calculated estimate, not a measurement.

**Batched solve was tried and dropped**
- Solving users in batches with a single `np.linalg.solve` was measured on the real timestamp data.
  - User step at 64 factors: batched 5.7 s (einsum variant 13.6 s) vs. per-user loop 4.5 s, with higher memory use.
  - Measured once in a cloud dev environment during development; not in `results/`.
- Same results, slower and more complex, so the loop was kept.

**RecentPopular window = 180 days (selected on validation)**
- Validation NDCG@10: 30 d .0137 / 90 d .0166 / 180 d .0178 / 365 d .0144 / 730 d .0127 (development analysis). The search now covers 90/180/365 days and re-selects on validation each run.
- The window ends at the last training timestamp, not at run time.

**Ranker candidates: RRF top 100 → union of each model's top 100**
- The first version merged ALS and ItemKNN with RRF and truncated to 100.
  - Only 5.5% of test targets were in the candidate set.
  - 87% of training users had no target among their candidates.
- Validation candidate recall (`results/candidate_recall_timestamp.json`)
  - RRF 100: 8.3%
  - RecentPopular 100 alone: 15.9%
  - Union of three models: 23.2%
- Merging with RRF and then truncating to 100 mixed the strong source (recent popularity) with weaker ones and cut it off. The union truncates nothing and leaves ranking to the ranker. RRF scores are kept as features.
- Results (`results/eval_timestamp.json`)
  - Test candidate recall: 5.5% → 17.1%
  - Training users with no target in candidates: 87% → 67%
  - Ranker NDCG@10: 0.0139 → 0.0210
- This 0.0210 is statistically tied with RecentPopular (0.0204) (paired difference +0.0006 [−0.0015, +0.0025]). Accuracy is the same, but top-10 catalog coverage rises from 0.07% to 5.94%, so recommendations are personalized.

**Ranker training: split validation into A/B**
- Using the same validation set for training labels, early stopping and hyperparameter selection makes validation scores optimistic and model selection unreliable. The test set is held out separately, so test itself is not contaminated.
- Users with no target among candidates are dropped from training only. They stay in evaluation, and targets are never forced into candidates.

**LightGBM uses the `eval_set` argument**
- Deprecated in 4.7 but works across all 4.x. Switching to the new `eval_X` argument caused a type error in CI, so it was reverted; only the warning is suppressed.

## Serving

**Precompute recommendations; the API only reads**
- Rejected alternative: model inference per request
- Each request is a single primary-key lookup (`model_version, user_id, rank`), so latency is predictable. Training is a heavy offline job, kept separate from serving.

**Switch model versions in a single transaction**
- A new version is fully loaded first, then the active version is switched within one transaction. Readers never see a half-loaded model.
- A partial unique index guarantees exactly one active version, so the switch is two steps: deactivate the old version, then activate the new one.

**Search uses PostgreSQL full-text search**
- Rejected alternative: Elasticsearch (overkill at this scale)
- Titles have a generated `tsvector` column with a GIN index. Semantic search is covered below.

**Service layer independent of web framework and database**
- Rules (k range, cold-start fallback, 404/503 decisions) live in `serving/service.py` and are tested against an in-memory fake store. FastAPI and PostgreSQL are thin adapters. CI runs integration tests against real PostgreSQL 16.

**Semantic search with pgvector; embeddings with fastembed (bge-small)**
- Rejected alternative 1: a separate vector DB (Pinecone, Qdrant, etc.). With 25K items, PostgreSQL is sufficient: no extra component to operate, and joins with titles happen in one query.
- Rejected alternative 2: sentence-transformers. It pulls in PyTorch and makes the API image several GB. fastembed uses ONNX and is lightweight; the model is downloaded at image build time, so serving needs no network access.
- Model: BAAI/bge-small-en-v1.5 (384 dimensions, MIT license), small enough for a laptop CPU.
- HNSW index with `ef_search = 100`. Top-10 agreement with exact search: 99.2% (category) / 95.1% (description).
- Evaluation was kept fair.
  - Both indexes see **titles only**.
  - Queries are built from non-title fields (category, description).
  - Description queries have title words removed.
- Result: category-query precision@10 rose from 0.107 to 0.348. Paired difference on the same queries: +0.241 [+0.196, +0.288].

**Hybrid search (RRF) is not the default**
- The expectation was that combining keyword and semantic search would help. Measured on both query sets, it was significantly worse than semantic search alone (category −0.072).
- Cause: for long queries to return results, the keyword side must match on any single word, and that list is low quality (0.146). RRF merges by rank only, so a weak list dilutes the result.
- `mode=hybrid` remains as an option for keyword-heavy queries where the exact model name appears in the title (e.g. "PS5 DualSense").
- Limitation: queries are built from metadata, not real user search logs, and category labels are noisy.

## Web app

**Next.js + TypeScript, with Next proxying the API**
- The browser only calls the web app; Next forwards `/api/*` to FastAPI (rewrites).
- No CORS configuration is needed, and the API address is not exposed to the page.
- Rejected alternative: calling the API directly from the browser (requires CORS and a public API address).

**UI tests with Playwright against the real stack**
- Rejected alternative: Jest component tests only (mocked API responses do not verify the connection to the serving layer).
- CI brings up a pgvector DB, the API loaded with demo data, and a Next.js production build, then checks four user flows in a browser.
- Demo data is 24 hand-written titles in three groups (adventure, racing, PC accessories). No dataset download is needed, and since items in a group are neighbors, results like "liked an adventure game → adventure games recommended" can be asserted.

**Tokens are stored in localStorage**
- Kept simple for a demo app. A production service should use httpOnly cookies to mitigate XSS. Documented as a known limitation.

## Sequential deep learning model (SASRec)

**Evaluate SASRec both as a standalone model and as a ranker candidate generator**
- Rejected alternative: a separate project. Keeping it in the same evaluation framework allows paired comparison with existing models on the same users.
- Early stopping uses only items held out from training data. Validation and test are never seen during training.
- Results:
  - Standalone SASRec beats ALS but loses to the recent-popularity list (−0.0074 [−0.0093, −0.0055]).
  - As a candidate source, it raises candidate recall from 17.1% to 19.4%, but the final accuracy gain is not significant (+0.0004 [−0.0013, +0.0019]).
  - The serving model was therefore left unchanged.

**PyTorch and LightGBM conflict on macOS**
- pip-installed torch ships its own libomp, causing a segmentation fault when used with LightGBM in the same process.
- Installing pytorch and llvm-openmp from conda-forge makes both share one libomp, which resolves it.
- The OpenMP build change shifted the same ranker's score from 0.0210 to 0.0223, so conclusions are drawn only from paired comparisons within the same run.

## MLOps

**MLflow for tracking and the registry; aliases, not stages**
- Rejected alternatives: Weights & Biases (hosted account), a hand-rolled JSON registry.
- MLflow runs locally against SQLite with no server, and the same code points at a shared server through `MLFLOW_TRACKING_URI`.
- Stages (Staging/Production) are deprecated in recent MLflow; `champion` / `challenger` / `previous` aliases express the same thing and make rollback a single alias move.

**Package the model as a pyfunc with its item vocabulary**
- The comparison step, the monitor and any server load the model by alias and call the same `predict`, so champion and challenger are always scored by identical code.
- Validation is computed from the logged artifact, not the in-memory model, so a packaging bug shows up as a bad score instead of a silent difference.

**Promotion rule: not significantly worse and within 5%, not "CI above a margin"**
- The stricter non-inferiority rule (paired CI lower bound > −margin) was tried first and rejected an equally good retrain on synthetic data: with a few hundred validation users the interval is wider than the margin, so nothing could be promoted.
- The rule kept: reject if the paired CI is entirely below 0, or if the mean drop exceeds 5% of the champion's NDCG; plus absolute floors so a broken first model is never promoted.

**PSI in numpy instead of Evidently**
- Three distributions and one formula; Evidently would add a large dependency to the training image for that.
- Per-user activity and ratings are compared with the most recent training window of the same length as the new batch. Comparing against the whole training period first flagged a stable batch as drifted (activity PSI 2.6), because a two-year window naturally holds more reviews per user than a two-month one.

## API observability

**prometheus_client with multiprocess mode, not a vendor agent**
- The API runs two uvicorn workers; per-process counters would make every scrape show one worker's share. Multiprocess mode aggregates them through a shared directory that the container empties at start.
- Readiness gauges are computed at scrape time with a custom collector, not a `Gauge`: in multiprocess mode a `Gauge` is written to the shared files and reported once per worker.

**Route templates as labels**
- `route="/recommend/{user_id}"`, never the raw path, so cardinality is bounded by the number of endpoints; unmatched paths share one label.

**Fault injection by environment variable, read at start-up**
- A runtime toggle endpoint would reach only one of the two workers and adds an attack surface. Restarting with `FAULT_ERROR_RATE` / `FAULT_LATENCY_MS` is how the CI drill runs, and both default to off.

**A 2 s pool timeout for the readiness ping**
- With the database down, the pool's default 30 s wait made `/ready` and `/metrics` hang. Readiness must answer fast so an orchestrator can act.
