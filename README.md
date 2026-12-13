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
  G --> H[FastAPI<br/>/recommend /similar /search<br/>/auth /me/wishlist /me/recommendations]
  G --- V[(pgvector<br/>title embeddings, HNSW)]
  H --> W[Next.js + TypeScript<br/>search, product pages, wishlist]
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

## Deep sequential model: SASRec (PyTorch)

Does a transformer over each user's review sequence beat the recency list? `recsys/models/sasrec.py` is SASRec (Kang & McAuley 2018): causal self-attention over the last 50 items, trained to score the next item above a sampled negative. Early stopping uses items held out inside train, so valid and test are untouched. It is evaluated in the same protocol (settings on valid, test once, paired bootstrap), and also added to the ranker as a fourth candidate source (`ranker_seq`). `scripts/eval_sasrec.py` → [`results/sasrec.md`](results/sasrec.md). The other models reuse their earlier best settings.

| model (timestamp split, one run) | NDCG@10 | coverage |
|---|---|---|
| ranker_seq (ALS + ItemKNN + recency + SASRec candidates) | 0.0227 [0.0207, 0.0247] | 6.78% |
| ranker (ALS + ItemKNN + recency candidates) | 0.0223 [0.0205, 0.0244] | 6.06% |
| recent_popular | 0.0204 [0.0186, 0.0225] | 0.07% |
| SASRec, dim 128 | 0.0131 [0.0114, 0.0146] | 8.52% |
| ALS | 0.0098 [0.0085, 0.0112] | 13.57% |

- **SASRec alone:** it beats ALS (+0.0033 [+0.0014, +0.0051]) and ItemKNN (+0.0067 [+0.0050, +0.0083]), but **loses to the recency list** (-0.0074 [-0.0093, -0.0055]). Sequence order adds something over plain collaborative filtering, but not enough to beat "what's popular right now", which matters more in this data (most recent reviews are of accessories).
- **As a candidate source:** it raises candidate recall on test from 17.1% to 19.4%, and the ranker uses its score (49 splits). But the final accuracy gain is **not significant**: ranker_seq − ranker = +0.0004 [-0.0013, +0.0019].
- **Run-to-run variation:** the 3-source ranker scored 0.0223 here and 0.0210 in the main run above. LightGBM's multi-threaded training is not bit-for-bit reproducible across environments (this run used a different OpenMP build). That variation is the size of the differences between rankers, so conclusions come from paired comparisons within one run. In this run both rankers beat the recency list (ranker +0.0019 [+0.0001, +0.0037], ranker_seq +0.0023 [+0.0003, +0.0041]); in the main run the difference was not significant.

## MLOps: tracked training, registry, promotion, rollback, monitoring

`recsys/mlops/` takes SASRec from a script that prints a number to a managed model lifecycle in **MLflow**:

```mermaid
flowchart LR
  T[train.py<br/>SASRec in PyTorch] -->|params, per-epoch loss,<br/>data hash, git commit| R[(MLflow tracking<br/>+ Model Registry)]
  R -->|alias: challenger| P[registry.compare_and_promote<br/>same users, paired bootstrap, gates]
  P -->|pass| CH[alias: champion]
  P -->|fail| X[rejected, reason tagged]
  CH --> M[monitor.py<br/>PSI drift + NDCG on new data]
  M -->|retrain_recommended| T
  CH -.->|rollback| PR[alias: previous]
```

| Step | What happens |
|---|---|
| **Train** | Every hyperparameter is logged, plus the loss (BCE with one sampled negative per position), the optimizer (Adam, β = 0.9/0.98) and the early-stopping rule. Training loss and held-out NDCG@10 are logged per epoch. Each run is tagged with the git commit and a fingerprint of the training data (rows, users, items, time range, content hash). |
| **Register** | The model is logged as a self-contained pyfunc (weights + item vocabulary + config, with a signature that declares `k`) and registered as a new version with the alias `challenger`. Validation is scored by loading that logged artifact, not the in-memory object, so the number belongs to what will be served. |
| **Compare** | Champion and challenger are loaded from the registry and scored by the same code on the same validation users. |
| **Promote** | The challenger replaces the champion only if it clears every gate: NDCG@10 and coverage floors, not significantly worse than the champion (upper end of the paired 95% CI ≥ 0), and a mean drop no larger than 5% of the champion's NDCG. The old champion gets the alias `previous`. Every decision and its reason are written to the version's tags. |
| **Rollback** | `champion` is pointed back to `previous`. The rolled-back version is kept and tagged, and is refused if offered for promotion again. |
| **Monitor** | Population stability index (PSI) of item popularity, ratings and per-user activity between the training data and a new batch, the share of interactions on items the model cannot score, and the champion's NDCG@10 on the batch against its validation NDCG. Any breach sets `retrain_recommended`. |
| **Retrain** | `.github/workflows/retrain.yml` runs weekly: monitor, retrain when recommended (or on demand), promote through the gates. The registry persists between runs in the Actions cache, or on a shared server via the `MLFLOW_TRACKING_URI` secret. |

```bash
pip install -r requirements.txt -r requirements-dl.txt
python -m recsys.mlops.pipeline retrain --data real --users 20000     # train -> register -> compare -> promote
python -m recsys.mlops.pipeline monitor --data real                   # drift + quality of the champion
python -m recsys.mlops.pipeline rollback --reason "bad release"
python -m recsys.mlops.pipeline status
mlflow ui --backend-store-uri sqlite:///mlruns.db                     # browse runs and versions
```

**Run on the real Amazon data** (`scripts/mlops_real_run.py --users 0`: all 91,562 training users, 736,827 training interactions, official `timestamp` split; every comparison on the same 5,000 validation users; 21 minutes on a MacBook CPU). Full record: [`results/mlops_real_run_all_users.md`](results/mlops_real_run_all_users.md).

| Step | Outcome |
|---|---|
| v1: SASRec, seed 0 | registered; validation NDCG@10 0.0088, Recall@10 0.0170 → **promoted** (no champion yet) |
| v2: routine retrain, seed 1 | NDCG@10 0.0114 → **promoted**: paired ΔNDCG@10 +0.0026 [+0.0006, +0.0046], significant; v1 became `previous` |
| v3: gate check, 1 epoch at lr 1e-5 | NDCG@10 0.0002 → **rejected**: below the floor and significantly worse than v2 (−0.0112 [−0.0134, −0.0092]) |
| Rollback drill | champion v2 → v1 restored through the registry aliases; v2 tagged as rolled back |
| Monitor v1 on the test period | NDCG@10 0.0076 (−14% vs validation, under the 30% alert); 60% of test interactions are on items absent from training (item-popularity PSI 6.2) → **retrain recommended** |

An earlier run on a 20,000-user sample ([`results/mlops_real_run_20k_users.md`](results/mlops_real_run_20k_users.md)) showed the gates catching a real failure: the seed-1 retrain collapsed onto a few popular items (coverage 0.1% vs 6.1%) and was rejected. The script now retries a failed retrain with new seeds, as an operations team would. The unseen-item share stays near 60% on the full data, so it is genuine drift (new releases after the training cut-off), not a sampling artefact. The rollback here is a drill: in production v2 would be re-promoted afterwards.

**Verified on synthetic data** (`--data synthetic`, the same code path; `tests/test_mlops.py` and the `mlops` CI job):

| Scenario | Outcome |
|---|---|
| First model (v1) | promoted, validation NDCG@10 0.415 |
| Broken retrain (1 epoch, learning rate 1e-5) | **rejected**: paired ΔNDCG@10 −0.384 [−0.417, −0.354], champion unchanged |
| Comparable retrain (new seed) | promoted: ΔNDCG@10 +0.001 (not significant, within the 5% margin) |
| Rollback | champion back to v1; the rolled-back version cannot be re-promoted by accident |
| Monitor, next period of the same process | item-popularity PSI 0.03, rating PSI 0.001, NDCG −2% → no alert |
| Monitor, drifted batch (new items take over, rating mix changes) | item-popularity PSI 2.91, 34% unseen items, NDCG −83% → `retrain_recommended` |

The first promotion rule required the paired CI's lower bound to sit above a fixed margin. It rejected the comparable retrain above, because with a few hundred validation users the interval is wider than any sensible margin, so nothing could ever have been promoted. The rule now rejects only a significant drop or a mean drop beyond 5% (see `recsys/mlops/config.py`). The weekly `retrain.yml` workflow runs the same lifecycle on a schedule.

## SASRec inference: torch.compile, INT8, ONNX Runtime, TensorRT

The same trained SASRec weights served by each backend (`scripts/bench_inference.py`; GPU run: [`notebooks/tensorrt_colab.ipynb`](notebooks/tensorrt_colab.ipynb)). Latency is one request (one user, batch 1) over 1,000 requests after a warm-up; NDCG@10 is on the full test set with the same top-10 code, compared per user against FP32. Full tables: [`results/inference_cpu.md`](results/inference_cpu.md), [`results/inference_cuda.md`](results/inference_cuda.md).

| hardware | backend | p50 latency | users/s | NDCG@10 change |
|---|---|---|---|---|
| MacBook Pro (Apple silicon, CPU) | PyTorch FP32 | 1.54 ms | 3,605 | — |
| | torch.compile | 1.57 ms (no gain) | 4,448 | none |
| | **ONNX Runtime** | **0.50 ms (3.1×)** | 4,783 | none |
| NVIDIA T4 (Colab) | PyTorch CUDA FP32 | 2.13 ms | 7,067 | — |
| | PyTorch CUDA FP16 (autocast) | 2.09 ms | 11,105 | none (−0.00003, n.s.) |
| | **TensorRT FP32 engine** | **0.67 ms (3.2× vs CUDA)** | 10,806 | none |

- **Batch-1 latency is overhead-bound.** The model is small (12 MB), so PyTorch's per-operator dispatch dominates a single request. ONNX Runtime and TensorRT run one fused graph and cut that overhead about 3×. FP16 barely changes batch-1 latency but raises batched throughput 1.6×.
- **INT8 dynamic quantization did not help.** On the T4 machine's CPU it was slower (0.86×) and saved 1.5% of size, because most of the model is the item embedding table, which dynamic quantization of Linear layers does not touch. The macOS PyTorch build has no quantized engine, so it is not in the laptop table.
- **torch.compile** gave 1.3× on the Colab CPU (1 thread) but nothing on the laptop (4 threads); the cause was not investigated.
- **TensorRT FP16 is not measured.** TensorRT 10 networks are strongly typed and the FP16 builder flag no longer exists; the script skips it rather than report a mislabelled number.
- The ONNX file (23 MB) is about twice the PyTorch state dict (12 MB); the item embedding is used for both lookup and scoring, which likely stores it twice (not verified).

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
- Other endpoints: `/browse` (search by meaning within filters, or filters alone), `/facets`, `/items/{id}`, `/popular?kind=game|hardware`, `/auth/signup`, `/auth/login`, `/me/wishlist`, `/me/recommendations`.
- CI runs the API and a schema → load → query test against a real PostgreSQL 16 service with pgvector.
- Latency (`results/latency.json`): over 1,000 requests to `/recommend` after 50 warm-up requests, 10% of them unknown users, one at a time against the local docker compose stack on an 8-core / 8.6 GB laptop: **p50 2.17 ms, p95 2.88 ms, p99 3.54 ms**. This includes HTTP, FastAPI and one PostgreSQL lookup, not network distance.
- Loaded version v1 (recent_popular): 1,895,240 precomputed recommendations, 512,230 item neighbours, 25,612 items.

### Operations: metrics, readiness, alerts

| Endpoint | Purpose |
|---|---|
| `/live` | liveness: the process answers; never touches the database |
| `/ready` | readiness: 200 only if PostgreSQL answers (2 s pool timeout) and a model version is active, else 503 |
| `/health` | detailed status for people and the web app, always 200 |
| `/metrics` | Prometheus: `recsys_http_requests_total{method,route,status}`, `recsys_http_request_duration_seconds` histogram (p50/p95/p99 via PromQL), `recsys_ready`, `recsys_db_up` |

- Labels use the route template (`/recommend/{user_id}`), so random URLs cannot create unbounded time series.
- The container runs two uvicorn workers. Their counters are aggregated through `PROMETHEUS_MULTIPROC_DIR`; without that, every scrape would see one worker's numbers.
- Every request writes one JSON log line (request id, route, status, duration) and returns `X-Request-ID`.
- Alert rules (`monitoring/alerts.yml`, unit-tested with promtool): 5xx ratio above 5%, p95 above 250 ms, not ready for 2 minutes, scrape target down. `docker compose --profile monitoring up -d` adds Prometheus and a provisioned Grafana dashboard (request rate, error rate, p50/p95/p99, per-route latency, readiness).
- Fault injection for drills, off unless set: `FAULT_ERROR_RATE=0.3 FAULT_LATENCY_MS=400` (operational routes are never affected). `scripts/load_test.py` generates traffic and reports client-side p50/p95/p99 and the error rate.
- The `observability` CI job runs the real API (two workers, PostgreSQL) with Prometheus. Under a baseline load no alert may fire. With faults injected, the error-rate and p95 alerts must fire. With the database stopped, `/ready` must return 503 while `/live` stays 200.

Measured in CI (GitHub Actions runner, 2 workers, demo data, 8 concurrent clients; [run 49157267942](https://github.com/jjeong4335/amazon-product-recommender/actions/runs/49157267942)):

| Drill | Result |
|---|---|
| Baseline, 60 s | 69,609 requests, 1,160 req/s, 0% errors, p50 6.6 ms, p95 11.1 ms, p99 13.6 ms; no alert fired |
| 30% injected 5xx + 400 ms | p95 alert firing after about 2 min 20 s, error-rate alert after about 2 min 35 s (2-minute rate window plus `for: 1m`) |
| PostgreSQL stopped | `/ready` 503, `/live` 200, `recsys_ready` 0 |

These are loopback numbers on a small demo catalog, not a production capacity figure.

## Web app

`web/` is a Next.js + TypeScript app.
- **Home:** the measured results from [`results/`](results/). Every figure comes from `web/lib/results.json`, which `scripts/export_web_results.py` generates, and a test fails if the two disagree.
- **Search:** by meaning (the method that measured best), with a filter panel: platform family (PlayStation, Xbox, Nintendo, PC, other), product type, ESRB age rating, release-year range and minimum star rating. Filters also work without a query, ordered by reviews in the last 180 days.
- **Trending:** split into games and consoles & accessories. It isn't affected by the search filters.
- **Product pages:** the listing's description, features, release date, ESRB rating and publisher, review numbers from this dataset, and Amazon's star rating. The star rating is a 2023 snapshot, shown for display only and never given to the models, because it includes the evaluation period.
- **Accounts:** sign-in and a wishlist whose recommendations say which saved game they come from.

The browser only talks to the web app. `/api/*` is proxied to FastAPI, so the API needs no CORS rules.

```bash
docker compose up -d --build                     # db + api + web
export DATABASE_URL=postgresql://recsys:recsys@localhost:5432/recsys
python scripts/export_serving.py --model recent_popular            # precomputed lists (once)
python scripts/update_items.py                                     # images, kinds, platforms, details, ratings
docker compose run --rm -v "$PWD/scripts:/app/scripts" api python scripts/embed_items.py   # title embeddings
open http://localhost:3000
```

**End-to-end tests:** Playwright drives the production build against a live API and PostgreSQL in CI, seeded with a small invented catalogue (`scripts/seed_demo.py`). They cover the landing page, trending by product group, search by meaning narrowed by filters, filters without a query, product details, sign-up → wishlist → recommendations with reasons, and a wrong password.

## Search: keyword vs semantic

Titles are embedded with BAAI/bge-small-en-v1.5 (fastembed/ONNX) into pgvector with an HNSW index (`scripts/embed_items.py`). Both indexes see **only the title**, and the queries come from other metadata fields (`scripts/search_eval.py` → [`results/search.md`](results/search.md)):

| query set | keyword (full-text) | semantic | hybrid (RRF) |
|---|---|---|---|
| category, 125 queries like "xbox one headsets": precision@10 | 0.107 [0.074, 0.145], 20 with no result | **0.348 [0.298, 0.397]** | 0.276 [0.234, 0.320] |
| describe, 1,000 queries from descriptions with the title's words removed: hit@10 | 0.000, 990 with no result | **0.027** | 0.017 |

- **Semantic vs keyword:** semantic − keyword on category queries is +0.241 [+0.196, +0.288] (same queries).
- **Hybrid** was worse than semantic alone (-0.072 [-0.105, -0.042]). Its keyword half must let any word match so long queries return something, and that list is weak, so it is not the default.
- **HNSW** returns 99.2% (category) / 95.1% (describe) of the exact top 10.

## Cold start: recommendations from a wishlist

A new user picks games. `GET /me/recommendations` sums the stored ItemKNN similarities of those games' top-20 neighbours in one SQL aggregation, names the saved game that contributes most, and tops up from the recency list. The same rule is evaluated offline (`scripts/coldstart_eval.py` → [`results/coldstart.md`](results/coldstart.md)):
- **Users:** test users of the time split who never appear in train or valid.
- **Wishlist stand-in:** their first reviews in time order.
- **Target:** the rest of their reviews.

| wishlist size | users | recent_popular NDCG@10 | wishlist ItemKNN NDCG@10 | paired difference |
|---|---|---|---|---|
| 1 | 1,062 | 0.0214 | 0.0301 | +0.0087 [+0.0019, +0.0173] |
| 2 | 890 | 0.0236 | 0.0337 | +0.0101 [+0.0011, +0.0197] |
| 3 | 773 | 0.0205 | 0.0424 | +0.0220 [+0.0113, +0.0332] |

Passwords use scrypt (stdlib, per-user salt, constant-time compare). Tokens are HS256 JWTs with the secret from `JWT_SECRET` only.

## Method

- **Official splits** (`timestamp` main, `last_out` comparison). The data are reviews, not a full purchase history.
- **Relevant** = items reviewed in the evaluation part and not reviewed before.
- **Tuning on valid, one test run per model**; final models are retrained on train + valid.
- **Ranker protocol:** candidate models trained on train; valid users split at random into A (training labels) and B (early stopping and settings); users with no positive candidate are left out of training only, never out of evaluation, and answers are never forced into the candidate set.
- **No leakage from metadata:** item `average_rating` / `rating_number` (collected in 2023) are never loaded; every feature is computed from the training history; "last 180 days" ends at the last training timestamp.
- **Uncertainty:** user-level bootstrap (1,000 resamples) and paired bootstrap for model differences.

Design choices and rejected alternatives: [`DECISIONS.md`](DECISIONS.md).

## Run

```bash
pip install -r requirements.txt -r requirements-dev.txt      # macOS + LightGBM: conda install -c conda-forge llvm-openmp
bash scripts/download_data.sh
python -m recsys.data_quality
python -m recsys.evaluate --split timestamp                  # about 30 min on a laptop
python -m recsys.evaluate --split last_out
python scripts/coldstart_eval.py                             # wishlist cold start -> results/coldstart.md
# search eval runs in the API container, which has the embedding model:
docker compose run --rm -v "$PWD/scripts:/app/scripts" -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" api python scripts/search_eval.py
python scripts/export_web_results.py                         # numbers for the landing page
python -m pytest -q                                          # CI also runs LightGBM, FastAPI and PostgreSQL tests
cd web && npm install && npm run typecheck                   # web app; e2e: npm run e2e (needs the API with demo data)
```

## Limitations

- Reviews ≠ purchases: an interaction means the user reviewed the item.
- Cold start: on the time split most test rows involve a new user or item. They are excluded from the CF evaluation. New users get the recency list until they save games, then wishlist recommendations (evaluated separately above, with first reviews standing in for picks made at sign-up).
- Popularity bias: RecentPopular's top 10 covers 0.07% of the catalogue.
- The Video_Games category is mostly hardware in recent reviews: of the 100 products most reviewed in the last 180 days, 83 are accessories, 3 consoles and 5 games. So the strong recency baseline largely predicts which accessories people review next. The site splits its "trending" list into games and hardware (`recsys.data_amazon.item_kind`, from the category path). The evaluated fallback list is unchanged.
- Search queries are built from the metadata, not taken from real users' search logs. Category labels are noisy (an item can fit a sibling category), so precision@10 understates all methods equally.
- Item metadata is a 2023 snapshot; titles and categories are assumed not to change over time.

## Data

Hou et al. 2024, *Bridging Language and Items for Retrieval and Recommendation* (BLaIR), arXiv:2403.03952, McAuley Lab, UCSD. No license is stated; this is a non-commercial portfolio project and the data are not redistributed.
