# Interview prep: amazon-recsys

Questions and answers are in English (the interview language), each with a one-line Korean note. Every number points to the file it comes from.

---

## 1. Data

**Q (validation). Why Amazon Reviews 2023 and the 5-core version?**
A. Real e-commerce interactions with review text for a later LLM step. 5-core keeps users and items with at least five reviews, which makes collaborative filtering meaningful and matches the size other work reports (94,762 users, 25,612 items, 814,586 interactions), so I could sanity-check my loader against it.
> 메모: 공개 수치와 맞는지 품질 리포트에서 자동으로 대조해요.

**Q (validation). How do you know the data is clean?**
A. `recsys/data_quality.py` writes a report: duplicate rows, repeated user–item pairs, users or items under 5, nulls, ratings outside 1–5, time order of the split, metadata coverage, and cold-start counts. The loader fails loudly on a missing column and converts millisecond timestamps explicitly.
> 메모: 밀리초를 초로 읽으면 2020년이 5만 년이 돼요. 그래서 테스트로 막아 뒀어요.

**Q (applied). A new data source arrives daily. How would you keep this trustworthy?**
A. Same checks as a gate: row counts against the source, schema checks, a "no future timestamps" check, and a cold-start report, failing the job instead of silently training on bad data. The CSV-to-Parquet cache keeps reloads cheap and reproducible.
> 메모: 검증에 실패하면 학습을 멈추는 게 원칙이에요.

**Q (applied). Why not use the metadata's average rating as a feature?**
A. It was collected in 2023, after the test period, so it contains the answers. All rating and popularity features are recomputed from the training history.
> 메모: 메타데이터도 시점이 있어요. 대표적인 누수 지점이에요.

## 2. Evaluation

**Q (validation). What is your main split and why?**
A. The official `timestamp` split: one global cut-off, so no training interaction is later than any test interaction. I also report `last_out` (each user's last two reviews held out) because papers use it, but it lets the model see other users' future reviews.
> 메모: 두 분할의 결과가 다르게 나온 것 자체가 핵심 소재예요.

**Q (validation). Why NDCG@10 and Recall@10, and not precision?**
A. Ranking quality at the top. With leave-one-out each user has one relevant item, so P@10 is capped at 0.1 and hit rate equals Recall@10.
> 메모: 지표의 한계까지 설명할 수 있어야 해요.

**Q (validation). Your ranker beat ALS by 0.004 NDCG. Is that real?**
A. I used a paired bootstrap on the same 10,049 test users: +0.0041 [+0.0025, +0.0057], which excludes zero (`results/results.md`). Separate confidence intervals can overlap even when one model is consistently better, so the paired test is the right one.
> 메모: 따로 낸 신뢰구간이 겹친다고 "차이 없음"이라고 하면 안 돼요.

**Q (applied). 56.6% of test rows were excluded as cold start. Isn't that hiding the problem?**
A. It is reported in every table, not hidden. CF models can't score unseen users or items, so they are evaluated on warm rows and the service gives cold users the RecentPopular list, labelled as fallback in the response. The large share is itself a finding: on this dataset a cold-start strategy matters as much as the CF model.
> 메모: 제외 비율을 먼저 말하면 신뢰를 얻어요.

## 3. Models

**Q (validation). Walk me through your ALS.**
A. Implicit feedback (Hu, Koren & Volinsky 2008): every review is a preference of 1 with confidence 1 + α·rating. Fix item factors and solve each user's ridge regression exactly, `(VᵀV + Vᵤᵀ(Cᵤ − I)Vᵤ + λI) x = Vᵤᵀ Cᵤ 1`, then swap. The VᵀV trick makes each solve depend only on that user's items. The objective never increases; a test checks that.
> 메모: VᵀV를 한 번만 계산하는 게 속도의 핵심이에요.

**Q (validation, problem solving). Tell me about a performance problem you fixed.**
A. *Problem:* at Amazon scale the loss computation would have built the full users × items matrix, theoretically 19.4 GB (94,762 × 25,612 × 8 bytes). *Root cause:* `U @ V.T` used just to compute the loss. *Solution:* the sum of all squared predictions equals `sum((UᵀU) ∘ (VᵀV))`, so I compute it from two small Gram matrices plus the observed cells. *Validation:* equal to the dense version on small data, the existing tests pass, and peak memory on synthetic data of the real size is 0.88 GB (`results/bench_als.json`). The 19.4 GB is an estimate, not a measurement.
> 메모: "95% 절감"이라고 말하지 않아요. 비교 대상은 추정치예요.

**Q (validation). Did you try to make ALS faster?**
A. Yes, a batched solve (pad users to equal length, one `np.linalg.solve` per batch). It gave identical results but was slower than the per-row loop on the real data and used more memory, so I kept the loop. I measured before deciding.
> 메모: 시도하고 버린 것도 좋은 답이에요. 측정 근거가 있으면요.

**Q (validation). Why did "most reviewed in the last 180 days" beat your personalised models?**
A. Video games are release-driven. On the time split, users review what just came out, which long-term co-occurrence models don't favour. On `last_out` the same baseline is the worst model because test times are spread over 1996–2023. The window was chosen on valid (180 days beat 30, 90, 365, 730).
> 메모: 도메인 특성(신작 위주)으로 설명해요.

**Q (applied). How did that change your design?**
A. I measured the ranker's ceiling. The first version's candidates (RRF of ALS + ItemKNN cut to 100) contained only 8.3% of valid answers, and 87% of training users had no positive candidate. The union of the top 100 from ALS, ItemKNN and RecentPopular reaches 23.2% (`results/candidate_recall_timestamp.json`). RRF-then-cut had diluted the strongest source. The ranker now ranks the union with recency features, which took it from 0.0139 to 0.0210 NDCG@10 on test: level with the recency list (paired difference +0.0006 [−0.0015, +0.0025], not significant) but covering 5.94% of the catalogue in its top 10s instead of 0.07%.
> 메모: "최근 인기와 동률, 대신 개인화" — 이기지 못한 걸 솔직하게 말하는 게 더 강해요.

**Q (applied). If the ranker only ties a popularity list, why ship it?**
A. Same accuracy, but it personalises: one list for everyone means every user sees the same 10 games, which hurts discovery and makes the catalogue's long tail invisible. The ranker also beats ALS by +0.0112 NDCG@10, so it is the best personalised model. I'd A/B test it against the recency list and watch engagement and catalogue coverage, not just NDCG.
> 메모: 후보 단계 재현율이 랭커 성능의 상한이에요.

**Q (validation). How did you train the LightGBM ranker without leakage?**
A. Candidate models are trained on train. Valid users are split at random into A (training labels) and B (early stopping and settings), because using the same users for both makes the validation score optimistic. Users without a positive candidate are dropped from training only; they stay in every evaluation, and answers are never forced into the candidate set. For test, the candidate models are refit on train + valid and the test is scored once.
> 메모: A/B를 나누는 이유는 test 오염이 아니라 valid가 낙관적으로 나와서예요.

## 4. Serving

**Q (validation). How does a request work?**
A. Recommendations are precomputed offline into PostgreSQL. `/recommend/{user}` is one primary-key lookup on `(model_version, user_id, rank)` joined to item titles. Unknown users get the RecentPopular fallback, marked `fallback_cold_start`. Measured locally: p50 2.17 ms, p95 2.88 ms over 1,000 requests (`results/latency.json`).
> 메모: 무거운 계산은 오프라인으로, API는 읽기만 해요.

**Q (applied). How do you deploy a new model without breaking requests?**
A. The new version is loaded in one transaction and made active at the end; a partial unique index guarantees exactly one active version; old versions stay for rollback. Every response includes `model_version`, so a bad recommendation can be traced to the model that made it.
> 메모: 롤백은 활성 버전을 되돌리는 것만으로 돼요.

**Q (applied). What would you change for 100× traffic?**
A. The lookup is already indexed, so first add a read replica and connection pooling, then a cache in front of `/recommend` keyed by model version (invalidated automatically when the version changes). Measure first: `scripts/latency.py` records p50/p95 so the bottleneck is known before adding parts.
> 메모: 먼저 측정하고, 그다음에 부품을 더해요.

**Q (validation). How is it tested?**
A. Rules live in a framework-free service layer tested with an in-memory repository; the FastAPI layer is tested for status codes (422 / 404 / 503); CI runs schema → load → query against a real PostgreSQL 16 service, and the real LightGBM ranker end to end.
> 메모: CI에서 실제 DB를 띄워서 테스트한다는 점을 강조해요.

**Q (applied). How did you add semantic search, and how do you know it's better?**
A. I embedded item titles with bge-small (fastembed/ONNX, so no PyTorch in the API image) into pgvector with an HNSW index, and added `mode=semantic|hybrid` to `/search`. To compare fairly, both indexes see only the title, and the queries come from other metadata fields. On 125 category queries like "xbox one headsets", precision@10 went from 0.107 with full-text search to 0.348, a paired difference of +0.241 [+0.196, +0.288]. Full-text search also returned nothing for 20 of them.
> 메모: "공정한 비교"(같은 텍스트, 다른 필드에서 만든 검색어)를 먼저 말해요.

**Q (applied). Didn't hybrid search beat both?**
A. That was my expectation, and it was wrong here. Hybrid was significantly worse than semantic alone (−0.072 on category queries). To get results for long queries, the keyword half must accept any matching word, and that list is weak (0.146). Reciprocal rank fusion only sees ranks, so a weak list pulls good items down. I kept hybrid as an option for exact-name queries and made the decision from the measurement.
> 메모: 예상이 틀렸고, 측정으로 결정했다는 이야기예요. 면접에서 좋은 소재예요.

**Q (validation). What does the HNSW index cost you?**
A. Exactness. I measured it against an exact sequential scan on the same query vectors: 99.2% of the exact top 10 on category queries and 95.1% on description queries at `ef_search = 100`. A semantic query takes 13–14 ms median including embedding the query. With 25k items an exact scan would also be feasible. The index matters as the catalogue grows, and `ef_search` is the knob between recall and speed.
> 메모: ANN은 정확도를 속도와 바꾸는 것이고, 그 비용을 직접 쟀다는 점을 말해요.

## 5. Web app

**Q (applied). Walk me through the frontend.**
A. Next.js 16 with TypeScript. The pages are a landing page with the measured results, search by meaning with a filter panel (platform family, type, age rating, release years, star rating), product pages with listing details and similar items, sign in, and the wishlist with recommendations that name the saved game they come from. The browser calls only the web app, which proxies `/api/*` to FastAPI, so there's no CORS and the API isn't publicly addressed. The API types are mirrored in one small client module, and a 401 signs the user out.
> 메모: 화면은 얇게, 규칙은 API에 둬요. 프록시로 CORS를 없앤 이유를 말해요.

**Q (validation). How do you test it?**
A. Playwright runs against the production build with a live API and PostgreSQL in CI, seeded with a small invented catalogue. One test checks that "fast cars" finds racing games by meaning even though no title contains those words, that a platform filter narrows the same query, and that filters work without a query. Others check trending games versus hardware and the product page details. Another signs up a new user, saves an adventure game, and checks that the wishlist recommendations are adventure games. It also checks that signed-out users are redirected and that a wrong password shows an error.
> 메모: "가짜가 아닌 실제 스택"과 "데이터로 결과를 검사한다"는 점을 강조해요.

**Q (applied). What would you change before real users?**
A. Store the token in an httpOnly, SameSite cookie instead of localStorage, so an XSS bug can't read it. Add rate limiting on login. And log search queries, so real queries replace the synthetic evaluation sets.
> 메모: 한계를 먼저 말하면 신뢰를 얻어요.

**Q (applied). Why did a popularity list do so well?**
A. Partly because of what's in the data. Amazon's Video_Games category includes hardware, and in the last 180 days of training data 83 of the 100 most reviewed products are accessories (skins, docks, controllers), with only 5 games. A recency list mostly predicts which popular accessories people review next, and that is hard to personalise. I found this when the demo's trending list was full of controllers. I split the site's trending list into games and hardware by category path. The next evaluation step would be to score games only.
> 메모: 화면에서 이상한 점을 보고 데이터로 원인을 찾았다는 흐름이에요. 다음 단계(게임만 따로 평가)까지 말해요.

## 6. Deep learning: SASRec

**Q (applied). Did a deep model beat the baseline?**
A. Not on its own. I added SASRec, a causal transformer over each user's review sequence, in PyTorch, inside the same evaluation. It beat ALS by +0.0033 [+0.0014, +0.0051] and ItemKNN, so sequence order does carry signal. But it lost to the 180-day popularity list by -0.0074 [-0.0093, -0.0055]. Recent reviews here are mostly accessories, and "what's popular now" is hard to beat. As a fourth candidate source for the LightGBM ranker it raised candidate recall from 17.1% to 19.4%, but the final NDCG gain was +0.0004 [-0.0013, +0.0019], not significant.
> 메모: "딥러닝이 이겼다"가 아니라 "어디서 도움이 되고 어디서 안 되는지 측정했다"가 이야기의 핵심이에요.

**Q (validation). How did you avoid leaking into SASRec's early stopping?**
A. Valid and test are never looked at during training. Before training I hold out the last item of up to 2,000 users inside train, and after each epoch I check NDCG@10 on predicting those items, keeping the best epoch. Settings (dim 64 vs 128) are still chosen on valid, and test is scored once.
> 메모: 조기 종료도 데이터 누수가 생길 수 있는 지점이라는 걸 아는 게 포인트예요.

**Q (validation). Your ranker number changed between runs. Why?**
A. The 3-source ranker scored 0.0210 in one run and 0.0223 in another, with different OpenMP builds. LightGBM's multi-threaded training isn't bit-for-bit reproducible. That variation is as large as the gap between ranker variants, so I only draw conclusions from paired comparisons inside one run, on the same users.
> 메모: 숫자가 바뀐 걸 숨기지 않고 설명하는 게 신뢰를 줘요.
