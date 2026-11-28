# Results

Test part of each official split, scored once per model after tuning on valid. Mean [95% bootstrap CI over users]. K = 10. Interactions are reviews.

## timestamp (main)

Run 2026-11-28T05:24:40+00:00 on 8 CPUs / 8.6 GB. Cold start excluded from test: 1,784 new users, 1,542 new items, 24,488 rows (56.6%). Users evaluated: 10,049.

| model | Recall@10 | NDCG@10 | coverage | ms/user | settings |
|---|---|---|---|---|---|
| popular | 0.0062 [0.0048, 0.0076] | 0.0035 [0.0027, 0.0043] | 0.0008 | 0.49 | - |
| recent_popular | 0.0322 [0.0293, 0.0353] | 0.0204 [0.0186, 0.0225] | 0.0007 | 0.60 | {'days': 180} |
| item_knn | 0.0106 [0.0089, 0.0122] | 0.0064 [0.0053, 0.0074] | 0.6410 | 0.27 | {'neighbors': 400, 'shrink': 10} |
| als | 0.0152 [0.0133, 0.0173] | 0.0098 [0.0085, 0.0112] | 0.1357 | 0.23 | {'factors': 128, 'reg': 0.1, 'alpha': 10} |
| ranker | 0.0353 [0.0324, 0.0384] | 0.0210 [0.0191, 0.0229] | 0.0594 | 0.12 | {'num_leaves': 15, 'min_child_samples': 50} |

Ranker candidates: union of the top 100 from als, item_knn, recent_popular (263 items per user on average); candidate recall = 0.1706 on test (the ceiling for the ranker). Training users A/B = 5,701/5,702; dropped from training for having no positive candidate: 3,810/3,869 (still scored in every evaluation).

Paired differences (same users):

| comparison | ΔRecall@10 | ΔNDCG@10 |
|---|---|---|
| ranker - recent_popular | +0.0031 [+0.0000, +0.0062] | +0.0006 [-0.0015, +0.0025] (n.s.) |
| ranker - als | +0.0201 [+0.0167, +0.0233] | +0.0112 [+0.0093, +0.0133] |
| ranker - item_knn | +0.0247 [+0.0215, +0.0279] | +0.0146 [+0.0127, +0.0166] |
| recent_popular - als | +0.0169 [+0.0136, +0.0206] | +0.0106 [+0.0086, +0.0131] |
| als - popular | +0.0090 [+0.0069, +0.0113] | +0.0063 [+0.0049, +0.0077] |
| item_knn - popular | +0.0044 [+0.0023, +0.0065] | +0.0028 [+0.0015, +0.0041] |
| als - item_knn | +0.0047 [+0.0028, +0.0066] | +0.0034 [+0.0022, +0.0047] |

## last_out (comparison with papers)

Run 2026-11-28T04:18:52+00:00 on 8 CPUs / 8.6 GB. Cold start excluded from test: 0 new users, 12 new items, 69 rows (0.1%). Users evaluated: 94,693.

| model | Recall@10 | NDCG@10 | coverage | ms/user | settings |
|---|---|---|---|---|---|
| popular | 0.0249 [0.0240, 0.0259] | 0.0127 [0.0122, 0.0133] | 0.0008 | 0.20 | - |
| recent_popular | 0.0036 [0.0032, 0.0040] | 0.0015 [0.0013, 0.0017] | 0.0006 | 0.16 | {'days': 180} |
| item_knn | 0.0727 [0.0711, 0.0742] | 0.0409 [0.0399, 0.0419] | 0.9466 | 0.21 | {'neighbors': 400, 'shrink': 10} |
| als | 0.0772 [0.0755, 0.0788] | 0.0423 [0.0412, 0.0433] | 0.1687 | 0.28 | {'factors': 128, 'reg': 0.01, 'alpha': 10} |
| ranker | 0.0897 [0.0879, 0.0915] | 0.0499 [0.0487, 0.0509] | 0.4583 | 0.35 | {'num_leaves': 15, 'min_child_samples': 50} |

Ranker candidates: RRF (k=60) of ALS + ItemKNN cut to 100 (first ranker version); candidate recall = 0.2385 on test (the ceiling for the ranker). Training users A/B = 47,299/47,300; dropped from training for having no positive candidate: 34,605/34,563 (still scored in every evaluation).

Paired differences (same users):

| comparison | ΔRecall@10 | ΔNDCG@10 |
|---|---|---|
| ranker - als | +0.0124 [+0.0111, +0.0137] | +0.0075 [+0.0068, +0.0082] |
| ranker - item_knn | +0.0169 [+0.0157, +0.0183] | +0.0089 [+0.0082, +0.0097] |
| als - popular | +0.0523 [+0.0503, +0.0541] | +0.0296 [+0.0284, +0.0307] |
| item_knn - popular | +0.0478 [+0.0460, +0.0496] | +0.0282 [+0.0271, +0.0293] |
| als - item_knn | +0.0045 [+0.0029, +0.0060] | +0.0014 [+0.0006, +0.0023] |
