# Cold start: recommendations from a few picked items

Population: timestamp-split test users absent from train + valid. The first `seed` reviews (in time order) stand in for a wishlist; the rest are the answers. Mean [95% bootstrap CI]. K = 10.

| seed items | users | model | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| 1 | 1062 | popular | 0.0085 [0.0059, 0.0113] | 0.0080 [0.0053, 0.0108] |
| 1 | 1062 | recent_popular | 0.0338 [0.0279, 0.0400] | 0.0214 [0.0176, 0.0251] |
| 1 | 1062 | wishlist_knn | 0.0343 [0.0276, 0.0416] | 0.0301 [0.0240, 0.0369] |
| 2 | 890 | popular | 0.0100 [0.0066, 0.0138] | 0.0081 [0.0050, 0.0113] |
| 2 | 890 | recent_popular | 0.0415 [0.0335, 0.0501] | 0.0236 [0.0190, 0.0283] |
| 2 | 890 | wishlist_knn | 0.0404 [0.0310, 0.0506] | 0.0337 [0.0259, 0.0422] |
| 3 | 773 | popular | 0.0111 [0.0065, 0.0163] | 0.0084 [0.0049, 0.0126] |
| 3 | 773 | recent_popular | 0.0407 [0.0321, 0.0508] | 0.0205 [0.0164, 0.0254] |
| 3 | 773 | wishlist_knn | 0.0569 [0.0442, 0.0703] | 0.0424 [0.0320, 0.0532] |

Paired differences (same users), NDCG@10:

| seed items | comparison | ΔNDCG@10 |
|---|---|---|
| 1 | wishlist_knn - recent_popular | +0.0087 [+0.0019, +0.0173] |
| 1 | wishlist_knn - popular | +0.0221 [+0.0152, +0.0297] |
| 2 | wishlist_knn - recent_popular | +0.0101 [+0.0011, +0.0197] |
| 2 | wishlist_knn - popular | +0.0256 [+0.0172, +0.0346] |
| 3 | wishlist_knn - recent_popular | +0.0220 [+0.0113, +0.0332] |
| 3 | wishlist_knn - popular | +0.0340 [+0.0231, +0.0450] |
