# SASRec (PyTorch) against the existing models

Split: timestamp. Test ndcg@10, mean [95% user-bootstrap CI]. Settings chosen on valid.

| model | NDCG@10 | Recall@10 | coverage |
|---|---|---|---|
| ranker_seq | 0.0227 [0.0207, 0.0247] | 0.0382 | 6.78% |
| ranker | 0.0223 [0.0205, 0.0244] | 0.0372 | 6.06% |
| recent_popular | 0.0204 [0.0186, 0.0225] | 0.0322 | 0.07% |
| sasrec | 0.0131 [0.0114, 0.0146] | 0.0204 | 8.52% |
| als | 0.0098 [0.0085, 0.0112] | 0.0152 | 13.57% |
| item_knn | 0.0064 [0.0053, 0.0074] | 0.0106 | 64.10% |

Paired differences (same users):

| comparison | ΔNDCG@10 |
|---|---|
| sasrec - recent_popular | -0.0074 [-0.0093, -0.0055] |
| sasrec - als | +0.0033 [+0.0014, +0.0051] |
| sasrec - item_knn | +0.0067 [+0.0050, +0.0083] |
| ranker_seq - ranker | +0.0004 [-0.0013, +0.0019] (n.s.) |
| ranker_seq - recent_popular | +0.0023 [+0.0003, +0.0041] |
| ranker_seq - sasrec | +0.0096 [+0.0079, +0.0114] |
| ranker - recent_popular | +0.0019 [+0.0001, +0.0037] |
| ranker - als | +0.0125 [+0.0105, +0.0148] |
| ranker - item_knn | +0.0160 [+0.0140, +0.0179] |
| recent_popular - als | +0.0106 [+0.0086, +0.0131] |
| als - item_knn | +0.0034 [+0.0022, +0.0047] |

SASRec best setting: {'dim': 128, 'layers': 2, 'max_len': 50, 'device': None}.
- {'dim': 64, 'layers': 2, 'max_len': 50, 'device': None}: valid ndcg@10 0.0122, best epoch 8, fit 451 s
- {'dim': 128, 'layers': 2, 'max_len': 50, 'device': None}: valid ndcg@10 0.0150, best epoch 6, fit 779 s
