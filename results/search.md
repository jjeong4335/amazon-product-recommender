# Search quality: keyword vs semantic vs hybrid

Generated from `search_eval.json` (`scripts/search_eval.py`). 25,611 items indexed by **title only** in both indexes; embeddings: BAAI/bge-small-en-v1.5. Mean [95% query-bootstrap CI]. Median latency is per query through the service layer on a laptop, docker compose.

## Category queries (125, e.g. "xbox one headsets"): precision@10

| method | precision@10 | queries with no result | ms p50 |
|---|---|---|---|
| keyword | 0.107 [0.074, 0.145] | 20 | 0.6 |
| keyword_any | 0.146 [0.113, 0.186] | 0 | 21.4 |
| semantic | 0.348 [0.298, 0.397] | 0 | 14.1 |
| hybrid | 0.276 [0.234, 0.320] | 0 | 40.8 |

## Describe queries (1000, description words with the title's words removed): one relevant item

| method | hit@10 | MRR@10 | queries with no result | ms p50 |
|---|---|---|---|---|
| keyword | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 990 | 0.3 |
| keyword_any | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.001] | 0 | 8.2 |
| semantic | 0.027 [0.017, 0.038] | 0.010 [0.006, 0.015] | 0 | 13.1 |
| hybrid | 0.017 [0.010, 0.025] | 0.004 [0.002, 0.007] | 0 | 30.6 |

## Paired differences (same queries)

| query set | comparison | difference |
|---|---|---|
| category (precision@10) | semantic - keyword | +0.241 [+0.196, +0.288] |
| category (precision@10) | semantic - keyword_any | +0.202 [+0.154, +0.251] |
| category (precision@10) | hybrid - semantic | -0.072 [-0.105, -0.042] |
| describe (MRR@10) | semantic - keyword | +0.010 [+0.006, +0.015] |
| describe (MRR@10) | semantic - keyword_any | +0.010 [+0.005, +0.015] |
| describe (MRR@10) | hybrid - semantic | -0.006 [-0.011, -0.003] |

HNSW vs exact nearest neighbours (ANN recall@10): category 0.992, describe 0.9506.

`keyword` is the served default (every word must match). `keyword_any` (any word may match) is the keyword half of `hybrid`.
