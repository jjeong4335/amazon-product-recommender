# SASRec inference: CPU

Machine: arm, torch 2.14.1, 4 threads. 9,263 test users, 22,976 items, model {'dim': 128, 'layers': 2, 'max_len': 50}.
Latency = one request (batch 1), 1000 requests after warm-up. Throughput = whole test set in batches of 256.

| backend | size MB | p50 ms | p95 ms | speed-up (p50) | users/s | NDCG@10 | ΔNDCG@10 vs FP32 [95% CI] |
|---|---|---|---|---|---|---|---|
| fp32_eager | 12.01 | 1.538 | 2.017 | 1.0× | 3,605 | 0.0132 | — |
| fp32_compile | 12.01 | 1.565 | 1.857 | 0.98× | 4,448 | 0.0132 | +0.00000 [+0.00000, +0.00000] |
| onnx_cpu | 23.27 | 0.503 | 0.851 | 3.06× | 4,783 | 0.0132 | +0.00000 [+0.00000, +0.00000] |
