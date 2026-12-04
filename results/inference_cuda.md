# SASRec inference: CUDA

Machine: Tesla T4, torch 2.14.1+cu130, 1 threads. 9,263 test users, 22,976 items, model {'dim': 128, 'layers': 2, 'max_len': 50}.
Latency = one request (batch 1), 1000 requests after warm-up. Throughput = whole test set in batches of 256.

| backend | size MB | p50 ms | p95 ms | speed-up (p50) | users/s | NDCG@10 | ΔNDCG@10 vs FP32 [95% CI] |
|---|---|---|---|---|---|---|---|
| fp32_eager | 12.01 | 3.023 | 4.921 | 1.0× | 1,224 | 0.0158 | — |
| fp32_compile | 12.01 | 2.326 | 3.196 | 1.3× | 1,552 | 0.0158 | +0.00000 [+0.00000, +0.00000] |
| int8_dynamic | 11.83 | 3.522 | 4.744 | 0.86× | 1,191 | 0.0159 | +0.00005 [-0.00004, +0.00016] |
| cuda_fp32 | 12.01 | 2.128 | 2.922 | 1.42× | 7,067 | 0.0158 | +0.00000 [+0.00000, +0.00000] |
| cuda_fp16 | 12.01 | 2.089 | 2.525 | 1.45× | 11,105 | 0.0158 | -0.00003 [-0.00012, +0.00001] |
| onnx_cpu | 23.27 | 1.304 | 1.578 | 2.32× | 1,329 | 0.0158 | +0.00000 [+0.00000, +0.00000] |
| tensorrt_fp32 | 23.27 | 0.666 | 1.059 | 4.54× | 10,806 | 0.0158 | +0.00000 [+0.00000, +0.00000] |
