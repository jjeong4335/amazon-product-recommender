"""ALS speed and memory at Amazon Video_Games scale, on SYNTHETIC data.

    python scripts/bench_als.py              # writes results/bench_als.json

Measures seconds per iteration and peak memory (tracemalloc, which numpy
reports to) for a fit on 94,762 users x 25,612 items x ~814K interactions.
The dense-matrix figure is a THEORETICAL estimate (users x items x 8 bytes),
i.e. what the old loss computation would have allocated; it is not measured.
"""
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recsys.env import run_info  # noqa: E402
from recsys.models import ALS  # noqa: E402

USERS, ITEMS, N = 94_762, 25_612, 814_586
SEED, FACTORS, ITERS = 0, 64, 3


def main():
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({"userId": rng.integers(0, USERS, N), "itemId": rng.zipf(1.2, N) % ITEMS,
                       "rating": rng.integers(1, 6, N).astype(float),
                       "timestamp": pd.Timestamp("2020-01-01", tz="UTC")})
    tracemalloc.start()
    t0 = time.perf_counter()
    m = ALS(factors=FACTORS, iterations=ITERS, verbose=True).fit(df)
    secs = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    n_u, n_i = m.ratings.shape
    out = {
        "data": "synthetic (random users, Zipf-distributed items), Amazon Video_Games 5-core size",
        "users": int(n_u), "items": int(n_i), "interactions": int(m.ratings.nnz),
        "factors": FACTORS, "iterations": ITERS,
        "measured": {"seconds_per_iteration": round(secs / ITERS, 2), "peak_memory_gb": round(peak / 1e9, 3)},
        "theoretical_dense_matrix_gb": round(USERS * ITEMS * 8 / 1e9, 1),
        "note": "theoretical_dense_matrix_gb is an estimate of the old dense loss, not a measurement",
        "run": run_info(SEED),
    }
    path = Path(__file__).resolve().parents[1] / "results" / "bench_als.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["measured"]), f"-> {path}")


if __name__ == "__main__":
    main()
