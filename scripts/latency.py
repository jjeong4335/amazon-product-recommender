"""Latency of the running API: p50 / p95 / p99 over N requests after a warm-up.

    python scripts/latency.py --base http://localhost:8000 --requests 1000 --concurrency 1

Requests pick random user ids that have recommendations (plus a share of
unknown users to hit the cold-start path). Results, machine and settings go to
results/latency.json. Measured against the local docker compose stack, so it
includes HTTP + FastAPI + one PostgreSQL lookup, not network distance.
"""
import argparse
import json
import random
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys.env import run_info  # noqa: E402


def get(url: str) -> float:
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=10) as r:
        r.read()
        if r.status != 200:
            raise RuntimeError(f"{url}: HTTP {r.status}")
    return (time.perf_counter() - t0) * 1000


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--users-file", default=str(REPO / "data" / "raw" / "timestamp" / "Video_Games.test.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    with open(args.users_file) as f:
        next(f)
        users = sorted({line.split(",")[0] for line in f})
    urls = []
    for _ in range(args.warmup + args.requests):
        u = rng.choice(users) if rng.random() < 0.9 else f"unknown-{rng.randrange(10**9)}"
        urls.append(f"{args.base}/recommend/{u}?k=10")
    for u in urls[:args.warmup]:
        get(u)
    with ThreadPoolExecutor(args.concurrency) as ex:
        times = list(ex.map(get, urls[args.warmup:]))
    out = {"endpoint": "/recommend/{user_id}?k=10", "requests": args.requests, "warmup": args.warmup,
           "concurrency": args.concurrency, "unknown_user_share": 0.1,
           "ms": {"p50": round(percentile(times, 50), 2), "p95": round(percentile(times, 95), 2),
                  "p99": round(percentile(times, 99), 2), "mean": round(statistics.mean(times), 2)},
           "setup": "local docker compose (api + postgres) on the same machine", "run": run_info(args.seed)}
    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "results" / "latency.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["ms"]))


if __name__ == "__main__":
    main()
