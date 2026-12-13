"""Small load generator for the serving API: client-side latency percentiles and error rate.

    python scripts/load_test.py --url http://localhost:8000 --seconds 60 --concurrency 8 --out results/load.json

Mix (weights): /recommend/{user} 50%, /popular 20%, /similar/{item} 15%, /items/{item} 15%.
Users and items are read from the API (/popular) and the seeded naming scheme (demo-u0..),
or pass --users-file with one user id per line. No dependencies beyond the standard library.
"""
import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter


def get(url: str, timeout=10):
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
    except Exception:                       # noqa: BLE001 - connection errors count as failures
        status = 0
    return status, time.perf_counter() - t


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--users-file")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    urllib.request.install_opener(opener)
    items = None
    for attempt in range(20):        # the item list is setup, not load: retry through injected faults
        try:
            with urllib.request.urlopen(f"{a.url}/popular?k=50", timeout=10) as r:
                items = [x["item_id"] for x in json.loads(r.read())["items"]]
            break
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    if not items:
        raise SystemExit("could not fetch the item list from /popular")
    users = ([u.strip() for u in open(a.users_file) if u.strip()] if a.users_file
             else [f"demo-u{i}" for i in range(150)])
    routes = [("recommend", 50), ("popular", 20), ("similar", 15), ("items", 15)]
    lat, status = {}, Counter()
    lock = threading.Lock()
    stop = time.time() + a.seconds

    def worker(seed):
        rng = random.Random(seed)
        while time.time() < stop:
            name = rng.choices([r for r, _ in routes], weights=[w for _, w in routes])[0]
            path = {"recommend": f"/recommend/{rng.choice(users)}?k=10", "popular": "/popular?k=10",
                    "similar": f"/similar/{rng.choice(items)}?k=10", "items": f"/items/{rng.choice(items)}"}[name]
            s, dt = get(a.url + path)
            with lock:
                lat.setdefault(name, []).append(dt)
                status[(name, s)] += 1

    threads = [threading.Thread(target=worker, args=(a.seed + i,)) for i in range(a.concurrency)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    every = [x for v in lat.values() for x in v]
    total = sum(status.values())
    errors = sum(n for (r, s), n in status.items() if s == 0 or s >= 500)
    out = {"url": a.url, "seconds": round(wall, 1), "concurrency": a.concurrency, "requests": total,
           "rps": round(total / wall, 1), "error_rate": round(errors / total, 4) if total else None,
           "p50_ms": round(pct(every, 0.5) * 1000, 2), "p95_ms": round(pct(every, 0.95) * 1000, 2),
           "p99_ms": round(pct(every, 0.99) * 1000, 2),
           "by_route": {r: {"requests": len(v), "p95_ms": round(pct(v, 0.95) * 1000, 2),
                            "status": {str(s): n for (rr, s), n in status.items() if rr == r}}
                        for r, v in sorted(lat.items())}}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
