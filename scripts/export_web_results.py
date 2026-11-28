"""Copy the numbers the landing page shows from results/*.json into web/lib/results.json.

    python scripts/export_web_results.py          # write
    python scripts/export_web_results.py --check  # fail if the committed file is stale (CI)

The web app never contains a hand-typed result: every figure on the landing page
comes from this file, and tests/test_web_results.py checks it matches results/.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "web" / "lib" / "results.json"
NAMES = {"popular": "Most reviewed, all time", "recent_popular": "Most reviewed, last 180 days",
         "item_knn": "Item-to-item neighbours", "als": "Matrix factorisation (ALS)",
         "ranker": "Two-stage LightGBM ranker"}
PERSONALISED = {"item_knn", "als", "ranker"}


def r4(x):
    return round(float(x), 4)


def build() -> dict:
    res = lambda name: json.loads((REPO / "results" / name).read_text())  # noqa: E731
    ev, cs, se, lat = res("eval_timestamp.json"), res("coldstart_timestamp.json"), res("search_eval.json"), res("latency.json")
    sys.path.insert(0, str(REPO))
    from recsys.data_amazon import EXPECTED_5CORE
    users, items, rows = (EXPECTED_5CORE["Video_Games"][k] for k in ("users", "items", "interactions"))
    board = sorted(({"model": m, "name": NAMES[m], "personalised": m in PERSONALISED,
                     "ndcg": r4(v["test"]["ndcg@10"]["mean"]), "ci": [r4(x) for x in v["test"]["ndcg@10"]["ci95"]],
                     "coverage": r4(v["test"]["coverage"])} for m, v in ev["models"].items()),
                   key=lambda x: -x["ndcg"])
    pair = lambda p: {"diff": r4(ev["paired"][p]["ndcg@10"]["mean_diff"]),  # noqa: E731
                      "ci": [r4(x) for x in ev["paired"][p]["ndcg@10"]["ci95"]],
                      "significant": ev["paired"][p]["ndcg@10"]["significant"]}
    cold = {s: {m: {"ndcg": r4(v["models"][m]["ndcg@10"]["mean"]), "ci": [r4(x) for x in v["models"][m]["ndcg@10"]["ci95"]]}
                for m in ("recent_popular", "wishlist_knn")} | {"users": v["users"]}
            for s, v in cs["by_seed"].items()}
    cat, desc = se["results"]["category"], se["results"]["describe"]
    return {
        "candidates_per_user": round(ev["models"]["ranker"]["candidates"]["avg_per_user"]),
        # ratio of the unrounded coverages (rounding first would give 85 instead of 91)
        "ranker_coverage_ratio": round(ev["models"]["ranker"]["test"]["coverage"]
                                       / ev["models"]["recent_popular"]["test"]["coverage"]),
        "data": {"users": users, "items": items, "interactions": rows,
                 "eval_users": ev["cold_start"]["test"]["eval_users"],
                 "cold_share": r4(ev["cold_start"]["test"]["excluded_share"])},
        "leaderboard": board,
        "ranker_vs_recent": pair("ranker - recent_popular"),
        "ranker_vs_als": pair("ranker - als"),
        "coldstart": cold,
        "coldstart_seed3_diff": {"diff": r4(cs["by_seed"]["3"]["paired"]["wishlist_knn - recent_popular"]["ndcg@10"]["mean_diff"]),
                                 "ci": [r4(x) for x in cs["by_seed"]["3"]["paired"]["wishlist_knn - recent_popular"]["ndcg@10"]["ci95"]]},
        "search": {"queries": cat["queries"],
                   "category": {m: {"p10": r4(cat[m]["mean"]), "ci": [r4(x) for x in cat[m]["ci95"]],
                                    "no_result": cat[m]["no_result"]} for m in ("keyword", "semantic", "hybrid")},
                   "semantic_vs_keyword": {"diff": r4(cat["paired"]["semantic - keyword"]["mean_diff"]),
                                           "ci": [r4(x) for x in cat["paired"]["semantic - keyword"]["ci95"]]},
                   "describe_queries": desc["queries"], "describe_keyword_no_result": desc["keyword"]["no_result"],
                   "ann_recall": r4(cat["ann_recall@10"])},
        "latency_ms": {"p50": lat["ms"]["p50"], "p95": lat["ms"]["p95"]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    text = json.dumps(build(), indent=2) + "\n"
    if ap.parse_args().check:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit(f"{OUT} is stale: run python scripts/export_web_results.py")
        print("web results up to date")
    else:
        OUT.write_text(text)
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
