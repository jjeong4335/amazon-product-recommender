"""Data quality report for one category and split.

    python -m recsys.data_quality                       # Video_Games, timestamp
    python -m recsys.data_quality --split last_out

Writes reports/data_quality_<split>.md and results/data_quality_<split>.json.
Warns (does not stop) when the 5-core size is more than 1% off the reported numbers.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from recsys import data_amazon as da
from recsys.env import run_info

REPO = Path(__file__).resolve().parents[1]
TOLERANCE = 0.01


def _quantiles(s: pd.Series) -> dict:
    q = s.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])
    return {f"p{int(k * 100)}": float(v) for k, v in q.items()}


def build(parts: dict[str, pd.DataFrame], meta: pd.DataFrame | None, category: str, split: str) -> dict:
    allp = pd.concat([p.assign(part=name) for name, p in parts.items()], ignore_index=True)
    per_user = allp.groupby("userId").size()
    per_item = allp.groupby("itemId").size()
    rep = {"category": category, "split": split, "run": run_info()}

    rep["parts"] = {name: {"rows": int(len(p)), "users": int(p["userId"].nunique()),
                           "items": int(p["itemId"].nunique()),
                           "first": str(p["timestamp"].min()), "last": str(p["timestamp"].max())}
                    for name, p in parts.items()}
    n_u, n_i, n_x = allp["userId"].nunique(), allp["itemId"].nunique(), len(allp)
    rep["overall"] = {"users": int(n_u), "items": int(n_i), "interactions": int(n_x),
                      "density": n_x / (n_u * n_i) if n_u and n_i else 0.0}

    exp = da.EXPECTED_5CORE.get(category)
    if exp:
        diffs = {k: (rep["overall"][k] - v) / v for k, v in exp.items()}
        rep["expected_5core"] = {"reported": exp, "relative_diff": diffs,
                                 "source": "unofficial reproduction (HF yufan/amazon2023-user-interactions)",
                                 "ok": all(abs(d) <= TOLERANCE for d in diffs.values())}

    rep["checks"] = {
        "duplicate_rows": int(allp.duplicated(["userId", "itemId", "timestamp"]).sum()),
        "repeat_user_item_pairs": int(allp.duplicated(["userId", "itemId"]).sum()),
        "users_below_5": int((per_user < 5).sum()),
        "items_below_5": int((per_item < 5).sum()),
        "null_cells": int(allp[["userId", "itemId", "rating", "timestamp"]].isna().sum().sum()),
        "ratings_outside_1_5": int((~allp["rating"].between(1, 5)).sum()),
    }
    if split == "timestamp":
        rep["checks"]["time_order_ok"] = bool(
            parts["train"]["timestamp"].max() <= parts["valid"]["timestamp"].min()
            and parts["valid"]["timestamp"].max() <= parts["test"]["timestamp"].min())
    rep["rating_distribution"] = {str(k): int(v) for k, v in allp["rating"].value_counts().sort_index().items()}
    rep["interactions_per_user"] = _quantiles(per_user)
    rep["interactions_per_item"] = _quantiles(per_item)
    rep["cold_start"] = da.cold_start(parts)

    if meta is not None:
        items = set(allp["itemId"])
        m = meta[meta["itemId"].isin(items)]
        rep["metadata"] = {
            "items_in_interactions": len(items),
            "items_with_metadata": int(m["itemId"].nunique()),
            "items_without_metadata": len(items - set(m["itemId"])),
            "empty_title": int((m["title"].str.strip() == "").sum()),
            "empty_description": int((m["description"].str.strip() == "").sum()),
            "price_parsed": int(m["price"].notna().sum()),
            "empty_categories": int((m["categories"].map(len) == 0).sum()),
            "note": "average_rating / rating_number not loaded: collected in 2023, would leak test-period reviews",
        }
    return rep


def to_markdown(rep: dict) -> str:
    o, c = rep["overall"], rep["checks"]
    lines = [f"# Data quality: {rep['category']} ({rep['split']} split)", "",
             f"Generated {rep['run']['run_at_utc']} by `python -m recsys.data_quality --split {rep['split']}`. "
             "Interactions are reviews, not a full purchase history.", "",
             "## Size", "",
             "| part | rows | users | items | first | last |", "|---|---|---|---|---|---|"]
    for name, p in rep["parts"].items():
        lines.append(f"| {name} | {p['rows']:,} | {p['users']:,} | {p['items']:,} | {p['first'][:10]} | {p['last'][:10]} |")
    lines += ["", f"Overall: {o['users']:,} users, {o['items']:,} items, {o['interactions']:,} interactions, "
              f"density {o['density']:.5%}."]
    if "expected_5core" in rep:
        e = rep["expected_5core"]
        status = "within 1%" if e["ok"] else "**WARNING: more than 1% off**"
        diffs = ", ".join(f"{k} {v:+.2%}" for k, v in e["relative_diff"].items())
        lines += ["", f"5-core check vs {e['source']}: {status} ({diffs})."]
    lines += ["", "## Checks", "", "| check | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in c.items()]
    lines += ["", "## Cold start (excluded from evaluation)", "",
              "| part | rows | new users | new items | excluded rows | excluded share | users evaluated |",
              "|---|---|---|---|---|---|---|"]
    for part, s in rep["cold_start"].items():
        lines.append(f"| {part} | {s['rows']:,} | {s['new_users']:,} | {s['new_items']:,} | "
                     f"{s['excluded_interactions']:,} | {s['excluded_share']:.2%} | {s['eval_users']:,} |")
    lines += ["", "## Distributions", "",
              "Ratings: " + ", ".join(f"{k}★ {v:,}" for k, v in rep["rating_distribution"].items()), "",
              "| | " + " | ".join(rep["interactions_per_user"]) + " |",
              "|---|" + "---|" * len(rep["interactions_per_user"]),
              "| interactions per user | " + " | ".join(f"{v:g}" for v in rep["interactions_per_user"].values()) + " |",
              "| interactions per item | " + " | ".join(f"{v:g}" for v in rep["interactions_per_item"].values()) + " |"]
    if "metadata" in rep:
        lines += ["", "## Metadata", "", "| field | value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in rep["metadata"].items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", default=da.CATEGORY)
    ap.add_argument("--split", default="timestamp", choices=da.SPLITS)
    ap.add_argument("--no-meta", action="store_true")
    args = ap.parse_args()
    parts = da.load_split(args.split, args.category)
    meta = None if args.no_meta else da.load_meta(args.category)
    rep = build(parts, meta, args.category, args.split)
    (REPO / "reports").mkdir(exist_ok=True)
    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "reports" / f"data_quality_{args.split}.md").write_text(to_markdown(rep))
    (REPO / "results" / f"data_quality_{args.split}.json").write_text(json.dumps(rep, indent=2, default=str))
    if "expected_5core" in rep and not rep["expected_5core"]["ok"]:
        print("WARNING: 5-core size differs from the reported numbers by more than 1%:",
              rep["expected_5core"]["relative_diff"])
    print(f"Wrote reports/data_quality_{args.split}.md")


if __name__ == "__main__":
    main()
