"""Product-page details.

From the metadata file: description, feature bullets, release date (or, when the
listing has none, the date it first appeared on Amazon, marked as such), ESRB
rating, publisher (store) and manufacturer.
From the interactions: how many reviews the product has in this dataset, their
mean rating and the first and last review date.

Amazon's star rating (average_rating, rating_number) is read here for display on
the site only. It is a 2023 snapshot that includes the evaluation period, so it is
never loaded for the models (see data_amazon.load_meta).
"""
import datetime as dt
import json
from pathlib import Path

import pandas as pd

DESCRIPTION_MAX, FEATURES_MAX = 4000, 8


def parse_date(s) -> dt.date | None:
    """Amazon writes dates as "September 16, 2016"."""
    try:
        return dt.datetime.strptime(str(s).strip(), "%B %d, %Y").date()
    except (TypeError, ValueError):
        return None


def _texts(x) -> list[str]:
    if isinstance(x, str):
        x = [x]
    return [t.strip() for t in (x or []) if isinstance(t, str) and t.strip()]


def _num(x, cast):
    try:
        return cast(float(x))
    except (TypeError, ValueError):
        return None


def details_from_record(r: dict) -> dict:
    d = r.get("details") if isinstance(r.get("details"), dict) else {}
    released, source = parse_date(d.get("Release date")), "release"
    if released is None:
        released = parse_date(d.get("Date First Available"))
        source = "first_available" if released else None
    description = " ".join(_texts(r.get("description")))[:DESCRIPTION_MAX] or None
    return {"item_id": r["parent_asin"], "description": description,
            "features": _texts(r.get("features"))[:FEATURES_MAX],
            "release_date": released, "date_source": source,
            "rated": (d.get("Rated") or None), "publisher": (r.get("store") or None),
            "manufacturer": (d.get("Manufacturer") or None),
            "rating": _num(r.get("average_rating"), float), "rating_count": _num(r.get("rating_number"), int)}


def read_details(path: Path, items: set[str]) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("parent_asin") in items:
                out.append(details_from_record(r))
    return out


def review_stats(df: pd.DataFrame, recent_days: int = 180) -> pd.DataFrame:
    """Per item: reviews in this dataset, mean rating, first and last review date, and
    reviews in the last `recent_days` of the data (the order used when browsing)."""
    g = df.groupby("itemId")
    recent = df[df["timestamp"] > df["timestamp"].max() - pd.Timedelta(days=recent_days)].groupby("itemId").size()
    out = pd.DataFrame({"reviews": g.size(), "mean_rating": g["rating"].mean().round(2),
                        "first_review": g["timestamp"].min().dt.date,
                        "last_review": g["timestamp"].max().dt.date})
    out["recent_reviews"] = recent.reindex(out.index).fillna(0).astype(int)
    return out.reset_index().rename(columns={"itemId": "item_id"})
