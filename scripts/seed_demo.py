"""Load a small synthetic catalogue into the serving database.

For the end-to-end browser tests (CI) and for trying the web app without
downloading the dataset. Invented titles in three groups (adventure games,
racing games, PC accessories); synthetic users mostly stay within one group,
so the neighbour lists and wishlist recommendations are meaningful.

    DATABASE_URL=... python scripts/seed_demo.py
"""
import datetime as dt
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import item_info  # noqa: E402
GROUPS = {
    "adventure": (["Sky Ruins", "Lantern Keep", "Hollow Crown", "Ember Vale", "Tidewalker", "Moss Temple",
                   "Starfall Isle", "Iron Lagoon"], "Adventure Quest", ["Video Games", "PlayStation 5", "Games"]),
    "racing": (["Turbo Drift", "Neon Circuit", "Dust Rally", "Apex Lane", "Night Sprint", "Gravel King",
                "Coastline GT", "Redline"], "Racing", ["Video Games", "Xbox Series X & S", "Games"]),
    "accessories": (["Mechanical Keyboard", "Wireless Gaming Mouse", "Over-Ear Headset", "Charging Dock",
                     "Racing Wheel", "Mouse Pad XL", "Arcade Stick", "USB Controller"], "",
                    ["Video Games", "PC", "Accessories", "Gaming Keyboards"]),
}


def catalogue() -> pd.DataFrame:
    rows = []
    for g, (names, suffix, cats) in GROUPS.items():
        for n, name in enumerate(names):
            title = f"{name} {suffix}".strip() + (" - RGB" if g == "accessories" and n % 2 else "")
            rows.append({"itemId": f"demo-{g[:3]}-{n}", "title": title, "main_category": "Video Games",
                         "categories": cats, "price": float(19 + 10 * n), "group": g})
    return pd.DataFrame(rows)


def interactions(items: pd.DataFrame, n_users=150, per_user=8, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = list(GROUPS)
    start = pd.Timestamp("2023-01-01", tz="UTC")
    rows = []
    for u in range(n_users):
        own = items[items["group"] == groups[u % 3]]["itemId"].to_numpy()
        rest = items[items["group"] != groups[u % 3]]["itemId"].to_numpy()
        picks = list(rng.choice(own, per_user - 1, replace=False)) + [rng.choice(rest)]
        for i in picks:
            rows.append({"userId": f"demo-u{u}", "itemId": i, "rating": 5.0,
                         "timestamp": start + pd.Timedelta(hours=int(rng.integers(0, 24 * 300)))})
    return pd.DataFrame(rows)


def main():
    spec = importlib.util.spec_from_file_location("export_serving", REPO / "scripts" / "export_serving.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    items = catalogue()
    df = interactions(items)
    params = {"neighbors": 20, "shrink": 2}
    t_items, recs, nb, fb = ex.build_tables(df, items, "item_knn", params, k=20)
    trending = ex.build_trending(df, t_items.set_index("item_id")["kind"])
    details = [{"item_id": r.itemId, "description": f"{r.title} is an invented product in the demo catalogue.",
                "features": ["Demo data for tests"], "release_date": dt.date(2022, 1 + n % 12, 1),
                "date_source": "release", "rated": "Everyone" if r.group != "accessories" else None,
                "publisher": "Demo Studio", "manufacturer": "Demo Hardware" if r.group == "accessories" else None,
                "rating": round(3.6 + (n % 14) / 10, 1), "rating_count": 40 + 37 * n}
               for n, r in enumerate(items.itertuples(index=False))]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        v = ex.load(conn, t_items, recs, nb, fb, "item_knn", params, {}, None, trending)
        with conn.cursor() as cur:
            ex.load_item_info(cur, details, item_info.review_stats(df))
        conn.commit()
    print(f"seeded {v}: {len(t_items)} items, {df['userId'].nunique()} users, {len(nb)} neighbours")


if __name__ == "__main__":
    sys.exit(main())
