"""Loader and quality-report tests on small fake files in the official format."""
import json

import pandas as pd
import pytest

from recsys import data_amazon as da
from recsys import data_quality as dq

T0 = 1_600_000_000_000  # ms


def write_split(root, split="timestamp", category="Toy"):
    """train: u1,u2 ; valid: u1 + a new user u9 ; test: u2 + new item i9. Extra column must be ignored."""
    rows = {
        "train": [("u1", "i1", 5.0, T0), ("u1", "i2", 4.0, T0 + 1), ("u2", "i1", 3.0, T0 + 2),
                  ("u2", "i3", 1.0, T0 + 3)],
        "valid": [("u1", "i3", 4.0, T0 + 10), ("u9", "i1", 5.0, T0 + 11)],
        "test": [("u2", "i2", 5.0, T0 + 20), ("u2", "i9", 2.0, T0 + 21)],
    }
    for part, rs in rows.items():
        p = da.csv_path(split, part, category, root)
        p.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rs, columns=["user_id", "parent_asin", "rating", "timestamp"])
        df["history"] = "x y"  # some official files carry extra columns
        df.to_csv(p, index=False)


def write_meta(root, category="Toy"):
    recs = [
        {"parent_asin": "i1", "title": "Game One", "main_category": "Video Games",
         "categories": ["Video Games", "PlayStation 4"], "price": "$19.99",
         "description": ["Co-op", "RPG"], "average_rating": 4.7, "rating_number": 1000},
        {"parent_asin": "i2", "title": None, "main_category": "Video Games", "categories": [],
         "price": "—", "description": []},
        {"parent_asin": "i2", "title": "dup", "categories": []},  # duplicate id, first wins
    ]
    p = da.meta_path(category, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in recs))


def test_loader_renames_and_converts_ms_timestamps(tmp_path):
    write_split(tmp_path)
    parts = da.load_split("timestamp", "Toy", tmp_path, use_cache=False)
    tr = parts["train"]
    assert list(tr.columns) == ["userId", "itemId", "rating", "timestamp"]
    assert str(tr["timestamp"].dt.tz) == "UTC"
    assert tr["timestamp"].iloc[0] == pd.Timestamp(T0, unit="ms", tz="UTC")
    assert tr["timestamp"].iloc[0].year == 2020  # ms, not seconds


def test_loader_fails_loudly_on_missing_column(tmp_path):
    p = da.csv_path("timestamp", "train", "Toy", tmp_path)
    p.parent.mkdir(parents=True)
    pd.DataFrame({"user_id": ["u"], "rating": [5]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="parent_asin"):
        da.read_split_csv(p)


def test_missing_files_point_to_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.sh"):
        da.load_split("timestamp", "Toy", tmp_path, use_cache=False)


def test_parquet_cache_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    write_split(tmp_path)
    first = da.load_split("timestamp", "Toy", tmp_path)
    for f in tmp_path.glob("raw/timestamp/*.csv"):
        f.unlink()  # second load must come from the cache
    second = da.load_split("timestamp", "Toy", tmp_path)
    pd.testing.assert_frame_equal(first["test"], second["test"])


def test_meta_never_loads_future_rating_fields_and_parses_price(tmp_path):
    write_meta(tmp_path)
    m = da.load_meta("Toy", tmp_path)
    assert "average_rating" not in m.columns and "rating_number" not in m.columns
    assert len(m) == 2                                    # duplicate id dropped
    one = m.set_index("itemId").loc["i1"]
    assert one["price"] == 19.99 and one["description"] == "Co-op RPG"
    two = m.set_index("itemId").loc["i2"]
    assert pd.isna(two["price"]) and two["title"] == ""


def test_cold_start_counts_and_drop(tmp_path):
    write_split(tmp_path)
    parts = da.load_split("timestamp", "Toy", tmp_path, use_cache=False)
    cs = da.cold_start(parts)
    assert cs["valid"] == {"rows": 2, "new_users": 1, "new_items": 0, "excluded_interactions": 1,
                           "excluded_share": 0.5, "eval_users": 1}
    assert cs["test"]["new_items"] == 1 and cs["test"]["eval_users"] == 1
    kept = da.drop_cold(parts)
    assert set(kept["valid"]["userId"]) == {"u1"} and set(kept["test"]["itemId"]) == {"i2"}


def test_quality_report_flags_size_and_time_order(tmp_path, monkeypatch):
    write_split(tmp_path)
    write_meta(tmp_path)
    parts = da.load_split("timestamp", "Toy", tmp_path, use_cache=False)
    monkeypatch.setitem(da.EXPECTED_5CORE, "Toy", {"users": 3, "items": 4, "interactions": 100})
    rep = dq.build(parts, da.load_meta("Toy", tmp_path), "Toy", "timestamp")
    assert rep["overall"] == {"users": 3, "items": 4, "interactions": 8, "density": 8 / 12}
    assert rep["expected_5core"]["ok"] is False           # 8 vs 100 interactions
    assert rep["checks"]["time_order_ok"] is True
    assert rep["metadata"]["items_without_metadata"] == 2  # i3, i9
    md = dq.to_markdown(rep)
    assert "WARNING" in md and "Cold start" in md


def test_main_image_prefers_main_variant_and_https():
    assert da.main_image([{"variant": "PT01", "large": "https://x/a.jpg"},
                          {"variant": "MAIN", "large": "https://x/main.jpg"}]) == "https://x/main.jpg"
    assert da.main_image([{"variant": "MAIN", "large": None, "hi_res": "https://x/hi.jpg"}]) == "https://x/hi.jpg"
    assert da.main_image(None) is None and da.main_image([{"large": "http://insecure"}]) is None


@pytest.mark.parametrize("path, kind", [
    (["Video Games", "PlayStation 4", "Games"], "game"),
    (["Video Games", "PlayStation Digital Content", "Games"], "game"),
    (["Video Games", "Nintendo Switch", "Consoles"], "console"),
    (["Video Games", "PC", "Accessories", "Gaming Mice"], "accessory"),
    (["Video Games", "PC", "Virtual Reality", "Headsets"], "accessory"),
    (["Video Games", "Online Game Services"], "other"),
    ([], "other"),
    (None, "other"),
])
def test_item_kind(path, kind):
    assert da.item_kind(path) == kind


@pytest.mark.parametrize("title, kind", [
    ("KICKDOT PS5 Stand with 3 Adjustable Cooling Fan, Dual Fast PS5 Controller Charging Station", "accessory"),
    ("NexiGo PS5 Wall Mount Kit with Charging Station", "accessory"),
    ("Mumba Nintendo Switch Screen Protector, Premium HD Clear Tempered Glass", "accessory"),
    ("Stronghold Crusader (Jewel Case) - PC", "game"),
    ("RiME - Nintendo Switch Standard Edition", "game"),
    ("Castle of Illusion starring Mickey Mouse - Sega Genesis", "game"),
    ("SOCOM U.S. Navy Seals (No Headset) - PlayStation 2", "game"),
    ("Mount & Blade 2: Bannerlord - Xbox Series X", "game"),
    ("Blacksad: Under The Skin Limited Edition (Xb1) - Xbox One", "game"),
])
def test_item_kind_title_overrides_a_wrong_games_category(title, kind):
    # sellers file some accessories under "... > Games"; the title corrects that
    assert da.item_kind(["Video Games", "Legacy Systems", "PlayStation Systems", "PlayStation 2", "Games"], title) == kind


def test_item_system():
    assert da.item_system(["Video Games", "Nintendo Switch", "Games"]) == ("Nintendo Switch", False)
    assert da.item_system(["Video Games", "Legacy Systems", "Xbox Systems", "Xbox 360", "Games"]) == ("Xbox 360", True)
    assert da.item_system(["Video Games", "Online Game Services"]) == (None, False)
    assert da.item_system(None) == (None, False)
