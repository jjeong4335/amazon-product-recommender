"""Amazon Reviews 2023 (McAuley Lab): official 5-core splits + item metadata.

Files (downloaded by scripts/download_data.sh, never committed):
    data/raw/<split>/<Category>.{train,valid,test}.csv   split = timestamp | last_out
    data/raw/meta/meta_<Category>.jsonl
CSV columns: user_id, parent_asin, rating, timestamp (milliseconds). Any
other column is ignored.

Everything is renamed to the names the models use:
    userId, itemId, rating, timestamp (UTC datetime)

The data are reviews, not a full purchase history: an "interaction" means
the user reviewed the item.
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data"
CATEGORY = "Video_Games"
SPLITS = ("timestamp", "last_out")
PARTS = ("train", "valid", "test")
CSV_COLS = {"user_id": "userId", "parent_asin": "itemId", "rating": "rating", "timestamp": "timestamp"}
META_COLS = ["parent_asin", "title", "main_category", "categories", "price", "description"]

# Reported by an unofficial reproduction (HF yufan/amazon2023-user-interactions),
# not by the dataset authors. Used only as a sanity check.
EXPECTED_5CORE = {"Video_Games": {"users": 94_762, "items": 25_612, "interactions": 814_586}}


def csv_path(split: str, part: str, category: str = CATEGORY, root: Path = ROOT) -> Path:
    return root / "raw" / split / f"{category}.{part}.csv"


def meta_path(category: str = CATEGORY, root: Path = ROOT) -> Path:
    return root / "raw" / "meta" / f"meta_{category}.jsonl"


def _cache_path(split, part, category, root) -> Path:
    return root / "cache" / split / f"{category}.{part}.parquet"


def read_split_csv(path: Path) -> pd.DataFrame:
    """One official CSV -> normalized DataFrame. Fails loudly if a column is missing."""
    df = pd.read_csv(path, dtype={"user_id": str, "parent_asin": str})
    missing = set(CSV_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    df = df[list(CSV_COLS)].rename(columns=CSV_COLS)
    df["rating"] = df["rating"].astype(float)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
    return df


def load_split(split: str = "timestamp", category: str = CATEGORY, root: Path = ROOT,
               use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """{'train': df, 'valid': df, 'test': df} for one official split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    out = {}
    for part in PARTS:
        cache = _cache_path(split, part, category, root)
        if use_cache and cache.exists():
            out[part] = pd.read_parquet(cache)
            continue
        src = csv_path(split, part, category, root)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found. Run: bash scripts/download_data.sh {category}")
        out[part] = read_split_csv(src)
        if use_cache:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                out[part].to_parquet(cache, index=False)
            except ImportError:
                print("pyarrow not installed: skipping the Parquet cache")
                use_cache = False
    return out


def _as_text(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    if isinstance(x, list):
        return " ".join(str(s) for s in x if s)
    return str(x)


def _as_price(x) -> float | None:
    """price is a number, a string like '$19.99' or '—', or missing."""
    if x is None:
        return None
    try:
        return float(str(x).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


KINDS = ("game", "console", "accessory", "other")

# Titles that can only be hardware. Sellers sometimes file accessories under a "Games"
# category (a PS5 stand under "PlayStation 2 > Games"), so the title overrides it.
# Checked against every title in the catalogue: game titles such as "Jewel Case",
# "Standard Edition", "Mickey Mouse", "(No Headset)" or "Mount & Blade" do not match.
HARDWARE_TITLE = re.compile(r"""\b(
    charg(?:er|ers|ing)\b | cooling | wall\ mount | screen\ protectors? | docks?\b | docking | thumb\ ?grips? |
    joy-?cons? | hdmi | usb\b | cables? | adapters? | batter(?:y|ies) | power\ supply | keyboards? | (?<!mickey\ )mouse(?!\ trap) | mice |
    (?<!no\ )headsets?(?!\ bundle) | headphones? | earbuds | (?:carrying|protective|storage|replacement|hard|travel)\ case |
    stand\ (?:for|with) | (?:ps5|ps4|switch|xbox|controller|vertical|horizontal|base|charging|cooling)\ stand | accessor(?:y|ies) | controllers?\ (?:for|compatible) |
    wireless\ (?:\w+\ ){0,3}controller | pro\ controller | gamepad | joystick | console\ system | handheld\ (?:\w+\ ){0,3}console |
    cup\ holder | strap | skins?\ (?:for|sticker|decal) | decals? | silicone | memory\ card | sd\ card | microsd |
    steering\ wheel | racing\ wheel | pedals | faceplate | shell\ replacement | repair\ kit
)\b""", re.I | re.X)


def item_kind(categories, title: str | None = None) -> str:
    """game / console / accessory / other, from the category path, corrected by the title.
    The Video_Games category also holds hardware: in the last 180 days of the
    timestamp split, 83 of the 100 most reviewed products are accessories."""
    path = list(categories) if isinstance(categories, (list, tuple)) else []
    s = set(path)
    hardware_title = bool(title and HARDWARE_TITLE.search(title))
    if "Games" in s or "Digital Games" in s or (len(path) > 1 and "Digital Content" in path[1]):
        return "accessory" if hardware_title else "game"
    if "Consoles" in s:
        return "console"
    if "Accessories" in s or "Virtual Reality" in s:
        return "accessory"
    return "other"


CURRENT_SYSTEMS = ("PlayStation 5", "PlayStation 4", "Xbox Series X & S", "Xbox One", "Nintendo Switch",
                   "PC", "Mac", "Virtual Reality")


def item_system(categories) -> tuple[str | None, bool]:
    """(system, is_older) for the platform filter. Current systems are the second level of
    the category path; older ones sit under "Legacy Systems > <family> > <system>"."""
    path = list(categories) if isinstance(categories, (list, tuple)) else []
    if len(path) > 1 and path[1] in CURRENT_SYSTEMS:
        return path[1], False
    if len(path) > 3 and path[1] == "Legacy Systems":
        return path[3], True
    return None, False


def main_image(images) -> str | None:
    """URL of the product's main image (Amazon CDN), or None."""
    if not isinstance(images, list):
        return None
    for im in sorted(images, key=lambda im: im.get("variant") != "MAIN"):
        url = im.get("large") or im.get("hi_res")
        if isinstance(url, str) and url.startswith("https://"):
            return url
    return None


def load_meta(category: str = CATEGORY, root: Path = ROOT, items: set | None = None) -> pd.DataFrame:
    """Item metadata, one row per itemId. average_rating / rating_number are deliberately
    NOT loaded: they were collected in 2023 and include reviews from the test period."""
    rows = []
    with open(meta_path(category, root), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if items is not None and rec.get("parent_asin") not in items:
                continue
            rows.append({**{k: rec.get(k) for k in META_COLS}, "image_url": main_image(rec.get("images"))})
    meta = pd.DataFrame(rows, columns=META_COLS + ["image_url"]).rename(columns={"parent_asin": "itemId"})
    meta["title"] = meta["title"].map(_as_text)
    meta["description"] = meta["description"].map(_as_text)
    meta["categories"] = meta["categories"].map(lambda c: c if isinstance(c, list) else [])
    meta["price"] = meta["price"].map(_as_price)
    return meta.drop_duplicates("itemId").reset_index(drop=True)


def cold_start(parts: dict[str, pd.DataFrame]) -> dict:
    """Valid/test rows whose user or item never appears in the history the model trains on
    (train for valid; train+valid for test). These rows can't be scored by a CF model."""
    out = {}
    for part, history in (("valid", parts["train"]),
                          ("test", pd.concat([parts["train"], parts["valid"]]))):
        df = parts[part]
        users, items = set(history["userId"]), set(history["itemId"])
        new_user = ~df["userId"].isin(users)
        new_item = ~df["itemId"].isin(items)
        excluded = new_user | new_item
        out[part] = {
            "rows": int(len(df)),
            "new_users": int(df.loc[new_user, "userId"].nunique()),
            "new_items": int(df.loc[new_item, "itemId"].nunique()),
            "excluded_interactions": int(excluded.sum()),
            "excluded_share": round(float(excluded.mean()), 4) if len(df) else 0.0,
            "eval_users": int(df.loc[~excluded, "userId"].nunique()),
        }
    return out


def drop_cold(parts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Same rule as cold_start(), applied: keep only rows a CF model can score."""
    out = {"train": parts["train"]}
    for part, history in (("valid", parts["train"]),
                          ("test", pd.concat([parts["train"], parts["valid"]]))):
        df = parts[part]
        out[part] = df[df["userId"].isin(set(history["userId"])) &
                       df["itemId"].isin(set(history["itemId"]))].reset_index(drop=True)
    return out
