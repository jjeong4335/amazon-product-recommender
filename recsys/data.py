"""MovieLens ml-latest-small: download once, load as DataFrames.

The dataset is not stored in this repository (GroupLens terms); it is
downloaded on first use into data/ (git-ignored), or read from a folder you
point MOVIELENS_DIR at.
"""
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "ml-latest-small"


def data_dir() -> Path:
    return Path(os.environ.get("MOVIELENS_DIR") or DEFAULT_DIR)


def download(dest: Path | None = None) -> Path:
    dest = dest or data_dir()
    if (dest / "ratings.csv").exists():
        return dest
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest.parent)
    return dest


def load(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ratings (userId, movieId, rating, timestamp as UTC datetime), movies (movieId, title, genres list)."""
    d = download(path)
    ratings = pd.read_csv(d / "ratings.csv")
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    movies = pd.read_csv(d / "movies.csv")
    movies["genres"] = movies["genres"].str.split("|").map(
        lambda g: [] if g == ["(no genres listed)"] else g)
    return ratings, movies
