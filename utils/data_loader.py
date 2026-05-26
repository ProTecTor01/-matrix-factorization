from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
RATINGS_COLUMNS = ["UserID", "MovieID", "Rating", "Timestamp"]
USERS_COLUMNS = ["UserID", "Gender", "Age", "Occupation", "Zip-code"]
MOVIES_COLUMNS = ["MovieID", "Title", "Genres"]


def download_movielens(data_dir: str | Path = "data") -> Path:
    """Download and unpack MovieLens 1M if the raw files are missing."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    expected = [data_path / "ratings.dat", data_path / "users.dat", data_path / "movies.dat"]
    if all(path.exists() for path in expected):
        return data_path

    zip_path = data_path / "ml-1m.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(MOVIELENS_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_path)

    source_dir = data_path / "ml-1m"
    for filename in ("ratings.dat", "users.dat", "movies.dat"):
        source = source_dir / filename
        target = data_path / filename
        if source.exists() and not target.exists():
            shutil.copyfile(source, target)

    return data_path


def load_movielens(data_dir: str | Path = "data", download: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ratings, users and movies as cleaned pandas data frames."""
    data_path = download_movielens(data_dir) if download else Path(data_dir)

    ratings = pd.read_csv(
        data_path / "ratings.dat",
        sep="::",
        names=RATINGS_COLUMNS,
        engine="python",
        encoding="ISO-8859-1",
    )
    users = pd.read_csv(
        data_path / "users.dat",
        sep="::",
        names=USERS_COLUMNS,
        engine="python",
        encoding="ISO-8859-1",
    )
    movies = pd.read_csv(
        data_path / "movies.dat",
        sep="::",
        names=MOVIES_COLUMNS,
        engine="python",
        encoding="ISO-8859-1",
    )

    ratings = ratings.dropna().astype(
        {"UserID": "int32", "MovieID": "int32", "Rating": "float32", "Timestamp": "int64"}
    )
    users = users.dropna().astype({"UserID": "int32", "Age": "int16", "Occupation": "int16"})
    movies = movies.dropna().astype({"MovieID": "int32"})
    return ratings, users, movies


def split_ratings(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible random train/test split."""
    rng = np.random.default_rng(random_state)
    mask = rng.random(len(ratings)) < test_size
    train = ratings.loc[~mask].reset_index(drop=True)
    test = ratings.loc[mask].reset_index(drop=True)
    return train, test


def save_raw_snapshot(
    ratings: pd.DataFrame,
    users: pd.DataFrame,
    movies: pd.DataFrame,
    output_dir: str | Path = "processed",
) -> None:
    """Persist compact CSV snapshots used by the dashboard and audit review."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(out / "ratings_clean.csv", index=False)
    users.to_csv(out / "users_clean.csv", index=False)
    movies.to_csv(out / "movies_clean.csv", index=False)
