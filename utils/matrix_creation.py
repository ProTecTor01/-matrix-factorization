from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix


def create_mappings(ratings: pd.DataFrame) -> tuple[dict[int, int], dict[int, int], list[int], list[int]]:
    """Create stable integer index mappings for users and movies."""
    user_ids = sorted(ratings["UserID"].unique().astype(int).tolist())
    movie_ids = sorted(ratings["MovieID"].unique().astype(int).tolist())
    user_to_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
    movie_to_index = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
    return user_to_index, movie_to_index, user_ids, movie_ids


def ratings_to_sparse_matrix(
    ratings: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
) -> csr_matrix:
    """Build a sparse user-item ratings matrix."""
    rows = ratings["UserID"].map(user_to_index).to_numpy()
    cols = ratings["MovieID"].map(movie_to_index).to_numpy()
    values = ratings["Rating"].to_numpy(dtype=np.float32)
    shape = (len(user_to_index), len(movie_to_index))
    return coo_matrix((values, (rows, cols)), shape=shape, dtype=np.float32).tocsr()


def add_matrix_indices(
    ratings: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
) -> pd.DataFrame:
    """Attach dense matrix indices to a ratings frame."""
    indexed = ratings.copy()
    indexed["user_idx"] = indexed["UserID"].map(user_to_index).astype("int32")
    indexed["movie_idx"] = indexed["MovieID"].map(movie_to_index).astype("int32")
    indexed["Rating"] = indexed["Rating"].astype("float32")
    return indexed


def save_processed_matrix(
    matrix: csr_matrix,
    user_ids: list[int],
    movie_ids: list[int],
    output_dir: str | Path = "processed",
) -> None:
    """Save normalized user-item matrix and mapping metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    normalized = matrix.astype(np.float32).toarray() / 5.0
    header = ",".join(str(movie_id) for movie_id in movie_ids)
    np.savetxt(out / "user_item_matrix.csv", normalized, delimiter=",", fmt="%.1f", header=header, comments="")

    mappings = {
        "user_ids": user_ids,
        "movie_ids": movie_ids,
        "user_to_index": {str(user_id): idx for user_id, idx in zip(user_ids, range(len(user_ids)))},
        "movie_to_index": {str(movie_id): idx for movie_id, idx in zip(movie_ids, range(len(movie_ids)))},
    }
    with (out / "mappings.json").open("w", encoding="utf-8") as file:
        json.dump(mappings, file)


def load_mappings(processed_dir: str | Path = "processed") -> tuple[dict[int, int], dict[int, int], list[int], list[int]]:
    """Load user/movie mappings saved during training."""
    with (Path(processed_dir) / "mappings.json").open(encoding="utf-8") as file:
        data = json.load(file)
    user_ids = [int(value) for value in data["user_ids"]]
    movie_ids = [int(value) for value in data["movie_ids"]]
    user_to_index = {int(key): int(value) for key, value in data["user_to_index"].items()}
    movie_to_index = {int(key): int(value) for key, value in data["movie_to_index"].items()}
    return user_to_index, movie_to_index, user_ids, movie_ids
