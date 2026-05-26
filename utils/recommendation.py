from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.matrix_creation import load_mappings


def _load_default_model(model_name: str) -> dict[str, Any]:
    model_key = model_name.lower()
    if model_key not in {"svd", "pmf"}:
        raise ValueError("model must be 'svd' or 'pmf'.")

    predictions_path = Path("reports") / f"{model_key}_predictions.npy"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {predictions_path}")

    _, movie_to_index, user_ids, movie_ids = load_mappings("processed")
    movies = pd.read_csv("processed/movies_clean.csv")
    ratings = pd.read_csv("processed/ratings_clean.csv")
    user_to_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
    index_to_movie = {idx: movie_id for movie_id, idx in movie_to_index.items()}
    return {
        "name": model_key.upper(),
        "predictions": np.load(predictions_path, mmap_mode="r"),
        "user_to_index": user_to_index,
        "index_to_movie": index_to_movie,
        "movies": movies,
        "ratings": ratings,
    }


def _as_model_context(model: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(model, str):
        return _load_default_model(model)
    return model


def generate_recommendations(user_id, model, top_n=10):
    """Return top-N unseen movie recommendations for a user.

    The public signature follows the assignment. The `model` argument can be a
    prepared context dict or the string "svd"/"pmf" to load saved predictions.
    """
    context = _as_model_context(model)
    user_id = int(user_id)
    user_to_index = context["user_to_index"]
    if user_id not in user_to_index:
        raise ValueError(f"Unknown user_id: {user_id}")

    ratings = context["ratings"]
    movies = context["movies"]
    watched_movie_ids = set(ratings.loc[ratings["UserID"] == user_id, "MovieID"].astype(int).tolist())
    user_idx = user_to_index[user_id]
    predictions = np.asarray(context["predictions"][user_idx], dtype=np.float32)
    index_to_movie = context["index_to_movie"]

    candidate_indices = [idx for idx, movie_id in index_to_movie.items() if movie_id not in watched_movie_ids]
    ranked = sorted(candidate_indices, key=lambda idx: predictions[idx], reverse=True)[:top_n]
    rows = [
        {
            "UserID": user_id,
            "MovieID": index_to_movie[idx],
            "PredictedRating": float(predictions[idx]),
            "Model": context.get("name", "MODEL"),
        }
        for idx in ranked
    ]
    result = pd.DataFrame(rows).merge(movies, on="MovieID", how="left")
    return result[["UserID", "Model", "MovieID", "Title", "Genres", "PredictedRating"]]


def top_rated_by_user(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the user's highest rated historical movies."""
    history = ratings.loc[ratings["UserID"] == int(user_id)].copy()
    history = history.sort_values(["Rating", "Timestamp"], ascending=[False, False]).head(top_n)
    return history.merge(movies, on="MovieID", how="left")[["MovieID", "Title", "Genres", "Rating"]]


def explain_recommendations(
    recommendations: pd.DataFrame,
    user_history: pd.DataFrame,
    movie_factors: np.ndarray,
    movie_to_index: dict[int, int],
    top_n_similar: int = 3,
) -> pd.DataFrame:
    """Attach a compact local explanation based on liked genres and latent similarity."""
    liked = user_history.loc[user_history["Rating"] >= 4.0].copy()
    liked_indices = [movie_to_index[int(movie_id)] for movie_id in liked["MovieID"] if int(movie_id) in movie_to_index]
    liked_vectors = movie_factors[liked_indices] if liked_indices else np.empty((0, movie_factors.shape[1]))

    rows = []
    for _, rec in recommendations.iterrows():
        movie_id = int(rec["MovieID"])
        rec_idx = movie_to_index.get(movie_id)
        similar_titles: list[str] = []
        if rec_idx is not None and len(liked_vectors):
            rec_vector = movie_factors[rec_idx]
            denom = np.linalg.norm(liked_vectors, axis=1) * np.linalg.norm(rec_vector)
            similarities = np.divide(liked_vectors @ rec_vector, denom, out=np.zeros(len(liked_vectors)), where=denom > 0)
            best_positions = np.argsort(similarities)[::-1][:top_n_similar]
            similar_titles = liked.iloc[best_positions]["Title"].astype(str).tolist()

        liked_genres = set()
        for genres in liked["Genres"].astype(str):
            liked_genres.update(genres.split("|"))
        rec_genres = set(str(rec["Genres"]).split("|"))
        common_genres = sorted(liked_genres & rec_genres)
        rows.append(
            {
                **rec.to_dict(),
                "CommonLikedGenres": ", ".join(common_genres[:5]) or "No direct genre overlap",
                "SimilarLikedMovies": "; ".join(similar_titles) or "No highly rated movie overlap",
            }
        )
    return pd.DataFrame(rows)


def save_recommendation_report(
    user_id: int,
    svd_recommendations: pd.DataFrame,
    pmf_recommendations: pd.DataFrame,
    output_dir: str | Path = "reports",
) -> Path:
    """Save side-by-side recommendations for a user."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([svd_recommendations, pmf_recommendations], ignore_index=True)
    path = out / f"user_{int(user_id)}_recommendations.csv"
    combined.to_csv(path, index=False)
    return path


def save_evaluated_users(user_ids: list[int], output_dir: str | Path = "reports") -> None:
    with (Path(output_dir) / "evaluated_users.json").open("w", encoding="utf-8") as file:
        json.dump({"evaluated_users": [int(user_id) for user_id in user_ids]}, file, indent=2)
