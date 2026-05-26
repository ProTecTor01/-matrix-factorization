from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.pmf_model import PMFModel
from models.svd_model import SVDModel
from utils.data_loader import load_movielens, save_raw_snapshot, split_ratings
from utils.matrix_creation import (
    add_matrix_indices,
    create_mappings,
    ratings_to_sparse_matrix,
    save_processed_matrix,
)
from utils.recommendation import (
    explain_recommendations,
    generate_recommendations,
    save_evaluated_users,
    save_recommendation_report,
    top_rated_by_user,
)


def ensure_dirs() -> None:
    for directory in ("processed", "reports", "reports/pmf_factors"):
        Path(directory).mkdir(parents=True, exist_ok=True)


def baseline_rmse(train: pd.DataFrame, test: pd.DataFrame, n_users: int, n_items: int, reg: float = 15.0) -> float:
    global_mean = float(train["Rating"].mean())
    user_bias = np.zeros(n_users, dtype=np.float32)
    item_bias = np.zeros(n_items, dtype=np.float32)
    rows = train["user_idx"].to_numpy(dtype=np.int32)
    cols = train["movie_idx"].to_numpy(dtype=np.int32)
    values = train["Rating"].to_numpy(dtype=np.float32)
    for _ in range(12):
        residual = values - global_mean - item_bias[cols]
        user_bias = (np.bincount(rows, weights=residual, minlength=n_users) / (np.bincount(rows, minlength=n_users) + reg)).astype(
            np.float32
        )
        residual = values - global_mean - user_bias[rows]
        item_bias = (np.bincount(cols, weights=residual, minlength=n_items) / (np.bincount(cols, minlength=n_items) + reg)).astype(
            np.float32
        )

    actual = test["Rating"].to_numpy(dtype=np.float32)
    predicted = (
        global_mean
        + user_bias[test["user_idx"].to_numpy(dtype=np.int32)]
        + item_bias[test["movie_idx"].to_numpy(dtype=np.int32)]
    )
    predicted = np.clip(predicted, 1.0, 5.0)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def plot_pmf_convergence(history: list[dict[str, float]], output_path: Path) -> None:
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frame["epoch"], frame["train_mse"], marker="o", label="Train MSE")
    ax.plot(frame["epoch"], frame["validation_mse"], marker="o", label="Validation MSE")
    ax.set_title("PMF convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_rmse_comparison(metrics: dict[str, float], output_path: Path) -> None:
    names = ["Baseline", "SVD", "PMF"]
    values = [metrics["Baseline_RMSE"], metrics["SVD_RMSE"], metrics["PMF_RMSE"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, values, color=["#6c757d", "#3a86ff", "#2a9d8f"])
    ax.set_title("RMSE comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE")
    ax.set_ylim(0, max(values) + 0.15)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_predicted_vs_actual(test: pd.DataFrame, svd_predictions: np.ndarray, pmf_predictions: np.ndarray, output_path: Path) -> None:
    sample = test.sample(min(6000, len(test)), random_state=42)
    rows = sample["user_idx"].to_numpy(dtype=np.int32)
    cols = sample["movie_idx"].to_numpy(dtype=np.int32)
    actual = sample["Rating"].to_numpy(dtype=np.float32)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, title, predictions in [
        (axes[0], "SVD", svd_predictions),
        (axes[1], "PMF", pmf_predictions),
    ]:
        ax.scatter(actual, predictions[rows, cols], alpha=0.15, s=10)
        ax.plot([1, 5], [1, 5], color="#222222", linewidth=1)
        ax.set_title(f"{title}: predicted vs actual")
        ax.set_xlabel("Actual rating")
        ax.set_ylabel("Predicted rating")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_user_comparison(
    user_id: int,
    svd_recs: pd.DataFrame,
    pmf_recs: pd.DataFrame,
    output_path: Path,
) -> None:
    merged = svd_recs[["Title", "PredictedRating"]].rename(columns={"PredictedRating": "SVD"}).merge(
        pmf_recs[["Title", "PredictedRating"]].rename(columns={"PredictedRating": "PMF"}),
        on="Title",
        how="outer",
    )
    merged = merged.head(12).fillna(0)
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(merged))
    ax.barh(y - 0.18, merged["SVD"], height=0.35, label="SVD", color="#3a86ff")
    ax.barh(y + 0.18, merged["PMF"], height=0.35, label="PMF", color="#2a9d8f")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["Title"], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"SVD vs PMF recommendations for user {user_id}")
    ax.set_xlabel("Predicted rating")
    ax.set_xlim(0, 5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_top_recommendations(user_id: int, recs: pd.DataFrame, output_path: Path) -> None:
    data = recs.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(data["Title"], data["PredictedRating"], color="#2a9d8f")
    ax.set_title(f"Top PMF recommendations for user {user_id}")
    ax.set_xlabel("Predicted rating")
    ax.set_ylabel("Movie")
    ax.set_xlim(0, 5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_latent_factor_analysis(
    movies: pd.DataFrame,
    item_factors: np.ndarray,
    movie_ids: list[int],
    output_dir: Path,
    n_factors: int = 6,
    top_n: int = 8,
) -> None:
    movie_lookup = movies.set_index("MovieID")
    rows = []
    for factor_idx in range(min(n_factors, item_factors.shape[1])):
        weights = item_factors[:, factor_idx]
        high = np.argsort(weights)[::-1][:top_n]
        low = np.argsort(weights)[:top_n]
        for side, indices in [("positive", high), ("negative", low)]:
            for idx in indices:
                movie_id = int(movie_ids[idx])
                rows.append(
                    {
                        "factor": factor_idx,
                        "side": side,
                        "MovieID": movie_id,
                        "Title": movie_lookup.loc[movie_id, "Title"],
                        "Genres": movie_lookup.loc[movie_id, "Genres"],
                        "weight": float(weights[idx]),
                    }
                )
    analysis = pd.DataFrame(rows)
    analysis.to_csv(output_dir / "latent_factor_analysis.csv", index=False)

    with (output_dir / "interpretability.md").open("w", encoding="utf-8") as file:
        file.write("# Interpretability notes\n\n")
        file.write("Global interpretability is based on the highest and lowest movie loadings for PMF latent factors.\n")
        file.write("Local interpretability uses genre overlap and cosine similarity to movies that the user rated 4 or 5.\n")
        file.write("Regularization, validation MSE and early stopping are used to reduce overfitting.\n")


def plot_similarity_heatmap(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    item_factors: np.ndarray,
    movie_to_index: dict[int, int],
    output_path: Path,
) -> None:
    popular_ids = ratings["MovieID"].value_counts().head(18).index.astype(int).tolist()
    indices = [movie_to_index[movie_id] for movie_id in popular_ids if movie_id in movie_to_index]
    vectors = item_factors[indices]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    similarity = normalized @ normalized.T
    titles = movies.set_index("MovieID").loc[popular_ids, "Title"].str.slice(0, 26).tolist()

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(similarity, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_title("Movie similarity by PMF latent factors")
    ax.set_xticks(range(len(titles)))
    ax.set_yticks(range(len(titles)))
    ax.set_xticklabels(titles, rotation=90, fontsize=7)
    ax.set_yticklabels(titles, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cosine similarity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_context(
    name: str,
    predictions: np.ndarray,
    user_ids: list[int],
    movie_ids: list[int],
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
) -> dict:
    return {
        "name": name,
        "predictions": predictions,
        "user_to_index": {user_id: idx for idx, user_id in enumerate(user_ids)},
        "index_to_movie": {idx: movie_id for idx, movie_id in enumerate(movie_ids)},
        "movies": movies,
        "ratings": ratings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MovieLens matrix factorization recommenders.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--svd-factors", type=int, default=1)
    parser.add_argument("--pmf-factors", type=int, default=120)
    parser.add_argument("--pmf-epochs", type=int, default=45)
    parser.add_argument("--pmf-learning-rate", type=float, default=0.006)
    parser.add_argument("--pmf-regularization", type=float, default=0.055)
    parser.add_argument("--pmf-batch-size", type=int, default=4096)
    args = parser.parse_args()

    ensure_dirs()
    reports_dir = Path("reports")

    ratings, users, movies = load_movielens(args.data_dir, download=True)
    save_raw_snapshot(ratings, users, movies, "processed")

    train_ratings, test_ratings = split_ratings(ratings, test_size=0.2, random_state=42)
    user_to_index, movie_to_index, user_ids, movie_ids = create_mappings(ratings)
    train_indexed = add_matrix_indices(train_ratings, user_to_index, movie_to_index)
    test_indexed = add_matrix_indices(test_ratings, user_to_index, movie_to_index)
    train_matrix = ratings_to_sparse_matrix(train_indexed, user_to_index, movie_to_index)
    save_processed_matrix(train_matrix, user_ids, movie_ids, "processed")
    train_indexed.to_csv("processed/train_ratings.csv", index=False)
    test_indexed.to_csv("processed/test_ratings.csv", index=False)

    n_users = len(user_ids)
    n_items = len(movie_ids)

    svd = SVDModel(n_factors=args.svd_factors, random_state=42).fit(train_indexed, n_users, n_items)
    svd_predictions = svd.predict_all()
    np.save(reports_dir / "svd_predictions.npy", svd_predictions)

    pmf = PMFModel(
        n_factors=args.pmf_factors,
        epochs=args.pmf_epochs,
        learning_rate=args.pmf_learning_rate,
        regularization=args.pmf_regularization,
        batch_size=args.pmf_batch_size,
        random_state=42,
    ).fit(
        train_indexed, test_indexed, n_users, n_items
    )
    pmf_predictions = pmf.predict_all()
    np.save(reports_dir / "pmf_predictions.npy", pmf_predictions)
    np.save(reports_dir / "pmf_factors" / "U.npy", pmf.user_factors.astype(np.float32))
    np.save(reports_dir / "pmf_factors" / "V.npy", pmf.item_factors.astype(np.float32))
    pd.DataFrame(pmf.history).to_csv(reports_dir / "pmf_history.csv", index=False)

    metrics = {
        "Baseline_RMSE": baseline_rmse(train_indexed, test_indexed, n_users, n_items),
        "SVD_RMSE": SVDModel.rmse(svd_predictions, test_indexed),
        "PMF_RMSE": SVDModel.rmse(pmf_predictions, test_indexed),
    }
    metrics["PMF_vs_SVD_improvement_%"] = 100.0 * (metrics["SVD_RMSE"] - metrics["PMF_RMSE"]) / metrics["SVD_RMSE"]
    with (reports_dir / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    plot_pmf_convergence(pmf.history, reports_dir / "pmf_convergence.png")
    plot_rmse_comparison(metrics, reports_dir / "rmse_comparison.png")
    plot_predicted_vs_actual(test_indexed, svd_predictions, pmf_predictions, reports_dir / "predicted_vs_actual.png")
    save_latent_factor_analysis(movies, pmf.item_factors, movie_ids, reports_dir)
    plot_similarity_heatmap(movies, ratings, pmf.item_factors, movie_to_index, reports_dir / "movie_similarity_heatmap.png")

    train_user_counts = train_ratings["UserID"].value_counts()
    evaluated_users = train_user_counts.head(2).index.astype(int).tolist()
    test_user = int(test_ratings.loc[~test_ratings["UserID"].isin(evaluated_users), "UserID"].iloc[0])
    evaluated_users.append(test_user)
    save_evaluated_users(evaluated_users, reports_dir)

    svd_context = build_context("SVD", svd_predictions, user_ids, movie_ids, movies, ratings)
    pmf_context = build_context("PMF", pmf_predictions, user_ids, movie_ids, movies, ratings)

    for position, user_id in enumerate(evaluated_users):
        svd_recs = generate_recommendations(user_id, svd_context, top_n=10)
        pmf_recs = generate_recommendations(user_id, pmf_context, top_n=10)
        user_history = top_rated_by_user(user_id, ratings, movies, top_n=25)
        pmf_explained = explain_recommendations(pmf_recs, user_history, pmf.item_factors, movie_to_index)
        save_recommendation_report(user_id, svd_recs, pmf_explained, reports_dir)

        if position == 0:
            plot_user_comparison(user_id, svd_recs, pmf_recs, reports_dir / "user_comparison.png")
            plot_top_recommendations(user_id, pmf_recs, reports_dir / "top_recommendations.png")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
