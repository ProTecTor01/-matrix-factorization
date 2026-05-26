from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.matrix_creation import load_mappings
from utils.recommendation import explain_recommendations, generate_recommendations, top_rated_by_user


st.set_page_config(page_title="MovieLens Matrix Factorization", layout="wide")


@st.cache_data(show_spinner=False)
def load_dashboard_data():
    required = [
        Path("processed/ratings_clean.csv"),
        Path("processed/movies_clean.csv"),
        Path("processed/mappings.json"),
        Path("reports/svd_predictions.npy"),
        Path("reports/pmf_predictions.npy"),
        Path("reports/pmf_factors/V.npy"),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"missing": missing}

    user_to_index, movie_to_index, user_ids, movie_ids = load_mappings("processed")
    movies = pd.read_csv("processed/movies_clean.csv")
    ratings = pd.read_csv("processed/ratings_clean.csv")
    metrics = {}
    metrics_path = Path("reports/model_metrics.json")
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    base = {
        "ratings": ratings,
        "movies": movies,
        "user_to_index": user_to_index,
        "movie_to_index": movie_to_index,
        "index_to_movie": {idx: movie_id for idx, movie_id in enumerate(movie_ids)},
        "metrics": metrics,
        "pmf_item_factors": np.load("reports/pmf_factors/V.npy", mmap_mode="r"),
    }
    base["svd_context"] = {
        "name": "SVD",
        "predictions": np.load("reports/svd_predictions.npy", mmap_mode="r"),
        "user_to_index": user_to_index,
        "index_to_movie": base["index_to_movie"],
        "movies": movies,
        "ratings": ratings,
    }
    base["pmf_context"] = {
        "name": "PMF",
        "predictions": np.load("reports/pmf_predictions.npy", mmap_mode="r"),
        "user_to_index": user_to_index,
        "index_to_movie": base["index_to_movie"],
        "movies": movies,
        "ratings": ratings,
    }
    return base


def recommendation_plot(user_id: int, svd_recs: pd.DataFrame, pmf_recs: pd.DataFrame):
    merged = svd_recs[["Title", "PredictedRating"]].rename(columns={"PredictedRating": "SVD"}).merge(
        pmf_recs[["Title", "PredictedRating"]].rename(columns={"PredictedRating": "PMF"}),
        on="Title",
        how="outer",
    )
    merged = merged.head(12).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(merged))
    ax.barh(y - 0.18, merged["SVD"], height=0.35, label="SVD", color="#3a86ff")
    ax.barh(y + 0.18, merged["PMF"], height=0.35, label="PMF", color="#2a9d8f")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["Title"], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"SVD vs PMF for user {user_id}")
    ax.set_xlabel("Predicted rating")
    ax.set_xlim(0, 5)
    ax.legend()
    fig.tight_layout()
    return fig


data = load_dashboard_data()

st.title("MovieLens Matrix Factorization")

if "missing" in data:
    st.error("Missing trained artifacts.")
    st.code("python train.py", language="bash")
    st.write("Missing files:")
    st.write(data["missing"])
    st.stop()

metrics = data["metrics"]
if metrics:
    cols = st.columns(3)
    cols[0].metric("SVD RMSE", f"{metrics.get('SVD_RMSE', 0):.4f}")
    cols[1].metric("PMF RMSE", f"{metrics.get('PMF_RMSE', 0):.4f}")
    cols[2].metric("PMF improvement", f"{metrics.get('PMF_vs_SVD_improvement_%', 0):.2f}%")

all_user_ids = sorted(data["user_to_index"].keys())
user_id = st.number_input(
    "User ID",
    min_value=min(all_user_ids),
    max_value=max(all_user_ids),
    value=all_user_ids[0],
    step=1,
)
top_n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10, step=1)

if int(user_id) not in data["user_to_index"]:
    st.error(f"User ID {int(user_id)} is not present in MovieLens 1M.")
    st.stop()

left, right = st.columns([1, 1])
with left:
    st.subheader("Highest rated movies")
    history = top_rated_by_user(int(user_id), data["ratings"], data["movies"], top_n=10)
    st.dataframe(history, hide_index=True, use_container_width=True)

with right:
    user_count = int((data["ratings"]["UserID"] == int(user_id)).sum())
    st.subheader("Profile")
    st.write({"ratings_count": user_count, "known_user": True})

svd_recs = generate_recommendations(int(user_id), data["svd_context"], top_n=top_n)
pmf_recs = generate_recommendations(int(user_id), data["pmf_context"], top_n=top_n)
explained_pmf = explain_recommendations(
    pmf_recs,
    history,
    np.asarray(data["pmf_item_factors"]),
    data["movie_to_index"],
)

tab_svd, tab_pmf, tab_compare = st.tabs(["SVD", "PMF", "Comparison"])
with tab_svd:
    st.dataframe(svd_recs, hide_index=True, use_container_width=True)

with tab_pmf:
    st.dataframe(
        explained_pmf[
            ["Title", "Genres", "PredictedRating", "CommonLikedGenres", "SimilarLikedMovies"]
        ],
        hide_index=True,
        use_container_width=True,
    )

with tab_compare:
    st.pyplot(recommendation_plot(int(user_id), svd_recs, pmf_recs))
    plot_path = Path("reports/predicted_vs_actual.png")
    if plot_path.exists():
        st.image(str(plot_path), caption="Predicted vs actual ratings on the test split")
