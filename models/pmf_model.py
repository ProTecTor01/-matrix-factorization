from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PMFModel:
    """Biased probabilistic matrix factorization trained with SGD."""

    n_factors: int = 80
    learning_rate: float = 0.008
    regularization: float = 0.045
    epochs: int = 35
    batch_size: int = 8192
    random_state: int = 42
    min_delta: float = 0.0002
    patience: int = 4

    global_mean: float | None = None
    user_bias: np.ndarray | None = None
    item_bias: np.ndarray | None = None
    user_factors: np.ndarray | None = None
    item_factors: np.ndarray | None = None
    history: list[dict[str, float]] = field(default_factory=list)

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame, n_users: int, n_items: int) -> "PMFModel":
        rng = np.random.default_rng(self.random_state)
        rows = train["user_idx"].to_numpy(dtype=np.int32)
        cols = train["movie_idx"].to_numpy(dtype=np.int32)
        ratings = train["Rating"].to_numpy(dtype=np.float32)

        self.global_mean = float(ratings.mean())
        self.user_bias = np.zeros(n_users, dtype=np.float32)
        self.item_bias = np.zeros(n_items, dtype=np.float32)
        self.user_factors = rng.normal(0.0, 0.08, size=(n_users, self.n_factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, 0.08, size=(n_items, self.n_factors)).astype(np.float32)

        best_rmse = np.inf
        best_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(ratings))
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                user_idx = rows[batch]
                movie_idx = cols[batch]
                rating = ratings[batch]

                user_vec = self.user_factors[user_idx].copy()
                item_vec = self.item_factors[movie_idx].copy()
                prediction = (
                    self.global_mean
                    + self.user_bias[user_idx]
                    + self.item_bias[movie_idx]
                    + np.sum(user_vec * item_vec, axis=1)
                )
                error = rating - prediction

                np.add.at(
                    self.user_bias,
                    user_idx,
                    self.learning_rate * (error - self.regularization * self.user_bias[user_idx]),
                )
                np.add.at(
                    self.item_bias,
                    movie_idx,
                    self.learning_rate * (error - self.regularization * self.item_bias[movie_idx]),
                )
                np.add.at(
                    self.user_factors,
                    user_idx,
                    self.learning_rate * (error[:, None] * item_vec - self.regularization * user_vec),
                )
                np.add.at(
                    self.item_factors,
                    movie_idx,
                    self.learning_rate * (error[:, None] * user_vec - self.regularization * item_vec),
                )

            train_rmse = self.rmse(train)
            validation_rmse = self.rmse(validation)
            self.history.append(
                {
                    "epoch": float(epoch),
                    "train_mse": train_rmse**2,
                    "validation_mse": validation_rmse**2,
                    "train_rmse": train_rmse,
                    "validation_rmse": validation_rmse,
                }
            )

            improved = validation_rmse < best_rmse
            materially_improved = validation_rmse + self.min_delta < best_rmse
            if improved:
                best_rmse = validation_rmse
                best_state = (
                    self.user_bias.copy(),
                    self.item_bias.copy(),
                    self.user_factors.copy(),
                    self.item_factors.copy(),
                )
            if materially_improved:
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        if best_state is not None:
            self.user_bias, self.item_bias, self.user_factors, self.item_factors = best_state
        return self

    def predict_all(self) -> np.ndarray:
        if any(value is None for value in (self.global_mean, self.user_bias, self.item_bias, self.user_factors)):
            raise RuntimeError("PMFModel must be fitted before prediction.")
        predictions = (
            float(self.global_mean)
            + self.user_bias[:, None]
            + self.item_bias[None, :]
            + self.user_factors @ self.item_factors.T
        )
        return np.clip(predictions, 1.0, 5.0).astype(np.float32)

    def rmse(self, ratings: pd.DataFrame) -> float:
        actual = ratings["Rating"].to_numpy(dtype=np.float32)
        predicted = self.predict_pairs(
            ratings["user_idx"].to_numpy(dtype=np.int32),
            ratings["movie_idx"].to_numpy(dtype=np.int32),
        )
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))

    def predict_pairs(self, user_indices: np.ndarray, movie_indices: np.ndarray) -> np.ndarray:
        if any(value is None for value in (self.global_mean, self.user_bias, self.item_bias, self.user_factors)):
            raise RuntimeError("PMFModel must be fitted before prediction.")
        predictions = (
            float(self.global_mean)
            + self.user_bias[user_indices]
            + self.item_bias[movie_indices]
            + np.sum(self.user_factors[user_indices] * self.item_factors[movie_indices], axis=1)
        )
        return np.clip(predictions, 1.0, 5.0).astype(np.float32)
