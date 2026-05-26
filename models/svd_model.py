from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds


@dataclass
class SVDModel:
    """Regularized baseline plus truncated SVD residual model."""

    n_factors: int = 60
    regularization: float = 15.0
    bias_iterations: int = 12
    random_state: int = 42

    global_mean: float | None = None
    user_bias: np.ndarray | None = None
    item_bias: np.ndarray | None = None
    user_factors: np.ndarray | None = None
    singular_values: np.ndarray | None = None
    item_factors_t: np.ndarray | None = None

    def fit(self, ratings: pd.DataFrame, n_users: int, n_items: int) -> "SVDModel":
        rows = ratings["user_idx"].to_numpy(dtype=np.int32)
        cols = ratings["movie_idx"].to_numpy(dtype=np.int32)
        values = ratings["Rating"].to_numpy(dtype=np.float32)

        self.global_mean = float(values.mean())
        self.user_bias = np.zeros(n_users, dtype=np.float32)
        self.item_bias = np.zeros(n_items, dtype=np.float32)

        for _ in range(self.bias_iterations):
            residual = values - self.global_mean - self.item_bias[cols]
            sums = np.bincount(rows, weights=residual, minlength=n_users)
            counts = np.bincount(rows, minlength=n_users)
            self.user_bias = (sums / (counts + self.regularization)).astype(np.float32)

            residual = values - self.global_mean - self.user_bias[rows]
            sums = np.bincount(cols, weights=residual, minlength=n_items)
            counts = np.bincount(cols, minlength=n_items)
            self.item_bias = (sums / (counts + self.regularization)).astype(np.float32)

        baseline = self.global_mean + self.user_bias[rows] + self.item_bias[cols]
        residuals = values - baseline
        residual_matrix = coo_matrix((residuals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32).tocsr()
        factors = min(self.n_factors, min(n_users, n_items) - 1)
        u, sigma, vt = svds(residual_matrix, k=factors, random_state=self.random_state)
        order = np.argsort(sigma)[::-1]
        self.user_factors = u[:, order].astype(np.float32)
        self.singular_values = sigma[order].astype(np.float32)
        self.item_factors_t = vt[order, :].astype(np.float32)
        return self

    def predict_all(self) -> np.ndarray:
        if any(value is None for value in (self.global_mean, self.user_bias, self.item_bias, self.user_factors)):
            raise RuntimeError("SVDModel must be fitted before prediction.")

        baseline = (
            float(self.global_mean)
            + self.user_bias[:, None].astype(np.float32)
            + self.item_bias[None, :].astype(np.float32)
        )
        residual = (self.user_factors * self.singular_values) @ self.item_factors_t
        return np.clip(baseline + residual, 1.0, 5.0).astype(np.float32)

    @staticmethod
    def rmse(predictions: np.ndarray, ratings: pd.DataFrame) -> float:
        actual = ratings["Rating"].to_numpy(dtype=np.float32)
        predicted = predictions[
            ratings["user_idx"].to_numpy(dtype=np.int32),
            ratings["movie_idx"].to_numpy(dtype=np.int32),
        ]
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))
