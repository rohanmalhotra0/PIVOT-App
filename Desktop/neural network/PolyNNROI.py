import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt


def clean_numeric_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Convert columns with commas/$ to numeric floats."""
    for column_name in columns:
        df[column_name] = (
            df[column_name]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df[column_name] = pd.to_numeric(df[column_name], errors="coerce")
    return df


def load_weekly_dataframe() -> Tuple[pd.DataFrame, List[str], str]:
    """Load and clean the weekly section of loveIsland.csv.

    Returns the cleaned DataFrame, list of feature column names, and target column name.
    """
    csv_path = os.path.join(os.path.dirname(__file__), "loveIsland.csv")
    df = pd.read_csv(csv_path, header=2)

    required_cols = [
        "Love Islanders",
        "Week #",
        "Instagram Story Views",
        "Average Screen Time per Episode",
        "Tiktok Followers",
        "PR/Styling Costs",
        "Tabloid Mentions",
        "Viewer Poll Rating (out of 10)",
    ]
    df = df[required_cols]

    df = clean_numeric_columns(
        df,
        [
            "Week #",
            "Instagram Story Views",
            "Average Screen Time per Episode",
            "Tiktok Followers",
            "PR/Styling Costs",
            "Tabloid Mentions",
            "Viewer Poll Rating (out of 10)",
        ],
    )

    target_column = "Viewer Poll Rating (out of 10)"
    feature_columns = [
        "Week #",
        "Instagram Story Views",
        "Average Screen Time per Episode",
        "Tiktok Followers",
        "PR/Styling Costs",
        "Tabloid Mentions",
    ]

    df = df.dropna(subset=[target_column] + feature_columns)
    return df, feature_columns, target_column


class PolynomialFeatures(nn.Module):
    """Simple polynomial expansion without cross terms.

    For input x of shape (N, F) and degree D, returns
    [x, x^2, ..., x^D] concatenated along feature dimension.
    """

    def __init__(self, degree: int = 2, include_bias: bool = False):
        super().__init__()
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = degree
        self.include_bias = include_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        if self.include_bias:
            features.append(torch.ones_like(x[:, :1]))
        for d in range(1, self.degree + 1):
            features.append(x.pow(d))
        return torch.cat(features, dim=1)


class PolynomialRegressor(nn.Module):
    """A very small polynomial regressor implemented in PyTorch.

    Expands inputs to polynomial features (no cross terms) then applies a
    single linear layer to predict a scalar target.
    """

    def __init__(self, in_features: int, degree: int = 2, include_bias: bool = False):
        super().__init__()
        self.poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        expanded_features = (in_features * degree) + (1 if include_bias else 0)
        self.regressor = nn.Linear(expanded_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_poly = self.poly(x)
        return self.regressor(x_poly)


class ROIRegressor:
    """Object-oriented wrapper for training and prediction with standardization."""

    def __init__(self, in_features: int, degree: int = 2, lr: float = 0.05):
        self.model = PolynomialRegressor(in_features=in_features, degree=degree)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        self.X_mean: np.ndarray | None = None
        self.X_std: np.ndarray | None = None

    def _standardize_fit(self, X: np.ndarray) -> np.ndarray:
        self.X_mean = X.mean(axis=0, keepdims=True)
        self.X_std = X.std(axis=0, keepdims=True) + 1e-8
        return (X - self.X_mean) / self.X_std

    def _standardize_transform(self, X: np.ndarray) -> np.ndarray:
        if self.X_mean is None or self.X_std is None:
            raise RuntimeError("Standardization stats not fitted.")
        return (X - self.X_mean) / self.X_std

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 400) -> None:
        Xs = self._standardize_fit(X)
        Xt = torch.from_numpy(Xs.astype(np.float32))
        yt = torch.from_numpy(y.astype(np.float32))
        for _ in range(epochs):
            self.optimizer.zero_grad()
            preds = self.model(Xt)
            loss = self.criterion(preds, yt)
            loss.backward()
            self.optimizer.step()

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self._standardize_transform(X)
        Xt = torch.from_numpy(Xs.astype(np.float32))
        with torch.no_grad():
            preds = self.model(Xt).numpy().reshape(-1)
        return preds


def main():
    # Load
    df, feature_columns, target_column = load_weekly_dataframe()

    # Arrays
    X_np = df[feature_columns].to_numpy(dtype=np.float32)
    y_np = df[[target_column]].to_numpy(dtype=np.float32).reshape(-1, 1)

    # Train very small polynomial model
    reg = ROIRegressor(in_features=X_np.shape[1], degree=2, lr=0.05)
    reg.fit(X_np, y_np, epochs=400)

    # Predictions
    preds = reg.predict(X_np)
    y_true = y_np.reshape(-1)

    # Aggregate predicted rating per contestant (mean across their weeks)
    df_pred = pd.DataFrame({
        "Love Islanders": df["Love Islanders"].values,
        "Predicted Rating": preds,
    })
    agg_pred = df_pred.groupby("Love Islanders", as_index=True)["Predicted Rating"].mean()
    ranking = agg_pred.sort_values(ascending=False)

    print("Predicted Rating Ranking (higher = better):")
    for name, score in ranking.items():
        print(f"- {name}: {score:.3f}")

    best_name = ranking.index[0]
    print("\nRecommendation: Bring back:", best_name)

    # Quick diagnostic plot
    plt.figure(figsize=(6, 6))
    min_val = float(min(y_true.min(), preds.min()))
    max_val = float(max(y_true.max(), preds.max()))
    plt.scatter(y_true, preds, c="darkorange", alpha=0.85)
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal")
    plt.xlabel("Actual Viewer Rating")
    plt.ylabel("Predicted Viewer Rating")
    plt.title("Polynomial NN (deg=2) — Actual vs Predicted (Weekly)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


