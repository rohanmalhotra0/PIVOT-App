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


class RidgeRegressor(nn.Module):
    """Simple ridge regression (L2-regularized linear model) in PyTorch."""

    def __init__(self, in_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ROIRegressor:
    """OO wrapper that standardizes features and trains with AdamW (ridge)."""

    def __init__(self, in_features: int, alpha: float = 0.1, lr: float = 0.01):
        self.model = RidgeRegressor(in_features)
        self.criterion = nn.MSELoss()

        # Separate weight and bias so we do NOT decay the bias (common ridge practice)
        weight_params = []
        bias_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith("bias"):
                bias_params.append(param)
            else:
                weight_params.append(param)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": weight_params, "weight_decay": alpha},
                {"params": bias_params, "weight_decay": 0.0},
            ],
            lr=lr,
        )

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

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 500) -> None:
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

    # Train ridge model
    reg = ROIRegressor(in_features=X_np.shape[1], alpha=0.1, lr=0.01)
    reg.fit(X_np, y_np, epochs=500)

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
    plt.scatter(y_true, preds, c="seagreen", alpha=0.85)
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal")
    plt.xlabel("Actual Viewer Rating")
    plt.ylabel("Predicted Viewer Rating")
    plt.title("Ridge Regression (AdamW) — Actual vs Predicted (Weekly)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


