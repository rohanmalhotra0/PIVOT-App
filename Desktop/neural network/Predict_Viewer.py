import os
from typing import List

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt


def clean_numeric_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Convert columns with commas/$ to numeric floats."""
    for column_name in columns:
        # Convert to string, strip commas and dollar signs, then coerce to numeric
        df[column_name] = (
            df[column_name]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df[column_name] = pd.to_numeric(df[column_name], errors="coerce")
    return df


def main():
    # Path to the CSV in this folder
    csv_path = os.path.join(os.path.dirname(__file__), "loveIsland.csv")

    # Read the sheet, the real header starts on the 3rd line (0-based index 2)
    df = pd.read_csv(csv_path, header=2)

    # Keep only the weekly rows; later section has different headers and NaNs in numeric columns
    columns_to_use: List[str] = [
        "Week #",
        "Instagram Story Views",
        "Average Screen Time per Episode",
        "Tiktok Followers",
        "PR/Styling Costs",
        "Tabloid Mentions",
        "Viewer Poll Rating (out of 10)",
    ]
    df = df[columns_to_use]

    # Clean numeric-like strings (commas, dollar signs)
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

    # Drop non-weekly rows and any remaining missing values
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

    # Prepare numpy arrays
    X_np = df[feature_columns].to_numpy(dtype=np.float32)
    y_np = df[[target_column]].to_numpy(dtype=np.float32)  # shape (N, 1)

    # Simple standardization for stability
    X_mean = X_np.mean(axis=0, keepdims=True)
    X_std = X_np.std(axis=0, keepdims=True) + 1e-8
    X_np = (X_np - X_mean) / X_std

    # Convert to tensors
    X = torch.from_numpy(X_np)
    y = torch.from_numpy(y_np)

    # Tiny MLP with ReLU (one hidden layer)
    hidden_dim = 8
    model = nn.Sequential(
        nn.Linear(in_features=X.shape[1], out_features=hidden_dim),
        nn.ReLU(),
        nn.Linear(in_features=hidden_dim, out_features=1),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # Train loop (very small)
    epochs = 500
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

    # Final loss and predictions
    with torch.no_grad():
        preds = model(X).numpy().reshape(-1)
        y_true = y.numpy().reshape(-1)
        final_mse = np.mean((preds - y_true) ** 2)
        print(f"Final MSE: {final_mse:.4f}")

    # Plot predicted vs actual
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, preds, c="steelblue")
    min_val = float(min(y_true.min(), preds.min()))
    max_val = float(max(y_true.max(), preds.max()))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal")
    plt.xlabel("Actual Viewer Rating")
    plt.ylabel("Predicted Viewer Rating")
    plt.title("Linear Regression (PyTorch) — Actual vs Predicted")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


