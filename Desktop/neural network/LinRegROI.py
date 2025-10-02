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
        df[column_name] = (
            df[column_name]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df[column_name] = pd.to_numeric(df[column_name], errors="coerce")
    return df


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "loveIsland.csv")

    # Read weekly section (real header at line 3 -> index 2)
    df = pd.read_csv(csv_path, header=2)

    # Keep weekly rows/columns only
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

    # Clean numeric-like strings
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

    # Drop any missing rows
    df = df.dropna(subset=[
        "Love Islanders",
        "Week #",
        "Instagram Story Views",
        "Average Screen Time per Episode",
        "Tiktok Followers",
        "PR/Styling Costs",
        "Tabloid Mentions",
        "Viewer Poll Rating (out of 10)",
    ])

    # Feature matrix and target
    target_column = "Viewer Poll Rating (out of 10)"
    feature_columns = [
        "Week #",
        "Instagram Story Views",
        "Average Screen Time per Episode",
        "Tiktok Followers",
        "PR/Styling Costs",
        "Tabloid Mentions",
    ]

    X_np = df[feature_columns].to_numpy(dtype=np.float32)
    y_np = df[[target_column]].to_numpy(dtype=np.float32)

    # Standardize features
    X_mean = X_np.mean(axis=0, keepdims=True)
    X_std = X_np.std(axis=0, keepdims=True) + 1e-8
    X_np = (X_np - X_mean) / X_std

    # Convert to tensors
    X = torch.from_numpy(X_np)
    y = torch.from_numpy(y_np)

    # Tiny MLP with ReLU
    hidden_dim = 8
    model = nn.Sequential(
        nn.Linear(in_features=X.shape[1], out_features=hidden_dim),
        nn.ReLU(),
        nn.Linear(in_features=hidden_dim, out_features=1),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # Train briefly
    epochs = 500
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

    # Predictions per weekly row
    with torch.no_grad():
        preds = model(X).numpy().reshape(-1)
        y_true = y.numpy().reshape(-1)

    # Aggregate predicted rating per contestant (mean across their weeks)
    df_pred = pd.DataFrame({
        "Love Islanders": df["Love Islanders"].values,
        "Predicted Rating": preds,
    })
    agg_pred = df_pred.groupby("Love Islanders", as_index=True)["Predicted Rating"].mean()
    ranking = agg_pred.sort_values(ascending=False)

    # Print ranking and recommendation
    print("Predicted Rating Ranking (higher = better):")
    for name, score in ranking.items():
        print(f"- {name}: {score:.3f}")

    best_name = ranking.index[0]
    print("\nRecommendation: Bring back:", best_name)

    # Optional: show overall fit scatter with per-person labels and legend
    plt.figure(figsize=(6, 6))
    names = df["Love Islanders"].values
    unique_names = list(pd.unique(df["Love Islanders"]))
    cmap = plt.get_cmap("tab10")
    color_map = {name: cmap(i % 10) for i, name in enumerate(unique_names)}

    # Plot each contestant separately for clear legend and consistent colors
    for name in unique_names:
        mask = names == name
        plt.scatter(y_true[mask], preds[mask], label=name, color=color_map[name], s=40, alpha=0.85)

    # Annotate every point with the contestant name (small offset)
    for i, name in enumerate(names):
        plt.annotate(name, (y_true[i], preds[i]), textcoords="offset points", xytext=(4, 4), fontsize=8, alpha=0.7)

    min_val = float(min(y_true.min(), preds.min()))
    max_val = float(max(y_true.max(), preds.max()))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal")
    plt.xlabel("Actual Viewer Rating")
    plt.ylabel("Predicted Viewer Rating")
    plt.title("Neural Net — Actual vs Predicted (Weekly)")
    plt.legend(title="Contestant")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Bar chart of per-contestant predicted ratings (colored and labeled)
    plt.figure(figsize=(8, 4))
    bar_colors = [color_map[name] for name in ranking.index]
    bars = plt.bar(ranking.index, ranking.values, color=bar_colors)
    plt.ylabel("Predicted Rating (Mean Across Weeks)")
    plt.title("Love Island Contestant — Predicted Ratings")
    plt.xticks(rotation=20, ha="right")
    # Label bar values
    for bar in bars:
        y_val = bar.get_height()
        x_val = bar.get_x() + bar.get_width() / 2
        plt.text(x_val, y_val, f"{y_val:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


