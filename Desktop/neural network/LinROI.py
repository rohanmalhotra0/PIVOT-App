import os
from typing import Dict, List

import numpy as np
import pandas as pd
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


def compute_scores(agg: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """Z-score each metric across contestants, then apply weights and sum."""
    # Ensure we only use the columns present
    common_keys = [k for k in weights.keys() if k in agg.columns]
    X = agg[common_keys].copy()

    # Z-score
    mean = X.mean(axis=0)
    std = X.std(axis=0).replace(0, 1.0)
    Xz = (X - mean) / std

    # Weighted sum
    w = np.array([weights[k] for k in common_keys], dtype=float)
    scores = (Xz * w).sum(axis=1)
    return scores


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "loveIsland.csv")

    # Header is on line 3 (0-based index 2)
    df = pd.read_csv(csv_path, header=2)

    # Keep only weekly section rows (drop the "Other Data" part)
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

    # Drop non-weekly and missing rows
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

    # Aggregate per contestant (mean across weeks)
    agg = (
        df.groupby("Love Islanders", as_index=True)[
            [
                "Instagram Story Views",
                "Average Screen Time per Episode",
                "Tiktok Followers",
                "PR/Styling Costs",
                "Tabloid Mentions",
                "Viewer Poll Rating (out of 10)",
            ]
        ]
        .mean()
        .sort_index()
    )

    # Simple weights (tweakable). Positive = good, negative = cost.
    weights: Dict[str, float] = {
        "Viewer Poll Rating (out of 10)": 0.5,
        "Instagram Story Views": 0.2,
        "Tiktok Followers": 0.2,
        "Tabloid Mentions": 0.1,
        "PR/Styling Costs": -0.1,
        # "Average Screen Time per Episode": can be added if desired
    }

    scores = compute_scores(agg, weights)
    ranking = scores.sort_values(ascending=False)

    # Print a simple table
    print("Contestant Ranking (higher = better):")
    for name, score in ranking.items():
        print(f"- {name}: {score:.3f}")

    best_name = ranking.index[0]
    print("\nRecommendation: Bring back:", best_name)

    # Plot scores
    plt.figure(figsize=(8, 4))
    plt.bar(ranking.index, ranking.values, color="steelblue")
    plt.ylabel("Composite Score (z-scored, weighted)")
    plt.title("Love Island Contestant Scores")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


