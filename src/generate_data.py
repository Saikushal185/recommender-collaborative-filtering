"""Synthetic user-item ratings with latent taste factors.

We draw a low-rank structure: each user and item has a hidden K-dim factor
vector, and the rating is their dot product plus user/item biases and noise.
Items also carry observable genre tags (correlated with their factors) so a
content-based recommender has signal too.

Ratings are sparse (each user rates a random subset), and we write a hidden
chronological-style holdout flag for honest top-N evaluation.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RATINGS = ROOT / "data" / "ratings.csv"
ITEMS = ROOT / "data" / "items.csv"
SEED = 11
N_USERS, N_ITEMS, K = 800, 250, 6
GENRES = ["action", "drama", "comedy", "scifi", "doc", "romance"]
RNG = np.random.default_rng(SEED)


def main():
    U = RNG.normal(0, 1, (N_USERS, K))
    V = RNG.normal(0, 1, (N_ITEMS, K))
    user_bias = RNG.normal(0, 0.4, N_USERS)
    item_bias = RNG.normal(0, 0.5, N_ITEMS)
    global_mean = 3.5

    # item genres: argmax of |factor| maps to a genre tag
    item_genre = [GENRES[i % len(GENRES)] for i in np.argmax(np.abs(V), axis=1)]

    rows = []
    for u in range(N_USERS):
        n = RNG.integers(15, 45)
        items = RNG.choice(N_ITEMS, size=n, replace=False)
        for it in items:
            r = (global_mean + user_bias[u] + item_bias[it]
                 + 0.6 * U[u] @ V[it] + RNG.normal(0, 0.5))
            rating = int(np.clip(round(r), 1, 5))
            rows.append((u, int(it), rating))
    df = pd.DataFrame(rows, columns=["user", "item", "rating"])
    df = df.drop_duplicates(["user", "item"]).reset_index(drop=True)

    # Holdout: 20% of each user's ratings -> test
    df["test"] = 0
    for u, g in df.groupby("user"):
        k = max(1, int(0.2 * len(g)))
        test_idx = RNG.choice(g.index.to_numpy(), size=k, replace=False)
        df.loc[test_idx, "test"] = 1

    RATINGS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RATINGS, index=False)
    pd.DataFrame({"item": range(N_ITEMS), "genre": item_genre}).to_csv(
        ITEMS, index=False)
    print(f"Wrote {len(df):,} ratings "
          f"({N_USERS} users x {N_ITEMS} items, "
          f"{len(df) / (N_USERS * N_ITEMS) * 100:.1f}% dense), "
          f"{df['test'].sum():,} held out")


if __name__ == "__main__":
    main()
