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
