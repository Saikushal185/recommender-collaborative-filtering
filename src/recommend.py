"""Recommenders + honest top-N ranking evaluation.

Three approaches, scored on each user's held-out items with NDCG@k, MAP@k and
catalog coverage:

  * popularity  — recommend globally highest-rated items (the baseline)
  * mf_sgd      — matrix factorization trained with SGD (the workhorse)
  * content     — genre-profile cosine similarity (cold-start friendly)

Matrix factorization is implemented from scratch (numpy) so the mechanics —
biases, latent factors, regularized SGD — are visible.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
SEED = 11
K, EPOCHS, LR, REG = 12, 40, 0.01, 0.05
TOPN = 10
RNG = np.random.default_rng(SEED)


class MF:
    """Biased matrix factorization trained by regularized SGD."""

    def __init__(self, n_users, n_items, k=K):
        s = 0.1
        self.P = RNG.normal(0, s, (n_users, k))
        self.Q = RNG.normal(0, s, (n_items, k))
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        self.mu = 0.0
