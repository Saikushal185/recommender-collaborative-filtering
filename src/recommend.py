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
        self.history = []

    def fit(self, train):
        u = train["user"].to_numpy()
        i = train["item"].to_numpy()
        r = train["rating"].to_numpy(dtype=float)
        self.mu = r.mean()
        for epoch in range(EPOCHS):
            order = RNG.permutation(len(train))
            for idx in order:
                uu, ii, rr = u[idx], i[idx], r[idx]
                pred = self.mu + self.bu[uu] + self.bi[ii] + self.P[uu] @ self.Q[ii]
                e = rr - pred
                self.bu[uu] += LR * (e - REG * self.bu[uu])
                self.bi[ii] += LR * (e - REG * self.bi[ii])
                puu = self.P[uu].copy()
                self.P[uu] += LR * (e * self.Q[ii] - REG * self.P[uu])
                self.Q[ii] += LR * (e * puu - REG * self.Q[ii])
            rmse = self._rmse(u, i, r)
            self.history.append(rmse)
        return self

    def _rmse(self, u, i, r):
        pred = self.mu + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(1)
        return float(np.sqrt(((r - pred) ** 2).mean()))

    def scores(self, user):
        return self.mu + self.bu[user] + self.bi + self.Q @ self.P[user]


def dcg(rels):
    return sum(rel / np.log2(idx + 2) for idx, rel in enumerate(rels))


def ndcg_at_k(recommended, relevant, k=TOPN):
    rels = [1.0 if it in relevant else 0.0 for it in recommended[:k]]
    ideal = dcg([1.0] * min(len(relevant), k))
    return dcg(rels) / ideal if ideal > 0 else 0.0


def ap_at_k(recommended, relevant, k=TOPN):
    hits, score = 0, 0.0
    for idx, it in enumerate(recommended[:k]):
        if it in relevant:
            hits += 1
            score += hits / (idx + 1)
    return score / min(len(relevant), k) if relevant else 0.0


def evaluate(rank_fn, test_by_user, train_by_user, n_items):
    ndcgs, aps, recommended_all = [], [], set()
    for user, relevant in test_by_user.items():
        seen = train_by_user.get(user, set())
        ranked = [it for it in rank_fn(user) if it not in seen][:TOPN]
        recommended_all.update(ranked)
        ndcgs.append(ndcg_at_k(ranked, relevant))
        aps.append(ap_at_k(ranked, relevant))
    return {"ndcg@10": round(float(np.mean(ndcgs)), 4),
            "map@10": round(float(np.mean(aps)), 4),
            "coverage": round(len(recommended_all) / n_items, 4)}


def main():
    df = pd.read_csv(DATA / "ratings.csv")
    items = pd.read_csv(DATA / "items.csv")
    n_users = int(df["user"].max() + 1)
    n_items = int(items["item"].max() + 1)
    train = df[df["test"] == 0]
    test = df[(df["test"] == 1) & (df["rating"] >= 4)]  # relevant = liked

    train_by_user = {u: set(g["item"]) for u, g in train.groupby("user")}
    test_by_user = {u: set(g["item"]) for u, g in test.groupby("user")}

    # popularity baseline
    pop = (train.groupby("item")["rating"].agg(["mean", "count"])
           .query("count >= 5").sort_values("mean", ascending=False))
    pop_rank = pop.index.to_numpy()

    def rank_pop(user):
        return list(pop_rank)

    # matrix factorization
    mf = MF(n_users, n_items).fit(train)

    def rank_mf(user):
        return list(np.argsort(-mf.scores(user)))

    # content-based: user genre profile from liked training items
    genre = items.set_index("item")["genre"]
    onehot = pd.get_dummies(genre).astype(float)
    item_vecs = onehot.to_numpy()

    def rank_content(user):
        liked = [it for it in train_by_user.get(user, [])
                 if it in onehot.index]
        if not liked:
            return list(pop_rank)
        profile = item_vecs[liked].mean(axis=0)
        sims = item_vecs @ profile / (
            np.linalg.norm(item_vecs, axis=1) * np.linalg.norm(profile) + 1e-9)
        return list(np.argsort(-sims))

    results = {
        "popularity": evaluate(rank_pop, test_by_user, train_by_user, n_items),
        "mf_sgd": evaluate(rank_mf, test_by_user, train_by_user, n_items),
        "content": evaluate(rank_content, test_by_user, train_by_user, n_items),
    }
    results["mf_sgd"]["train_rmse"] = round(mf.history[-1], 4)

    print(f"{len(test_by_user):,} users with held-out liked items\n")
    print(f"{'model':<12} {'NDCG@10':>8} {'MAP@10':>8} {'coverage':>9}")
    for name, m in results.items():
        print(f"{name:<12} {m['ndcg@10']:>8.4f} {m['map@10']:>8.4f} "
              f"{m['coverage']:>9.3f}")
    lift = results["mf_sgd"]["ndcg@10"] / results["popularity"]["ndcg@10"]
    print(f"\nMF beats popularity on NDCG@10 by {lift:.2f}x")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(mf.history) + 1), mf.history, marker="o", ms=3)
    plt.xlabel("epoch"); plt.ylabel("train RMSE")
    plt.title("Matrix factorization — SGD learning curve")
    plt.tight_layout()
    plt.savefig(REPORTS / "learning_curve.png", dpi=110)
    print(f"Wrote {REPORTS/'metrics.json'} and {REPORTS/'learning_curve.png'}")


if __name__ == "__main__":
    main()
