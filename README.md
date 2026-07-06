# 🎬 Collaborative-Filtering Recommender

Top-N recommendation on a sparse user-item rating matrix. A from-scratch
**matrix factorization** (biased, regularized SGD) is benchmarked against a
**popularity** baseline and a **content-based** genre recommender, scored the
way recommenders are actually judged — **NDCG@10, MAP@10, and catalog
coverage** on each user's held-out items.

## What this project demonstrates
- **Matrix factorization from scratch** — latent user/item factors + biases
  trained with regularized SGD, in plain numpy (no `surprise`/`implicit`).
- **Ranking metrics done right** — NDCG and MAP at K on a per-user holdout,
  not RMSE alone (good RMSE ≠ good recommendations).
- **Coverage matters** — a popularity model gets easy hits but recommends the
  same head items to everyone; MF spreads across the catalog.
- **Cold-start contrast** — a content-based genre profile that works even for
  users MF struggles with.

## Demo

```text
$ python3 src/recommend.py
752 users with held-out liked items

model         NDCG@10   MAP@10  coverage
popularity     0.0415   0.0202     0.060
mf_sgd         0.0547   0.0288     0.868
content        0.0276   0.0138     0.408

MF beats popularity on NDCG@10 by 1.32x
