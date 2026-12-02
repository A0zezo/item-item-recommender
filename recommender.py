"""Item-item collaborative filtering with cosine similarity and leave-one-out evaluation."""
from __future__ import annotations
import numpy as np


def cosine_items(R: np.ndarray) -> np.ndarray:
    """R: users x items ratings (0 = missing). Returns item x item similarity, mean-centered by user."""
    Ru = np.where(R > 0, R, np.nan)
    with np.errstate(invalid="ignore"):
        means = np.nanmean(Ru, axis=1, keepdims=True)
    means = np.where(np.isnan(means), 3.0, means)  # users with no ratings center at the scale midpoint
    C = np.where(R > 0, R - means, 0.0)
    num = C.T @ C
    norm = np.linalg.norm(C, axis=0)
    den = np.outer(norm, norm)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def item_means(R: np.ndarray) -> np.ndarray:
    """Mean observed rating per item; unrated items fall back to the global mean."""
    g = float(R[R > 0].mean()) if (R > 0).any() else 3.0
    cnt = (R > 0).sum(0)
    return np.divide(R.sum(0), cnt, out=np.full(R.shape[1], g), where=cnt > 0)


def predict(R: np.ndarray, S: np.ndarray, u: int, i: int, k: int = 20, mu: np.ndarray | None = None) -> float:
    """Weighted item-item prediction: item mean plus similarity-weighted neighbor deviations."""
    if mu is None:
        mu = item_means(R)
    rated = np.where(R[u] > 0)[0]
    rated = rated[rated != i]  # never use the target item's own rating
    if len(rated) == 0:
        return float(mu[i])
    sims = S[i, rated]
    keep = np.argsort(-np.abs(sims))[:k]
    top, w = rated[keep], sims[keep]
    denom = np.abs(w).sum()
    if denom < 1e-9:
        return float(mu[i])
    return float(np.clip(mu[i] + (w @ (R[u, top] - mu[top])) / denom, 1, 5))


def loo_eval(R: np.ndarray, k: int = 20):
    S = cosine_items(R)
    users, items = np.where(R > 0)
    errs, base = [], []
    gmean = R[R > 0].mean()
    for u, i in zip(users, items):
        Rm = R.copy(); Rm[u, i] = 0
        p = predict(Rm, S, u, i, k, item_means(Rm))
        errs.append(abs(p - R[u, i]))
        base.append(abs(gmean - R[u, i]))
    return float(np.mean(errs)), float(np.mean(base))


def top_n(R: np.ndarray, S: np.ndarray, u: int, n: int = 3) -> list[int]:
    mu = item_means(R)
    unrated = np.where(R[u] == 0)[0]
    scored = sorted(((predict(R, S, u, i, mu=mu), i) for i in unrated), reverse=True)
    return [i for _, i in scored[:n]]
