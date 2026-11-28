"""Top-K ranking metrics (binary relevance) and bootstrap confidence intervals.

Reported: Recall@K and NDCG@K per user, then averaged. Precision@K and hit
rate are left out of the tables: with the leave-one-out split each user has
a single relevant item, so P@10 is capped at 0.1 and hit rate equals Recall.
"""
import math

import numpy as np


def recall_at_k(recs: list, relevant: set, k: int) -> float:
    return sum(1 for i in recs[:k] if i in relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(recs: list, relevant: set, k: int) -> float:
    dcg = sum(1 / math.log2(rank + 2) for rank, i in enumerate(recs[:k]) if i in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def per_user(all_recs: dict, relevant: dict, k: int) -> dict[str, dict]:
    """{metric: {user: value}} for every user with relevant items. A user the model
    returned nothing for scores 0 (never dropped)."""
    out = {f"recall@{k}": {}, f"ndcg@{k}": {}}
    for u, rel in relevant.items():
        recs = all_recs.get(u, [])
        out[f"recall@{k}"][u] = recall_at_k(recs, rel, k)
        out[f"ndcg@{k}"][u] = ndcg_at_k(recs, rel, k)
    return out


def coverage(all_recs: dict, users, k: int, n_items: int) -> float:
    """Share of the catalog that appears in anyone's top K (low = only blockbusters)."""
    return len({i for u in users for i in all_recs.get(u, [])[:k]}) / n_items if n_items else 0.0


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of the mean, resampling users with replacement."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap(a: dict, b: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean of (a - b) over the SAME users and its CI. Two models' separate CIs can
    overlap even when one is consistently better; resampling the per-user
    differences answers "is A better than B on these users?" directly."""
    users = sorted(set(a) & set(b))
    diff = np.array([a[u] - b[u] for u in users])
    lo, hi = bootstrap_ci(diff, n_boot, seed)
    return {"mean_diff": float(diff.mean()) if len(diff) else float("nan"), "ci95": [lo, hi],
            "users": len(users), "significant": bool(lo > 0 or hi < 0)}
