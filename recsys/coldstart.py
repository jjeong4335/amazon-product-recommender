"""Recommendations for users with no history, from a few items they picked (a wishlist).

score(item) = sum over picked items of similarity(picked, item), using the
ItemKNN neighbour lists, keeping only each item's top `per_item` neighbours
(the serving database stores 20, so offline evaluation uses the same cut).
Items the user picked are excluded; if fewer than k items have a score, the
list is filled from a fallback order (RecentPopular), so a new user always
gets k items. The API computes the same thing with one SQL aggregation over
the item_neighbors table (serving/repository.py).
"""
import numpy as np
from scipy import sparse


def top_neighbors(sim: sparse.csr_matrix, per_item: int) -> sparse.csr_matrix:
    """Keep each row's `per_item` largest similarities (what the serving DB stores)."""
    rows, cols, vals = [], [], []
    for i in range(sim.shape[0]):
        s, e = sim.indptr[i], sim.indptr[i + 1]
        if s == e:
            continue
        idx, val = sim.indices[s:e], sim.data[s:e]
        keep = np.argsort(-val, kind="stable")[:per_item]
        rows.extend([i] * len(keep))
        cols.extend(idx[keep])
        vals.extend(val[keep])
    return sparse.csr_matrix((vals, (rows, cols)), shape=sim.shape)


def from_items(sim: sparse.csr_matrix, picked: list[int], fallback: np.ndarray, k: int = 10) -> list[int]:
    """Top-k item indices for a user who picked `picked` (item indices).

    `fallback` is an item-index order (best first) used to fill the list."""
    picked_set = set(picked)
    scores = np.asarray(sim[picked].sum(axis=0)).ravel() if picked else np.zeros(sim.shape[1])
    scores[list(picked_set)] = 0.0
    ranked = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:k]
    for i in fallback:
        if len(ranked) >= k:
            break
        i = int(i)
        if i not in picked_set and i not in ranked:
            ranked.append(i)
    return ranked
