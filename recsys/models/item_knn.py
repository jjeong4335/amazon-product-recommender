"""Item-based collaborative filtering ("because you watched X").

Similarity = cosine between item columns of the implicit user-item matrix,
with shrinkage so two items that share one user aren't called near-identical,
and only each item's top-n neighbours kept.
"""
import numpy as np
from scipy import sparse

from recsys.models.base import Recommender


class ItemKNN(Recommender):
    name = "item_knn"

    def __init__(self, neighbors: int = 100, shrink: float = 10.0):
        self.neighbors = neighbors
        self.shrink = shrink

    def _fit(self, train, items):
        x = self.seen.tocsc()                                   # binary: interacted or not
        co = (x.T @ x).tocsr().astype(float)                    # co-occurrence counts
        norms = np.sqrt(np.asarray(x.sum(axis=0)).ravel())
        co.setdiag(0)
        co.eliminate_zeros()
        r, c = co.nonzero()
        vals = np.asarray(co[r, c]).ravel()
        sim = vals / (norms[r] * norms[c] + self.shrink)
        s = sparse.csr_matrix((sim, (r, c)), shape=co.shape)
        self.sim = self._top_n(s, self.neighbors)

    @staticmethod
    def _top_n(m: sparse.csr_matrix, n: int) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for i in range(m.shape[0]):
            start, end = m.indptr[i], m.indptr[i + 1]
            if end == start:
                continue
            idx, data = m.indices[start:end], m.data[start:end]
            keep = np.argsort(-data)[:n]
            rows.extend([i] * len(keep))
            cols.extend(idx[keep])
            vals.extend(data[keep])
        return sparse.csr_matrix((vals, (rows, cols)), shape=m.shape)

    def scores(self, user_rows):
        return (self.seen[user_rows] @ self.sim).toarray()
