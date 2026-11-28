"""Shared plumbing: id <-> index maps, the user-item matrix, top-K with seen items removed."""
import numpy as np
import pandas as pd
from scipy import sparse


class Recommender:
    name = "base"

    def fit(self, train: pd.DataFrame, items: pd.DataFrame | None = None) -> "Recommender":
        # a user can review the same item twice; keep the latest so the matrix stays one cell per pair
        train = train.sort_values("timestamp").drop_duplicates(["userId", "itemId"], keep="last") \
            if "timestamp" in train else train.drop_duplicates(["userId", "itemId"], keep="last")
        self.user_ids = np.sort(train["userId"].unique())
        self.item_ids = np.sort(train["itemId"].unique())
        self.uidx = {u: i for i, u in enumerate(self.user_ids)}
        self.iidx = {m: i for i, m in enumerate(self.item_ids)}
        rows = train["userId"].map(self.uidx).to_numpy()
        cols = train["itemId"].map(self.iidx).to_numpy()
        self.ratings = sparse.csr_matrix((train["rating"].to_numpy(float), (rows, cols)),
                                         shape=(len(self.user_ids), len(self.item_ids)))
        self.seen = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=self.ratings.shape)
        self._fit(train, items)
        return self

    def _fit(self, train, items):
        raise NotImplementedError

    def scores(self, user_rows: np.ndarray) -> np.ndarray:
        """Dense (len(user_rows), n_items) score matrix; higher = better."""
        raise NotImplementedError

    def recommend(self, users, k: int = 10, batch: int = 256) -> dict:
        """Top-k itemIds per known user, never an item the user already interacted with."""
        known = [u for u in users if u in self.uidx]
        out = {}
        for start in range(0, len(known), batch):
            chunk = known[start:start + batch]
            rows = np.array([self.uidx[u] for u in chunk])
            s = np.asarray(self.scores(rows), dtype=float)
            s[self.seen[rows].nonzero()] = -np.inf
            top = np.argpartition(-s, kth=min(k, s.shape[1] - 1), axis=1)[:, :k]
            for r, u in enumerate(chunk):
                order = top[r][np.argsort(-s[r, top[r]], kind="stable")]
                out[u] = [self.item_ids[i] for i in order if np.isfinite(s[r, i])]
        return out
