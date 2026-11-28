"""Implicit-feedback matrix factorization (ALS), Hu, Koren & Volinsky (2008).

Every rating is treated as "watched" (preference p = 1) with confidence
c = 1 + alpha * rating, so a 5-star rating counts more than a 2-star one but
both say the user chose the movie. Alternating least squares: fix the item
factors and solve each user's ridge regression exactly, then the other way
round. Written with numpy so every step can be explained in an interview.
"""
import numpy as np

from recsys.models.base import Recommender


class ALS(Recommender):
    name = "als"

    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 10.0,
                 iterations: int = 15, seed: int = 0, verbose: bool = False):
        self.factors, self.reg, self.alpha = factors, reg, alpha
        self.iterations, self.seed, self.verbose = iterations, seed, verbose

    def _fit(self, train, items):
        rng = np.random.default_rng(self.seed)
        n_u, n_i = self.ratings.shape
        self.U = rng.normal(0, 0.01, (n_u, self.factors))
        self.V = rng.normal(0, 0.01, (n_i, self.factors))
        conf_ui = self.ratings.copy()
        conf_ui.data = 1.0 + self.alpha * conf_ui.data           # users x items
        conf_iu = conf_ui.T.tocsr()
        self.loss_history, self.loss_parts = [], []
        for it in range(self.iterations):
            self.U = self._solve(conf_ui, self.V)
            self.V = self._solve(conf_iu, self.U)
            parts = self.loss_components(conf_ui)
            self.loss_parts.append(parts)
            self.loss_history.append(parts["total"])
            if self.verbose:
                print(f"    als iter {it + 1}/{self.iterations} objective {parts['total']:.4g}", flush=True)

    def _solve(self, conf, Y):
        """For each row x: (YtY + Y_x^T (C_x - I) Y_x + reg I) x = Y_x^T C_x 1."""
        f = Y.shape[1]
        YtY = Y.T @ Y
        reg = self.reg * np.eye(f)
        X = np.zeros((conf.shape[0], f))
        for row in range(conf.shape[0]):
            start, end = conf.indptr[row], conf.indptr[row + 1]
            if start == end:
                continue
            idx, c = conf.indices[start:end], conf.data[start:end]
            Yx = Y[idx]
            A = YtY + (Yx.T * (c - 1.0)) @ Yx + reg
            b = Yx.T @ c
            X[row] = np.linalg.solve(A, b)
        return X

    def loss_components(self, conf_ui) -> dict:
        """The ALS objective, split into its parts:
            reconstruction = sum_obs c (1 - u.v)^2 + sum_unobs (u.v)^2
            regularization = reg * (|U|^2 + |V|^2)
            total          = reconstruction + regularization
        Exact ALS never increases `total`. `total` is only comparable between
        runs with the same reg (reg changes the objective itself), so settings
        are chosen on validation metrics, not on this number.
        Never builds the dense users x items matrix (94k x 25k = 19 GB on Amazon):
        sum of all squared predictions = sum((UtU) * (VtV))."""
        coo = conf_ui.tocoo()
        r, c, w = coo.row, coo.col, coo.data
        pred_obs = np.einsum("ij,ij->i", self.U[r], self.V[c])
        observed = np.sum(w * (1 - pred_obs) ** 2)
        all_sq = np.sum((self.U.T @ self.U) * (self.V.T @ self.V))
        unobserved = all_sq - np.sum(pred_obs ** 2)
        recon = float(observed + unobserved)
        penalty = float(self.reg * (np.sum(self.U ** 2) + np.sum(self.V ** 2)))
        return {"reconstruction": recon, "regularization": penalty, "total": recon + penalty}

    def _loss(self, conf_ui) -> float:
        return self.loss_components(conf_ui)["total"]

    def scores(self, user_rows):
        return self.U[user_rows] @ self.V.T
