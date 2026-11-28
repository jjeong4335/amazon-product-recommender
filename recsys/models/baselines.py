"""Non-personalised baseline. Every model has to beat it."""
import numpy as np
import pandas as pd

from recsys.models.base import Recommender


class Popular(Recommender):
    """Items with the most interactions (reviews) in the training data, the same list for everyone."""
    name = "popular"

    def _fit(self, train, items):
        self.pop = np.asarray(self.seen.sum(axis=0)).ravel()

    def scores(self, user_rows):
        return np.tile(self.pop, (len(user_rows), 1))


class RecentPopular(Recommender):
    """Most interactions in the last `days` days of the TRAINING data. The window ends at
    the last training timestamp, never at "now", so no future data can leak in."""
    name = "recent_popular"

    def __init__(self, days: int = 180):
        self.days = days

    def _fit(self, train, items):
        cutoff = train["timestamp"].max() - pd.Timedelta(days=self.days)
        recent = train[train["timestamp"] > cutoff]
        counts = recent.groupby("itemId").size()
        self.pop = np.zeros(len(self.item_ids))
        idx = [self.iidx[i] for i in counts.index]
        self.pop[idx] = counts.to_numpy()
        # tie-break by all-time popularity so the list is full even if the window is sparse
        self.pop = self.pop + 1e-6 * np.asarray(self.seen.sum(axis=0)).ravel()
        self.window_end = train["timestamp"].max()

    def scores(self, user_rows):
        return np.tile(self.pop, (len(user_rows), 1))
