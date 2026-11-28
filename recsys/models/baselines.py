"""Non-personalised baseline. Every model has to beat it."""
import numpy as np

from recsys.models.base import Recommender


class Popular(Recommender):
    """Items with the most interactions (reviews) in the training data, the same list for everyone."""
    name = "popular"

    def _fit(self, train, items):
        self.pop = np.asarray(self.seen.sum(axis=0)).ravel()

    def scores(self, user_rows):
        return np.tile(self.pop, (len(user_rows), 1))
