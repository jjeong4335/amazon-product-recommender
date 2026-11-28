"""Non-personalised and lightly personalised baselines. Every model has to beat these."""
import numpy as np

from recsys.models.base import Recommender
from recsys.split import LIKE_THRESHOLD


class Popular(Recommender):
    """Most-liked movies in the training period, the same list for everyone."""
    name = "popular"

    def _fit(self, train, movies):
        liked = (self.ratings >= LIKE_THRESHOLD).astype(float)
        self.pop = np.asarray(liked.sum(axis=0)).ravel()

    def scores(self, user_rows):
        return np.tile(self.pop, (len(user_rows), 1))


class GenrePopular(Recommender):
    """Popularity weighted by how much of the user's liked history is in each genre
    (the idea behind recco's `genre` strategy)."""
    name = "genre_popular"

    def _fit(self, train, movies):
        if movies is None:
            raise ValueError("GenrePopular needs the movies table")
        genres = sorted({g for gs in movies["genres"] for g in gs})
        gidx = {g: j for j, g in enumerate(genres)}
        by_id = dict(zip(movies["movieId"], movies["genres"]))
        self.item_genres = np.zeros((len(self.item_ids), len(genres)))
        for i, m in enumerate(self.item_ids):
            for g in by_id.get(m, []):
                self.item_genres[i, gidx[g]] = 1.0
        liked = (self.ratings >= LIKE_THRESHOLD).astype(float)
        self.pop = np.log1p(np.asarray(liked.sum(axis=0)).ravel())
        prof = liked @ self.item_genres                       # users x genres
        totals = prof.sum(axis=1, keepdims=True)
        self.profile = np.divide(prof, totals, out=np.zeros_like(prof), where=totals > 0)

    def scores(self, user_rows):
        affinity = self.profile[user_rows] @ self.item_genres.T  # users x items
        return affinity * self.pop + 1e-6 * self.pop            # tiny pop term breaks ties for empty profiles
