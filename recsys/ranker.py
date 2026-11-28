"""Stage 2 of the recommender: re-rank ALS + ItemKNN candidates with LightGBM LambdaRank.

    candidates  the UNION of the top 100 from ALS, ItemKNN and RecentPopular (up to
                300 items per user, duplicates removed). On the real timestamp split
                this covers 23.2% of the valid answers, against 8.3% for an RRF merge of
                ALS + ItemKNN cut to 100: the time split rewards recency, and cutting a
                fused list to 100 threw most recent items away. The RRF score
                (sum 1 / (60 + rank) over the three lists) is kept as a feature.
    features    computed from the history the candidate models were trained on
                (never from the evaluation part, never from 2023 metadata ratings)
    training    candidate models fit on train. Valid users are split at random
                (seed 0) into A and B: A gives the training labels, B is used
                for early stopping and choosing settings. Using one set for both
                would make the validation score optimistic and model selection
                unreliable.
    test        candidate models are refit on train + valid, then candidates and
                features are rebuilt and the ranker scores test once.

Users whose correct item is not among the candidates are dropped from ranker
TRAINING only (no positive label to learn from; counted). They stay in every
evaluation, where they score 0, and the answer is never forced into the
candidates.
"""
import warnings

import numpy as np
import pandas as pd

RRF_K = 60
PER_SOURCE = 100            # top-N taken from each candidate source
N_CANDIDATES = 3 * PER_SOURCE
FEATURES = ["als_score", "als_rank", "knn_score", "knn_rank", "recent_score", "recent_rank", "rrf",
            "item_pop", "item_mean_rating", "item_days_since_last",
            "user_count", "user_mean_rating", "category_match"]
SEQ_FEATURES = ["seq_score", "seq_rank"]      # added when a sequential model (SASRec) is a fourth source


def feature_cols(cands: pd.DataFrame) -> list[str]:
    return FEATURES + [f for f in SEQ_FEATURES if f in cands.columns]


def rrf_merge(lists: list[list], n: int = N_CANDIDATES, k: int = RRF_K) -> list[tuple]:
    """[(item, rrf_score)] best first, each item once, at most n."""
    score = {}
    for ranked in lists:
        for rank, item in enumerate(ranked, start=1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: (-x[1], str(x[0])))[:n]


def item_categories(meta: pd.DataFrame | None) -> dict:
    """itemId -> second-level category (e.g. platform), or main_category as a fallback."""
    if meta is None:
        return {}
    out = {}
    for item, cats, main in zip(meta["itemId"], meta["categories"],
                                meta.get("main_category", pd.Series([None] * len(meta)))):
        out[item] = cats[1] if len(cats) > 1 else (cats[0] if cats else main)
    return out


class CandidateFeatures:
    """Builds the candidate table (one row per user x candidate) from two fitted models."""

    def __init__(self, als, knn, history: pd.DataFrame, meta: pd.DataFrame | None = None, recent=None, seq=None):
        self.als, self.knn, self.recent, self.seq = als, knn, recent, seq
        self.features = FEATURES + (SEQ_FEATURES if seq is not None else [])
        h = history.sort_values("timestamp")
        end = h["timestamp"].max()
        g = h.groupby("itemId")
        self.item_pop = g.size()
        self.item_mean = g["rating"].mean()
        self.item_days = (end - g["timestamp"].max()).dt.days
        gu = h.groupby("userId")
        self.user_count = gu.size()
        self.user_mean = gu["rating"].mean()
        self.cat = item_categories(meta)
        if recent is not None:   # interactions in the recent window, same definition as RecentPopular
            self.recent_pop = h[h["timestamp"] > end - pd.Timedelta(days=recent.days)].groupby("itemId").size()
        else:
            self.recent_pop = pd.Series(dtype=float)
        self.user_cats = (h.assign(cat=h["itemId"].map(self.cat)).dropna(subset=["cat"])
                          .groupby("userId")["cat"].agg(lambda s: s.value_counts(normalize=True).to_dict()))

    def build(self, users: list, batch: int = 512) -> pd.DataFrame:
        """Candidate table, built with numpy arrays in batches of users.

        Same rows and values as build_reference() (tests check that), but memory is
        ~60 bytes per row instead of a Python dict per row: on last_out that is
        94,600 users x ~263 candidates = 25M rows, which the row-by-row version
        could not fit in 8 GB.
        """
        als, knn = self.als, self.knn
        if not np.array_equal(als.item_ids, knn.item_ids) or \
                (self.seq is not None and not np.array_equal(als.item_ids, self.seq.item_ids)):
            raise ValueError("candidate models must be trained on the same data")
        item_ids = als.item_ids                      # sorted, so index order == string order
        n_items = len(item_ids)
        iidx = als.iidx

        def per_item(series, default):
            out = np.full(n_items, default, dtype=np.float64)
            idx = [iidx[i] for i in series.index if i in iidx]
            out[idx] = series[[i for i in series.index if i in iidx]].to_numpy(dtype=np.float64)
            return out

        pop = per_item(self.item_pop, 0.0)
        mean = per_item(self.item_mean, np.nan)
        days = per_item(self.item_days, np.nan)
        recent = per_item(self.recent_pop, 0.0)
        cats = sorted({c for c in self.cat.values() if c is not None})
        code = {c: j for j, c in enumerate(cats)}
        item_cat = np.full(n_items, -1, dtype=np.int64)
        for i, c in self.cat.items():
            if i in iidx and c in code:
                item_cat[iidx[i]] = code[c]

        users = [u for u in users if u in als.uidx]
        cols = {name: [] for name in ["user", "item"] + self.features}
        for start in range(0, len(users), batch):
            chunk = users[start:start + batch]
            a_top = als.recommend(chunk, k=PER_SOURCE)
            b_top = knn.recommend(chunk, k=PER_SOURCE)
            c_top = self.recent.recommend(chunk, k=PER_SOURCE) if self.recent is not None else {}
            d_top = self.seq.recommend(chunk, k=PER_SOURCE) if self.seq is not None else None
            rows = np.array([als.uidx[u] for u in chunk])
            A = als.scores(rows)
            B = np.asarray(knn.scores(rows))
            D = np.asarray(self.seq.scores(np.array([self.seq.uidx[u] for u in chunk]))) if d_top is not None else None
            for r, u in enumerate(chunk):
                lists = [np.array([iidx[i] for i in top.get(u, [])], dtype=np.int64)
                         for top in (a_top, b_top, c_top) + ((d_top,) if d_top is not None else ())]
                allc = np.concatenate(lists)
                if len(allc) == 0:
                    continue
                w = np.concatenate([1.0 / (RRF_K + np.arange(1, len(x) + 1)) for x in lists])
                uniq, inv = np.unique(allc, return_inverse=True)
                rrf = np.bincount(inv, weights=w)
                order = np.lexsort((uniq, -rrf))       # best RRF first, ties by item id
                uniq, rrf = uniq[order], rrf[order]
                pos = {int(i): j for j, i in enumerate(uniq)}
                ranks = []
                for x in lists:
                    rk = np.full(len(uniq), N_CANDIDATES + 1, dtype=np.int64)
                    for rank, i in enumerate(x, 1):
                        rk[pos[int(i)]] = rank
                    ranks.append(rk)
                share = np.zeros(len(cats) + 1)
                for c, v in self.user_cats.get(u, {}).items():
                    if c in code:
                        share[code[c]] = v
                cm = share[np.where(item_cat[uniq] >= 0, item_cat[uniq], len(cats))]
                n = len(uniq)
                cols["user"].append(np.full(n, start + r, dtype=np.int64))
                cols["item"].append(uniq)
                cols["als_score"].append(A[r, uniq])
                cols["als_rank"].append(ranks[0])
                cols["knn_score"].append(B[r, uniq])
                cols["knn_rank"].append(ranks[1])
                cols["recent_score"].append(recent[uniq])
                cols["recent_rank"].append(ranks[2])
                cols["rrf"].append(rrf)
                cols["item_pop"].append(pop[uniq])
                cols["item_mean_rating"].append(mean[uniq])
                cols["item_days_since_last"].append(days[uniq])
                cols["user_count"].append(np.full(n, float(self.user_count.get(u, 0))))
                cols["user_mean_rating"].append(np.full(n, float(self.user_mean.get(u, np.nan))))
                cols["category_match"].append(cm)
                if D is not None:
                    cols["seq_score"].append(D[r, uniq])
                    cols["seq_rank"].append(ranks[3])
        if not cols["user"]:
            return pd.DataFrame(columns=["userId", "itemId"] + self.features)
        user_idx = np.concatenate(cols.pop("user"))
        out = pd.DataFrame({"userId": np.array(users, dtype=object)[user_idx],
                            "itemId": item_ids[np.concatenate(cols.pop("item"))]})
        for name in self.features:
            v = np.concatenate(cols[name])
            out[name] = v.astype(np.float32) if name.endswith(("score", "rating", "match", "pop", "last", "count")) \
                or name == "rrf" else v
        return out

    def build_reference(self, users: list) -> pd.DataFrame:
        """Row-by-row version, kept only to check build() against (tests). Uses ~1 KB per row."""
        als_top = self.als.recommend(users, k=PER_SOURCE)
        knn_top = self.knn.recommend(users, k=PER_SOURCE)
        rec_top = self.recent.recommend(users, k=PER_SOURCE) if self.recent is not None else {}
        seq_top = self.seq.recommend(users, k=PER_SOURCE) if self.seq is not None else {}
        rows = []
        for u in users:
            a, b, c = als_top.get(u, []), knn_top.get(u, []), rec_top.get(u, [])
            d = seq_top.get(u, [])
            lists = [a, b, c] + ([d] if self.seq is not None else [])
            merged = rrf_merge(lists, n=len(lists) * PER_SOURCE)     # union: nothing is cut
            if not merged:
                continue
            items = [i for i, _ in merged]
            a_rank = {i: r for r, i in enumerate(a, 1)}
            b_rank = {i: r for r, i in enumerate(b, 1)}
            c_rank = {i: r for r, i in enumerate(c, 1)}
            urow = np.array([self.als.uidx[u]])
            cols_a = [self.als.iidx[i] for i in items]
            cols_b = [self.knn.iidx[i] for i in items]
            a_sc = self.als.scores(urow)[0, cols_a]
            b_sc = np.asarray(self.knn.scores(urow))[0, cols_b]
            d_rank = {i: r for r, i in enumerate(d, 1)}
            d_sc = np.asarray(self.seq.scores(np.array([self.seq.uidx[u]])))[0, [self.seq.iidx[i] for i in items]] \
                if self.seq is not None else None
            ucats = self.user_cats.get(u, {})
            for j, (item, rrf) in enumerate(merged):
                rows.append({
                    "userId": u, "itemId": item,
                    "als_score": float(a_sc[j]), "als_rank": a_rank.get(item, N_CANDIDATES + 1),
                    "knn_score": float(b_sc[j]), "knn_rank": b_rank.get(item, N_CANDIDATES + 1),
                    "recent_score": float(self.recent_pop.get(item, 0.0)),
                    "recent_rank": c_rank.get(item, N_CANDIDATES + 1),
                    "rrf": rrf,
                    "item_pop": float(self.item_pop.get(item, 0)),
                    "item_mean_rating": float(self.item_mean.get(item, np.nan)),
                    "item_days_since_last": float(self.item_days.get(item, np.nan)),
                    "user_count": float(self.user_count.get(u, 0)),
                    "user_mean_rating": float(self.user_mean.get(u, np.nan)),
                    "category_match": float(ucats.get(self.cat.get(item), 0.0)),
                    **({"seq_score": float(d_sc[j]), "seq_rank": d_rank.get(item, N_CANDIDATES + 1)}
                       if self.seq is not None else {}),
                })
        return pd.DataFrame(rows)


def label(cands: pd.DataFrame, relevant: dict) -> pd.DataFrame:
    rel_pairs = {(u, i) for u, items in relevant.items() for i in items}
    cands = cands.copy()
    cands["label"] = [int((u, i) in rel_pairs) for u, i in zip(cands["userId"], cands["itemId"])]
    return cands


def candidate_recall(cands: pd.DataFrame, relevant: dict) -> float:
    """Recall of the candidate step (all candidates): the ceiling for anything the ranker can do."""
    got = cands.groupby("userId")["itemId"].agg(set).to_dict()
    vals = [len(items & got.get(u, set())) / len(items) for u, items in relevant.items()]
    return float(np.mean(vals)) if vals else float("nan")


def split_users(users, seed: int = 0) -> tuple[list, list]:
    users = sorted(users)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(users))
    half = len(users) // 2
    return [users[i] for i in perm[:half]], [users[i] for i in perm[half:]]


def training_groups(labelled: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep only users with at least one positive candidate; return how many were dropped."""
    has_pos = labelled.groupby("userId")["label"].transform("max") > 0
    dropped = labelled.loc[~has_pos, "userId"].nunique()
    kept = labelled[has_pos].sort_values(["userId", "rrf"], ascending=[True, False])
    return kept, int(dropped)


def rank_with(model, cands: pd.DataFrame, k: int = 10) -> dict:
    """Top-k per user by the ranker's score."""
    if cands.empty:
        return {}
    c = cands.assign(pred=model.predict(cands[feature_cols(cands)]))
    c = c.sort_values(["userId", "pred"], ascending=[True, False])
    return {u: g["itemId"].head(k).tolist() for u, g in c.groupby("userId", sort=False)}


def fit_ranker(train_set: pd.DataFrame, stop_set: pd.DataFrame, params: dict, seed: int = 0):
    import lightgbm as lgb

    model = lgb.LGBMRanker(objective="lambdarank", n_estimators=1000, learning_rate=0.05,
                           random_state=seed, verbose=-1, **params)
    group = train_set.groupby("userId", sort=False).size().to_numpy()
    eval_group = [stop_set.groupby("userId", sort=False).size().to_numpy()]
    # eval_set is deprecated in LightGBM 4.7 (eval_X / eval_y) but still works and is the
    # form every 4.x version accepts; the deprecation warning is silenced on purpose.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
        cols = feature_cols(train_set)
        model.fit(train_set[cols], train_set["label"], group=group,
                  eval_set=[(stop_set[cols], stop_set["label"])], eval_group=eval_group,
                  eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)])
    return model
