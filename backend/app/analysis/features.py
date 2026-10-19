from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

from .data import AnalysisError, Dataset

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


@dataclass
class History:
    users: dict = field(default_factory=dict)
    movies: dict = field(default_factory=dict)
    total: float = 0.0
    count: int = 0

    def values(self, uid: int, mid: int) -> tuple[list[float], dict]:
        us, un = self.users.get(int(uid), (0.0, 0))
        ms, mn = self.movies.get(int(mid), (0.0, 0))
        fallback = self.total / self.count if self.count else 3.0
        return [us / un if un else fallback, ms / mn if mn else fallback, float(mn)], {"user_history_count": un, "movie_history_count": mn, "fallback_mean": fallback}

    def update(self, uid: int, mid: int, rating: int):
        for mapping, key in ((self.users, int(uid)), (self.movies, int(mid))):
            total, count = mapping.get(key, (0.0, 0))
            mapping[key] = (total + float(rating), count + 1)
        self.total += float(rating)
        self.count += 1


def temporal_numeric(ratings: np.ndarray, t1: int) -> tuple[np.ndarray, History]:
    """Query an entire timestamp before committing any event at that timestamp.

    After T1 the snapshot stays frozen, including across validation/test events.
    """
    if len(ratings) and np.any(np.diff(ratings[:, 3]) < 0):
        raise AnalysisError("事件必须按时间升序排列")
    numeric = np.empty((len(ratings), 3), dtype=np.float32)
    history = History()
    start = 0
    while start < len(ratings):
        end = start + 1
        timestamp = ratings[start, 3]
        while end < len(ratings) and ratings[end, 3] == timestamp:
            end += 1
        for index in range(start, end):
            uid, mid = ratings[index, :2]
            numeric[index] = history.values(uid, mid)[0]
        if timestamp <= t1:
            for uid, mid, rating, _ in ratings[start:end]:
                history.update(uid, mid, rating)
        start = end
    return numeric, history


class EventEncoder:
    """Training-only category vocabularies; numeric scaling only for LR."""

    def fit(self, data: Dataset, train: np.ndarray, numeric: np.ndarray):
        self.user_ids = sorted(data.users)
        self.movie_ids = sorted(data.movies)
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.movie_index = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.categories = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        self.genres = MultiLabelBinarizer(sparse_output=True)
        self.categories.fit([[data.users[int(uid)]["Gender"], data.users[int(uid)]["Occupation"]] for uid in np.unique(train[:, 0])])
        self.genres.fit([data.movies[int(mid)]["Genres"].split("|") for mid in np.unique(train[:, 1])])
        self.user_matrix = self.categories.transform([[data.users[uid]["Gender"], data.users[uid]["Occupation"]] for uid in self.user_ids])
        # Ignore genres unseen in training without fitting on later movies.
        known = set(self.genres.classes_)
        self.movie_matrix = self.genres.transform([[g for g in data.movies[mid]["Genres"].split("|") if g in known] for mid in self.movie_ids]).astype(np.float32)
        self.scaler = StandardScaler().fit(numeric)
        self.feature_names = list(self.categories.get_feature_names_out(["Gender", "Occupation"])) + [f"Genre={g}" for g in self.genres.classes_] + ["user_prior_mean", "movie_prior_mean", "movie_prior_count"]
        return self

    def transform(self, events: np.ndarray, numeric: np.ndarray, scale: bool) -> sparse.csr_matrix:
        ui = np.fromiter((self.user_index[int(uid)] for uid in events[:, 0]), dtype=np.int64, count=len(events))
        mi = np.fromiter((self.movie_index[int(mid)] for mid in events[:, 1]), dtype=np.int64, count=len(events))
        values = self.scaler.transform(numeric) if scale else numeric
        return sparse.hstack([self.user_matrix[ui], self.movie_matrix[mi], sparse.csr_matrix(values)], format="csr", dtype=np.float32)


def make_profiles(data: Dataset, min_history: int) -> tuple[list[dict], np.ndarray, np.ndarray, list[dict]]:
    """18 smoothed genre means + log history length, using only timestamp<=T1."""
    sums, counts, histories = {}, {}, defaultdict(int)
    user_movies: dict[int, list[int]] = defaultdict(list)
    gi = {name: i for i, name in enumerate(GENRES)}
    for uid, mid, rating, timestamp in data.ratings:
        if timestamp > data.t1:
            break
        uid, mid = int(uid), int(mid)
        if uid not in sums:
            sums[uid], counts[uid] = np.zeros(18), np.zeros(18, dtype=np.int64)
        for genre in data.movies[mid]["Genres"].split("|"):
            if genre not in gi:
                raise AnalysisError(f"未知电影类型 {genre}")
            index = gi[genre]
            sums[uid][index] += rating
            counts[uid][index] += 1
        histories[uid] += 1
        user_movies[uid].append(mid)
    records, eligible, vectors, insufficient = [], [], [], []
    for uid in sorted(data.users):
        n = histories[uid]
        row = {"user_id": uid, "history_count": n, "cutoff": data.t1, "status": "AVAILABLE" if n >= min_history else "INSUFFICIENT_HISTORY"}
        if n < min_history:
            insufficient.append(row)
        else:
            values = (sums[uid] + 5 * 3.0) / (counts[uid] + 5)
            top = sorted([(GENRES[i], float(values[i]), int(counts[uid][i])) for i in range(18) if counts[uid][i]], key=lambda item: (-item[1], -item[2], item[0]))[:3]
            row.update(genre_means={g: float(v) for g, v in zip(GENRES, values)}, top_genres=[{"genre": g, "mean": m, "count": c} for g, m, c in top], movie_ids=user_movies[uid])
            vectors.append(np.r_[values, np.log1p(n)])
            eligible.append(uid)
        records.append(row)
    if len(eligible) < 3:
        raise AnalysisError("训练期历史充足的用户不足 3 人", "INSUFFICIENT_HISTORY")
    return records, np.asarray(eligible), np.asarray(vectors, dtype=np.float64), insufficient
