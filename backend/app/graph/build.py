from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from ..pipeline import hash_file, hash_manifest
from .data import GraphError, GraphInputs, read_jsonl


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _projection(train: np.ndarray, movie_ids: list[int], minimum: int) -> sparse.csr_matrix:
    """Positive-rating co-occurrence projection, capped deterministically per user."""
    index = {mid: i for i, mid in enumerate(movie_ids)}
    by_user: dict[int, list[int]] = defaultdict(list)
    for uid, mid, rating, _ in train:
        if int(rating) >= 4:
            by_user[int(uid)].append(int(mid))
    counts: Counter[tuple[int, int]] = Counter()
    for movies in by_user.values():
        # Prevent a few very active users from creating a dense all-pairs graph.
        unique = sorted(set(movies))[:120]
        for left, a in enumerate(unique):
            for b in unique[left + 1:]:
                counts[(a, b)] += 1
    rows, cols, values = [], [], []
    for (a, b), count in counts.items():
        if count >= minimum:
            ia, ib = index[a], index[b]
            rows.extend((ia, ib)); cols.extend((ib, ia)); values.extend((float(count), float(count)))
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(movie_ids), len(movie_ids)), dtype=np.float64)


def build_graph(inputs: GraphInputs, request, output: Path, update) -> dict:
    started = time.perf_counter()
    data, analysis = inputs.data, inputs.analysis_report
    output.mkdir(parents=True, exist_ok=True)
    update(phase="VALIDATING", status="RUNNING", progress=5)
    train = data.ratings[data.ratings[:, 3] <= data.t1]
    if len(train) == 0:
        raise GraphError("no training ratings are available", "DATA_UNAVAILABLE")
    update(phase="ENTITIES", progress=20)
    genres = sorted({genre for movie in data.movies.values() for genre in movie["Genres"].split("|")})
    users = [{"id": uid, "entity": "User", "source": "iteration1", "cutoff": data.t1, "attributes": data.users[uid]} for uid in sorted(data.users)]
    movies = [{"id": mid, "entity": "Movie", "title": row["Title"], "genres": row["Genres"].split("|"), "source": "iteration1", "cutoff": data.t1} for mid, row in sorted(data.movies.items())]
    genre_rows = [{"id": genre, "entity": "Genre", "source": "iteration1", "cutoff": data.t1} for genre in genres]
    rated = [{"source": int(uid), "target": int(mid), "relation": "RATED", "rating": int(rating), "timestamp": int(timestamp), "provenance": "iteration1-train", "cutoff": data.t1} for uid, mid, rating, timestamp in train]
    has_genre = [{"source": mid, "target": genre, "relation": "HAS_GENRE", "provenance": "iteration1", "cutoff": data.t1} for mid, row in data.movies.items() for genre in row["Genres"].split("|")]
    _write_jsonl(output / "users.jsonl", users)
    _write_jsonl(output / "movies.jsonl", movies)
    _write_jsonl(output / "genres.jsonl", genre_rows)
    _write_jsonl(output / "edges-rated.jsonl", rated)
    _write_jsonl(output / "edges-has-genre.jsonl", has_genre)
    update(phase="ITERATION2_PROVENANCE", progress=40)
    profiles = read_jsonl(inputs.analysis_directory / "profiles.jsonl")
    memberships = read_jsonl(inputs.analysis_directory / "memberships.jsonl")
    derived = [{"source": row["user_id"], "target": f"profile:{row['user_id']}", "relation": "HAS_PROFILE", "provenance": "iteration2", "analysis_version": analysis["analysis_version"], "status": row["status"]} for row in profiles]
    derived.extend({"source": row["user_id"], "target": f"cluster:{row['algorithm']}:{row['cluster_id']}", "relation": "IN_CLUSTER", "provenance": "iteration2", "analysis_version": row["model_version"], "noise": row["noise"]} for row in memberships)
    _write_jsonl(output / "edges-derived.jsonl", derived)
    update(phase="PROJECTION", progress=60)
    movie_ids = [row["id"] for row in movies]
    matrix = _projection(train, movie_ids, request.min_co_ratings)
    sparse.save_npz(output / "movie_projection.npz", matrix)
    _write_json(output / "projection-index.json", {"movie_ids": movie_ids})
    update(phase="REPORTING", progress=85)
    validation = {
        "training_only_ratings": bool(np.all(train[:, 3] <= data.t1)),
        "matching_clean_version": analysis["versions"]["clean_version"] == data.manifest["clean_version"],
        "iteration2_report_available": bool(analysis.get("analysis_version")),
        "projection_symmetric": (matrix != matrix.T).nnz == 0,
    }
    if not all(validation.values()):
        raise GraphError("graph validation failed", "VERSION_MISMATCH")
    versions = {"data_version": data.manifest["data_version"], "clean_version": data.manifest["clean_version"], "analysis_version": analysis["analysis_version"], "t1": data.t1, "t2": data.t2}
    report = {"schema_version": "graph-report-v1", "source_id": data.source_id, "source_analysis_run": request.analysis_run_id, "versions": versions, "config": request.model_dump(), "counts": {"entities": {"User": len(users), "Movie": len(movies), "Genre": len(genre_rows)}, "relations": {"RATED": len(rated), "HAS_GENRE": len(has_genre), "ITERATION2_DERIVED": len(derived), "MOVIE_PROJECTION_EDGES": matrix.nnz // 2}}, "coverage": {"training_ratings": len(train), "users_with_training_ratings": len({row['source'] for row in rated}), "projection_movies": int(np.sum(np.diff(matrix.indptr) > 0))}, "validation": validation, "anomalies": [], "execution": {"seconds": time.perf_counter() - started, "projection_shape": list(matrix.shape)}}
    code_hash = hash_file(Path(__file__).resolve())
    report["graph_version"] = "graph-" + hash_manifest({"versions": versions, "config": report["config"], "code": code_hash, "counts": report["counts"]})[:16]
    _write_json(output / "report.json", report)
    files = {path.name: hash_file(path) for path in output.iterdir() if path.is_file() and path.name != "manifest.json"}
    _write_json(output / "manifest.json", {"schema_version": "graph-manifest-v1", "graph_version": report["graph_version"], "versions": versions, "files_sha256": files})
    update(phase="SUCCEEDED", status="SUCCEEDED", progress=100)
    return report
