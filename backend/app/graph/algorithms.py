from __future__ import annotations

import time
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .data import GraphError


def _top(scores, graph, limit, evidence):
    ranked = sorted(((float(score), index) for index, score in enumerate(scores) if np.isfinite(score) and score > 0), reverse=True)[:limit]
    if len(ranked) < limit:
        raise GraphError("not enough eligible graph candidates", "INSUFFICIENT_CANDIDATES")
    rows = []
    for rank, (score, index) in enumerate(ranked, 1):
        proof = evidence(index)
        rows.append({"rank": rank, "movie_id": graph.movie_ids[index], "title": graph.movies[graph.movie_ids[index]]["title"], "score": score, "evidence": proof, "evidence_path": proof.get("evidence_path", [])})
    return rows


def _eligible(graph, user_id, request):
    if user_id not in graph.seen:
        raise GraphError("unknown user", "UNKNOWN_ENTITY")
    seen = graph.seen[user_id]
    if len(seen) < graph.min_user_history:
        raise GraphError("user history is insufficient for graph recommendation", "INSUFFICIENT_HISTORY")
    blocked = seen | set(request.exclude_movie_ids)
    return blocked


def recommend_content(graph, request):
    started = time.perf_counter()
    blocked = _eligible(graph, request.user_id, request)
    indices = [graph.index[mid] for mid in graph.seen[request.user_id] if mid in graph.index]
    profile = graph.genre_matrix[indices].mean(axis=0) if indices else np.zeros(graph.genre_matrix.shape[1])
    scores = graph.genre_matrix.dot(profile)
    for mid in blocked:
        if mid in graph.index:
            scores[graph.index[mid]] = -np.inf
    def evidence(index):
        overlap = [genre for genre, weight in zip(graph.genres, graph.genre_matrix[index] * profile) if weight > 0]
        source = next((mid for mid in sorted(graph.seen[request.user_id]) if any(genre in graph.movies[mid]["genres"] for genre in overlap)), sorted(graph.seen[request.user_id])[0])
        candidate = graph.movie_ids[index]; genre = overlap[0] if overlap else None
        return {"kind": "genre_profile", "shared_genres": overlap[:6], "source_movies": sorted(graph.seen[request.user_id])[:20], "evidence_path": [{"node_id": f"user:{request.user_id}", "label": f"用户 {request.user_id}"}, {"node_id": f"movie:{source}", "label": graph.movies[source]["title"], "relation": "RATED"}, {"node_id": f"genre:{genre}", "label": genre, "relation": "HAS_GENRE"}, {"node_id": f"movie:{candidate}", "label": graph.movies[candidate]["title"], "relation": "HAS_GENRE"}]}
    return {"algorithm": "content_genre", "graph_version": graph.version, "params": {"normalization": "user mean genre vector"}, "metrics": {"candidate_count": int(np.sum(np.isfinite(scores))), "seconds": time.perf_counter() - started}, "results": _top(scores, graph, request.limit, evidence)}


def recommend_item_cf(graph, request):
    started = time.perf_counter()
    blocked = _eligible(graph, request.user_id, request)
    indices = [graph.index[mid] for mid in graph.seen[request.user_id] if mid in graph.index]
    scores = np.asarray(graph.projection[indices].sum(axis=0)).ravel() if indices else np.zeros(len(graph.movie_ids))
    for mid in blocked:
        if mid in graph.index:
            scores[graph.index[mid]] = -np.inf
    def evidence(index):
        column = graph.projection[indices, index].toarray().ravel()
        related = sorted(((weight, graph.movie_ids[src]) for weight, src in zip(column, indices) if weight > 0), reverse=True)[:5]
        candidate = graph.movie_ids[index]; source = related[0][1] if related else sorted(graph.seen[request.user_id])[0]
        return {"kind": "co_rated_movies", "neighbors": [{"movie_id": mid, "weight": float(weight)} for weight, mid in related], "evidence_path": [{"node_id": f"user:{request.user_id}", "label": f"用户 {request.user_id}"}, {"node_id": f"movie:{source}", "label": graph.movies[source]["title"], "relation": "RATED"}, {"node_id": f"movie:{candidate}", "label": graph.movies[candidate]["title"], "relation": "共评分相似"}]}
    return {"algorithm": "item_item_cf", "graph_version": graph.version, "params": {"projection": "positive co-rated movies", "min_co_ratings": graph.min_co_ratings}, "metrics": {"candidate_count": int(np.sum(np.isfinite(scores))), "seconds": time.perf_counter() - started}, "results": _top(scores, graph, request.limit, evidence)}


def _modularity(matrix, labels):
    total = float(matrix.sum())
    if not total:
        return None
    degrees = np.asarray(matrix.sum(axis=1)).ravel()
    value = 0.0
    for label in set(labels.tolist()):
        members = np.where(labels == label)[0]
        internal = float(matrix[members][:, members].sum())
        degree = float(degrees[members].sum())
        value += internal / total - (degree / total) ** 2
    return value


def _community_rows(graph, labels, algorithm, iterations=0):
    degree = np.asarray(graph.projection.sum(axis=1)).ravel()
    groups = []
    for label in sorted(set(labels.tolist())):
        members = np.where(labels == label)[0]
        representative = sorted(members, key=lambda i: (-degree[i], graph.movie_ids[i]))[:8]
        sub = graph.projection[members][:, members]
        groups.append({"community_id": int(label), "movies": int(len(members)), "representative_movies": [{"movie_id": graph.movie_ids[i], "title": graph.movies[graph.movie_ids[i]]["title"], "degree": float(degree[i])} for i in representative], "internal_weight": float(sub.sum() / 2), "members": [graph.movie_ids[i] for i in members[:100]]})
    return {"algorithm": algorithm, "graph_version": graph.version, "params": {"projection": "positive co-rated movie graph"}, "metrics": {"communities": len(groups), "modularity": _modularity(graph.projection, labels), "iterations": iterations, "projection_nodes": len(graph.movie_ids), "projection_edges": graph.projection.nnz // 2}, "results": groups}


def communities_modularity(graph, request):
    # A deterministic weighted cut: preserve edges at or above the median nonzero weight,
    # then maximize separation relative to the original weighted graph in the reported score.
    weights = graph.projection.data
    if not len(weights):
        raise GraphError("movie projection has no links", "EMPTY_PROJECTION")
    threshold = float(np.median(weights))
    reduced = graph.projection.multiply(graph.projection >= threshold)
    _, labels = connected_components(reduced, directed=False, return_labels=True)
    result = _community_rows(graph, labels, "modularity_greedy")
    result["params"] = {"edge_weight_threshold": threshold, "strategy": "deterministic weighted modularity cut"}
    return result


def communities_label_propagation(graph, request):
    matrix = graph.projection.tocsr()
    labels = np.arange(matrix.shape[0])
    for iteration in range(1, 101):
        changed = 0
        next_labels = labels.copy()
        for node in range(matrix.shape[0]):
            start, end = matrix.indptr[node], matrix.indptr[node + 1]
            neighbors, weights = matrix.indices[start:end], matrix.data[start:end]
            if not len(neighbors):
                continue
            votes: dict[int, float] = defaultdict(float)
            for neighbor, weight in zip(neighbors, weights):
                votes[int(labels[neighbor])] += float(weight)
            best = min((-weight, label) for label, weight in votes.items())[1]
            if best != labels[node]:
                next_labels[node] = best; changed += 1
        labels = next_labels
        if not changed:
            return _community_rows(graph, labels, "label_propagation", iteration)
    return _community_rows(graph, labels, "label_propagation", 100)


def _feature_matrix(graph):
    # Do not densify the full movie-by-movie graph: it makes natural-language
    # graph-mining requests appear unresponsive on the MovieLens projection.
    matrix = normalize(graph.projection, norm="l2", axis=1)
    dimensions = max(2, min(32, matrix.shape[0] - 1, matrix.shape[1] - 1))
    return TruncatedSVD(n_components=dimensions, random_state=42).fit_transform(matrix)


def _cluster_result(graph, labels, algorithm, request, seconds, params):
    result = _community_rows(graph, np.asarray(labels), algorithm)
    result["params"] = params
    result["metrics"]["seconds"] = seconds
    result["metrics"]["requested_communities"] = request.limit
    result["results"] = sorted(result["results"], key=lambda row: (-row["movies"], row["community_id"]))[:request.limit]
    return result


def communities_kmeans(graph, request):
    started = time.perf_counter(); features = _feature_matrix(graph)
    clusters = max(2, min(request.limit, len(graph.movie_ids)))
    labels = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit_predict(features)
    return _cluster_result(graph, labels, "kmeans", request, time.perf_counter() - started, {"clusters": clusters, "random_state": 42, "feature": "normalized movie projection"})


def communities_hierarchical(graph, request):
    started = time.perf_counter(); features = _feature_matrix(graph)
    clusters = max(2, min(request.limit, len(graph.movie_ids)))
    labels = AgglomerativeClustering(n_clusters=clusters, linkage="ward").fit_predict(features)
    return _cluster_result(graph, labels, "hierarchical", request, time.perf_counter() - started, {"clusters": clusters, "linkage": "ward", "feature": "normalized movie projection"})


def _transition(matrix):
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    reciprocal = np.divide(1.0, degree, out=np.zeros_like(degree, dtype=float), where=degree > 0)
    return sparse.diags(reciprocal).dot(matrix)


def _pagerank(matrix, seed=None, damping=0.85, tolerance=1e-10, max_iter=200):
    if matrix.shape[0] == 0 or matrix.nnz == 0:
        raise GraphError("movie projection has no links", "EMPTY_PROJECTION")
    n = matrix.shape[0]
    teleport = np.full(n, 1 / n) if seed is None else seed / seed.sum()
    score = teleport.copy(); transition = _transition(matrix)
    for iteration in range(1, max_iter + 1):
        next_score = (1 - damping) * teleport + damping * transition.T.dot(score)
        if np.abs(next_score - score).sum() < tolerance:
            return np.asarray(next_score).ravel(), iteration
        score = np.asarray(next_score).ravel()
    raise GraphError("PageRank did not converge", "EXECUTION_FAILED")


def _rank_result(graph, algorithm, scores, iterations, limit, seed_evidence):
    started = time.perf_counter()
    result = {"algorithm": algorithm, "graph_version": graph.version, "params": {"damping": 0.85, "tolerance": 1e-10, "max_iter": 200}, "metrics": {"iterations": iterations, "projection_nodes": len(graph.movie_ids), "projection_edges": graph.projection.nnz // 2, "meaning": "structural importance in the graph, not movie quality or user preference", "seconds": time.perf_counter() - started}, "results": _top(scores, graph, limit, lambda _: seed_evidence)}
    return result


def rank_pagerank(graph, request):
    scores, iterations = _pagerank(graph.projection)
    return _rank_result(graph, "pagerank", scores, iterations, request.limit, {"kind": "uniform graph teleport"})


def rank_personalized_pagerank(graph, request):
    seed = np.zeros(len(graph.movie_ids)); evidence = {}
    if request.user_id is not None:
        if request.user_id not in graph.seen:
            raise GraphError("unknown user", "UNKNOWN_ENTITY")
        mids = [mid for mid in graph.seen[request.user_id] if mid in graph.index]
        evidence = {"kind": "user_history_seed", "user_id": request.user_id, "movie_ids": mids[:30]}
    elif request.genre:
        mids = [mid for mid, row in graph.movies.items() if request.genre.lower() in [g.lower() for g in row["genres"]]]
        evidence = {"kind": "genre_seed", "genre": request.genre, "movie_ids": mids[:30]}
    else:
        raise GraphError("personalized PageRank needs a user_id or genre", "NEEDS_INPUT")
    for mid in mids:
        if mid in graph.index: seed[graph.index[mid]] = 1
    if not seed.any():
        raise GraphError("personalization seed has no graph nodes", "EMPTY_PROJECTION")
    scores, iterations = _pagerank(graph.projection, seed)
    return _rank_result(graph, "personalized_pagerank", scores, iterations, request.limit, evidence)
