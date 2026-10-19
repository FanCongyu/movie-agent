"""Persist real parameter/subset analyses without retraining classifiers."""
from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ..pipeline import hash_file, hash_manifest
from .algorithms import CLUSTERERS, REDUCERS, compare_clusters, fit_cluster, fit_reducer
from .data import AnalysisError, read_json
from .schemas import AnalysisConfig
from .training import scatter_svg, write_json

_lock = threading.Lock()


def variant(service, run_id: str, request, kind: str, report: dict, profiles: list[dict]) -> list[dict]:
    overrides = request.model_dump(exclude_none=True)
    config = {**report["config"], **{key: value for key, value in overrides.items() if key in AnalysisConfig.model_fields}}
    if overrides.get("retention") is not None and overrides.get("n_components") is None:
        config["n_components"] = None
    config = AnalysisConfig(**config).model_dump()
    bundle = service.bundle(run_id, "profiles", report)
    selected = {row["user_id"] for row in profiles}
    mask = np.array([int(uid) in selected for uid in bundle["user_ids"]]) if request.refit_subset else np.ones(len(bundle["user_ids"]), dtype=bool)
    x, uids = bundle["matrix"][mask], bundle["user_ids"][mask]
    if len(x) < 3:
        raise AnalysisError("重新拟合至少需要 3 位历史充足用户", "INSUFFICIENT_HISTORY")
    names = [request.algorithm] if request.algorithm else CLUSTERERS if kind == "clustering" else REDUCERS
    results = []
    # Bounded serial CPU work; same variant is reused rather than recomputed.
    with _lock, threadpool_limits(limits=1):
        for name in names:
            version = "variant-" + hash_manifest({"analysis": report["analysis_version"], "algorithm": name, "config": config, "users": uids.tolist(), "code": hash_file(Path(__file__))})[:16]
            directory = service.directory(run_id) / "variants" / version
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / "result.json"
            if result_path.is_file():
                result = read_json(verified_variant_file(service, run_id, version, "result.json"))
            else:
                if kind == "clustering":
                    model, labels, result = fit_cluster(name, x, config)
                    by_id = {row["user_id"]: row for row in profiles}
                    # Summaries cover all fitted users, even when the query selects only a few.
                    if not request.refit_subset:
                        all_profiles, _ = service.populations(run_id, [])
                        by_id = {row["user_id"]: row for row in all_profiles}
                    groups = []
                    for label in sorted(set(labels.tolist())):
                        ids = uids[labels == label]
                        genre_names = list(by_id[int(ids[0])]["genre_means"])
                        means = np.mean([[by_id[int(uid)]["genre_means"][g] for g in genre_names] for uid in ids], axis=0)
                        top = np.argsort(-means, kind="stable")[:3]
                        movie_counts = Counter(mid for uid in ids for mid in bundle["movie_histories"][int(uid)])
                        representatives = [{"movie_id": mid, "title": bundle["movie_titles"][mid], "training_ratings": count} for mid, count in sorted(movie_counts.items(), key=lambda item: (-item[1], item[0]))[:5]]
                        groups.append({"cluster_id": label, "noise": label == -1, "users": len(ids), "summary": "噪声集合" if label == -1 else " / ".join(genre_names[i] for i in top),
                                       "mean_history_count": float(np.mean([by_id[int(uid)]["history_count"] for uid in ids])),
                                       "top_genres": [{"genre": genre_names[i], "smoothed_mean": float(means[i])} for i in top], "representative_movies": representatives})
                    result.update(groups=groups, memberships=[{"user_id": int(uid), "cluster_id": int(label), "noise": bool(label == -1)} for uid, label in zip(uids, labels)])
                    joblib.dump({"versions": report["versions"], "model": model, "user_ids": uids, "labels": labels}, directory / "model.joblib", compress=3)
                else:
                    models, coordinates, visual, result = fit_reducer(name, x, config)
                    comparator = config["comparison_clusterer"]
                    _, original_labels, original = fit_cluster(comparator, x, config)
                    comparison_model, labels, reduced = fit_cluster(comparator, coordinates, config)
                    result["comparison"] = {"algorithm": comparator, "original": original["metrics"], "reduced": reduced["metrics"], "original_fit_seconds": original["fit_seconds"], "reduced_fit_seconds": reduced["fit_seconds"], **compare_clusters(original_labels, labels)}
                    result["coordinates"] = [{"user_id": int(uid), "x": float(point[0]), "y": float(point[1]), "components": coordinate.tolist(), "cluster_id": int(label), "noise": bool(label == -1)} for uid, point, coordinate, label in zip(uids, visual, coordinates, labels)]
                    (directory / "projection.svg").write_text(scatter_svg(visual, labels, f"{name}; {comparator} on {coordinates.shape[1]}D"), encoding="utf-8")
                    result["chart_file"] = "projection.svg"
                    result["chart_url"] = f"/api/analysis/runs/{run_id}/variants/{version}/files/projection.svg"
                    joblib.dump({"versions": report["versions"], **models, "comparison_model": comparison_model, "user_ids": uids, "coordinates": coordinates, "visual": visual, "labels": labels}, directory / "model.joblib", compress=3)
                    result["resources"]["model_bytes"] = (directory / "model.joblib").stat().st_size
                result.update(model_version=version, result_version=version, versions=report["versions"], config=config, fit_users=len(uids),
                              population="指定训练期用户集合重新拟合" if request.refit_subset else "全体训练期画像重新拟合；返回所选成员", result_url=f"/api/analysis/runs/{run_id}/variants/{version}/files/result.json")
                write_json(result_path, result)
                write_json(directory / "manifest.json", {"analysis_version": report["analysis_version"], "files_sha256": {p.name: hash_file(p) for p in directory.iterdir() if p.is_file() and p.name != "manifest.json"}})
            result = dict(result)
            key = "memberships" if kind == "clustering" else "coordinates"
            result[key] = [row for row in result[key] if row["user_id"] in selected]
            results.append(result)
    return results


def verified_variant_file(service, run_id: str, version: str, name: str) -> Path:
    import re
    if not re.fullmatch(r"variant-[0-9a-f]{16}", version) or name not in ("result.json", "projection.svg"):
        raise AnalysisError("分析变体产物未登记", "NOT_FOUND")
    directory = service.directory(run_id) / "variants" / version
    manifest = read_json(directory / "manifest.json")
    path = directory / name
    if not path.is_file() or name not in manifest["files_sha256"]:
        raise AnalysisError("分析变体产物不可用", "DATA_UNAVAILABLE")
    if hash_file(path) != manifest["files_sha256"][name]:
        raise AnalysisError("分析变体文件哈希不一致", "VERSION_MISMATCH")
    return path
