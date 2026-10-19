from __future__ import annotations

import csv
import json
import platform
import time
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..pipeline import hash_file, hash_manifest
from .algorithms import (CLASSIFIERS, CLUSTERERS, REDUCERS, TOOL_REGISTRY, classification_metrics,
                         compare_clusters, fit_classifier, fit_cluster, fit_reducer)
from .data import FEATURE_VERSION, PROFILE_VERSION, Dataset, load_dataset
from .features import EventEncoder, GENRES, make_profiles, temporal_numeric
from .storage import now

LIMITATIONS = [
    "预测是在已观测评分事件上学到的高分概率估计，不等于一定观看、评分或推荐质量，且未经概率校准。",
    "训练事件仅用严格早于该时间戳的历史；验证、测试和公开推断冻结 T1 快照，忽略 T1 后反馈。",
    "人口属性与电影类型缺少变更时间，假定预测前已可获得；数据合法性不能证明属性现实真实。",
    "历史数据来自 2000–2003 年且包含实验异常注入，不能证明适用于当下用户偏好。",
    "用户画像只使用训练期；历史不足不分群。聚类是统计描述，群名与代表内容不能视为因果或真人标签。",
    "降维聚类在同一训练用户群上对照；内部指标不代表外部真值。DBSCAN 的噪声比例必须与非噪声指标共同阅读。",
    "训练使用单机 scikit-learn；复用既有 Hadoop 清洗证据，本轮不宣称重新运行 YARN 或分布式训练。",
    "未提供聚类、降维 PPT 原文件；选用 K-Means/DBSCAN/PCA/截断 SVD，算法是否全部位于课件范围仍待课程方核对。",
]


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_jsonl(path: Path, values):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in values:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def scatter_svg(points: np.ndarray, labels: np.ndarray, title: str) -> str:
    low, high = points.min(axis=0), points.max(axis=0)
    normalized = (points - low) / np.maximum(high - low, 1e-12)
    palette = ["#36d4de", "#ffbd5c", "#7c9cff", "#ff7b8b", "#59dc9b", "#b793ed", "#e7db98"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="640" viewBox="0 0 960 640" role="img">', f'<title>{escape(title)}</title>', '<rect width="960" height="640" fill="#0c1722"/>', f'<text x="44" y="32" fill="#e6f0fa" font-family="sans-serif" font-size="16">{escape(title)}</text>', '<path d="M44 50V596H928" stroke="#8297aa" fill="none"/>']
    for index, (x, y) in enumerate(normalized):
        color = "#8297aa" if labels[index] == -1 else palette[int(labels[index]) % len(palette)]
        parts.append(f'<circle cx="{50+x*870:.3f}" cy="{586-y*528:.3f}" r="2" fill="{color}" fill-opacity=".65"/>')
    parts.append('<text x="44" y="625" fill="#8297aa" font-family="sans-serif" font-size="12">Training profiles only; axes = projection components 1 and 2; gray = noise</text></svg>')
    return "\n".join(parts)


def summarize_groups(data: Dataset, profiles: list[dict], uids: np.ndarray, labels: np.ndarray) -> list[dict]:
    by_id = {p["user_id"]: p for p in profiles}
    groups = []
    for label in sorted(set(labels.tolist())):
        members = [by_id[int(uid)] for uid in uids[labels == label]]
        means = np.mean([[p["genre_means"][g] for g in GENRES] for p in members], axis=0)
        top = np.argsort(-means, kind="stable")[:3]
        movie_counts = Counter(mid for profile in members for mid in profile["movie_ids"])
        representatives = [{"movie_id": mid, "title": data.movies[mid]["Title"], "training_ratings": count} for mid, count in sorted(movie_counts.items(), key=lambda item: (-item[1], item[0]))[:5]]
        groups.append({"cluster_id": label, "noise": label == -1, "users": len(members),
                       "summary": "噪声点集合，不能当作偏好群" if label == -1 else " / ".join(GENRES[i] for i in top) + " 平滑均分较高",
                       "top_genres": [{"genre": GENRES[i], "smoothed_mean": float(means[i])} for i in top],
                       "mean_history_count": float(np.mean([p["history_count"] for p in members])), "representative_movies": representatives})
    return groups


def run_training(directory: Path, source_id: str, request: dict, output: Path, update) -> dict:
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    update(phase="VALIDATING", status="RUNNING", progress=5)
    data = load_dataset(directory, source_id, request.get("clean_version"))
    config = request["config"]
    dependencies = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__}
    code_hashes = {p.name: hash_file(p) for p in Path(__file__).parent.glob("*.py")}
    update(phase="FEATURES", progress=15)
    numeric, history = temporal_numeric(data.ratings, data.t1)
    train_mask = data.ratings[:, 3] <= data.t1
    val_mask = (data.ratings[:, 3] > data.t1) & (data.ratings[:, 3] <= data.t2)
    test_mask = data.ratings[:, 3] > data.t2
    labels = (data.ratings[:, 2] >= 4).astype(np.int8)
    encoder = EventEncoder().fit(data, data.ratings[train_mask], numeric[train_mask])
    versions = {"data_version": data.manifest["data_version"], "clean_version": data.manifest["clean_version"], "feature_version": FEATURE_VERSION, "profile_version": PROFILE_VERSION,
                "t1": data.t1, "t2": data.t2, "rule_version": data.manifest["rule_version"], "scoring_version": data.manifest["scoring_version"]}
    # This snapshot is retained separately, and never updated during inference.
    shared = {"versions": versions, "encoder": encoder, "history": history, "users": data.users, "movies": data.movies}
    joblib.dump(shared, output / "features.joblib", compress=3)
    report = {"schema_version": "analysis-report-v1", "generated_at": now(), "source_id": source_id,
              "source_task_id": data.report["task_id"], "versions": versions, "config": config, "dependencies": dependencies, "code_sha256": code_hashes,
              "source_execution": data.report["execution"], "execution": {"engine": "scikit-learn CPU", "threads": 1, "seed": 42},
              "metric_definitions": {"primary": ["f1", "roc_auc"], "pr_auc": "辅助指标采用 Average Precision（AP），不是梯形积分；不用于本轮选择", "confusion_matrix": "[[TN,FP],[FN,TP]]", "probability": "未经校准的高分概率估计"},
              "time_split": data.report["time_split"], "feature_names": encoder.feature_names, "semantic_feature_count": 6,
              "classification": {}, "clustering": {}, "reduction": {}, "limitations": LIMITATIONS,
              "algorithm_selection": TOOL_REGISTRY, "population": {}, "test_policy": "两模型参数和阈值均锁定后，只执行一次测试评价；不合并训练与验证重训"}
    for split_name, mask in (("train", train_mask), ("validation", val_mask), ("test", test_mask)):
        report["population"][split_name] = {"events": int(np.sum(mask)), "positive": int(labels[mask].sum()), "negative": int(np.sum(mask) - labels[mask].sum())}
    fitted = {}
    with threadpool_limits(limits=1):
        for index, name in enumerate(CLASSIFIERS):
            update(phase=f"TRAIN_{name.upper()}", progress=25 + index * 15)
            x_train = encoder.transform(data.ratings[train_mask], numeric[train_mask], name == "logistic_regression")
            x_val = encoder.transform(data.ratings[val_mask], numeric[val_mask], name == "logistic_regression")
            model, result = fit_classifier(name, x_train, labels[train_mask], x_val, labels[val_mask])
            fitted[name] = model
            result["train"] = classification_metrics(labels[train_mask], model.predict_proba(x_train)[:, 1], result["threshold"])
            result["validation_at_0_5"] = classification_metrics(labels[val_mask], model.predict_proba(x_val)[:, 1], 0.5)
            result["feature_matrix_bytes"] = int(x_train.data.nbytes + x_train.indices.nbytes + x_train.indptr.nbytes)
            report["classification"][name] = result
            del x_train, x_val
        # Persist the selection before touching test probabilities or labels for evaluation.
        write_json(output / "selection-lock.json", {name: {k: report["classification"][name][k] for k in ("params", "threshold", "validation")} for name in CLASSIFIERS})
        update(phase="FINAL_TEST", progress=55)
        for name in CLASSIFIERS:
            model, result = fitted[name], report["classification"][name]
            test_events, test_y = data.ratings[test_mask], labels[test_mask]
            x_test = encoder.transform(test_events, numeric[test_mask], name == "logistic_regression")
            inference_start = time.perf_counter()
            probabilities = model.predict_proba(x_test)[:, int(np.where(model.classes_ == 1)[0][0])]
            result["test_predict_seconds"] = time.perf_counter() - inference_start
            result["test"] = classification_metrics(test_y, probabilities, result["threshold"])
            result["test_at_0_5"] = classification_metrics(test_y, probabilities, 0.5)
            cold_u = np.array([history.users.get(int(uid), (0, 0))[1] == 0 for uid in test_events[:, 0]])
            cold_m = np.array([history.movies.get(int(mid), (0, 0))[1] == 0 for mid in test_events[:, 1]])
            result["test_groups"] = {}
            for group, mask in (("cold_user", cold_u), ("warm_user", ~cold_u), ("cold_movie", cold_m), ("warm_movie", ~cold_m)):
                result["test_groups"][group] = classification_metrics(test_y[mask], probabilities[mask], result["threshold"]) if mask.any() else {"samples": 0, "f1": None, "roc_auc": None, "unavailable_reason": "空分组"}
            # Exact label ordering and predictions remain available for independent auditing.
            with (output / f"predictions-{name}.tsv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                writer.writerow(["UserID", "MovieID", "Timestamp", "Label", "Probability", "Prediction", "UserColdStart", "MovieColdStart"])
                for event, y, probability, uc, mc in zip(test_events, test_y, probabilities, cold_u, cold_m):
                    writer.writerow([int(event[0]), int(event[1]), int(event[3]), int(y), float(probability), int(probability >= result["threshold"]), int(uc), int(mc)])
            importance = model.coef_[0] if name == "logistic_regression" else model.feature_importances_
            result["top_features"] = [{"feature": encoder.feature_names[i], "value": float(importance[i])} for i in np.argsort(-np.abs(importance))[:12]]
            bundle = {"versions": versions, "algorithm": name, "params": result["params"], "threshold": result["threshold"], "model": model}
            path = output / f"{name}.joblib"
            joblib.dump(bundle, path, compress=3)
            result["model_bytes"] = path.stat().st_size
            result["model_version"] = f"{name}-{hash_file(path)[:16]}"
            del x_test
        report["baselines"] = {split: classification_metrics(labels[mask], np.ones(int(mask.sum())), 0.5) for split, mask in (("validation_all_positive", val_mask), ("test_all_positive", test_mask))}
        update(phase="PROFILES", progress=65)
        profiles, uids, raw_profiles, insufficient = make_profiles(data, config["min_history"])
        # Keep the common mean: PCA centers internally, while SVD is genuinely
        # uncentered. Otherwise these two methods coincide on a centered matrix.
        scaler = StandardScaler(with_mean=False).fit(raw_profiles)
        x = scaler.transform(raw_profiles)
        report["profiles"] = {"total_users": len(profiles), "eligible_users": len(uids), "insufficient_history_users": len(insufficient),
                              "dimensions": x.shape[1], "feature_names": [f"smoothed_mean_{g}" for g in GENRES] + ["log1p_history_count"],
                              "cutoff": data.t1, "smoothing": {"prior_mean": 3.0, "prior_weight": 5}, "min_history": config["min_history"],
                              "scaling": "训练期按列标准差缩放，不预先中心化；PCA 内部中心化，截断 SVD 不中心化"}
        write_jsonl(output / "profiles.jsonl", [{k: v for k, v in row.items() if k != "movie_ids"} for row in profiles])
        joblib.dump({"versions": versions, "scaler": scaler, "user_ids": uids, "matrix": x,
                     "movie_histories": {p["user_id"]: p["movie_ids"] for p in profiles if p["status"] == "AVAILABLE"},
                     "movie_titles": {mid: row["Title"] for mid, row in data.movies.items()}}, output / "profiles.joblib", compress=3)
        cluster_labels = {}
        memberships = []
        for index, name in enumerate(CLUSTERERS):
            update(phase=f"CLUSTER_{name.upper()}", progress=70 + index * 5)
            model, assignments, result = fit_cluster(name, x, config)
            cluster_labels[name] = assignments
            result["groups"] = summarize_groups(data, profiles, uids, assignments)
            joblib.dump({"versions": versions, "model": model, "user_ids": uids, "labels": assignments}, output / f"{name}.joblib", compress=3)
            result["model_version"] = f"{name}-{hash_file(output / f'{name}.joblib')[:16]}"
            report["clustering"][name] = result
            memberships.extend({"user_id": int(uid), "algorithm": name, "cluster_id": int(label), "noise": int(label) == -1, "model_version": result["model_version"], "clean_version": versions["clean_version"], "cutoff": data.t1} for uid, label in zip(uids, assignments))
        write_jsonl(output / "memberships.jsonl", memberships)
        for index, name in enumerate(REDUCERS):
            update(phase=f"REDUCE_{name.upper()}", progress=82 + index * 5)
            model_bundle, coordinates, visual, result = fit_reducer(name, x, config)
            comparator = config["comparison_clusterer"]
            compare_model, assignments, compare_result = fit_cluster(comparator, coordinates, config)
            result["comparison"] = {"algorithm": comparator, "original": report["clustering"][comparator]["metrics"], "reduced": compare_result["metrics"],
                                    "original_fit_seconds": report["clustering"][comparator]["fit_seconds"], "reduced_fit_seconds": compare_result["fit_seconds"],
                                    **compare_clusters(cluster_labels[comparator], assignments)}
            result["coordinate_file"] = f"coordinates-{name}.tsv"
            result["chart_file"] = f"projection-{name}.svg"
            joblib.dump({"versions": versions, **model_bundle, "comparison_model": compare_model, "user_ids": uids, "coordinates": coordinates, "visual": visual, "labels": assignments}, output / f"{name}.joblib", compress=3)
            result["model_version"] = f"{name}-{hash_file(output / f'{name}.joblib')[:16]}"
            result["resources"]["model_bytes"] = (output / f"{name}.joblib").stat().st_size
            with (output / result["coordinate_file"]).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                writer.writerow(["UserID", "X", "Y", "ClusterID", *[f"Component{i+1}" for i in range(coordinates.shape[1])]])
                for uid, point, coordinate, label in zip(uids, visual, coordinates, assignments):
                    writer.writerow([int(uid), *point.tolist(), int(label), *coordinate.tolist()])
            (output / result["chart_file"]).write_text(scatter_svg(visual, assignments, f"{name} 2D; colors: {comparator} on {coordinates.shape[1]}D"), encoding="utf-8")
            report["reduction"][name] = result
    update(phase="REPORTING", progress=95)
    report["execution"]["total_seconds"] = time.perf_counter() - start
    report["analysis_version"] = "analysis-" + hash_manifest({"versions": versions, "config": config, "code": code_hashes, "dependencies": dependencies,
                                                            "models": {name: report[kind][name]["model_version"] for kind in ("classification", "clustering", "reduction") for name in report[kind]}})[:16]
    # Preserve the first-iteration input evidence next to the derived outputs.
    write_json(output / "source-manifest.json", data.manifest)
    write_json(output / "source-report.json", data.report)
    write_json(output / "report.json", report)
    (output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    artifacts = {p.name: hash_file(p) for p in sorted(output.iterdir()) if p.is_file() and p.name not in ("manifest.json", "analysis-results.zip")}
    write_json(output / "manifest.json", {"schema_version": "analysis-manifest-v1", "analysis_version": report["analysis_version"], "versions": versions, "files_sha256": artifacts})
    # Models stay local. The downloadable evidence bundle contains no pickles.
    with zipfile.ZipFile(output / "analysis-results.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in output.iterdir():
            if path.suffix in (".json", ".jsonl", ".tsv", ".md", ".svg"):
                bundle.write(path, path.name)
    return report


def markdown_report(report: dict) -> str:
    lines = ["# MovieLens 迭代二真实运行报告", "", f"分析版本：`{report['analysis_version']}`", f"清洗版本：`{report['versions']['clean_version']}`", f"T1={report['versions']['t1']}，T2={report['versions']['t2']}", "", "## 分类最终测试", "", "| 算法 | 阈值 | F1 | ROC-AUC | 模型版本 |", "|---|---:|---:|---:|---|"]
    for name, row in report["classification"].items():
        lines.append(f"| {name} | {row['threshold']} | {row['test']['f1']:.6f} | {row['test']['roc_auc']} | {row['model_version']} |")
    lines.extend(["", "## 聚类", "", "| 算法 | 群数 | 噪声比例 | Silhouette |", "|---|---:|---:|---:|"])
    for name, row in report["clustering"].items():
        m = row["metrics"]
        lines.append(f"| {name} | {m['clusters']} | {m['noise_rate']:.4f} | {m['silhouette']} |")
    lines.extend(["", "## 降维", "", "| 算法 | 维数 | 解释方差 | 原始字节 | 压缩字节 |", "|---|---:|---:|---:|---:|"])
    for name, row in report["reduction"].items():
        r = row["resources"]
        lines.append(f"| {name} | {row['dimensions']} | {row['explained_variance_ratio']:.6f} | {r['input_bytes']} | {r['output_bytes']} |")
    lines.extend(["", "## 评价限制", "", *[f"- {item}" for item in report["limitations"]], "", "完整参数、网格验证、混淆矩阵、冷启动分组与资源数据见 report.json。"])
    return "\n".join(lines)
