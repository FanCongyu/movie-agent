from __future__ import annotations

import time
import warnings
from itertools import product

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score, calinski_harabasz_score,
                             confusion_matrix, davies_bouldin_score, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.tree import DecisionTreeClassifier

from .data import AnalysisError

CLASSIFIERS = ("logistic_regression", "decision_tree")
CLUSTERERS = ("kmeans", "dbscan")
REDUCERS = ("pca", "truncated_svd")
TOOL_REGISTRY = {
    "logistic_regression": {"kind": "classification", "name": "逻辑回归", "reason": "线性概率基线；类别独热、多标签类型和标准化历史数值"},
    "decision_tree": {"kind": "classification", "name": "决策树", "reason": "非线性阈值与交互；深度和叶节点样本数约束过拟合"},
    "kmeans": {"kind": "clustering", "name": "K-Means", "reason": "欧氏空间质心分群，可解释、可复现"},
    "dbscan": {"kind": "clustering", "name": "DBSCAN", "reason": "密度分群并标识噪声，不预设群数"},
    "pca": {"kind": "reduction", "name": "PCA", "reason": "中心化正交投影，以解释方差衡量信息保留"},
    "truncated_svd": {"kind": "reduction", "name": "截断 SVD", "reason": "奇异值低秩投影，可拓展到稀疏画像"},
}


def classification_metrics(y, probability, threshold: float) -> dict:
    prediction = np.asarray(probability) >= threshold
    both = len(np.unique(y)) == 2
    return {"f1": float(f1_score(y, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, probability)) if both else None,
            "pr_auc": float(average_precision_score(y, probability)) if both else None,
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
            "samples": len(y), "positive_rate": float(np.mean(y)),
            "unavailable_reason": None if both else "仅一个类别，ROC-AUC/PR-AUC 不适用"}


def choose_threshold(y, probabilities) -> float:
    candidates = [0.0, *[v / 100 for v in range(5, 96)], 1.0]
    # Ties go to the higher threshold, as specified in assignment four.
    return max(candidates, key=lambda t: (f1_score(y, probabilities >= t, zero_division=0), t))


def fit_classifier(name: str, x_train, y_train, x_validation, y_validation):
    if len(np.unique(y_train)) < 2 or len(np.unique(y_validation)) < 2:
        raise AnalysisError("训练集与验证集必须均包含正负类；不能选择 AUC 模型", "INSUFFICIENT_LABELS")
    if name == "logistic_regression":
        grid = [{"C": c, "solver": "lbfgs", "max_iter": 1000, "random_state": 42} for c in (0.1, 1.0, 10.0)]
        constructor = LogisticRegression
    elif name == "decision_tree":
        grid = [{"max_depth": depth, "min_samples_leaf": leaf, "random_state": 42} for depth, leaf in product((6, 10, 14), (200, 50))]
        constructor = DecisionTreeClassifier
    else:
        raise AnalysisError("未登记的分类工具", "INVALID_INPUT")
    start = time.perf_counter()
    trials, best_model, best_score, best_params = [], None, -1.0, None
    for params in grid:
        model = constructor(**params)
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        probs = model.predict_proba(x_validation)[:, 1]
        auc = float(roc_auc_score(y_validation, probs))
        converged = not any(isinstance(m.message, ConvergenceWarning) for m in messages)
        trials.append({"params": params, "validation_roc_auc": auc, "converged": converged})
        if converged and auc > best_score:
            best_model, best_score, best_params = model, auc, params
    if best_model is None:
        raise AnalysisError("所有候选模型均未收敛", "TRAINING_FAILED")
    probabilities = best_model.predict_proba(x_validation)[:, 1]
    threshold = choose_threshold(y_validation, probabilities)
    return best_model, {"algorithm": name, "params": best_params, "trials": trials, "threshold": threshold,
                        "selection": "验证集 ROC-AUC 最大；并列取网格首项；锁定后验证 F1 选择阈值，并列取较大阈值",
                        "validation": classification_metrics(y_validation, probabilities, threshold),
                        "fit_and_select_seconds": time.perf_counter() - start}


def cluster_metrics(x: np.ndarray, labels: np.ndarray) -> dict:
    retained = labels != -1
    clean_x, clean_labels = x[retained], labels[retained]
    n_clusters = len(set(clean_labels.tolist()))
    metrics = {"clusters": n_clusters, "noise_count": int(np.sum(~retained)), "noise_rate": float(np.mean(~retained)),
               "silhouette": None, "calinski_harabasz": None, "davies_bouldin": None,
               "metric_population": "非噪声用户；silhouette 最多固定随机抽样 2000 人", "metric_sample_count": min(2000, len(clean_x)), "unavailable_reason": None}
    if n_clusters < 2 or n_clusters >= len(clean_x):
        metrics["unavailable_reason"] = "非噪声群数不足 2 或每人单独成群；聚类质量指标不适用"
        return metrics
    # Deterministic stratification retains every label when possible.
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(clean_x), min(2000, len(clean_x)), replace=False)
    sx, sl = clean_x[chosen], clean_labels[chosen]
    if 1 < len(set(sl.tolist())) < len(sl):
        metrics["silhouette"] = float(silhouette_score(sx, sl))
    else:
        metrics["silhouette_unavailable_reason"] = "固定样本未包含至少两个有效群"
    metrics["calinski_harabasz"] = float(calinski_harabasz_score(clean_x, clean_labels))
    metrics["davies_bouldin"] = float(davies_bouldin_score(clean_x, clean_labels))
    return metrics


def fit_cluster(name: str, x: np.ndarray, config: dict):
    start = time.perf_counter()
    if name == "kmeans":
        if config["n_clusters"] >= len(x):
            raise AnalysisError("群数必须小于历史充足用户数", "INVALID_INPUT")
        params = {"n_clusters": config["n_clusters"], "n_init": 10, "random_state": 42, "max_iter": 300}
        model = KMeans(**params)
    elif name == "dbscan":
        params = {"eps": config["eps"], "min_samples": config["min_samples"], "metric": "euclidean", "n_jobs": 1}
        model = DBSCAN(**params)
    else:
        raise AnalysisError("未登记的聚类工具", "INVALID_INPUT")
    labels = model.fit_predict(x)
    elapsed = time.perf_counter() - start
    result = {"algorithm": name, "params": params, "metrics": cluster_metrics(x, labels), "fit_seconds": elapsed, "input_bytes": int(x.nbytes)}
    return model, labels, result


def fit_reducer(name: str, x: np.ndarray, config: dict):
    if name not in REDUCERS:
        raise AnalysisError("未登记的降维工具", "INVALID_INPUT")
    if not np.isfinite(x).all() or float(np.var(x, axis=0).sum()) < 1e-15:
        raise AnalysisError("画像缺少有效变化，无法计算解释方差或降维对照", "INSUFFICIENT_VARIATION")
    start = time.perf_counter()
    limit = min(x.shape)
    requested = config.get("n_components")
    if requested is not None and requested > limit:
        raise AnalysisError(f"目标维数大于可用秩上限 {limit}", "INVALID_INPUT")
    # Probe the full spectrum on training profiles to select a retained prefix.
    constructor = PCA if name == "pca" else TruncatedSVD
    params = {"n_components": limit, "svd_solver": "full"} if name == "pca" else {"n_components": limit, "algorithm": "randomized", "n_iter": 7, "random_state": 42}
    probe = constructor(**params).fit(x)
    cumulative = np.cumsum(probe.explained_variance_ratio_)
    k = requested or min(int(np.searchsorted(cumulative, config["retention"]) + 1), limit)
    k = max(2, k)
    params["n_components"] = k
    model = constructor(**params).fit(x)
    coordinates = model.transform(x)
    # A separate two-dimensional projection is explicit when analysis uses >2D.
    visual_params = {**params, "n_components": 2}
    visual_model = constructor(**visual_params).fit(x) if k != 2 else model
    visual = visual_model.transform(x)
    reconstructed = model.inverse_transform(coordinates)
    total_energy = float(np.sum(x * x))
    variance = float(np.sum(model.explained_variance_ratio_))
    info = {"algorithm": name, "params": params, "original_dimensions": x.shape[1], "dimensions": k,
            "requested_retention": config.get("retention"), "explained_variance_ratio": variance,
            "retention_met": None if config.get("retention") is None else variance + 1e-9 >= config["retention"],
            "component_variance_ratios": model.explained_variance_ratio_.tolist(),
            "reconstruction_mse": float(np.mean((x - reconstructed) ** 2)),
            "retained_energy": 1 - float(np.sum((x - reconstructed) ** 2)) / total_energy if total_energy else None,
            "projection_2d_variance_ratio": float(np.sum(visual_model.explained_variance_ratio_)),
            "resources": {"fit_transform_seconds": time.perf_counter() - start, "input_bytes": int(x.nbytes), "output_bytes": int(coordinates.nbytes),
                          "byte_ratio": float(coordinates.nbytes / x.nbytes), "note": "数组实际字节数；不等同进程峰值内存。耗时含选维探测和二维投影"}}
    return {"model": model, "visual_model": visual_model}, coordinates, visual, info


def compare_clusters(before: np.ndarray, after: np.ndarray) -> dict:
    both = (before != -1) & (after != -1)
    return {"adjusted_rand_including_noise": float(adjusted_rand_score(before, after)),
            "adjusted_rand_non_noise": float(adjusted_rand_score(before[both], after[both])) if np.sum(both) > 1 else None,
            "non_noise_overlap": int(np.sum(both)), "note": "ARI 比较标签一致性；不代表语义真实性或因果关系"}
