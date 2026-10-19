"""Independently reconcile full input, registered artifacts and test predictions.

This script reads state without initializing/recovering either task store.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from app.config import settings
from app.pipeline import hash_file


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--write-docs", action="store_true")
    args = parser.parse_args()
    db_path = (settings.state_db.parent / "analysis.db").resolve()
    with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True) as db:
        rows = [json.loads(row[0]) for row in db.execute("SELECT payload FROM analysis_runs")]
    candidates = [row for row in rows if row["status"] == "SUCCEEDED" and (args.run_id is None or row["run_id"] == args.run_id)]
    if not candidates:
        raise RuntimeError("没有可复核的成功任务")
    row = max(candidates, key=lambda r: r["created_at"])
    directory = Path(row["report_path"]).parent
    checks = {}

    def require(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    require("manifest_registered_sha256", hash_file(directory / "manifest.json") == row.get("manifest_sha256"))
    require("archive_registered_sha256", hash_file(directory / "analysis-results.zip") == row.get("archive_sha256"))
    manifest = read_json(directory / "manifest.json")
    for name, expected in manifest["files_sha256"].items():
        require(f"artifact_hash:{name}", hash_file(directory / name) == expected)
    report = read_json(directory / "report.json")
    require("analysis_version_binding", report["analysis_version"] == row["analysis_version"] == manifest["analysis_version"])
    require("code_matches_run", all(hash_file(ROOT / "backend/app/analysis" / name) == value for name, value in report["code_sha256"].items()))
    source_id = row["request"]["source_id"]
    if source_id == "packaged-iteration1":
        source = settings.iteration1_dir
    else:
        with sqlite3.connect(f"file:{settings.state_db.resolve().as_posix()}?mode=ro", uri=True) as db:
            source_row = db.execute("SELECT result_path FROM tasks WHERE task_id=?", (source_id,)).fetchone()
        source = Path(source_row[0]).parent
    source_manifest = read_json(directory / "source-manifest.json")
    for name, expected in source_manifest["clean_sha256"].items():
        require(f"input_hash:{name}", hash_file(source / name) == expected)
    with (source / "ratings.tsv").open(encoding="utf-8", newline="") as handle:
        records = [tuple(int(item[name]) for name in ("UserID", "MovieID", "Rating", "Timestamp")) for item in csv.DictReader(handle, delimiter="\t")]
    records.sort(key=lambda event: event[3])
    t1, t2 = report["versions"]["t1"], report["versions"]["t2"]
    train = [event for event in records if event[3] <= t1]
    validation = [event for event in records if t1 < event[3] <= t2]
    test = [event for event in records if event[3] > t2]
    require("full_time_split_counts", {"train": len(train), "validation": len(validation), "test": len(test)} == report["time_split"]["counts"])
    for name, population in (("train", train), ("validation", validation), ("test", test)):
        require(f"positive_count:{name}", sum(event[2] >= 4 for event in population) == report["population"][name]["positive"])
    locks = read_json(directory / "selection-lock.json")
    metrics = {}
    for name in ("logistic_regression", "decision_tree"):
        saved = report["classification"][name]
        require(f"selection_lock:{name}", all(locks[name][key] == saved[key] for key in ("params", "threshold", "validation")))
        with (directory / f"predictions-{name}.tsv").open(encoding="utf-8", newline="") as handle:
            predictions = list(csv.DictReader(handle, delimiter="\t"))
        require(f"prediction_count:{name}", len(predictions) == len(test))
        require(f"prediction_event_order_and_labels:{name}", all((int(p["UserID"]), int(p["MovieID"]), int(p["Timestamp"]), int(p["Label"])) == (e[0], e[1], e[3], int(e[2] >= 4)) for p, e in zip(predictions, test)))
        y = np.array([int(p["Label"]) for p in predictions])
        probabilities = np.array([float(p["Probability"]) for p in predictions])
        predicted = probabilities >= saved["threshold"]
        require(f"finite_probabilities:{name}", np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all())
        require(f"prediction_threshold:{name}", all(int(p["Prediction"]) == int(label) for p, label in zip(predictions, predicted)))
        tn, fp = int(np.sum((y == 0) & ~predicted)), int(np.sum((y == 0) & predicted))
        fn, tp = int(np.sum((y == 1) & ~predicted)), int(np.sum((y == 1) & predicted))
        f1 = 2 * tp / (2 * tp + fp + fn)
        auc = float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None
        require(f"test_f1_recomputed:{name}", abs(f1 - saved["test"]["f1"]) < 1e-12)
        require(f"test_auc_recomputed:{name}", saved["test"]["roc_auc"] is None if auc is None else abs(auc - saved["test"]["roc_auc"]) < 1e-12)
        require(f"confusion_matrix:{name}", [[tn, fp], [fn, tp]] == saved["test"]["confusion_matrix"])
        model = joblib.load(directory / f"{name}.joblib")
        require(f"model_binding:{name}", model["versions"] == report["versions"] and model["threshold"] == saved["threshold"] and model["params"] == saved["params"])
        metrics[name] = {"f1": f1, "roc_auc": auc, "threshold": saved["threshold"], "model_version": saved["model_version"]}
    counts = Counter(event[0] for event in train)
    training_movies = Counter(event[1] for event in train)
    shared = joblib.load(directory / "features.joblib")
    require("snapshot_cutoff_counts", shared["history"].count == len(train) and shared["history"].count == sum(value[1] for value in shared["history"].users.values()))
    require("snapshot_users_only_train", {uid: value[1] for uid, value in shared["history"].users.items()} == dict(counts))
    require("snapshot_movies_only_train", {mid: value[1] for mid, value in shared["history"].movies.items()} == dict(training_movies))
    with (directory / "profiles.jsonl").open(encoding="utf-8") as handle:
        profiles = [json.loads(line) for line in handle]
    require("profile_history_counts_and_cutoff", all(profile["history_count"] == counts.get(profile["user_id"], 0) and profile["cutoff"] == t1 for profile in profiles))
    eligible = {uid for uid, n in counts.items() if n >= report["config"]["min_history"]}
    require("eligible_user_population", {p["user_id"] for p in profiles if p["status"] == "AVAILABLE"} == eligible)
    with (directory / "memberships.jsonl").open(encoding="utf-8") as handle:
        memberships = [json.loads(line) for line in handle]
    for name in ("kmeans", "dbscan"):
        population = [p for p in memberships if p["algorithm"] == name]
        require(f"membership_coverage:{name}", len(population) == len(eligible) and {p["user_id"] for p in population} == eligible)
        require(f"noise_flags:{name}", all(p["noise"] == (p["cluster_id"] == -1) for p in population))
    for name in ("pca", "truncated_svd"):
        with (directory / f"coordinates-{name}.tsv").open(encoding="utf-8", newline="") as handle:
            coordinates = list(csv.DictReader(handle, delimiter="\t"))
        require(f"coordinate_coverage:{name}", len(coordinates) == len(eligible) and {int(p["UserID"]) for p in coordinates} == eligible)
        require(f"coordinate_dimensions:{name}", len([key for key in coordinates[0] if key.startswith("Component")]) == report["reduction"][name]["dimensions"])
    evidence = {"verified_at": datetime.now(timezone.utc).isoformat(), "run_id": row["run_id"], "analysis_version": report["analysis_version"], "checks_passed": len(checks), "checks": checks,
                "counts": report["time_split"]["counts"], "classification_test": metrics, "eligible_users": len(eligible), "notes": ["复核未重新选择参数、阈值或模型；只核对已保存的最终测试事件与概率", "本轮是单机真实全量训练，不是新 YARN 集群验收"]}
    if args.write_docs:
        docs = ROOT / "docs"
        (docs / "iteration2-results.json").write_text(json.dumps({"run_id": row["run_id"], **report}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (docs / "iteration2-verification.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        text = (directory / "report.md").read_text(encoding="utf-8")
        text += f"\n\n## 本次实验与复核\n\n- 运行标识：`{row['run_id']}`\n- 生成时间：{report['generated_at']}\n- 全量耗时：{report['execution']['total_seconds']:.2f} 秒\n- 历史充足画像：{len(eligible):,} 位用户\n- 自动复核：{len(checks)} 项检查通过；证据见 iteration2-verification.json。\n- 完整参数、依赖、代码哈希、分组与资源数据见 iteration2-results.json。\n- 产物目录：`artifacts/analysis/{row['run_id']}/`；模型与运行数据不加入 Git。\n"
        baseline = report["baselines"]["test_all_positive"]["f1"]
        text += f"\n## 实际结果解释\n\n两种分类器的测试 F1 分别为 {metrics['logistic_regression']['f1']:.4f} 和 {metrics['decision_tree']['f1']:.4f}，高于全预测正类基线 {baseline:.4f}。这只能描述本次固定时间切分，不能据此证明当下线上推荐效果。逻辑回归的最优 C 为 {report['classification']['logistic_regression']['params']['C']}，决策树参数为 {report['classification']['decision_tree']['params']}，均由验证集选择。\n\n"
        dbscan = report["clustering"]["dbscan"]["metrics"]
        text += f"DBSCAN 噪声率为 {dbscan['noise_rate']:.2%}，轮廓系数只使用剩余非噪声用户，不能与覆盖全部用户的 K-Means 直接判定优劣。{report['profiles']['insufficient_history_users']:,} 位历史不足用户不生成群体或坐标。\n\n"
        for name, reduced in report["reduction"].items():
            comparison = reduced["comparison"]
            before = comparison['original']['silhouette']
            after = comparison['reduced']['silhouette']
            before_text = "不适用" if before is None else f"{before:.4f}"
            after_text = "不适用" if after is None else f"{after:.4f}"
            text += f"{name} 将 {reduced['original_dimensions']} 维压缩到 {reduced['dimensions']} 维，解释方差 {reduced['explained_variance_ratio']:.2%}；{comparison['algorithm']} 轮廓系数 {before_text} → {after_text}，标签 ARI {comparison['adjusted_rand_including_noise']:.4f}。\n\n"
        text += "耗时是本次机器上的实际单次测量，包含首次调用、库预热和调度影响，不构成稳定的加速比基准。PCA 与 SVD 使用相同的按标准差缩放画像；PCA 内部中心化而 SVD 不中心化，结果相近但不完全相同。\n"
        text += "\n## 算法选型确认\n\n2026-10-19 已确认按 K-Means、DBSCAN、PCA、截断 SVD 实现，沿用现有训练结果。上文课件范围备注保留原运行记录，不再表示实施选型待定；没有将未提供的 PPT 表述为已核验。\n"
        (docs / "iteration2-experiment.md").write_text(text, encoding="utf-8")
    print(json.dumps({key: value for key, value in evidence.items() if key != "checks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
