from __future__ import annotations

import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from pydantic import ValidationError

from ..config import Settings
from ..db import TaskStore
from ..pipeline import hash_file
from .algorithms import CLASSIFIERS, CLUSTERERS, REDUCERS, TOOL_REGISTRY
from .data import AnalysisError, read_json
from .schemas import AgentRequest, AnalysisCreate, ClusterRequest, PredictionRequest, ReductionRequest
from .storage import AnalysisStore
from .training import run_training
from .variants import variant

TOOLS = {
    "predict_high_score_lr": "logistic_regression", "predict_high_score_tree": "decision_tree",
    "cluster_users_kmeans": "kmeans", "cluster_users_dbscan": "dbscan",
    "reduce_users_pca": "pca", "reduce_users_svd": "truncated_svd",
}


class AnalysisService:
    def __init__(self, settings: Settings, governance_store: TaskStore):
        self.settings = settings
        self.governance_store = governance_store
        self.root = settings.artifact_dir / "analysis"
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = AnalysisStore(settings.state_db.parent / "analysis.db")
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")

    def source_directory(self, source_id: str) -> Path:
        if source_id == "packaged-iteration1":
            directory = self.settings.iteration1_dir
        else:
            try:
                row = self.governance_store.get(source_id)
            except KeyError as exc:
                raise AnalysisError("迭代一数据来源尚未登记", "DATA_UNAVAILABLE") from exc
            if row["status"] != "SUCCEEDED" or not row["result_path"]:
                raise AnalysisError("迭代一任务尚未成功完成", "DATA_UNAVAILABLE")
            directory = Path(row["result_path"]).parent
        if not directory.is_dir():
            raise AnalysisError("迭代一结果目录不可用，请运行治理任务或配置 ITERATION1_RESULTS_DIR")
        return directory

    def sources(self) -> list[dict]:
        result = []
        ids = ["packaged-iteration1", *[row["task_id"] for row in self.governance_store.list() if row["status"] == "SUCCEEDED"]]
        for source_id in ids:
            try:
                path = self.source_directory(source_id)
                manifest = read_json(path / "manifest.json")
                result.append({"source_id": source_id, "status": "REGISTERED", "clean_version": manifest.get("clean_version"), "t1": manifest.get("t1"), "t2": manifest.get("t2"), "note": "提交任务时执行全量哈希、外键和切分核验"})
            except AnalysisError as exc:
                result.append({"source_id": source_id, "status": exc.status, "reason": str(exc)})
        return result

    def create(self, request: AnalysisCreate, asynchronous: bool = True) -> dict:
        self.source_directory(request.source_id)
        run_id = str(uuid.uuid4())
        row = self.store.create(run_id, request.model_dump())
        if asynchronous:
            self.executor.submit(self.run, run_id)
        else:
            self.run(run_id)
            row = self.store.get(run_id)
        return self.public_run(row)

    @staticmethod
    def public_run(row: dict) -> dict:
        return {key: value for key, value in row.items() if key != "report_path"}

    def run(self, run_id: str):
        row = self.store.get(run_id)
        try:
            directory = self.source_directory(row["request"]["source_id"])
            report = run_training(directory, row["request"]["source_id"], row["request"], self.root / run_id, lambda **kw: self.store.update(run_id, **kw))
            self.store.update(run_id, status="SUCCEEDED", phase="SUCCEEDED", progress=100, report_path=str((self.root / run_id / "report.json").resolve()), analysis_version=report["analysis_version"], clean_version=report["versions"]["clean_version"],
                              manifest_sha256=hash_file(self.root / run_id / "manifest.json"), archive_sha256=hash_file(self.root / run_id / "analysis-results.zip"))
        except Exception as exc:
            # Keep the last successful/active phase for an actionable failure explanation.
            self.store.update(run_id, status="FAILED", error=str(exc)[-5000:], error_code=exc.status if isinstance(exc, AnalysisError) else "EXECUTION_FAILED")

    def directory(self, run_id: str) -> Path:
        row = self.store.get(run_id)
        if row["status"] != "SUCCEEDED" or not row["report_path"]:
            raise AnalysisError(f"分析未完成：{row['status']}，环节 {row['phase']}。{row.get('error') or ''}", "NOT_COMPLETED")
        directory = Path(row["report_path"]).parent.resolve()
        if directory.parent != self.root.resolve():
            raise AnalysisError("登记产物目录超出分析仓库", "VERSION_MISMATCH")
        manifest = directory / "manifest.json"
        if not manifest.is_file():
            raise AnalysisError("分析 manifest 缺失", "DATA_UNAVAILABLE")
        if not row.get("manifest_sha256") or hash_file(manifest) != row["manifest_sha256"]:
            raise AnalysisError("分析 manifest 哈希未登记或不一致，请重新执行任务", "VERSION_MISMATCH")
        return directory

    def verified_file(self, run_id: str, name: str) -> Path:
        directory = self.directory(run_id)
        manifest = read_json(directory / "manifest.json")
        if name not in manifest.get("files_sha256", {}):
            raise AnalysisError("产物未登记或不可下载", "NOT_FOUND")
        path = directory / name
        if not path.is_file():
            raise AnalysisError(f"产物缺失：{name}", "MODEL_UNAVAILABLE" if name.endswith(".joblib") else "DATA_UNAVAILABLE")
        if hash_file(path) != manifest["files_sha256"][name]:
            raise AnalysisError(f"产物哈希不一致：{name}", "VERSION_MISMATCH")
        return path

    def report(self, run_id: str) -> dict:
        report = read_json(self.verified_file(run_id, "report.json"))
        manifest = read_json(self.directory(run_id) / "manifest.json")
        if report["analysis_version"] != manifest.get("analysis_version") or report["versions"] != manifest.get("versions") or report["analysis_version"] != self.store.get(run_id).get("analysis_version"):
            raise AnalysisError("分析报告与模型登记版本不一致", "VERSION_MISMATCH")
        return report

    def bundle(self, run_id: str, name: str, report: dict):
        # Only hashes registered by our own training worker may be deserialized.
        path = self.verified_file(run_id, f"{name}.joblib")
        try:
            bundle = joblib.load(path)
        except Exception as exc:
            raise AnalysisError(f"模型无法加载：{name}，请检查依赖版本或重新训练", "MODEL_UNAVAILABLE") from exc
        if bundle["versions"] != report["versions"]:
            raise AnalysisError("模型与分析数据版本不一致", "VERSION_MISMATCH")
        return bundle

    def predict(self, run_id: str, request: PredictionRequest) -> dict:
        started = time.perf_counter()
        report = self.report(run_id)
        if request.as_of <= report["versions"]["t2"]:
            raise AnalysisError("公开预测时点必须晚于 T2；训练期和验证期只用于离线评价", "INVALID_TIME")
        shared = self.bundle(run_id, "features", report)
        uid, mid = request.user_id, request.movie_id
        if uid not in shared["users"] or mid not in shared["movies"]:
            raise AnalysisError("未知 UserID 或 MovieID；缺少必要实体属性", "UNKNOWN_ENTITY")
        values, evidence = shared["history"].values(uid, mid)
        encoder = shared["encoder"]
        warnings = ["历史与画像冻结于 T1；概率未经校准；该输出不是推荐结果"]
        if evidence["user_history_count"] == 0:
            warnings.append("用户冷启动：无训练期评分，均分回退到训练全局均分")
        elif evidence["user_history_count"] < 5:
            warnings.append("用户训练历史不足 5 条，个体统计不稳定")
        if evidence["movie_history_count"] == 0:
            warnings.append("电影冷启动：无训练期评分，均分回退且次数为 0")
        row = shared["users"][uid]
        for value, vocabulary in zip((row["Gender"], row["Occupation"]), encoder.categories.categories_):
            if value not in vocabulary:
                warnings.append(f"训练未见类别 {value}，相应独热块为 0")
        unknown_genres = set(shared["movies"][mid]["Genres"].split("|")) - set(encoder.genres.classes_)
        if unknown_genres:
            warnings.append("训练未见电影类型已过滤：" + ",".join(sorted(unknown_genres)))
        results = []
        names = [request.algorithm] if request.algorithm else CLASSIFIERS
        for name in names:
            bundle = self.bundle(run_id, name, report)
            x = encoder.transform(np.array([[uid, mid]]), np.asarray([values], dtype=np.float32), name == "logistic_regression")
            index = int(np.where(bundle["model"].classes_ == 1)[0][0])
            probability = float(bundle["model"].predict_proba(x)[0, index])
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise AnalysisError("模型返回非法概率", "PREDICTION_FAILED")
            saved = report["classification"][name]
            threshold = request.threshold if request.threshold is not None else bundle["threshold"]
            results.append({"algorithm": name, "probability": probability, "label": int(probability >= threshold), "threshold_used": threshold,
                            "threshold_source": "request" if request.threshold is not None else "validation_selected", "model_version": saved["model_version"],
                            "params": bundle["params"], "evaluation_at_saved_threshold": saved["test"], "validation": saved["validation"],
                            "evaluation_note": "展示的 F1 对应保存阈值；自定阈值不重新评价或调参", "versions": report["versions"]})
        response = {"status": "AVAILABLE", "kind": "classification", "user_id": uid, "movie_id": mid, "as_of": request.as_of,
                    "snapshot_cutoff": report["versions"]["t1"], "user_cold_start": evidence["user_history_count"] == 0,
                    "movie_cold_start": evidence["movie_history_count"] == 0, "history_evidence": evidence,
                    "semantic_features": {"Gender": row["Gender"], "Occupation": row["Occupation"], "Genres": shared["movies"][mid]["Genres"].split("|"), "user_prior_mean": values[0], "movie_prior_mean": values[1], "movie_prior_count": values[2]},
                    "warnings": warnings, "results": results}
        self.store.log_call(run_id, {"tools": [next(tool for tool, algorithm in TOOLS.items() if algorithm == name) for name in names], "input": request.model_dump(), "elapsed_seconds": time.perf_counter() - started, "versions": report["versions"], "results": results})
        return response

    def populations(self, run_id: str, requested: list[int]) -> tuple[list[dict], list[dict]]:
        profiles_path = self.verified_file(run_id, "profiles.jsonl")
        with profiles_path.open(encoding="utf-8") as handle:
            profiles = [json.loads(line) for line in handle]
        selected = set(requested)
        known = {row["user_id"] for row in profiles}
        unknown = selected - known
        rows = [row for row in profiles if not selected or row["user_id"] in selected]
        unavailable = [{"user_id": uid, "status": "UNKNOWN_ENTITY", "reason": "用户不在清洗主表"} for uid in sorted(unknown)]
        unavailable += [row for row in rows if row["status"] != "AVAILABLE"]
        return [row for row in rows if row["status"] == "AVAILABLE"], unavailable

    def clusters(self, run_id: str, request: ClusterRequest) -> dict:
        report = self.report(run_id)
        profiles, unavailable = self.populations(run_id, request.user_ids)
        ids = {row["user_id"] for row in profiles}
        if ids and (request.refit_subset or any(getattr(request, key) is not None for key in ("n_clusters", "eps", "min_samples"))):
            results = variant(self, run_id, request, "clustering", report, profiles)
            self.store.log_call(run_id, {"kind": "clustering_variant", "input": request.model_dump(), "versions": [row["model_version"] for row in results]})
            return {"status": "AVAILABLE", "kind": "clustering", "population": results[0]["population"], "profiles": profiles, "unavailable": unavailable, "results": results}
        results = []
        for name in ([request.algorithm] if request.algorithm else CLUSTERERS):
            bundle = self.bundle(run_id, name, report)
            result = report["clustering"][name]
            results.append({**result, "versions": report["versions"], "memberships": [{"user_id": int(uid), "cluster_id": int(label), "noise": int(label) == -1} for uid, label in zip(bundle["user_ids"], bundle["labels"]) if int(uid) in ids]})
        self.store.log_call(run_id, {"kind": "clustering", "algorithms": [r["algorithm"] for r in results], "input": request.model_dump(), "versions": report["versions"]})
        return {"status": "AVAILABLE" if ids else "NO_ELIGIBLE_USERS", "kind": "clustering", "population": "全体训练期历史充足用户拟合的登记群体；输入集合用于筛选成员，指标是全体口径", "profiles": profiles, "unavailable": unavailable, "results": results}

    def reductions(self, run_id: str, request: ReductionRequest) -> dict:
        report = self.report(run_id)
        profiles, unavailable = self.populations(run_id, request.user_ids)
        ids = {row["user_id"] for row in profiles}
        if ids and (request.refit_subset or any(getattr(request, key) is not None for key in ("n_clusters", "eps", "min_samples", "n_components", "retention", "comparison_clusterer"))):
            results = variant(self, run_id, request, "reduction", report, profiles)
            self.store.log_call(run_id, {"kind": "reduction_variant", "input": request.model_dump(), "versions": [row["model_version"] for row in results]})
            return {"status": "AVAILABLE", "kind": "reduction", "population": results[0]["population"], "unavailable": unavailable, "results": results}
        results = []
        for name in ([request.algorithm] if request.algorithm else REDUCERS):
            bundle = self.bundle(run_id, name, report)
            result = report["reduction"][name]
            coordinates = [{"user_id": int(uid), "x": float(point[0]), "y": float(point[1]), "components": coordinate.tolist(), "cluster_id": int(label), "noise": int(label) == -1} for uid, point, coordinate, label in zip(bundle["user_ids"], bundle["visual"], bundle["coordinates"], bundle["labels"]) if int(uid) in ids]
            results.append({**result, "versions": report["versions"], "coordinates": coordinates})
        self.store.log_call(run_id, {"kind": "reduction", "algorithms": [r["algorithm"] for r in results], "input": request.model_dump(), "versions": report["versions"]})
        return {"status": "AVAILABLE" if ids else "NO_ELIGIBLE_USERS", "kind": "reduction", "population": "训练期画像全体拟合；筛选坐标不改变全体评价。二维图与实际压缩维数分别记录", "unavailable": unavailable, "results": results}

    def call_tool(self, run_id: str, tool: str, payload: dict):
        name = TOOLS.get(tool)
        if name is None:
            raise AnalysisError("工具尚未登记", "NOT_FOUND")
        if payload.get("algorithm") not in (None, name):
            raise AnalysisError("算法参数与所调用工具不一致", "INVALID_INPUT")
        args = {**payload, "algorithm": name}
        try:
            if name in CLASSIFIERS:
                return self.predict(run_id, PredictionRequest(**args))
            if name in CLUSTERERS:
                return self.clusters(run_id, ClusterRequest(**args))
            return self.reductions(run_id, ReductionRequest(**args))
        except ValidationError as exc:
            raise AnalysisError(str(exc), "INVALID_INPUT") from exc

    def ask(self, run_id: str, request: AgentRequest) -> dict:
        question = request.question.lower()
        algorithm = request.algorithm
        matched = []
        if algorithm is None:
            aliases = {"logistic_regression": ("逻辑回归", "logistic", " lr"), "decision_tree": ("决策树", "decision_tree"), "kmeans": ("k-means", "kmeans", "k 均值", "k均值"), "dbscan": ("dbscan", "密度聚类"), "pca": ("pca", "主成分"), "truncated_svd": ("svd", "奇异值")}
            matched = [name for name, words in aliases.items() if any(word in question for word in words)]
            if len(matched) == 1:
                algorithm = matched[0]
        uid, mid = request.user_id, request.movie_id
        if uid is None:
            match = re.search(r"(?:用户|user)\s*(?:id)?\s*[:：=]?\s*(\d+)", question)
            if match:
                uid = int(match[1])
        if mid is None:
            match = re.search(r"(?:电影|movie)\s*(?:id)?\s*[:：=]?\s*(\d+)", question)
            if match:
                mid = int(match[1])
        selected_users = request.user_ids or ([uid] if uid is not None else [])
        overrides = {key: getattr(request, key) for key in ("n_clusters", "eps", "min_samples", "refit_subset") if getattr(request, key) is not None}
        for key, pattern in (("n_clusters", r"(?:n_clusters|群数)\s*[:=：]\s*([+-]?\d+)"), ("eps", r"eps\s*[:=：]\s*([+-]?[\d.]+)"), ("min_samples", r"min_samples\s*[:=：]\s*([+-]?\d+)")):
            match = re.search(pattern, question)
            if match and key not in request.model_fields_set:
                try:
                    overrides[key] = float(match[1]) if key == "eps" else int(match[1])
                except ValueError as exc:
                    raise AnalysisError(f"无法解析参数 {key}={match[1]}", "INVALID_INPUT") from exc
        try:
            if algorithm in REDUCERS or (matched and set(matched) <= set(REDUCERS)) or any(w in question for w in ("降维", "压缩", "坐标", "二维")):
                if algorithm and algorithm not in REDUCERS:
                    raise AnalysisError("降维问题指定了其他类型算法，请在训练配置中指定聚类对照工具", "INVALID_INPUT")
                reduction_overrides = {key: getattr(request, key) for key in ("n_components", "retention", "comparison_clusterer") if getattr(request, key) is not None}
                match = re.search(r"(?:降到|压缩到|目标维数\s*[:=：]?)\s*(\d+)\s*维?", question)
                if match and "n_components" not in request.model_fields_set:
                    reduction_overrides["n_components"] = int(match[1])
                result = self.reductions(run_id, ReductionRequest(user_ids=selected_users, algorithm=algorithm, **overrides, **reduction_overrides))
            elif algorithm in CLUSTERERS or (matched and set(matched) <= set(CLUSTERERS)) or any(w in question for w in ("聚类", "分群", "群体", "偏好群")):
                if algorithm and algorithm not in CLUSTERERS:
                    raise AnalysisError("聚类问题与算法类型不一致", "INVALID_INPUT")
                result = self.clusters(run_id, ClusterRequest(user_ids=selected_users, algorithm=algorithm, **overrides))
            elif algorithm in CLASSIFIERS or any(w in question for w in ("预测", "高分", "分类", "概率")):
                if uid is None or mid is None:
                    return {"status": "NEEDS_INPUT", "answer": "分类预测需要 UserID 和 MovieID；可在问题中写“用户 1 对电影 2 会给高分吗，比较分类预测”。", "tools_called": []}
                result = self.predict(run_id, PredictionRequest(user_id=uid, movie_id=mid, as_of=request.as_of or int(datetime.now(timezone.utc).timestamp()), algorithm=algorithm, threshold=request.threshold))
            elif any(w in question for w in ("局限", "限制", "无法", "未验证", "问题", "风险")):
                report = self.report(run_id)
                return {"status": "AVAILABLE", "kind": "evidence", "answer": "\n".join(report["limitations"]), "evidence": {"analysis_version": report["analysis_version"], "limitations": report["limitations"]}, "tools_called": ["query_analysis_evidence"]}
            elif any(w in question for w in ("比较", "对照", "指标", "结果", "模型", "版本", "时间", "t1", "t2", "证据", "报告")):
                report = self.report(run_id)
                return {"status": "AVAILABLE", "kind": "evidence", "answer": "以下为登记任务实际结果。分类指标来自锁定参数后的测试；聚类和降维指标描述训练期画像。", "evidence": report, "tools_called": ["query_analysis_evidence"]}
            else:
                return {"status": "UNSUPPORTED_REQUEST", "answer": "可查询高分预测、用户聚类、画像降维、实验对照、版本和局限。请提供所需 ID；系统不会生成推测结果。", "tools_called": []}
        except ValidationError as exc:
            raise AnalysisError(str(exc), "INVALID_INPUT") from exc
        called = [next(tool for tool, name in TOOLS.items() if name == row["algorithm"]) for row in result["results"]]
        return {**result, "answer": "已调用登记工具，以下数据均来自实际模型与分析产物。", "mode": "offline-grounded-tools", "tools_called": called}
