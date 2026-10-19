from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.analysis.algorithms import choose_threshold, classification_metrics, cluster_metrics, fit_reducer
from app.analysis.data import AnalysisError, load_dataset
from app.analysis.features import EventEncoder, History, make_profiles, temporal_numeric
from app.analysis.routes import create_router
from app.analysis.schemas import AnalysisConfig, AnalysisCreate, PredictionRequest
from app.analysis.service import AnalysisService, TOOLS
from app.analysis.storage import AnalysisStore
from app.config import Settings
from app.db import TaskStore
from app.pipeline import hash_file, hash_manifest


def fixture(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    user_rows = [[i, "F" if i % 2 else "M", 25, i % 4, "12345"] for i in range(1, 13)]
    user_rows.append([99, "F", 25, 20, "01234"])
    movie_rows = [[i, f"Movie {i} (2000)", "Action|Drama" if i % 2 else "Comedy"] for i in range(1, 16)]
    movie_rows.append([99, "Cold (2000)", "Sci-Fi"])
    rng = np.random.default_rng(42)
    ratings = [[int(rng.integers(1, 13)), int(rng.integers(1, 16)), int(rng.integers(1, 6)), i + 1] for i in range(1200)]
    ratings[-1] = [99, 99, 4, 1200]
    tables = {"users": (["UserID", "Gender", "Age", "Occupation", "Zip-code"], user_rows), "movies": (["MovieID", "Title", "Genres"], movie_rows), "ratings": (["UserID", "MovieID", "Rating", "Timestamp"], ratings)}
    for table, (header, records) in tables.items():
        with (directory / f"{table}.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(records)
    source_hashes = {f"{table}.dat": str(index) * 64 for index, table in enumerate(tables, 1)}
    clean_hashes = {f"{table}.tsv": hash_file(directory / f"{table}.tsv") for table in tables}
    data_version = "raw-" + hash_manifest(source_hashes)[:16]
    rule, scoring = "clean-rules-v1.0.0", "scoring-v1.0.0"
    clean_version = "clean-" + hash_manifest({"source": data_version, "rule": rule, "scoring": scoring, "files": clean_hashes})[:16]
    manifest = {"schema_version": "manifest-v1", "data_version": data_version, "clean_version": clean_version, "rule_version": rule, "scoring_version": scoring, "source_sha256": source_hashes, "clean_sha256": clean_hashes, "t1": 800, "t2": 1000}
    report = {**{key: manifest[key] for key in ("data_version", "clean_version", "rule_version", "scoring_version")}, "task_id": "fixture-governance", "versions": {"clean_sha256": clean_hashes, "source_sha256": source_hashes}, "time_split": {"t1": 800, "t2": 1000, "t1_utc": "1970-01-01T00:13:20Z", "t2_utc": "1970-01-01T00:16:40Z", "counts": {"train": 800, "validation": 200, "test": 200}}, "disposition": {table: {"cleaned": len(records)} for table, (_, records) in tables.items()}, "execution": {"engine": "test fixture", "verified_hadoop": False, "applications": []}}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return manifest


class TemporalSafetyTests(unittest.TestCase):
    def test_target_and_same_second_do_not_enter_history(self):
        events = np.array([[1, 1, 5, 10], [1, 2, 1, 10], [1, 3, 4, 11], [2, 1, 2, 12]])
        x, history = temporal_numeric(events, 11)
        np.testing.assert_array_equal(x[:2], [[3, 3, 0], [3, 3, 0]])
        np.testing.assert_array_equal(x[2], [3, 3, 0])
        self.assertEqual(history.count, 3)
        self.assertAlmostEqual(x[3, 0], 10 / 3, places=5)

    def test_future_labels_cannot_change_features_or_snapshot(self):
        events = np.array([[1, 1, 1, 1], [1, 2, 5, 2], [1, 1, 1, 3], [2, 2, 5, 4], [1, 1, 2, 5]])
        changed = events.copy()
        changed[events[:, 3] > 2, 2] = 4
        before, h1 = temporal_numeric(events, 2)
        after, h2 = temporal_numeric(changed, 2)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(h1, h2)
        np.testing.assert_array_equal(before[2], before[4])

    def test_timestamp_group_order_does_not_change_statistics(self):
        events = np.array([[1, 1, 5, 1], [1, 2, 1, 1], [1, 1, 4, 2]])
        x1, h1 = temporal_numeric(events, 2)
        x2, h2 = temporal_numeric(events[[1, 0, 2]], 2)
        np.testing.assert_array_equal(x1[[1, 0, 2]], x2)
        self.assertEqual(h1, h2)

    def test_unsorted_events_are_rejected(self):
        with self.assertRaises(AnalysisError):
            temporal_numeric(np.array([[1, 1, 5, 2], [1, 2, 1, 1]]), 2)

    def test_no_history_fallback_uses_available_global_mean(self):
        history = History()
        self.assertEqual(history.values(1, 1)[0], [3, 3, 0])
        history.update(2, 2, 5)
        self.assertEqual(history.values(1, 1)[0], [5, 5, 0])

    def test_threshold_tie_uses_higher_threshold(self):
        self.assertEqual(choose_threshold(np.array([0, 1]), np.array([0.1, 0.9])), 0.9)

    def test_single_class_metric_is_not_fabricated(self):
        metrics = classification_metrics(np.ones(5), np.full(5, 0.9), 0.5)
        self.assertIsNone(metrics["roc_auc"])
        self.assertIsNone(metrics["pr_auc"])
        self.assertIsNotNone(metrics["unavailable_reason"])

    def test_noise_and_single_cluster_metrics_mark_unavailable(self):
        x = np.eye(5)
        for labels in (np.full(5, -1), np.zeros(5), np.arange(5)):
            with self.subTest(labels=labels):
                metrics = cluster_metrics(x, labels)
                self.assertIsNone(metrics["silhouette"])
                self.assertIsNotNone(metrics["unavailable_reason"])

    def test_identical_profiles_fail_without_nan_coordinates(self):
        for name in ("pca", "truncated_svd"):
            with self.subTest(name=name), self.assertRaises(AnalysisError) as caught:
                fit_reducer(name, np.ones((10, 5)), AnalysisConfig(n_components=2).model_dump())
            self.assertEqual(caught.exception.status, "INSUFFICIENT_VARIATION")


class InputIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        fixture(self.directory)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_boundaries_and_all_input_records(self):
        data = load_dataset(self.directory, "fixture")
        self.assertEqual(int(np.sum(data.ratings[:, 3] <= data.t1)), 800)
        self.assertEqual(int(np.sum((data.ratings[:, 3] > data.t1) & (data.ratings[:, 3] <= data.t2))), 200)
        self.assertEqual(int(np.sum(data.ratings[:, 3] > data.t2)), 200)

    def test_modified_clean_file_is_rejected(self):
        with (self.directory / "ratings.tsv").open("a", encoding="utf-8") as handle:
            handle.write("1\t1\t5\t9999\n")
        with self.assertRaisesRegex(AnalysisError, "哈希"):
            load_dataset(self.directory, "fixture")

    def test_requested_version_is_enforced(self):
        with self.assertRaisesRegex(AnalysisError, "指定清洗版本"):
            load_dataset(self.directory, "fixture", "clean-wrong")

    def test_report_boundary_disagreement_is_rejected(self):
        path = self.directory / "report.json"
        report = json.loads(path.read_text())
        report["time_split"]["t2"] += 1
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(AnalysisError, "T1/T2"):
            load_dataset(self.directory, "fixture")

    def test_missing_report_fails_without_results(self):
        (self.directory / "report.json").unlink()
        with self.assertRaises(AnalysisError):
            load_dataset(self.directory, "fixture")

    def test_training_only_vocabulary_and_profiles(self):
        data = load_dataset(self.directory, "fixture")
        mask = data.ratings[:, 3] <= data.t1
        numeric, _ = temporal_numeric(data.ratings, data.t1)
        encoder = EventEncoder().fit(data, data.ratings[mask], numeric[mask])
        self.assertNotIn("20", encoder.categories.categories_[1])
        self.assertNotIn("Sci-Fi", encoder.genres.classes_)
        x = encoder.transform(np.array([[99, 99]]), np.array([[3, 3, 0]], dtype=np.float32), True)
        self.assertTrue(np.isfinite(x.data).all())
        records, uids, vectors, insufficient = make_profiles(data, 5)
        self.assertNotIn(99, uids)
        self.assertEqual(insufficient[0]["user_id"], 99)
        changed = data.ratings.copy()
        changed[~mask, 2] = 1
        data.ratings = changed
        np.testing.assert_array_equal(vectors, make_profiles(data, 5)[2])

    def test_reduction_honors_dimensions_and_retention(self):
        x = np.random.default_rng(42).normal(size=(30, 5))
        for name in ("pca", "truncated_svd"):
            with self.subTest(name=name):
                _, coordinates, visual, report = fit_reducer(name, x, AnalysisConfig(n_components=3).model_dump())
                self.assertEqual(coordinates.shape, (30, 3))
                self.assertEqual(visual.shape, (30, 2))
                self.assertEqual(report["dimensions"], 3)
                _, _, _, retained = fit_reducer(name, x, AnalysisConfig(retention=0.8).model_dump())
                self.assertTrue(retained["retention_met"])


class EndToEndAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        directory = cls.root / "input"
        fixture(directory)
        settings = Settings(data_dir=cls.root, artifact_dir=cls.root / "artifacts", state_db=cls.root / "state/tasks.db", iteration1_dir=directory, hadoop_mode="local")
        cls.service = AnalysisService(settings, TaskStore(settings.state_db))
        cls.training_run = cls.service.create(AnalysisCreate(config=AnalysisConfig(n_clusters=3)), asynchronous=False)
        if cls.training_run["status"] != "SUCCEEDED":
            raise AssertionError(cls.training_run)
        cls.run_id = cls.training_run["run_id"]
        cls.base = f"/api/analysis/runs/{cls.run_id}"
        app = FastAPI()
        app.include_router(create_router(cls.service))
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.service.executor.shutdown(wait=True)
        cls.temp.cleanup()

    def test_six_independent_tools_and_default_comparison(self):
        for tool, name in TOOLS.items():
            with self.subTest(tool=tool):
                payload = {"user_id": 1, "movie_id": 1, "as_of": 1001} if name in ("logistic_regression", "decision_tree") else {"user_ids": [1]}
                response = self.client.post(f"{self.base}/tools/{tool}", json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual([r["algorithm"] for r in response.json()["results"]], [name])
        result = self.client.post(f"{self.base}/predict", json={"user_id": 1, "movie_id": 1, "as_of": 1001}).json()
        self.assertEqual(len(result["results"]), 2)

    def test_real_probabilities_and_custom_threshold(self):
        response = self.client.post(f"{self.base}/predict", json={"user_id": 1, "movie_id": 1, "as_of": 1001, "algorithm": "logistic_regression", "threshold": 1})
        result = response.json()["results"][0]
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 1)
        self.assertEqual(result["label"], int(result["probability"] >= 1))
        self.assertEqual(result["threshold_used"], 1)
        self.assertTrue(result["model_version"].startswith("logistic_regression-"))

    def test_known_cold_entities_still_predict_with_warning(self):
        response = self.client.post(f"{self.base}/predict", json={"user_id": 99, "movie_id": 99, "as_of": 1001})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["user_cold_start"])
        self.assertTrue(result["movie_cold_start"])
        self.assertTrue(any("类型" in warning for warning in result["warnings"]))

    def test_unknown_entity_invalid_time_and_invalid_number(self):
        for payload, status in (({"user_id": 9999, "movie_id": 1, "as_of": 1001}, "UNKNOWN_ENTITY"), ({"user_id": 1, "movie_id": 1, "as_of": 1000}, "INVALID_TIME")):
            response = self.client.post(f"{self.base}/predict", json=payload)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["detail"]["status"], status)
        self.assertEqual(self.client.post(f"{self.base}/predict", json={"user_id": -1, "movie_id": 1, "as_of": 1001}).status_code, 422)

    def test_memberships_and_coordinates_never_invent_unknown_users(self):
        for endpoint in ("clusters", "reductions"):
            response = self.client.post(f"{self.base}/{endpoint}", json={"user_ids": [1, 99, 9999]})
            result = response.json()
            self.assertEqual({row["status"] for row in result["unavailable"]}, {"INSUFFICIENT_HISTORY", "UNKNOWN_ENTITY"})
            for row in result["results"]:
                items = row.get("memberships", row.get("coordinates"))
                self.assertEqual([item["user_id"] for item in items], [1])

    def test_agent_uses_tools_and_limitations_are_not_hallucinated(self):
        response = self.client.post(f"{self.base}/questions", json={"question": "预测用户 1 对电影 2 会给高分吗"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(set(response.json()["tools_called"]), {"predict_high_score_lr", "predict_high_score_tree"})
        response = self.client.post(f"{self.base}/questions", json={"question": "还有哪些问题无法验证？"})
        self.assertIn("PPT", response.json()["answer"])
        response = self.client.post(f"{self.base}/questions", json={"question": "明天天气如何？"})
        self.assertEqual(response.json()["status"], "UNSUPPORTED_REQUEST")
        self.assertEqual(response.json()["tools_called"], [])

    def test_agent_missing_ids_requests_input(self):
        result = self.client.post(f"{self.base}/questions", json={"question": "预测高分概率"}).json()
        self.assertEqual(result["status"], "NEEDS_INPUT")
        self.assertEqual(result["tools_called"], [])

    def test_parameter_overrides_and_subset_are_real_persisted_analyses(self):
        response = self.client.post(f"{self.base}/clusters", json={"algorithm": "kmeans", "n_clusters": 2, "user_ids": [1, 2, 3, 4, 5, 6], "refit_subset": True})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()["results"][0]
        self.assertEqual(result["metrics"]["clusters"], 2)
        self.assertEqual(result["fit_users"], 6)
        self.assertTrue(result["model_version"].startswith("variant-"))
        self.assertEqual(self.client.get(result["result_url"]).status_code, 200)
        response = self.client.post(f"{self.base}/reductions", json={"n_components": 2, "comparison_clusterer": "dbscan", "eps": 0.00001})
        self.assertEqual(response.status_code, 200, response.text)
        for row in response.json()["results"]:
            self.assertEqual(row["dimensions"], 2)
            self.assertEqual(row["comparison"]["algorithm"], "dbscan")
            self.assertIsNone(row["comparison"]["reduced"]["silhouette"])
            self.assertEqual(self.client.get(row["chart_url"]).status_code, 200)

    def test_natural_language_dimension_request_is_honored(self):
        response = self.client.post(f"{self.base}/questions", json={"question": "用 PCA 将画像压缩到 2 维，显示用户 1 坐标"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["results"][0]["dimensions"], 2)
        self.assertEqual(response.json()["tools_called"], ["reduce_users_pca"])

    def test_invalid_natural_language_parameters_are_not_silently_ignored(self):
        for question in ("DBSCAN 聚类 eps=2.0.0", "K-Means 聚类 群数=-1"):
            with self.subTest(question=question):
                response = self.client.post(f"{self.base}/questions", json={"question": question})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json()["detail"]["status"], "INVALID_INPUT")

    def test_report_predictions_and_download_are_actual_files(self):
        report = self.client.get(f"{self.base}/report").json()
        directory = self.service.directory(self.run_id)
        self.assertTrue((directory / "selection-lock.json").is_file())
        with (directory / "predictions-logistic_regression.tsv").open(encoding="utf-8") as handle:
            predictions = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(predictions), 200)
        y = np.array([int(row["Label"]) for row in predictions])
        p = np.array([float(row["Probability"]) for row in predictions])
        actual = classification_metrics(y, p, report["classification"]["logistic_regression"]["threshold"])
        self.assertEqual(actual, report["classification"]["logistic_regression"]["test"])
        self.assertEqual(self.client.get(f"{self.base}/download").status_code, 200)
        self.assertEqual(self.client.get(f"{self.base}/files/logistic_regression.joblib").status_code, 404)
        self.assertEqual(len(self.client.get(f"{self.base}/samples?kind=profiles&limit=3").json()["records"]), 3)

    def test_missing_or_tampered_model_fails_explicitly(self):
        directory = self.service.directory(self.run_id)
        path = directory / "decision_tree.joblib"
        content = path.read_bytes()
        try:
            path.unlink()
            response = self.client.post(f"{self.base}/predict", json={"user_id": 1, "movie_id": 1, "as_of": 1001, "algorithm": "decision_tree"})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["detail"]["status"], "MODEL_UNAVAILABLE")
            path.write_bytes(b"tampered")
            response = self.client.post(f"{self.base}/predict", json={"user_id": 1, "movie_id": 1, "as_of": 1001, "algorithm": "decision_tree"})
            self.assertEqual(response.json()["detail"]["status"], "VERSION_MISMATCH")
        finally:
            path.write_bytes(content)

    def test_restarted_store_marks_unfinished_tasks_and_preserves_phase(self):
        other = AnalysisStore(self.root / "restart.db")
        other.create("interrupted", {})
        other.update("interrupted", status="RUNNING", phase="FEATURES", progress=15)
        recovered = AnalysisStore(other.path)
        row = recovered.get("interrupted")
        self.assertEqual(row["status"], "FAILED")
        self.assertEqual(row["phase"], "FEATURES")
        self.assertIn("重启", row["error"])

    def test_wrong_source_version_produces_failed_task_not_dummy_report(self):
        row = self.service.create(AnalysisCreate(clean_version="wrong"), asynchronous=False)
        self.assertEqual(row["status"], "FAILED")
        self.assertEqual(row["phase"], "VALIDATING")
        self.assertEqual(row["error_code"], "VERSION_MISMATCH")
        with self.assertRaises(AnalysisError):
            self.service.report(row["run_id"])


if __name__ == "__main__":
    unittest.main()
