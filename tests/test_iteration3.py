import sys
import unittest
from pathlib import Path
import tempfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


class GraphContractTests(unittest.TestCase):
    def test_recommendation_schema_rejects_unknown_algorithm_and_bad_limit(self):
        from app.graph.schemas import RecommendRequest

        with self.assertRaises(ValueError):
            RecommendRequest(user_id=1, algorithm="unknown")
        with self.assertRaises(ValueError):
            RecommendRequest(user_id=1, limit=0)

    def test_analysis_runs_endpoint_returns_json_list(self):
        from app.analysis.service import AnalysisService
        from app.config import Settings
        from app.db import TaskStore
        from app.graph.routes import create_router
        from app.graph.service import GraphService

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = Settings(data_dir=root, artifact_dir=root / "artifacts", state_db=root / "state" / "tasks.db", iteration1_dir=root)
            analysis = AnalysisService(settings, TaskStore(settings.state_db))
            graph = GraphService(settings, TaskStore(settings.state_db), analysis)
            app = FastAPI(); app.include_router(create_router(graph))
            with TestClient(app) as client:
                response = client.get("/api/graph/analysis-runs")
            analysis.executor.shutdown(wait=True); graph.executor.shutdown(wait=True)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), [])

    def test_graph_create_error_is_structured_json_not_internal_server_error(self):
        from app.analysis.service import AnalysisService
        from app.config import Settings
        from app.db import TaskStore
        from app.graph.routes import create_router
        from app.graph.service import GraphService

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = Settings(data_dir=root, artifact_dir=root / "artifacts", state_db=root / "state" / "tasks.db", iteration1_dir=root)
            analysis = AnalysisService(settings, TaskStore(settings.state_db))
            graph = GraphService(settings, TaskStore(settings.state_db), analysis)
            app = FastAPI(); app.include_router(create_router(graph))
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post("/api/graph/runs", json={"analysis_run_id": "missing"})
            analysis.executor.shutdown(wait=True); graph.executor.shutdown(wait=True)
        self.assertNotEqual(response.status_code, 500, response.text)
        self.assertEqual(response.headers["content-type"].split(";")[0], "application/json")
        self.assertIn("status", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
