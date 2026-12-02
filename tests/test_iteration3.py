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


class GraphQueryTests(unittest.TestCase):
    def test_snapshot_search_detail_and_subgraph_keep_real_rating_provenance(self):
        from app.graph.service import GraphService, GraphSnapshot

        snapshot = GraphSnapshot.__new__(GraphSnapshot)
        snapshot.version = "graph-test"
        snapshot.report = {"versions": {"t1": 100}}
        snapshot.movies = {1: {"id": 1, "entity": "Movie", "title": "Toy Story", "genres": ["Animation"], "source": "iteration1", "cutoff": 100}}
        snapshot.users = {7: {"id": 7, "entity": "User", "attributes": {"Age": 25}, "source": "iteration1", "cutoff": 100}}
        snapshot.genre_rows = {"Animation": {"id": "Animation", "entity": "Genre", "source": "iteration1", "cutoff": 100}}
        snapshot.rated_edges = [{"source": 7, "target": 1, "relation": "RATED", "rating": 5, "timestamp": 90, "provenance": "iteration1-train", "cutoff": 100}]
        snapshot.genre_edges = [{"source": 1, "target": "Animation", "relation": "HAS_GENRE", "provenance": "iteration1", "cutoff": 100}]
        service = GraphService.__new__(GraphService)
        service.snapshot = lambda _: snapshot

        found = service.search_nodes("run", "toy", 10)
        self.assertEqual(found[0]["id"], "movie:1")
        detail = service.node_detail("run", "movie:1")
        self.assertEqual(detail["node"]["title"], "Toy Story")
        self.assertEqual(detail["edges"][0]["rating"], 5)
        self.assertEqual(detail["edges"][0]["provenance"], "iteration1-train")
        graph = service.subgraph("run", "movie:1", 2, 20)
        self.assertEqual({node["entity"] for node in graph["nodes"]}, {"User", "Movie", "Genre"})
        self.assertEqual({edge["relation"] for edge in graph["edges"]}, {"RATED", "HAS_GENRE"})


class GraphResultTests(unittest.TestCase):
    def test_recommendations_include_verifiable_graph_paths(self):
        from scipy import sparse
        from app.graph.algorithms import recommend_content, recommend_item_cf
        from app.graph.schemas import RecommendRequest

        graph = type("Snapshot", (), {})()
        graph.version = "graph-test"; graph.min_user_history = 1; graph.min_co_ratings = 1
        graph.movie_ids = [1, 2, 3]; graph.index = {mid: i for i, mid in enumerate(graph.movie_ids)}
        graph.movies = {1: {"title": "Seen", "genres": ["Drama"]}, 2: {"title": "Candidate", "genres": ["Drama"]}, 3: {"title": "Other", "genres": ["Comedy"]}}
        graph.seen = {7: {1}}; graph.genres = ["Comedy", "Drama"]
        graph.genre_matrix = __import__("numpy").array([[0., 1.], [0., 1.], [1., 0.]])
        graph.projection = sparse.csr_matrix([[0., 3., 0.], [3., 0., 0.], [0., 0., 0.]])
        request = RecommendRequest(user_id=7, limit=1)
        for result in (recommend_content(graph, request), recommend_item_cf(graph, request)):
            path = result["results"][0]["evidence_path"]
            self.assertEqual(path[0]["node_id"], "user:7")
            self.assertEqual(path[-1]["node_id"], "movie:2")

    def test_natural_language_parser_extracts_limit_and_graph_mining_alias(self):
        from app.graph.service import GraphService

        parsed = GraphService.parse_question("图挖掘，社区数8，使用 K-Means")
        self.assertEqual(parsed["kind"], "community")
        self.assertEqual(parsed["limit"], 8)
        self.assertEqual(parsed["algorithm"], "kmeans")


if __name__ == "__main__":
    unittest.main()
