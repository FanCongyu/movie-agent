from __future__ import annotations

import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

from ..analysis.data import read_json
from ..analysis.service import AnalysisService
from ..pipeline import hash_file
from .algorithms import (communities_label_propagation, communities_modularity,
                         rank_pagerank, rank_personalized_pagerank,
                         recommend_content, recommend_item_cf)
from .build import build_graph
from .data import GraphError, load_graph_inputs, read_jsonl, verified_graph_file
from .schemas import CommunityRequest, GraphAgentRequest, GraphCreate, LinkRequest, RecommendRequest
from .storage import GraphStore

GRAPH_TOOLS = {
    "recommend_content_genre": "content_genre", "recommend_item_item_cf": "item_item_cf",
    "mine_communities_modularity": "modularity_greedy", "mine_communities_label_propagation": "label_propagation",
    "rank_movies_pagerank": "pagerank", "rank_movies_personalized_pagerank": "personalized_pagerank",
}


class GraphSnapshot:
    def __init__(self, directory: Path, report: dict):
        self.version, self.report = report["graph_version"], report
        self.min_user_history = report["config"]["min_user_history"]
        self.min_co_ratings = report["config"]["min_co_ratings"]
        movie_rows = read_jsonl(verified_graph_file(directory, "movies.jsonl"))
        self.movies = {row["id"]: row for row in movie_rows}; self.movie_ids = [row["id"] for row in movie_rows]
        self.index = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.projection = sparse.load_npz(verified_graph_file(directory, "movie_projection.npz")).tocsr()
        rated = read_jsonl(verified_graph_file(directory, "edges-rated.jsonl"))
        self.seen: dict[int, set[int]] = {}
        for edge in rated:
            self.seen.setdefault(edge["source"], set()).add(edge["target"])
        self.genres = sorted({genre for row in movie_rows for genre in row["genres"]})
        genre_index = {genre: i for i, genre in enumerate(self.genres)}
        self.genre_matrix = np.zeros((len(self.movie_ids), len(self.genres)), dtype=float)
        for index, row in enumerate(movie_rows):
            for genre in row["genres"]: self.genre_matrix[index, genre_index[genre]] = 1.0


class GraphService:
    def __init__(self, settings, governance_store, analysis_service: AnalysisService):
        self.settings, self.governance_store, self.analysis_service = settings, governance_store, analysis_service
        self.root = settings.artifact_dir / "graph"; self.root.mkdir(parents=True, exist_ok=True)
        self.store = GraphStore(settings.state_db.parent / "graph.db")
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="graph")

    def sources(self):
        return [{"source_id": row["source_id"], "status": row["status"], "clean_version": row.get("clean_version"), "reason": row.get("reason")} for row in self.analysis_service.sources()]

    def analysis_runs(self):
        return [row for row in self.analysis_service.store.list() if row["status"] == "SUCCEEDED"]

    def create(self, request: GraphCreate, asynchronous=True):
        load_graph_inputs(self.settings, self.governance_store, self.analysis_service, request.source_id, request.analysis_run_id)
        run_id = str(uuid.uuid4()); row = self.store.create(run_id, request.model_dump())
        if asynchronous: self.executor.submit(self.run, run_id)
        else: self.run(run_id); row = self.store.get(run_id)
        return self.public(row)

    @staticmethod
    def public(row): return {key: value for key, value in row.items() if key != "report_path"}

    def run(self, run_id):
        row = self.store.get(run_id)
        try:
            request = GraphCreate(**row["request"])
            inputs = load_graph_inputs(self.settings, self.governance_store, self.analysis_service, request.source_id, request.analysis_run_id)
            report = build_graph(inputs, request, self.root / run_id, lambda **values: self.store.update(run_id, **values))
            manifest = self.root / run_id / "manifest.json"
            self.store.update(run_id, status="SUCCEEDED", phase="SUCCEEDED", progress=100, report_path=str((self.root / run_id / "report.json").resolve()), graph_version=report["graph_version"], manifest_sha256=hash_file(manifest))
        except Exception as exc:
            self.store.update(run_id, status="FAILED", error=str(exc)[-5000:], error_code=getattr(exc, "status", "EXECUTION_FAILED"))

    def directory(self, run_id):
        try: row = self.store.get(run_id)
        except KeyError as exc: raise GraphError("graph run is not registered", "NOT_FOUND") from exc
        if row["status"] != "SUCCEEDED" or not row.get("report_path"): raise GraphError("graph build is not complete", "NOT_COMPLETED")
        directory = Path(row["report_path"]).parent.resolve()
        if directory.parent != self.root.resolve(): raise GraphError("graph artifact path is outside registry", "VERSION_MISMATCH")
        manifest = directory / "manifest.json"
        if not manifest.is_file() or hash_file(manifest) != row.get("manifest_sha256"): raise GraphError("graph manifest is unavailable or changed", "VERSION_MISMATCH")
        return directory

    def report(self, run_id):
        directory = self.directory(run_id); report = read_json(verified_graph_file(directory, "report.json"))
        if report["graph_version"] != self.store.get(run_id).get("graph_version"): raise GraphError("graph version differs from registry", "VERSION_MISMATCH")
        return report

    def snapshot(self, run_id):
        directory = self.directory(run_id); return GraphSnapshot(directory, self.report(run_id))

    def _call(self, snapshot, name, payload):
        if name == "content_genre": return recommend_content(snapshot, RecommendRequest(**payload))
        if name == "item_item_cf": return recommend_item_cf(snapshot, RecommendRequest(**payload))
        if name == "modularity_greedy": return communities_modularity(snapshot, CommunityRequest(**payload))
        if name == "label_propagation": return communities_label_propagation(snapshot, CommunityRequest(**payload))
        if name == "pagerank": return rank_pagerank(snapshot, LinkRequest(**payload))
        return rank_personalized_pagerank(snapshot, LinkRequest(**payload))

    def call_tool(self, run_id, tool, payload):
        name = GRAPH_TOOLS.get(tool)
        if name is None: raise GraphError("graph tool is not registered", "NOT_FOUND")
        if payload.get("algorithm") not in (None, name): raise GraphError("algorithm does not match requested tool", "INVALID_INPUT")
        started = time.perf_counter(); result = self._call(self.snapshot(run_id), name, {**payload, "algorithm": name})
        self.store.log_call(run_id, {"tool": tool, "input": payload, "seconds": time.perf_counter() - started, "graph_version": result["graph_version"]})
        return {"status": "AVAILABLE", "kind": self.kind(name), "results": [result], "tools_called": [tool]}

    @staticmethod
    def kind(name):
        return "recommendation" if name in ("content_genre", "item_item_cf") else "community" if name in ("modularity_greedy", "label_propagation") else "link_analysis"

    def ask(self, run_id, request: GraphAgentRequest):
        question = request.question.lower(); algorithm = request.algorithm
        uid = request.user_id or self._number(question, r"(?:user|用户)\s*(?:id)?\s*(\d+)")
        mid = request.movie_id or self._number(question, r"(?:movie|电影)\s*(?:id)?\s*(\d+)")
        if algorithm is None:
            aliases = {"content_genre": ("content", "内容", "genre"), "item_item_cf": ("item", "协同", "cf"), "modularity_greedy": ("modularity", "模块", "社区"), "label_propagation": ("label propagation", "标签传播"), "pagerank": ("pagerank", "page rank"), "personalized_pagerank": ("personalized", "个性化", "主题")}
            matches = [name for name, words in aliases.items() if any(word in question for word in words)]
            if len(matches) == 1: algorithm = matches[0]
        if algorithm in ("content_genre", "item_item_cf") or any(word in question for word in ("推荐", "recommend")):
            if uid is None: return {"status": "NEEDS_INPUT", "answer": "recommendation needs a UserID", "tools_called": []}
            names = [algorithm] if algorithm else ["content_genre", "item_item_cf"]; payload = {"user_id": uid, "limit": request.limit, "exclude_movie_ids": request.exclude_movie_ids}
        elif algorithm in ("modularity_greedy", "label_propagation") or any(word in question for word in ("社区", "社群", "community")):
            names = [algorithm] if algorithm else ["modularity_greedy", "label_propagation"]; payload = {"movie_id": mid, "limit": request.limit}
        elif algorithm in ("pagerank", "personalized_pagerank") or any(word in question for word in ("排名", "重要", "pagerank", "链接", "link")):
            names = [algorithm] if algorithm else ["pagerank", "personalized_pagerank"]; payload = {"movie_id": mid, "user_id": uid, "genre": request.genre, "limit": request.limit}
        else: return {"status": "UNSUPPORTED_REQUEST", "answer": "supported tasks are recommendation, movie communities, and link ranking", "tools_called": []}
        snapshot = self.snapshot(run_id); results = [self._call(snapshot, name, {**payload, "algorithm": name}) for name in names]
        tools = [next(tool for tool, value in GRAPH_TOOLS.items() if value == row["algorithm"]) for row in results]
        self.store.log_call(run_id, {"tools": tools, "input": request.model_dump(), "graph_version": snapshot.version})
        return {"status": "AVAILABLE", "kind": self.kind(names[0]), "answer": "results are computed from the registered training-period graph", "results": results, "tools_called": tools}

    @staticmethod
    def _number(text, pattern):
        match = re.search(pattern, text, re.I)
        return int(match.group(1)) if match else None
