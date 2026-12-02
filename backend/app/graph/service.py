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
from .algorithms import (communities_hierarchical, communities_kmeans,
                         rank_pagerank, rank_personalized_pagerank,
                         recommend_content, recommend_item_cf)
from .build import build_graph
from .data import GraphError, load_graph_inputs, read_jsonl, verified_graph_file
from .schemas import CommunityRequest, GraphAgentRequest, GraphCreate, LinkRequest, RecommendRequest
from .storage import GraphStore

GRAPH_TOOLS = {
    "recommend_content_genre": "content_genre", "recommend_item_item_cf": "item_item_cf",
    "mine_communities_kmeans": "kmeans", "mine_communities_hierarchical": "hierarchical",
    "rank_movies_pagerank": "pagerank", "rank_movies_personalized_pagerank": "personalized_pagerank",
}


class GraphSnapshot:
    def __init__(self, directory: Path, report: dict):
        self.version, self.report = report["graph_version"], report
        self.min_user_history = report["config"]["min_user_history"]
        self.min_co_ratings = report["config"]["min_co_ratings"]
        movie_rows = read_jsonl(verified_graph_file(directory, "movies.jsonl"))
        self.movies = {row["id"]: row for row in movie_rows}; self.movie_ids = [row["id"] for row in movie_rows]
        self.users = {row["id"]: row for row in read_jsonl(verified_graph_file(directory, "users.jsonl"))}
        self.genre_rows = {row["id"]: row for row in read_jsonl(verified_graph_file(directory, "genres.jsonl"))}
        self.index = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.projection = sparse.load_npz(verified_graph_file(directory, "movie_projection.npz")).tocsr()
        rated = read_jsonl(verified_graph_file(directory, "edges-rated.jsonl"))
        self.rated_edges = rated
        self.genre_edges = read_jsonl(verified_graph_file(directory, "edges-has-genre.jsonl"))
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

    @staticmethod
    def _node_id(entity, value):
        return f"{entity.lower()}:{value}"

    @staticmethod
    def _public_node(row):
        entity = row["entity"]
        return {**row, "id": GraphService._node_id(entity, row["id"]), "entity": entity, "label": row.get("title", str(row["id"]))}

    def _graph_rows(self, snapshot):
        return [self._public_node(row) for row in snapshot.users.values()] + [self._public_node(row) for row in snapshot.movies.values()] + [self._public_node(row) for row in snapshot.genre_rows.values()]

    def search_nodes(self, run_id, query, limit=20):
        query = query.strip().lower()
        if not query:
            return self._graph_rows(self.snapshot(run_id))[:max(1, min(limit, 50))]
        rows = []
        for row in self._graph_rows(self.snapshot(run_id)):
            values = (str(row["id"]), str(row.get("title", "")), str(row.get("label", "")))
            if any(query in value.lower() for value in values):
                rows.append(row)
        return rows[:max(1, min(limit, 50))]

    def _edges_for(self, snapshot, node_id):
        output = []
        for edge in snapshot.rated_edges:
            public = {**edge, "source": self._node_id("User", edge["source"]), "target": self._node_id("Movie", edge["target"])}
            if node_id in (public["source"], public["target"]): output.append(public)
        for edge in snapshot.genre_edges:
            public = {**edge, "source": self._node_id("Movie", edge["source"]), "target": self._node_id("Genre", edge["target"])}
            if node_id in (public["source"], public["target"]): output.append(public)
        return output

    def node_detail(self, run_id, node_id):
        snapshot = self.snapshot(run_id)
        node = next((row for row in self._graph_rows(snapshot) if row["id"] == node_id), None)
        if node is None: raise GraphError("未找到指定图谱节点", "UNKNOWN_ENTITY")
        return {"node": node, "edges": self._edges_for(snapshot, node_id)[:50], "graph_version": snapshot.version, "cutoff": snapshot.report["versions"]["t1"]}

    def subgraph(self, run_id, node_id=None, depth=1, limit=40):
        snapshot = self.snapshot(run_id); limit = max(12, min(int(limit), 80)); depth = max(1, min(int(depth), 2))
        all_nodes = {row["id"]: row for row in self._graph_rows(snapshot)}
        if node_id is None:
            # A graph overview must start from a real, connected user rather than an arbitrary first record.
            user_id = max(snapshot.seen, key=lambda uid: (len(snapshot.seen[uid]), -uid), default=None)
            node_id = self._node_id("User", user_id) if user_id is not None else next(iter(all_nodes), None)
        if node_id not in all_nodes: raise GraphError("未找到指定图谱节点", "UNKNOWN_ENTITY")
        # Keep each entity lane represented.  A generic BFS creates a hub-and-spoke
        # view because a high-degree user/movie consumes the node limit before genres
        # and neighboring users are reached.
        center_edges = self._edges_for(snapshot, node_id)
        movie_ids = []
        if node_id.startswith("user:"):
            movie_ids = [edge["target"] for edge in sorted(center_edges, key=lambda edge: (-edge.get("rating", 0), -edge.get("timestamp", 0))) if edge["target"].startswith("movie:")][:18]
        elif node_id.startswith("movie:"):
            movie_ids = [node_id]
        else:
            movie_ids = [edge["source"] for edge in center_edges if edge["source"].startswith("movie:")][:18]
        selected, edges = {node_id, *movie_ids}, []
        for movie_id in movie_ids:
            edges.extend([edge for edge in self._edges_for(snapshot, movie_id) if edge["source"] == movie_id or edge["target"] == movie_id])
        selected.update(edge["target"] for edge in edges if edge["relation"] == "HAS_GENRE")
        # Retain a bounded set of other real users who rated the selected movies.
        related_users = []
        for edge in edges:
            if edge["relation"] == "RATED" and edge["source"] != node_id:
                related_users.append(edge["source"])
        selected.update(dict.fromkeys(related_users[:10]))
        selected = set(list(selected)[:limit])
        edges = [edge for edge in edges if edge["source"] in selected and edge["target"] in selected]
        unique = {(edge["source"], edge["target"], edge["relation"]): edge for edge in edges}
        return {"center_id": node_id, "graph_version": snapshot.version, "nodes": [all_nodes[key] for key in selected if key in all_nodes], "edges": list(unique.values())}

    def _call(self, snapshot, name, payload):
        if name == "content_genre": return recommend_content(snapshot, RecommendRequest(**payload))
        if name == "item_item_cf": return recommend_item_cf(snapshot, RecommendRequest(**payload))
        if name == "kmeans": return communities_kmeans(snapshot, CommunityRequest(**payload))
        if name == "hierarchical": return communities_hierarchical(snapshot, CommunityRequest(**payload))
        if name == "pagerank": return rank_pagerank(snapshot, LinkRequest(**payload))
        return rank_personalized_pagerank(snapshot, LinkRequest(**payload))

    def call_tool(self, run_id, tool, payload):
        name = GRAPH_TOOLS.get(tool)
        if name is None: raise GraphError("graph tool is not registered", "NOT_FOUND")
        if payload.get("algorithm") not in (None, name): raise GraphError("algorithm does not match requested tool", "INVALID_INPUT")
        started = time.perf_counter(); result = self._call(self.snapshot(run_id), name, {**payload, "algorithm": name})
        self.store.log_call(run_id, {"status": "SUCCEEDED", "status_label": "已完成", "tool": tool, "input": payload, "seconds": time.perf_counter() - started, "graph_version": result["graph_version"]})
        return {"status": "AVAILABLE", "status_label": "可用", "kind": self.kind(name), "results": [result], "tools_called": [tool]}

    @staticmethod
    def kind(name):
        return "recommendation" if name in ("content_genre", "item_item_cf") else "community" if name in ("kmeans", "hierarchical") else "link_analysis"

    @staticmethod
    def parse_question(question):
        text = question.lower()
        limit_match = re.search(r"(?:前|返回|推荐|社区数|数量)\s*(\d+)\s*(?:个|部|项|社区)?", text)
        limit = max(1, min(int(limit_match.group(1)), 50)) if limit_match else 5
        algorithm = "kmeans" if any(word in text for word in ("k-means", "kmeans", "k均值")) else "hierarchical" if any(word in text for word in ("层次", "hierarchical", "ward")) else None
        kind = "community" if any(word in text for word in ("图挖掘", "社区", "社群", "community")) else "recommendation" if any(word in text for word in ("推荐", "recommend")) else "link_analysis" if any(word in text for word in ("排名", "重要", "pagerank", "链接", "link")) else None
        return {"kind": kind, "limit": limit, "algorithm": algorithm}

    def ask(self, run_id, request: GraphAgentRequest):
        question = request.question.lower(); parsed = self.parse_question(question); algorithm = request.algorithm or parsed["algorithm"]
        uid = request.user_id or self._number(question, r"(?:user|用户)\s*(?:id)?\s*(\d+)")
        mid = request.movie_id or self._number(question, r"(?:movie|电影)\s*(?:id)?\s*(\d+)")
        if algorithm is None:
            aliases = {"content_genre": ("content", "内容", "genre"), "item_item_cf": ("item", "协同", "cf"), "modularity_greedy": ("modularity", "模块", "社区"), "label_propagation": ("label propagation", "标签传播"), "pagerank": ("pagerank", "page rank"), "personalized_pagerank": ("personalized", "个性化", "主题")}
            matches = [name for name, words in aliases.items() if any(word in question for word in words)]
            if len(matches) == 1: algorithm = matches[0]
        if algorithm in ("content_genre", "item_item_cf") or any(word in question for word in ("推荐", "recommend")):
            if uid is None: return {"status": "NEEDS_INPUT", "answer": "recommendation needs a UserID", "tools_called": []}
            names = [algorithm] if algorithm else ["content_genre", "item_item_cf"]; payload = {"user_id": uid, "limit": parsed["limit"], "exclude_movie_ids": request.exclude_movie_ids}
        elif algorithm in ("kmeans", "hierarchical") or parsed["kind"] == "community":
            names = [algorithm] if algorithm else ["kmeans", "hierarchical"]; payload = {"movie_id": mid, "limit": parsed["limit"]}
        elif algorithm in ("pagerank", "personalized_pagerank") or any(word in question for word in ("排名", "重要", "pagerank", "链接", "link")):
            names = [algorithm] if algorithm else ["pagerank", "personalized_pagerank"]; payload = {"movie_id": mid, "user_id": uid, "genre": request.genre, "limit": parsed["limit"]}
        else: return {"status": "UNSUPPORTED_REQUEST", "answer": "未识别任务类型，请说明推荐、图挖掘或链接分析", "tools_called": [], "results": []}
        snapshot = self.snapshot(run_id); results = [self._call(snapshot, name, {**payload, "algorithm": name}) for name in names]
        tools = [next(tool for tool, value in GRAPH_TOOLS.items() if value == row["algorithm"]) for row in results]
        metrics = [{"algorithm": row["algorithm"], "params": row["params"], "metrics": row["metrics"]} for row in results]
        identifiers = [{item.get("movie_id", item.get("community_id", index)) for index, item in enumerate(row["results"])} for row in results]
        overlap = len(set.intersection(*identifiers)) / max(1, len(set.union(*identifiers))) if len(identifiers) == 2 else 1.0
        answer = {"status": "AVAILABLE", "status_label": "可用", "kind": self.kind(names[0]), "answer": "结果基于已登记训练期图谱计算", "results": results, "tools_called": tools, "comparison": {"algorithms": metrics, "overlap_ratio": overlap}}
        (self.directory(run_id) / "latest-result.json").write_text(json.dumps(answer, ensure_ascii=False, indent=2), encoding="utf-8")
        self.store.log_call(run_id, {"status": "SUCCEEDED", "status_label": "已完成", "tools": tools, "input": request.model_dump(), "graph_version": snapshot.version, "summary": {"kind": answer["kind"], "result_count": sum(len(row["results"]) for row in results)}})
        return answer

    def latest_result(self, run_id):
        path = self.directory(run_id) / "latest-result.json"
        if not path.is_file(): raise GraphError("尚无可下载的任务结果", "NOT_FOUND")
        return read_json(path)

    @staticmethod
    def _number(text, pattern):
        match = re.search(pattern, text, re.I)
        return int(match.group(1)) if match else None
