from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse

from .algorithms import TOOL_REGISTRY
from .data import AnalysisError
from .schemas import AgentRequest, AnalysisCreate, ClusterRequest, PredictionRequest, ReductionRequest
from .service import AnalysisService, TOOLS
from ..pipeline import hash_file
from .variants import verified_variant_file


def create_router(service: AnalysisService) -> APIRouter:
    router = APIRouter(prefix="/api/analysis", tags=["Iteration two"])

    def invoke(function, *args):
        try:
            return function(*args)
        except AnalysisError as exc:
            if args and isinstance(args[0], str) and function.__name__ in ("predict", "clusters", "reductions", "ask", "call_tool"):
                try:
                    service.store.log_call(args[0], {"tool": function.__name__, "status": exc.status, "error": str(exc)})
                except Exception:
                    pass
            status = 404 if exc.status == "NOT_FOUND" else 422 if exc.status in ("INVALID_INPUT", "INVALID_TIME", "UNKNOWN_ENTITY") else 409
            raise HTTPException(status, {"status": exc.status, "reason": str(exc)}) from exc

    @router.get("/sources")
    def sources():
        return service.sources()

    @router.get("/tools")
    def tools():
        return [{"tool": tool, "algorithm": algorithm, **TOOL_REGISTRY[algorithm]} for tool, algorithm in TOOLS.items()]

    @router.post("/runs", status_code=202)
    def create(request: AnalysisCreate):
        return invoke(service.create, request)

    @router.get("/runs")
    def runs():
        return [service.public_run(row) for row in service.store.list()]

    @router.get("/runs/{run_id}")
    def run(run_id: str):
        return service.public_run(invoke(service.store.get, run_id))

    @router.get("/runs/{run_id}/report")
    def report(run_id: str):
        return invoke(service.report, run_id)

    @router.post("/runs/{run_id}/predict")
    def predict(run_id: str, request: PredictionRequest):
        return invoke(service.predict, run_id, request)

    @router.post("/runs/{run_id}/clusters")
    def clusters(run_id: str, request: ClusterRequest):
        return invoke(service.clusters, run_id, request)

    @router.post("/runs/{run_id}/reductions")
    def reductions(run_id: str, request: ReductionRequest):
        return invoke(service.reductions, run_id, request)

    @router.post("/runs/{run_id}/questions")
    def ask(run_id: str, request: AgentRequest):
        return invoke(service.ask, run_id, request)

    @router.post("/runs/{run_id}/tools/{tool}")
    def call(run_id: str, tool: str, payload: dict = Body(default={})):
        return invoke(service.call_tool, run_id, tool, payload)

    @router.get("/runs/{run_id}/calls")
    def calls(run_id: str):
        return invoke(service.store.calls, run_id)

    @router.get("/runs/{run_id}/samples")
    def samples(run_id: str, kind: str = Query("profiles", pattern="^(profiles|memberships|logistic_regression|decision_tree)$"), offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        if kind in ("profiles", "memberships"):
            import itertools
            import json
            path = invoke(service.verified_file, run_id, f"{kind}.jsonl")
            with path.open(encoding="utf-8") as handle:
                records = [json.loads(line) for line in itertools.islice(handle, offset, offset + limit)]
        else:
            import csv
            import itertools
            path = invoke(service.verified_file, run_id, f"predictions-{kind}.tsv")
            with path.open(encoding="utf-8", newline="") as handle:
                records = list(itertools.islice(csv.DictReader(handle, delimiter="\t"), offset, offset + limit))
        return {"kind": kind, "offset": offset, "limit": limit, "records": records}

    @router.get("/runs/{run_id}/files/{name}")
    def file(run_id: str, name: str):
        if not name.endswith((".json", ".jsonl", ".tsv", ".md", ".svg")) or name == "manifest.json":
            raise HTTPException(404, "仅提供登记的报告、画像、预测、群体、坐标与图表")
        path = invoke(service.verified_file, run_id, name)
        return FileResponse(path, filename=name)

    @router.get("/runs/{run_id}/download")
    def download(run_id: str):
        directory = invoke(service.directory, run_id)
        # Check every exported member, rather than returning a stale archive.
        manifest = __import__("json").loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name in manifest["files_sha256"]:
            if not name.endswith(".joblib"):
                invoke(service.verified_file, run_id, name)
        archive = directory / "analysis-results.zip"
        if not archive.is_file():
            raise HTTPException(409, "报告下载包缺失，请重新执行任务")
        expected = service.store.get(run_id).get("archive_sha256")
        if expected is None or hash_file(archive) != expected:
            raise HTTPException(409, "下载包哈希不一致或尚未登记，请重新执行任务")
        return FileResponse(archive, media_type="application/zip", filename=f"iteration2-{run_id}.zip")

    @router.get("/runs/{run_id}/variants/{version}/files/{name}")
    def variant_file(run_id: str, version: str, name: str):
        path = invoke(verified_variant_file, service, run_id, version, name)
        return FileResponse(path, filename=name)

    return router
