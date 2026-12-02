from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

from .data import GraphError, verified_graph_file
from .schemas import GraphAgentRequest, GraphCreate
from .service import GRAPH_TOOLS


def create_router(service):
    router = APIRouter(prefix="/api/graph", tags=["Iteration three"])
    def invoke(fn, *args):
        try: return fn(*args)
        except GraphError as exc: raise HTTPException(422 if exc.status in ("INVALID_INPUT", "UNKNOWN_ENTITY", "INSUFFICIENT_HISTORY", "INSUFFICIENT_CANDIDATES", "NEEDS_INPUT") else 409 if exc.status in ("VERSION_MISMATCH", "NOT_COMPLETED") else 404 if exc.status == "NOT_FOUND" else 422, {"status": exc.status, "reason": str(exc)})
        except Exception as exc: raise HTTPException(500, {"status": "EXECUTION_FAILED", "reason": f"图挖掘双算法执行失败：{exc}"}) from exc
    @router.get("/sources")
    def sources(): return service.sources()
    @router.get("/analysis-runs")
    def analysis_runs(): return [service.public(row) for row in service.analysis_runs()]
    @router.get("/tools")
    def tools(): return [{"tool": tool, "algorithm": algorithm, "kind": service.kind(algorithm)} for tool, algorithm in GRAPH_TOOLS.items()]
    @router.post("/runs", status_code=202)
    def create(request: GraphCreate): return invoke(service.create, request)
    @router.get("/runs")
    def runs(): return [service.public(row) for row in service.store.list()]
    @router.get("/runs/{run_id}")
    def run(run_id: str):
        try: return service.public(service.store.get(run_id))
        except KeyError: raise HTTPException(404, "graph run not found")
    @router.get("/runs/{run_id}/report")
    def report(run_id: str): return invoke(service.report, run_id)
    @router.get("/runs/{run_id}/nodes")
    def nodes(run_id: str, q: str = "", limit: int = 20): return invoke(service.search_nodes, run_id, q, limit)
    @router.get("/runs/{run_id}/nodes/{node_id}")
    def node(run_id: str, node_id: str): return invoke(service.node_detail, run_id, node_id)
    @router.get("/runs/{run_id}/subgraph")
    def subgraph(run_id: str, node_id: str | None = None, depth: int = 1, limit: int = 40): return invoke(service.subgraph, run_id, node_id, depth, limit)
    @router.post("/runs/{run_id}/tools/{tool}")
    def call(run_id: str, tool: str, payload: dict = Body(default={})): return invoke(service.call_tool, run_id, tool, payload)
    @router.post("/runs/{run_id}/questions")
    def ask(run_id: str, request: GraphAgentRequest): return invoke(service.ask, run_id, request)
    @router.get("/runs/{run_id}/calls")
    def calls(run_id: str): return service.store.calls(run_id)
    @router.get("/runs/{run_id}/downloads/latest-result.json")
    def latest_result(run_id: str): return invoke(service.latest_result, run_id)
    @router.get("/runs/{run_id}/files/{name}")
    def file(run_id: str, name: str): return FileResponse(invoke(verified_graph_file, service.directory(run_id), name), filename=name)
    return router
