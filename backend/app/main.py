from __future__ import annotations

import json
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agent import GovernanceAgent
from .config import settings
from .db import TaskStore
from .models import QuestionAnswer, QuestionCreate, TaskCreate, TaskStatus, TaskView
from .pipeline import GovernancePipeline
from .analysis.routes import create_router
from .analysis.service import AnalysisService
from .graph.routes import create_router as create_graph_router
from .graph.service import GraphService


settings.artifact_dir.mkdir(parents=True, exist_ok=True)
store = TaskStore(settings.state_db)
pipeline = GovernancePipeline(settings, store)
agent = GovernanceAgent(settings, store)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="governance-task")

app = FastAPI(title="MovieLens 治理与分析 Agent", version="2.0.0")
analysis_service = AnalysisService(settings, store)
app.include_router(create_router(analysis_service))
graph_service = GraphService(settings, store, analysis_service)
app.include_router(create_graph_router(graph_service))


def task_view(row: dict) -> TaskView:
    return TaskView(**{key: row.get(key) for key in TaskView.model_fields})


@app.get("/api/health")
def health() -> dict:
    hdfs = yarn = False
    details: dict[str, str] = {}
    if settings.hadoop_mode == "local":
        details["warning"] = "当前为本地测试模式，结果不构成 Hadoop 执行证明。"
    else:
        for name, cmd in (("hdfs", ["hdfs", "dfs", "-test", "-e", "/"]), ("yarn", ["yarn", "node", "-list"])):
            try:
                result = subprocess.run(cmd, capture_output=True, timeout=6)
                if name == "hdfs":
                    hdfs = result.returncode == 0
                else:
                    yarn = result.returncode == 0
                details[name] = "ok" if result.returncode == 0 else (result.stderr.decode(errors="replace")[-300:] or "unavailable")
            except Exception as exc:
                details[name] = str(exc)
    return {
        "api": True,
        "database": settings.state_db.exists(),
        "hdfs": hdfs,
        "yarn": yarn,
        "mode": settings.hadoop_mode,
        "llm": "configured" if settings.llm_enabled else "offline-fallback",
        "details": details,
    }


@app.post("/api/tasks", response_model=TaskView, status_code=202)
def create_task(request: TaskCreate) -> TaskView:
    task_id = str(uuid.uuid4())
    row = store.create(task_id, request.prompt)
    executor.submit(pipeline.run, task_id)
    return task_view(row)


@app.get("/api/tasks", response_model=list[TaskView])
def list_tasks() -> list[TaskView]:
    return [task_view(row) for row in store.list()]


@app.get("/api/tasks/{task_id}", response_model=TaskView)
def get_task(task_id: str) -> TaskView:
    try:
        return task_view(agent.get_task_status(task_id))
    except KeyError:
        raise HTTPException(404, "任务不存在")


def load_result(task_id: str) -> tuple[dict, dict]:
    try:
        row = store.get(task_id)
    except KeyError:
        raise HTTPException(404, "任务不存在")
    if row["status"] != TaskStatus.SUCCEEDED.value or not row["result_path"]:
        raise HTTPException(409, f"任务尚未成功完成，当前状态为 {row['status']}")
    return row, json.loads(Path(row["result_path"]).read_text(encoding="utf-8"))


@app.get("/api/tasks/{task_id}/result")
def get_result(task_id: str) -> dict:
    return load_result(task_id)[1]


@app.post("/api/tasks/{task_id}/questions", response_model=QuestionAnswer)
def ask_question(task_id: str, request: QuestionCreate) -> QuestionAnswer:
    try:
        return agent.query_task_evidence(task_id, request.question)
    except KeyError:
        raise HTTPException(404, "任务不存在")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/tasks/{task_id}/samples")
def get_samples(
    task_id: str,
    kind: Literal["clean", "quarantine", "duplicate"] = "clean",
    table: Literal["users", "movies", "ratings"] = "ratings",
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
) -> dict:
    row, _ = load_result(task_id)
    directory = Path(row["result_path"]).parent
    if kind == "clean":
        path = directory / f"{table}.tsv"
        encoding = "utf-8"
        with path.open("r", encoding=encoding) as handle:
            header = handle.readline().rstrip("\r\n").split("\t")
            records = []
            for index, line in enumerate(handle):
                if index < offset:
                    continue
                if len(records) >= limit:
                    break
                records.append(dict(zip(header, line.rstrip("\r\n").split("\t"))))
    else:
        path = directory / ("quarantine.jsonl" if kind == "quarantine" else "duplicates.jsonl")
        records = []
        matching_index = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                if item.get("table") != table:
                    continue
                if matching_index < offset:
                    matching_index += 1
                    continue
                records.append(item)
                matching_index += 1
                if len(records) >= limit:
                    break
    return {"kind": kind, "table": table, "offset": offset, "limit": limit, "records": records}


@app.get("/api/tasks/{task_id}/download")
def download(task_id: str) -> FileResponse:
    row, result = load_result(task_id)
    directory = Path(row["result_path"]).parent
    archive = directory / f"movielens-{result['clean_version']}.zip"
    return FileResponse(archive, media_type="application/zip", filename=archive.name)


static_dir = Path(__file__).resolve().parents[1] / "static"
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
