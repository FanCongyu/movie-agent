from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .data import AnalysisError


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnalysisStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS analysis_runs (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS tool_calls (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, payload TEXT NOT NULL)")
            for row in db.execute("SELECT run_id,payload FROM analysis_runs").fetchall():
                value = json.loads(row[1])
                if value["status"] not in ("SUCCEEDED", "FAILED"):
                    value.update(status="FAILED", error="服务重启，分析任务中断；请重新提交。", updated_at=now())
                    db.execute("UPDATE analysis_runs SET payload=? WHERE run_id=?", (json.dumps(value, ensure_ascii=False), row[0]))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def create(self, run_id: str, request: dict) -> dict:
        row = {"run_id": run_id, "status": "QUEUED", "phase": "QUEUED", "progress": 0, "request": request, "created_at": now(), "updated_at": now(), "error": None, "error_code": None, "report_path": None}
        with self.connect() as db:
            db.execute("INSERT INTO analysis_runs VALUES(?,?)", (run_id, json.dumps(row, ensure_ascii=False)))
        return row

    def get(self, run_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM analysis_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise AnalysisError("分析任务不存在", "NOT_FOUND")
        return json.loads(row[0])

    def update(self, run_id: str, **values):
        row = self.get(run_id)
        row.update(values, updated_at=now())
        with self.connect() as db:
            db.execute("UPDATE analysis_runs SET payload=? WHERE run_id=?", (json.dumps(row, ensure_ascii=False), run_id))

    def list(self) -> list[dict]:
        with self.connect() as db:
            rows = [json.loads(row[0]) for row in db.execute("SELECT payload FROM analysis_runs")]
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)[:100]

    def log_call(self, run_id: str, payload: dict):
        with self.connect() as db:
            db.execute("INSERT INTO tool_calls(run_id,payload) VALUES(?,?)", (run_id, json.dumps({"at": now(), **payload}, ensure_ascii=False)))

    def calls(self, run_id: str) -> list[dict]:
        self.get(run_id)
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT payload FROM tool_calls WHERE run_id=? ORDER BY id DESC LIMIT 100", (run_id,))]
