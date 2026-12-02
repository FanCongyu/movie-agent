import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GraphStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS graph_runs (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS graph_tool_calls (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, payload TEXT NOT NULL)")
            for run_id, payload in db.execute("SELECT run_id,payload FROM graph_runs").fetchall():
                value = json.loads(payload)
                if value["status"] not in ("SUCCEEDED", "FAILED"):
                    value.update(status="FAILED", error="service restarted before graph build finished", error_code="INTERRUPTED", updated_at=now())
                    db.execute("UPDATE graph_runs SET payload=? WHERE run_id=?", (json.dumps(value, ensure_ascii=False), run_id))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def create(self, run_id: str, request: dict) -> dict:
        row = {"run_id": run_id, "status": "QUEUED", "phase": "QUEUED", "progress": 0, "request": request, "created_at": now(), "updated_at": now(), "error": None, "error_code": None, "report_path": None, "graph_version": None}
        with self.connect() as db:
            db.execute("INSERT INTO graph_runs VALUES(?,?)", (run_id, json.dumps(row, ensure_ascii=False)))
        return row

    def get(self, run_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM graph_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return json.loads(row[0])

    def update(self, run_id: str, **values):
        row = self.get(run_id)
        row.update(values, updated_at=now())
        with self.connect() as db:
            db.execute("UPDATE graph_runs SET payload=? WHERE run_id=?", (json.dumps(row, ensure_ascii=False), run_id))

    def list(self):
        with self.connect() as db:
            rows = [json.loads(value) for (value,) in db.execute("SELECT payload FROM graph_runs")]
        return sorted(rows, key=lambda value: value["created_at"], reverse=True)[:100]

    def log_call(self, run_id: str, payload: dict):
        with self.connect() as db:
            db.execute("INSERT INTO graph_tool_calls(run_id,payload) VALUES(?,?)", (run_id, json.dumps({"at": now(), **payload}, ensure_ascii=False)))

    def calls(self, run_id: str):
        self.get(run_id)
        with self.connect() as db:
            return [json.loads(value) for (value,) in db.execute("SELECT payload FROM graph_tool_calls WHERE run_id=? ORDER BY id DESC LIMIT 100", (run_id,))]
