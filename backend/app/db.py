from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import PROGRESS, TaskStatus


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def init(self) -> None:
        with self.connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error TEXT,
                    result_path TEXT,
                    data_version TEXT,
                    clean_version TEXT,
                    hadoop_apps TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    evidence TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_created_at ON tasks(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_task_id ON messages(task_id, id);
                """
            )
            active = tuple(s.value for s in TaskStatus if s not in {TaskStatus.SUCCEEDED, TaskStatus.FAILED})
            placeholders = ",".join("?" for _ in active)
            stamp = now_iso()
            db.execute(
                f"UPDATE tasks SET status=?, progress=100, error=?, updated_at=? WHERE status IN ({placeholders})",
                (TaskStatus.FAILED.value, "服务重启导致任务中断；请重新提交任务。", stamp, *active),
            )
            db.execute("PRAGMA optimize")

    def create(self, task_id: str, prompt: str) -> dict[str, Any]:
        stamp = now_iso()
        with self.connect() as db:
            db.execute(
                "INSERT INTO tasks(task_id,prompt,status,progress,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                (task_id, prompt, TaskStatus.QUEUED.value, 0, stamp, stamp),
            )
        return self.get(task_id)

    def update(self, task_id: str, status: TaskStatus, **values: Any) -> None:
        allowed = {"error", "result_path", "data_version", "clean_version"}
        fields = {k: v for k, v in values.items() if k in allowed}
        fields.update(status=status.value, progress=PROGRESS[status], updated_at=now_iso())
        assignments = ",".join(f"{key}=?" for key in fields)
        with self.connect() as db:
            db.execute(f"UPDATE tasks SET {assignments} WHERE task_id=?", (*fields.values(), task_id))

    def add_application(self, task_id: str, application_id: str) -> None:
        row = self.get(task_id)
        apps = row["hadoop_applications"]
        if application_id not in apps:
            apps.append(application_id)
        with self.connect() as db:
            db.execute(
                "UPDATE tasks SET hadoop_apps=?, updated_at=? WHERE task_id=?",
                (json.dumps(apps), now_iso(), task_id),
            )

    def get(self, task_id: str) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        result = dict(row)
        result["hadoop_applications"] = json.loads(result.pop("hadoop_apps") or "[]")
        return result

    def list(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["hadoop_applications"] = json.loads(item.pop("hadoop_apps") or "[]")
            result.append(item)
        return result

    def add_message(self, task_id: str, role: str, content: str, evidence: list[dict[str, Any]]) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO messages(task_id,role,content,evidence,created_at) VALUES(?,?,?,?,?)",
                (task_id, role, content, json.dumps(evidence, ensure_ascii=False), now_iso()),
            )

