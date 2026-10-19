from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.agent import GovernanceAgent
from app.config import Settings
from app.db import TaskStore
from app.models import TaskStatus


REPORT = {
    "scores": {
        "before": {"Accurate": 90.0, "Complete": 91.0, "Unique": 92.0, "Up-to-date": 93.0, "Consistent": 94.0},
        "after": {"Accurate": 99.0, "Complete": 99.0, "Unique": 99.0, "Up-to-date": 99.0, "Consistent": 99.0},
    },
    "disposition": {"users": {"input": 2, "cleaned": 1, "repaired": 0, "duplicate": 1, "quarantine": 0}},
    "fixes": {}, "quarantine_reasons": {},
    "time_split": {"t1": 1, "t2": 2, "t1_utc": "a", "t2_utc": "b", "counts": {"train": 1, "validation": 1, "test": 1}},
    "limitations": ["test limitation"],
    "execution": {"engine": "Hadoop", "verified_hadoop": True, "applications": ["application_1_1"]},
    "data_version": "raw-test", "clean_version": "clean-test", "versions": {},
}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.report_path = root / "report.json"
        self.report_path.write_text(json.dumps(REPORT), encoding="utf-8")
        self.store = TaskStore(root / "tasks.db")
        self.store.create("task", "prompt")
        self.store.update("task", TaskStatus.SUCCEEDED, result_path=str(self.report_path))

    def tearDown(self):
        self.temp.cleanup()

    def settings(self, **values):
        return Settings(
            data_dir=Path("."), artifact_dir=Path("."), state_db=Path("tasks.db"), hadoop_home=Path("."),
            hadoop_mode="local", llm_base_url=values.get("base", ""), llm_api_key=values.get("key", ""), llm_model=values.get("model", ""),
        )

    def test_offline_answer_is_grounded_in_scores(self):
        answer = GovernanceAgent(self.settings(), self.store).query_task_evidence("task", "score change")
        self.assertEqual(answer.mode, "offline-grounded")
        self.assertIn("Unique 92.00→99.00", answer.answer)
        self.assertEqual(len(answer.evidence), 5)

    def test_openai_compatible_answer_and_authorization(self):
        class Response:
            def raise_for_status(self): pass
            def json(self): return {"choices": [{"message": {"content": "grounded model answer"}}]}

        agent = GovernanceAgent(self.settings(base="https://provider.example/v1", key="secret", model="model"), self.store)
        with patch("app.agent.httpx.post", return_value=Response()) as post:
            answer = agent.query_task_evidence("task", "score change")
        self.assertEqual(answer.mode, "openai-compatible-grounded")
        self.assertEqual(answer.answer, "grounded model answer")
        self.assertEqual(post.call_args.args[0], "https://provider.example/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer secret")


if __name__ == "__main__":
    unittest.main()

