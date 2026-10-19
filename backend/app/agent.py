from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from .config import Settings
from .db import TaskStore
from .models import QuestionAnswer, TaskStatus


SYSTEM_PROMPT = """你是 MovieLens 数据治理 Agent。只能根据提供的任务报告回答，不得补造数字或结论。
每个数字必须能在报告中找到。明确区分修复、去重和隔离，并保留关于现实真实性与历史时效性的限制。
请用简洁中文回答；如果证据不足，明确说无法从本次任务判断。"""


class GovernanceAgent:
    """Controlled Agent tools used by both the REST API and optional LLM."""

    def __init__(self, settings: Settings, store: TaskStore):
        self.settings = settings
        self.store = store

    def run_governance(self, task_id: str) -> dict[str, Any]:
        """Return the registered task; execution is owned by the task worker."""
        return self.store.get(task_id)

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        return self.store.get(task_id)

    def _report(self, task_id: str) -> dict[str, Any]:
        task = self.store.get(task_id)
        if task["status"] != TaskStatus.SUCCEEDED.value or not task["result_path"]:
            raise ValueError(f"任务尚未成功完成，当前状态为 {task['status']}")
        return json.loads(Path(task["result_path"]).read_text(encoding="utf-8"))

    def query_task_evidence(self, task_id: str, question: str) -> QuestionAnswer:
        report = self._report(task_id)
        answer, evidence = self._offline_answer(report, question)
        mode = "offline-grounded"
        if self.settings.llm_enabled:
            try:
                answer = self._llm_answer(report, question, answer)
                mode = "openai-compatible-grounded"
            except Exception:
                mode = "offline-grounded-fallback"
        self.store.add_message(task_id, "user", question, [])
        self.store.add_message(task_id, "assistant", answer, evidence)
        return QuestionAnswer(answer=answer, evidence=evidence, mode=mode)

    def _offline_answer(self, report: dict, question: str) -> tuple[str, list[dict[str, Any]]]:
        text = question.lower()
        if any(word in text for word in ("分数", "评分", "提高", "变化", "准确", "完整", "唯一", "一致", "时效", "score", "unique", "accurate", "complete", "consistent", "change")):
            rows = []
            evidence = []
            for name in ("Accurate", "Complete", "Unique", "Up-to-date", "Consistent"):
                before = report["scores"]["before"][name]
                after = report["scores"]["after"][name]
                rows.append(f"{name} {before:.2f}→{after:.2f}（{after-before:+.2f}）")
                evidence.append({"metric": name, "before": before, "after": after})
            return "；".join(rows) + "。这些分数使用同一 scoring-v1.0.0 口径。", evidence
        if any(word in text for word in ("隔离", "删除", "去重", "异常", "问题", "处理", "quarantine", "duplicate", "issue", "clean")):
            chunks = []
            evidence = []
            for table, values in report["disposition"].items():
                chunks.append(f"{table}：修复 {values['repaired']}、去重 {values['duplicate']}、隔离 {values['quarantine']}")
                evidence.append({"table": table, **values})
            top = sorted(report["quarantine_reasons"].items(), key=lambda item: item[1], reverse=True)[:5]
            return "；".join(chunks) + "。主要隔离原因：" + "、".join(f"{name}={count}" for name, count in top) + "。隔离不等于修复。", evidence + [{"top_reasons": top}]
        if any(word in text for word in ("t1", "t2", "时间", "训练", "验证", "测试")):
            split = report["time_split"]
            answer = f"T1={split['t1']}（{split['t1_utc']}），T2={split['t2']}（{split['t2_utc']}）；训练/验证/测试记录数为 {split['counts']}。相同时间戳不会跨集合拆分。"
            return answer, [{"time_split": split}]
        if any(word in text for word in ("版本", "哈希", "依据", "hadoop", "yarn", "执行")):
            execution = report["execution"]
            answer = f"原始版本 {report['data_version']}，清洗版本 {report['clean_version']}。执行引擎：{execution['engine']}；Hadoop 验证状态={execution['verified_hadoop']}；作业编号：{execution['applications']}。"
            return answer, [{"versions": report["versions"]}, execution]
        return (
            "本地兜底 Agent 可回答评分变化、异常处置、T1/T2、版本与 Hadoop 执行依据。当前问题无法仅凭已登记证据可靠回答，请改问上述内容或配置兼容大模型接口。",
            [{"available_evidence": ["scores", "disposition", "time_split", "versions", "execution"]}],
        )

    def _llm_answer(self, report: dict, question: str, fallback: str) -> str:
        base = self.settings.llm_base_url.rstrip("/")
        endpoint = base if base.endswith("/chat/completions") else base + "/chat/completions"
        compact = {
            "scores": report["scores"],
            "disposition": report["disposition"],
            "fixes": report["fixes"],
            "quarantine_reasons": report["quarantine_reasons"],
            "time_split": report["time_split"],
            "limitations": report["limitations"],
            "execution": report["execution"],
        }
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"任务报告：\n{json.dumps(compact, ensure_ascii=False)}\n\n问题：{question}\n\n离线证据摘要：{fallback}"},
            ],
        }
        response = httpx.post(endpoint, headers={"Authorization": f"Bearer {self.settings.llm_api_key}"}, json=payload, timeout=25)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        if not content:
            raise ValueError("模型返回空答案")
        return content
