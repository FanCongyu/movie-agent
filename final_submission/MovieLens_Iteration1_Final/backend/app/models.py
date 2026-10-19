from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


RULE_VERSION = "clean-rules-v1.0.0"
SCORING_VERSION = "scoring-v1.0.0"


class TaskStatus(str, Enum):
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    PRE_EVALUATING = "PRE_EVALUATING"
    CLEANING = "CLEANING"
    POST_EVALUATING = "POST_EVALUATING"
    REPORTING = "REPORTING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


PROGRESS = {
    TaskStatus.QUEUED: 0,
    TaskStatus.VALIDATING: 8,
    TaskStatus.PRE_EVALUATING: 22,
    TaskStatus.CLEANING: 52,
    TaskStatus.POST_EVALUATING: 78,
    TaskStatus.REPORTING: 92,
    TaskStatus.SUCCEEDED: 100,
    TaskStatus.FAILED: 100,
}


class TaskCreate(BaseModel):
    prompt: str = Field(min_length=2, max_length=2000)
    data_version: str | None = None
    rule_version: str = RULE_VERSION
    scoring_version: str = SCORING_VERSION

    @field_validator("rule_version")
    @classmethod
    def registered_rule(cls, value: str) -> str:
        if value != RULE_VERSION:
            raise ValueError(f"未登记的清洗规则版本：{value}")
        return value

    @field_validator("scoring_version")
    @classmethod
    def registered_scoring(cls, value: str) -> str:
        if value != SCORING_VERSION:
            raise ValueError(f"未登记的评分版本：{value}")
        return value


class QuestionCreate(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


class TaskView(BaseModel):
    task_id: str
    status: TaskStatus
    progress: int
    prompt: str
    created_at: str
    updated_at: str
    error: str | None = None
    hadoop_applications: list[str] = []
    data_version: str | None = None
    clean_version: str | None = None


class QuestionAnswer(BaseModel):
    answer: str
    evidence: list[dict[str, Any]] = []
    mode: str
