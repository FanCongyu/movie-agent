from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("DATA_DIR", "ml-1m"))
    artifact_dir: Path = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
    state_db: Path = Path(os.getenv("STATE_DB", "state/tasks.db"))
    hadoop_home: Path = Path(os.getenv("HADOOP_HOME", "/opt/hadoop"))
    hadoop_mode: str = os.getenv("HADOOP_MODE", "streaming")
    iteration1_dir: Path = Path(os.getenv("ITERATION1_RESULTS_DIR", "final_submission/MovieLens_Iteration1_Final/results"))
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "")

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)


settings = Settings()

