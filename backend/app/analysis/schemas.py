from __future__ import annotations

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Classifier = Literal["logistic_regression", "decision_tree"]
Clusterer = Literal["kmeans", "dbscan"]
Reducer = Literal["pca", "truncated_svd"]
UserID = Annotated[int, Field(gt=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class AnalysisConfig(StrictModel):
    n_clusters: int = Field(5, ge=2, le=30)
    eps: float = Field(2.0, gt=0, le=20)
    min_samples: int = Field(10, ge=2, le=200)
    min_history: int = Field(5, ge=1, le=100)
    n_components: int | None = Field(None, ge=2, le=19)
    retention: float | None = Field(0.90, gt=0, le=1)
    comparison_clusterer: Clusterer = "kmeans"

    @model_validator(mode="after")
    def dimension_or_retention(self):
        # Explicit dimension takes precedence, and is recorded as such.
        if self.n_components is not None:
            self.retention = None
        if self.n_components is None and self.retention is None:
            raise ValueError("请指定目标维数或信息保留阈值")
        return self


class AnalysisCreate(StrictModel):
    prompt: str = Field("训练并比较分类、聚类和降维的六种算法", min_length=2, max_length=2000)
    source_id: str = "packaged-iteration1"
    clean_version: str | None = None
    config: AnalysisConfig = Field(default_factory=AnalysisConfig)


class PredictionRequest(StrictModel):
    user_id: int = Field(gt=0)
    movie_id: int = Field(gt=0)
    as_of: int = Field(gt=0)
    algorithm: Classifier | None = None
    threshold: float | None = Field(None, ge=0, le=1)


class AnalysisOverrides(StrictModel):
    n_clusters: int | None = Field(None, ge=2, le=30)
    eps: float | None = Field(None, gt=0, le=20)
    min_samples: int | None = Field(None, ge=2, le=200)
    refit_subset: bool = False


class ClusterRequest(AnalysisOverrides):
    user_ids: list[UserID] = Field(default_factory=list, max_length=6040)
    algorithm: Clusterer | None = None


class ReductionRequest(AnalysisOverrides):
    user_ids: list[UserID] = Field(default_factory=list, max_length=6040)
    algorithm: Reducer | None = None
    n_components: int | None = Field(None, ge=2, le=19)
    retention: float | None = Field(None, gt=0, le=1)
    comparison_clusterer: Clusterer | None = None


class AgentRequest(AnalysisOverrides):
    question: str = Field(min_length=2, max_length=2000)
    user_id: int | None = Field(None, gt=0)
    movie_id: int | None = Field(None, gt=0)
    as_of: int | None = Field(None, gt=0)
    user_ids: list[UserID] = Field(default_factory=list, max_length=6040)
    algorithm: Literal["logistic_regression", "decision_tree", "kmeans", "dbscan", "pca", "truncated_svd"] | None = None
    n_components: int | None = Field(None, ge=2, le=19)
    retention: float | None = Field(None, gt=0, le=1)
    comparison_clusterer: Clusterer | None = None
    threshold: float | None = Field(None, ge=0, le=1)
