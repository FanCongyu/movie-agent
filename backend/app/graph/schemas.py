from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


RecommendationAlgorithm = Literal["content_genre", "item_item_cf"]
CommunityAlgorithm = Literal["modularity_greedy", "label_propagation"]
LinkAlgorithm = Literal["pagerank", "personalized_pagerank"]
GraphAlgorithm = RecommendationAlgorithm | CommunityAlgorithm | LinkAlgorithm


class GraphCreate(StrictModel):
    source_id: str = "packaged-iteration1"
    analysis_run_id: str
    min_co_ratings: int = Field(3, ge=1, le=100)
    min_user_history: int = Field(3, ge=1, le=100)


class RecommendRequest(StrictModel):
    user_id: int = Field(gt=0)
    limit: int = Field(10, ge=1, le=50)
    algorithm: RecommendationAlgorithm | None = None
    exclude_movie_ids: list[int] = Field(default_factory=list, max_length=500)


class CommunityRequest(StrictModel):
    movie_id: int | None = Field(None, gt=0)
    limit: int = Field(10, ge=1, le=50)
    algorithm: CommunityAlgorithm | None = None


class LinkRequest(StrictModel):
    movie_id: int | None = Field(None, gt=0)
    user_id: int | None = Field(None, gt=0)
    genre: str | None = Field(None, min_length=1, max_length=80)
    limit: int = Field(10, ge=1, le=50)
    algorithm: LinkAlgorithm | None = None


class GraphAgentRequest(StrictModel):
    question: str = Field(min_length=2, max_length=2000)
    user_id: int | None = Field(None, gt=0)
    movie_id: int | None = Field(None, gt=0)
    genre: str | None = Field(None, min_length=1, max_length=80)
    limit: int = Field(10, ge=1, le=50)
    algorithm: GraphAlgorithm | None = None
    exclude_movie_ids: list[int] = Field(default_factory=list, max_length=500)
