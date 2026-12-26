"""Pydantic schemas shared across routers and services."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


CANONICAL_FIELDS = [
    "review_text",
    "rating",
    "category",
    "timestamp",
    "product_id",
    "reviewer_id",
]


class SchemaMapUpdateRequest(BaseModel):
    schema_map: Dict[str, Optional[str]] = Field(
        ...,
        description="Mapping from canonical keys to detected source column names.",
    )


class DatasetDownloadRequest(BaseModel):
    dataset_handle: Optional[str] = Field(
        default=None,
        description="Kaggle dataset handle, defaults to rogate16/amazon-reviews-2018-full-dataset",
    )
    max_rows: Optional[int] = Field(
        default=100000,
        ge=1000,
        le=500000,
        description="Maximum rows to ingest into the raw Parquet cache for responsive analytics.",
    )
    actor_role: str = Field(default="Admin")


class CleanRequest(BaseModel):
    use_pyspark: Optional[bool] = Field(
        default=None,
        description="Force PySpark (true), Pandas fallback (false), or auto-detect (null).",
    )
    schema_map: Optional[Dict[str, Optional[str]]] = None
    top_n_words: int = Field(default=30, ge=5, le=100)
    actor_role: str = Field(default="Admin")


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)


class SamplingRequest(BaseModel):
    sample_sizes: List[int] = Field(default=[500, 1000, 5000])
    seed: int = Field(default=42)


class TrainModelsRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    max_samples: int = Field(default=15000, ge=500, le=60000)
    include_lstm: bool = Field(default=False)
    include_distilbert: bool = Field(default=False)
    distilbert_max_samples: int = Field(default=500, ge=100, le=2000)
    distilbert_train_samples: int = Field(default=1200, ge=200, le=5000)
    lstm_epochs: int = Field(default=4, ge=1, le=10)
    bert_epochs: int = Field(default=2, ge=1, le=5)
    actor_role: str = Field(default="Analyst")


class ModerationActionRequest(BaseModel):
    review_id: str
    status: str = Field(..., pattern="^(pending|approved|quarantined|dismissed)$")
    reason: Optional[str] = None
    actor_role: str = Field(default="Admin")


class HealthResponse(BaseModel):
    status: str
    version: str
    dataset_loaded: bool
    cleaned_ready: bool
    pyspark_available: bool
    java_available: bool
    python_version: str
    details: Dict[str, Any] = Field(default_factory=dict)
