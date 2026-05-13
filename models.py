from __future__ import annotations

from datetime import date, datetime
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from helpers import normalize_deploy_status


def _split_csv(value: Union[str, List[str], None]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return [x.strip() for x in str(value).split(",") if x.strip()]


class WorkUpdate(BaseModel):
    """One work log row. summary can be short if stack fields carry the facts."""

    summary: str = Field(
        default="",
        description="Free-text notes; optional if stack fields describe the change",
    )
    repos: List[str] = Field(default_factory=list)
    links: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    python_version: Optional[str] = Field(default=None)
    tensorflow_version: Optional[str] = Field(default=None)
    ml_models: List[str] = Field(default_factory=list)
    branch: Optional[str] = Field(default=None, description="Git branch (optional)")
    work_date: Optional[date] = Field(default=None)
    entry_id: Optional[str] = Field(default=None)
    deployed: Optional[str] = Field(
        default=None,
        description=(
            "Canonical deploy status: 'not_deployed' | 'sent_for_deployment' | 'deployed'. "
            "Booleans and legacy 'yes'/'no' are accepted and normalized."
        ),
    )
    cluster: Optional[str] = Field(default=None)
    namespace: Optional[str] = Field(default=None)

    @field_validator("repos", "links", "tags", "ml_models", mode="before")
    @classmethod
    def parse_csv_lists(cls, v: Union[str, List[str], None]) -> List[str]:
        return _split_csv(v)

    @field_validator("work_date", mode="before")
    @classmethod
    def parse_work_date(cls, v: Union[str, date, datetime, None]) -> Optional[date]:
        if v is None or v == "":
            return None
        if isinstance(v, date) and not isinstance(v, datetime):
            return v
        if isinstance(v, datetime):
            return v.date()
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return None
            try:
                return date.fromisoformat(s[:10])
            except ValueError:
                return datetime.strptime(s[:10], "%Y-%m-%d").date()
        return None

    @field_validator(
        "cluster",
        "namespace",
        "python_version",
        "tensorflow_version",
        "branch",
        mode="before",
    )
    @classmethod
    def strip_optional_str(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    @field_validator("deployed", mode="before")
    @classmethod
    def normalize_deployed(cls, v: object) -> Optional[str]:
        canon = normalize_deploy_status(v)
        return canon or None

    @model_validator(mode="after")
    def has_minimum_content(self) -> WorkUpdate:
        if (
            not (self.summary or "").strip()
            and not self.repos
            and not self.ml_models
            and not self.python_version
            and not self.tensorflow_version
        ):
            raise ValueError(
                "Provide at least a note, repos, models/services, or Python/TensorFlow versions."
            )
        return self


class SaveLogResponse(BaseModel):
    status: str = "success"
    entry_id: str
    message: str = "Memory synchronized."


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1)


class StructuredAnswer(BaseModel):
    summary: str = ""
    headline: str = ""
    details: str = ""
    repos: List[str] = Field(default_factory=list)
    models: List[str] = Field(default_factory=list)
    work_dates: List[str] = Field(default_factory=list)
    links: List[str] = Field(default_factory=list)
    branch: str = ""
    python_version: str = ""
    tensorflow_version: str = ""
    deployed: Optional[str] = None
    cluster: str = ""
    namespace: str = ""
    entry_ids: List[str] = Field(
        default_factory=list,
        description="Memory entry ids the answer actually relied on.",
    )


class QueryResponse(BaseModel):
    answer: str
    structured: StructuredAnswer
    thinking: str = ""
    checks: List[str] = Field(default_factory=list)
    source_dates: List[str] = Field(default_factory=list)
    relevant_links: List[str] = Field(default_factory=list)


class MemoryEntrySummary(BaseModel):
    entry_id: str
    work_date: str
    summary: str
    repos: List[str] = Field(default_factory=list)
    branch: str = ""
    python_version: str = ""
    tensorflow_version: str = ""
    logged_at: str = ""
    updated_at: str = ""


class MatchRow(BaseModel):
    entry_id: str
    work_date: str
    summary: str
    repos: List[str]
    ml_models: List[str]
    python_norm: str
    tensorflow_norm: str
    branch: str = ""
    links: List[str]
    deployed: str
    cluster: str
    namespace: str


class RetrievalHit(BaseModel):
    entry_id: str = ""
    document: str
    work_date: str
    repos: str
    links: str
    tags: str
    ml_models: str = ""
    branch: str = ""
    python_version: str = ""
    tensorflow_version: str = ""
    deployed: str = ""
    cluster: str = ""
    namespace: str = ""
    distance: Optional[float] = None
