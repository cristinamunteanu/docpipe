"""Pipeline data contracts — typed shapes passed between every layer."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ExtractionMethod(StrEnum):
    """Backend used to convert raw bytes into text."""

    PDFPLUMBER = "pdfplumber"
    PYPDF = "pypdf"
    VISION = "vision"
    DOCX = "docx"
    HTML = "html"


class StopReason(StrEnum):
    """LLM-reported reason the generation ended."""

    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    TOOL_USE = "tool_use"


class ErrorType(StrEnum):
    """Categorical label stored on quarantine records."""

    UNSUPPORTED_FORMAT = "unsupported_format"
    CORRUPT_FILE = "corrupt_file"
    PASSWORD_PROTECTED = "password_protected"
    LLM_SCHEMA_VIOLATION = "llm_schema_violation"
    LLM_REFUSAL = "llm_refusal"
    TRANSIENT_FAILURE = "transient_failure"
    LOW_CONFIDENCE = "low_confidence"


class PipelineStatus(StrEnum):
    """Terminal status of a full pipeline run for a single document."""

    STORED = "stored"
    QUARANTINED = "quarantined"
    DUPLICATE = "duplicate"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Layer errors
# ---------------------------------------------------------------------------


class ExtractionError(Exception):
    """Raised for unrecoverable problems during extraction."""

    def __init__(
        self, message: str, *, error_type: ErrorType, document_id: UUID
    ) -> None:
        """Attach structured metadata so the orchestrator can route to quarantine."""
        super().__init__(message)
        self.error_type = error_type
        self.document_id = document_id


class RoutingError(Exception):
    """Raised when the Document Router cannot select a backend for a document."""

    def __init__(
        self, message: str, *, error_type: ErrorType, document_id: UUID
    ) -> None:
        """Attach structured metadata so the orchestrator can route to quarantine."""
        super().__init__(message)
        self.error_type = error_type
        self.document_id = document_id


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class PageContent(BaseModel):
    """Text and optional layout metadata for a single document page."""

    model_config = ConfigDict(strict=True, frozen=True)

    page_number: int
    text: str
    bounding_boxes: list[dict[str, float]] = Field(default_factory=list)


class Violation(BaseModel):
    """A single business-rule failure produced by the validation layer."""

    model_config = ConfigDict(strict=True, frozen=True)

    field: str
    rule: str
    message: str


# ---------------------------------------------------------------------------
# Pipeline stage outputs
# ---------------------------------------------------------------------------


class DocumentRecord(BaseModel):
    """Raw document as ingested — deduplication key is content_hash."""

    model_config = ConfigDict(strict=True)

    id: UUID = Field(default_factory=uuid4)
    source_uri: str
    content_hash: str
    raw_bytes: bytes
    mime_type: str
    ingested_at: str  # ISO-8601; str keeps this model free of tz-aware datetime deps

    @field_validator("content_hash")
    @classmethod
    def validate_sha256_hex(cls, v: str) -> str:
        """Reject anything that is not a 64-character lowercase hex string."""
        if len(v) != 64 or not all(c in "0123456789abcdef" for c in v):
            raise ValueError(
                "content_hash must be a SHA-256 hex digest (64 lowercase hex chars)"
            )
        return v


class RoutingDecision(BaseModel):
    """Document Router output — selects extraction backend and target schema."""

    model_config = ConfigDict(strict=True, frozen=True)

    document_id: UUID
    extraction_backend: ExtractionMethod
    schema_name: str
    schema_version: str


class ExtractedDocument(BaseModel):
    """Extraction layer output — LLM-ready text with provenance."""

    model_config = ConfigDict(strict=True)

    document_id: UUID
    pages: list[PageContent]
    extraction_method: ExtractionMethod
    extraction_warnings: list[str] = Field(default_factory=list)

    # Computed by model_validator — do not set manually.
    full_text: str = ""
    extraction_hash: str = ""

    @model_validator(mode="after")
    def compute_text_and_hash(self) -> ExtractedDocument:
        """Concatenate page text and compute SHA-256 over the result."""
        self.full_text = "\n\n".join(p.text for p in self.pages)
        self.extraction_hash = hashlib.sha256(self.full_text.encode()).hexdigest()
        return self


class TransformResult(BaseModel):
    """Transformation layer output — LLM extraction with full provenance."""

    model_config = ConfigDict(strict=True)

    document_id: UUID
    schema_name: str
    schema_version: str
    prompt_name: str
    prompt_version: str
    parsed_model: Any  # Concrete Pydantic model; type varies per schema
    raw_llm_response: str = Field(repr=False)  # Kept for audit; excluded from repr
    provider: str
    model_used: str
    input_tokens: int
    output_tokens: int
    stop_reason: StopReason
    transform_latency_ms: int

    # Computed by model_validator — do not set manually.
    transform_hash: str = ""

    @model_validator(mode="after")
    def compute_transform_hash(self) -> TransformResult:
        """SHA-256 over the raw LLM response for reproducibility auditing."""
        self.transform_hash = hashlib.sha256(self.raw_llm_response.encode()).hexdigest()
        return self


class ValidationReport(BaseModel):
    """Validation layer output — business-rule results and confidence score."""

    model_config = ConfigDict(strict=True)

    document_id: UUID
    violations: list[Violation] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)

    # Computed by model_validator — do not set manually.
    passed: bool = True

    @model_validator(mode="after")
    def compute_passed(self) -> ValidationReport:
        """A report passes only when there are no violations."""
        self.passed = len(self.violations) == 0
        return self


class PipelineOutcome(BaseModel):
    """Orchestrator output — the terminal result of running one document through the pipeline."""

    model_config = ConfigDict(strict=True, frozen=True)

    document_id: UUID
    status: PipelineStatus
    content_hash: str | None = None
    error_type: ErrorType | None = None
    error_message: str | None = None
