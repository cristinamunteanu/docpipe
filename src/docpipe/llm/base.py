"""LLM adapter Protocol — the contract every provider adapter must satisfy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel

from docpipe.models import TransformResult


@runtime_checkable
class LLMAdapter(Protocol):
    """Provider-agnostic interface for LLM-based structured extraction.

    Concrete adapters (OpenAI, Anthropic, Gemini, Ollama) implement this
    Protocol. The Transformation layer only ever depends on this interface.
    """

    provider_name: str
    model_name: str

    def extract(
        self,
        text: str,
        schema_cls: type[BaseModel],
        prompt: str,
        *,
        document_id: UUID,
        schema_name: str,
        schema_version: str,
        prompt_name: str,
        prompt_version: str,
    ) -> TransformResult:
        """Call the LLM and return a validated TransformResult.

        Raises ExtractionError(LLM_SCHEMA_VIOLATION) when the response cannot
        be parsed into schema_cls, and ExtractionError(LLM_REFUSAL) when the
        provider refuses to process the content.
        """
        ...
