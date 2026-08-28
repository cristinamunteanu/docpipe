"""OpenAI LLM adapter — extracts structured data using the OpenAI chat API."""

from __future__ import annotations

import time
from uuid import UUID

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from docpipe.models import ErrorType, ExtractionError, StopReason, TransformResult

# Maps OpenAI finish_reason strings to the pipeline's StopReason enum.
_FINISH_REASON_MAP: dict[str, StopReason] = {
    "stop": StopReason.END_TURN,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
    "tool_calls": StopReason.TOOL_USE,
}


class OpenAIAdapter:
    """Calls the OpenAI chat completions API and parses the response into a Pydantic model."""

    provider_name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", client: OpenAI | None = None) -> None:
        """Initialise with a model name and an optional pre-built client (useful for testing)."""
        self.model_name = model
        self._client = client or OpenAI()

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
        """Send the document text to OpenAI and return a validated TransformResult.

        The system message carries the extraction instructions and target JSON schema.
        The user message carries the raw document text. JSON mode is enabled so the
        model is constrained to return a valid JSON object.

        Raises ExtractionError(LLM_REFUSAL) when finish_reason is 'content_filter'.
        Raises ExtractionError(LLM_SCHEMA_VIOLATION) when the JSON does not match schema_cls.
        """
        t0 = time.perf_counter()

        response = self._client.chat.completions.create(
            model=self.model_name,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
        )

        latency_ms = int((time.perf_counter() - t0) * 1000)

        choice = response.choices[0]
        finish_reason = choice.finish_reason or "stop"
        stop_reason = _FINISH_REASON_MAP.get(finish_reason, StopReason.END_TURN)

        if stop_reason == StopReason.REFUSAL:
            raise ExtractionError(
                f"OpenAI refused to process the document (finish_reason='{finish_reason}')",
                error_type=ErrorType.LLM_REFUSAL,
                document_id=document_id,
            )

        raw = choice.message.content or ""

        try:
            parsed = schema_cls.model_validate_json(raw)
        except ValidationError as exc:
            raise ExtractionError(
                f"OpenAI response did not match schema '{schema_name}': {exc}",
                error_type=ErrorType.LLM_SCHEMA_VIOLATION,
                document_id=document_id,
            ) from exc

        usage = response.usage
        return TransformResult(
            document_id=document_id,
            schema_name=schema_name,
            schema_version=schema_version,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            parsed_model=parsed,
            raw_llm_response=raw,
            provider=self.provider_name,
            model_used=self.model_name,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            stop_reason=stop_reason,
            transform_latency_ms=latency_ms,
        )
