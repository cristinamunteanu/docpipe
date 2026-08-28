"""Transformation layer — orchestrates prompt lookup, LLM call, and schema parsing."""

from __future__ import annotations

import json

from docpipe.llm.base import LLMAdapter
from docpipe.models import ExtractedDocument, RoutingDecision, TransformResult
from docpipe.registry.prompts import get_prompt
from docpipe.schemas.registry import get_schema

__all__ = ["transform"]


def transform(
    extracted: ExtractedDocument,
    routing: RoutingDecision,
    adapter: LLMAdapter,
) -> TransformResult:
    """Run LLM-based extraction and return a validated TransformResult.

    Steps:
    1. Look up the target Pydantic schema class from the schema registry.
    2. Load the prompt template from the prompt registry.
    3. Format the prompt by injecting the JSON Schema and schema label.
    4. Delegate the LLM call to the adapter, which handles timing, parsing,
       and raises ExtractionError on schema violations or refusals.
    """
    schema_cls = get_schema(routing.schema_name, routing.schema_version)

    prompt_name = f"{routing.schema_name}_extraction"
    prompt_version = "1.0"
    prompt_record = get_prompt(prompt_name, prompt_version)

    # Use an empty instance as the template so the model sees the exact flat
    # structure to return, not the JSON Schema meta-document (which caused the
    # model to mirror the schema shape and wrap values inside "properties").
    schema_json = json.dumps(schema_cls().model_dump(), indent=2)
    formatted_prompt = prompt_record.template.format(
        schema_name=routing.schema_name,
        schema_json=schema_json,
    )

    return adapter.extract(
        text=extracted.full_text,
        schema_cls=schema_cls,
        prompt=formatted_prompt,
        document_id=extracted.document_id,
        schema_name=routing.schema_name,
        schema_version=routing.schema_version,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
    )
