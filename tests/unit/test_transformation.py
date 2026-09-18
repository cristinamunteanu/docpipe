"""Unit tests for the Transformation layer and OpenAI adapter (no real API calls)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
from uuid import uuid4

import openai
import pytest

from docpipe.llm import LLMAdapter, OpenAIAdapter
from docpipe.models import (
    ErrorType,
    ExtractedDocument,
    ExtractionError,
    ExtractionMethod,
    PageContent,
    RoutingDecision,
    StopReason,
    TransformResult,
)
from docpipe.registry import PromptNotFoundError, get_prompt, list_prompts
from docpipe.schemas import IncomeStatement, Invoice
from docpipe.transformation import transform

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_extracted(text: str = "Revenue: $1,000,000") -> ExtractedDocument:
    """Build a minimal ExtractedDocument with the given full text."""
    doc_id = uuid4()
    return ExtractedDocument(
        document_id=doc_id,
        pages=[PageContent(page_number=1, text=text)],
        extraction_method=ExtractionMethod.HTML,
    )


def _make_routing(schema_name: str = "income_statement") -> RoutingDecision:
    """Build a RoutingDecision for a given schema name."""
    return RoutingDecision(
        document_id=uuid4(),
        extraction_backend=ExtractionMethod.HTML,
        schema_name=schema_name,
        schema_version="1.0",
    )


def _fake_openai_response(content: str, finish_reason: str = "stop") -> MagicMock:
    """Build a mock openai ChatCompletion response object."""
    mock_usage = MagicMock()
    mock_usage.prompt_tokens = 100
    mock_usage.completion_tokens = 50

    mock_message = MagicMock()
    mock_message.content = content

    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_choice.finish_reason = finish_reason

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = mock_usage
    return mock_response


# ---------------------------------------------------------------------------
# Prompt Registry
# ---------------------------------------------------------------------------


def test_get_prompt_income_statement():
    """get_prompt returns a PromptRecord for income_statement_extraction."""
    record = get_prompt("income_statement_extraction", "1.0")
    assert record.name == "income_statement_extraction"
    assert record.version == "1.0"
    assert "{schema_json}" in record.template
    assert "{schema_name}" in record.template


def test_get_prompt_balance_sheet():
    """get_prompt returns a PromptRecord for balance_sheet_extraction."""
    record = get_prompt("balance_sheet_extraction", "1.0")
    assert record.name == "balance_sheet_extraction"


def test_get_prompt_invoice():
    """get_prompt returns a PromptRecord for invoice_extraction."""
    record = get_prompt("invoice_extraction", "1.0")
    assert record.name == "invoice_extraction"


def test_get_prompt_default_version():
    """get_prompt uses '1.0' when version is omitted."""
    record = get_prompt("invoice_extraction")
    assert record.version == "1.0"


def test_get_prompt_unknown_raises():
    """get_prompt raises PromptNotFoundError for unknown prompt names."""
    with pytest.raises(PromptNotFoundError):
        get_prompt("nonexistent_prompt")


def test_list_prompts_contains_all_three():
    """list_prompts includes all three registered prompt names."""
    names = {name for name, _ in list_prompts()}
    assert names == {
        "income_statement_extraction",
        "balance_sheet_extraction",
        "invoice_extraction",
    }


# ---------------------------------------------------------------------------
# OpenAIAdapter
# ---------------------------------------------------------------------------


def test_adapter_implements_protocol():
    """OpenAIAdapter satisfies the LLMAdapter Protocol."""
    with patch("docpipe.llm.openai_adapter.OpenAI"):
        adapter = OpenAIAdapter()
    assert isinstance(adapter, LLMAdapter)


def test_adapter_provider_name():
    """OpenAIAdapter.provider_name is 'openai'."""
    assert OpenAIAdapter.provider_name == "openai"


def test_adapter_default_model():
    """OpenAIAdapter defaults to gpt-4o-mini."""
    with patch("docpipe.llm.openai_adapter.OpenAI"):
        adapter = OpenAIAdapter()
    assert adapter.model_name == "gpt-4o-mini"


def test_adapter_custom_model():
    """OpenAIAdapter accepts a custom model name."""
    with patch("docpipe.llm.openai_adapter.OpenAI"):
        adapter = OpenAIAdapter(model="gpt-4o")
    assert adapter.model_name == "gpt-4o"


def test_adapter_successful_extraction():
    """OpenAIAdapter returns a TransformResult when the LLM returns valid JSON."""
    valid_json = json.dumps({"revenue": 1_000_000, "net_income": 200_000})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(valid_json)

    adapter = OpenAIAdapter(client=mock_client)
    doc_id = uuid4()
    result = adapter.extract(
        text="Some financial text",
        schema_cls=IncomeStatement,
        prompt="Extract as income_statement JSON",
        document_id=doc_id,
        schema_name="income_statement",
        schema_version="1.0",
        prompt_name="income_statement_extraction",
        prompt_version="1.0",
    )

    assert isinstance(result, TransformResult)
    assert result.document_id == doc_id
    assert result.provider == "openai"
    assert result.schema_name == "income_statement"
    assert result.stop_reason == StopReason.END_TURN
    assert result.input_tokens == 100
    assert result.output_tokens == 50
    assert isinstance(result.parsed_model, IncomeStatement)
    assert result.parsed_model.revenue == 1_000_000


def test_adapter_computes_transform_hash():
    """TransformResult.transform_hash is the SHA-256 of raw_llm_response."""
    import hashlib

    raw = json.dumps({"revenue": 500_000})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(raw)

    adapter = OpenAIAdapter(client=mock_client)
    result = adapter.extract(
        text="text",
        schema_cls=IncomeStatement,
        prompt="prompt",
        document_id=uuid4(),
        schema_name="income_statement",
        schema_version="1.0",
        prompt_name="income_statement_extraction",
        prompt_version="1.0",
    )

    assert result.transform_hash == hashlib.sha256(raw.encode()).hexdigest()


def test_adapter_schema_violation_raises():
    """OpenAIAdapter raises ExtractionError(LLM_SCHEMA_VIOLATION) for invalid JSON."""
    bad_json = json.dumps({"revenue": "not-a-number", "shares_outstanding": 0})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(bad_json)

    adapter = OpenAIAdapter(client=mock_client)
    with pytest.raises(ExtractionError) as exc_info:
        adapter.extract(
            text="text",
            schema_cls=IncomeStatement,
            prompt="prompt",
            document_id=uuid4(),
            schema_name="income_statement",
            schema_version="1.0",
            prompt_name="income_statement_extraction",
            prompt_version="1.0",
        )
    assert exc_info.value.error_type == ErrorType.LLM_SCHEMA_VIOLATION


def test_adapter_content_filter_raises_refusal():
    """OpenAIAdapter raises ExtractionError(LLM_REFUSAL) on content_filter finish_reason."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(
        "", finish_reason="content_filter"
    )

    adapter = OpenAIAdapter(client=mock_client)
    with pytest.raises(ExtractionError) as exc_info:
        adapter.extract(
            text="text",
            schema_cls=IncomeStatement,
            prompt="prompt",
            document_id=uuid4(),
            schema_name="income_statement",
            schema_version="1.0",
            prompt_name="income_statement_extraction",
            prompt_version="1.0",
        )
    assert exc_info.value.error_type == ErrorType.LLM_REFUSAL


def test_adapter_max_tokens_stop_reason():
    """finish_reason='length' maps to StopReason.MAX_TOKENS."""
    valid_json = json.dumps({"invoice_number": "INV-001"})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(
        valid_json, finish_reason="length"
    )

    adapter = OpenAIAdapter(client=mock_client)
    result = adapter.extract(
        text="text",
        schema_cls=Invoice,
        prompt="prompt",
        document_id=uuid4(),
        schema_name="invoice",
        schema_version="1.0",
        prompt_name="invoice_extraction",
        prompt_version="1.0",
    )
    assert result.stop_reason == StopReason.MAX_TOKENS


def test_adapter_passes_json_mode_to_openai():
    """OpenAIAdapter sets response_format={'type': 'json_object'} on every call."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(
        json.dumps({"revenue": 0})
    )

    adapter = OpenAIAdapter(client=mock_client)
    adapter.extract(
        text="text",
        schema_cls=IncomeStatement,
        prompt="prompt",
        document_id=uuid4(),
        schema_name="income_statement",
        schema_version="1.0",
        prompt_name="income_statement_extraction",
        prompt_version="1.0",
    )

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["response_format"] == {"type": "json_object"}


def test_adapter_sends_prompt_as_system_message():
    """Adapter sends the prompt string as the system role message."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(
        json.dumps({"revenue": 0})
    )

    adapter = OpenAIAdapter(client=mock_client)
    adapter.extract(
        text="document text here",
        schema_cls=IncomeStatement,
        prompt="MY SYSTEM PROMPT",
        document_id=uuid4(),
        schema_name="income_statement",
        schema_version="1.0",
        prompt_name="income_statement_extraction",
        prompt_version="1.0",
    )

    messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "MY SYSTEM PROMPT"}
    assert messages[1] == {"role": "user", "content": "document text here"}


# ---------------------------------------------------------------------------
# transform() orchestration
# ---------------------------------------------------------------------------


def test_transform_returns_transform_result():
    """transform() returns a TransformResult with correct metadata."""
    valid_json = json.dumps({"revenue": 750_000, "net_income": 100_000})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(valid_json)

    extracted = _make_extracted("Annual revenue was $750,000.")
    routing = _make_routing("income_statement")
    adapter = OpenAIAdapter(client=mock_client)

    result = transform(extracted, routing, adapter)

    assert isinstance(result, TransformResult)
    assert result.schema_name == "income_statement"
    assert result.schema_version == "1.0"
    assert result.prompt_name == "income_statement_extraction"
    assert result.prompt_version == "1.0"
    assert result.provider == "openai"
    assert isinstance(result.parsed_model, IncomeStatement)


def test_transform_injects_schema_json_into_prompt():
    """transform() formats the prompt so it contains the target schema's JSON Schema."""
    valid_json = json.dumps({"invoice_number": "INV-999"})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(valid_json)

    extracted = _make_extracted("Invoice details...")
    routing = _make_routing("invoice")
    adapter = OpenAIAdapter(client=mock_client)
    transform(extracted, routing, adapter)

    system_msg = mock_client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    assert "invoice_number" in system_msg  # field name from Invoice JSON Schema


def test_transform_document_id_propagates():
    """transform() passes extracted.document_id through to the TransformResult."""
    valid_json = json.dumps({"total_assets": 1_000_000})
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(valid_json)

    extracted = _make_extracted("Balance sheet data")
    routing = _make_routing("balance_sheet")
    adapter = OpenAIAdapter(client=mock_client)

    result = transform(extracted, routing, adapter)
    assert result.document_id == extracted.document_id


def test_transform_propagates_extraction_error():
    """transform() lets ExtractionError from the adapter propagate unchanged."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _fake_openai_response(
        "", finish_reason="content_filter"
    )

    extracted = _make_extracted("Some text")
    routing = _make_routing("income_statement")
    adapter = OpenAIAdapter(client=mock_client)

    with pytest.raises(ExtractionError) as exc_info:
        transform(extracted, routing, adapter)
    assert exc_info.value.error_type == ErrorType.LLM_REFUSAL


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------


@patch("docpipe.llm.openai_adapter.time.sleep")
def test_adapter_retries_on_rate_limit_then_succeeds(mock_sleep):
    """Adapter retries after RateLimitError and returns result on next success."""
    valid_json = json.dumps({"revenue": 1_000_000})
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        openai.RateLimitError("rate limited", response=MagicMock(), body={}),
        _fake_openai_response(valid_json),
    ]

    adapter = OpenAIAdapter(client=mock_client, max_retries=2)
    result = adapter.extract(
        text="text",
        schema_cls=IncomeStatement,
        prompt="prompt",
        document_id=uuid4(),
        schema_name="income_statement",
        schema_version="1.0",
        prompt_name="income_statement_extraction",
        prompt_version="1.0",
    )

    assert mock_client.chat.completions.create.call_count == 2
    assert isinstance(result, TransformResult)
    assert result.parsed_model.revenue == 1_000_000


@patch("docpipe.llm.openai_adapter.time.sleep")
def test_adapter_raises_transient_failure_after_retry_exhaustion(mock_sleep):
    """Adapter raises ExtractionError(TRANSIENT_FAILURE) when retry budget is exhausted."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.RateLimitError(
        "rate limited", response=MagicMock(), body={}
    )

    adapter = OpenAIAdapter(client=mock_client, max_retries=2)
    with pytest.raises(ExtractionError) as exc_info:
        adapter.extract(
            text="text",
            schema_cls=IncomeStatement,
            prompt="prompt",
            document_id=uuid4(),
            schema_name="income_statement",
            schema_version="1.0",
            prompt_name="income_statement_extraction",
            prompt_version="1.0",
        )

    assert exc_info.value.error_type == ErrorType.TRANSIENT_FAILURE
    assert mock_client.chat.completions.create.call_count == 3  # 1 initial + 2 retries


def test_adapter_wraps_non_retryable_openai_error():
    """Non-retryable OpenAI errors (e.g. auth) are wrapped immediately, no retry."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.AuthenticationError(
        "invalid key", response=MagicMock(), body={}
    )

    adapter = OpenAIAdapter(client=mock_client, max_retries=3)
    with pytest.raises(ExtractionError) as exc_info:
        adapter.extract(
            text="text",
            schema_cls=IncomeStatement,
            prompt="prompt",
            document_id=uuid4(),
            schema_name="income_statement",
            schema_version="1.0",
            prompt_name="income_statement_extraction",
            prompt_version="1.0",
        )

    assert exc_info.value.error_type == ErrorType.TRANSIENT_FAILURE
    assert mock_client.chat.completions.create.call_count == 1  # no retry
