"""LLM adapter layer — provider-agnostic extraction interface."""

from __future__ import annotations

from docpipe.llm.base import LLMAdapter
from docpipe.llm.openai_adapter import OpenAIAdapter

__all__ = ["LLMAdapter", "OpenAIAdapter"]
