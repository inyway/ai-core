"""
LLM client abstraction layer.

This module provides a unified interface for calling different LLM providers
(OpenAI, Anthropic, Gemini) without coupling domain logic to specific APIs.

Usage:
    from ai_core.llm import call_llm_json, LLMMessage

    messages = [LLMMessage(role="user", content="Hello")]
    result = call_llm_json(model="gpt-4o", messages=messages)
"""

from ai_core.llm.client import call_llm_json
from ai_core.llm.schemas import LLMMessage, LLMResponse, LLMConfig

__all__ = ["call_llm_json", "LLMMessage", "LLMResponse", "LLMConfig"]
