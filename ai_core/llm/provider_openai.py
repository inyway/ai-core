"""
OpenAI provider implementation.

This module provides the OpenAI-specific implementation for LLM calls.
It uses the official OpenAI Python SDK and supports JSON mode for structured outputs.
"""

import json
import os
from typing import Any

from openai import OpenAI

from ai_core.llm.schemas import LLMConfig, LLMMessage, LLMResponse


def _get_client() -> OpenAI:
    """
    Get or create an OpenAI client instance.

    Returns:
        Configured OpenAI client.

    Raises:
        ValueError: If OPENAI_API_KEY environment variable is not set.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please set it to your OpenAI API key."
        )
    return OpenAI(api_key=api_key)


def call_openai(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
    json_mode: bool = False,
    json_schema: dict[str, Any] | None = None,
) -> LLMResponse:
    """
    Make a call to the OpenAI API.

    Args:
        model: The model to use (e.g., "gpt-4o", "gpt-4o-mini").
        messages: List of messages in the conversation.
        config: Optional configuration for the call.
        json_mode: If True, request JSON output format.
        json_schema: Optional JSON schema for structured outputs (requires json_mode=True).

    Returns:
        LLMResponse containing the model's response.

    Raises:
        ValueError: If API key is not set.
        openai.APIError: If the API call fails.
    """
    config = config or LLMConfig()
    client = _get_client()

    # Convert messages to dict format
    message_dicts = [msg.to_dict() for msg in messages]

    # Build request kwargs
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": message_dicts,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "top_p": config.top_p,
        "timeout": config.timeout,
    }

    # Handle JSON mode / structured outputs
    if json_schema is not None:
        # Use structured outputs with JSON schema (more reliable)
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": json_schema,
            },
        }
    elif json_mode:
        # Use basic JSON mode
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)

    # Extract response data
    choice = response.choices[0]
    content = choice.message.content or ""

    return LLMResponse(
        content=content,
        raw_response=response,
        model=response.model,
        usage={
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0,
        },
        finish_reason=choice.finish_reason or "",
    )


def call_openai_json(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
    json_schema: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], LLMResponse]:
    """
    Make a call to OpenAI and parse the response as JSON.

    This is a convenience wrapper that ensures JSON output and parses it.

    Args:
        model: The model to use.
        messages: List of messages in the conversation.
        config: Optional configuration for the call.
        json_schema: Optional JSON schema for structured outputs.

    Returns:
        Tuple of (parsed JSON dict, LLMResponse).

    Raises:
        json.JSONDecodeError: If the response is not valid JSON.
    """
    response = call_openai(
        model=model,
        messages=messages,
        config=config,
        json_mode=True,
        json_schema=json_schema,
    )

    data = json.loads(response.content)
    return data, response
