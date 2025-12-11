"""
Anthropic provider implementation.

This module provides the Anthropic-specific implementation for LLM calls.
It uses the official Anthropic Python SDK.
"""

import json
import os
from typing import Any

from anthropic import Anthropic

from ai_core.llm.schemas import LLMConfig, LLMMessage, LLMResponse


def _get_client() -> Anthropic:
    """
    Get or create an Anthropic client instance.

    Returns:
        Configured Anthropic client.

    Raises:
        ValueError: If ANTHROPIC_API_KEY environment variable is not set.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Please set it to your Anthropic API key."
        )
    return Anthropic(api_key=api_key)


def call_anthropic(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
    json_mode: bool = False,
) -> LLMResponse:
    """
    Make a call to the Anthropic API.

    Args:
        model: The model to use (e.g., "claude-3-5-sonnet-latest").
        messages: List of messages in the conversation.
        config: Optional configuration for the call.
        json_mode: If True, append JSON instruction to system prompt.

    Returns:
        LLMResponse containing the model's response.

    Raises:
        ValueError: If API key is not set.
        anthropic.APIError: If the API call fails.
    """
    config = config or LLMConfig()
    client = _get_client()

    # Anthropic uses a separate system parameter
    system_content = ""
    conversation_messages: list[dict[str, str]] = []

    for msg in messages:
        if msg.role == "system":
            system_content = msg.content
        else:
            conversation_messages.append(msg.to_dict())

    # If JSON mode, add instruction to system prompt
    if json_mode:
        json_instruction = "\n\nYou must respond with valid JSON only. No other text."
        system_content = (system_content + json_instruction).strip()

    # Build request kwargs
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": conversation_messages,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
    }

    if system_content:
        kwargs["system"] = system_content

    response = client.messages.create(**kwargs)

    # Extract content from response
    content = ""
    if response.content:
        content = response.content[0].text

    return LLMResponse(
        content=content,
        raw_response=response,
        model=response.model,
        usage={
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        },
        finish_reason=response.stop_reason or "",
    )


def call_anthropic_json(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
) -> tuple[dict[str, Any], LLMResponse]:
    """
    Make a call to Anthropic and parse the response as JSON.

    Args:
        model: The model to use.
        messages: List of messages in the conversation.
        config: Optional configuration for the call.

    Returns:
        Tuple of (parsed JSON dict, LLMResponse).

    Raises:
        json.JSONDecodeError: If the response is not valid JSON.
    """
    response = call_anthropic(
        model=model,
        messages=messages,
        config=config,
        json_mode=True,
    )

    data = json.loads(response.content)
    return data, response
