"""
Google Gemini provider implementation.

This module provides the Gemini-specific implementation for LLM calls.
It uses the official Google Generative AI Python SDK.
"""

import json
import os
from typing import Any

import google.generativeai as genai

from ai_core.llm.schemas import LLMConfig, LLMMessage, LLMResponse


_client_configured = False


def _configure_client() -> None:
    """
    Configure the Google Generative AI client.

    Raises:
        ValueError: If GOOGLE_API_KEY environment variable is not set.
    """
    global _client_configured
    if _client_configured:
        return

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY environment variable is not set. "
            "Please set it to your Google API key."
        )
    genai.configure(api_key=api_key)
    _client_configured = True


def call_gemini(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
    json_mode: bool = False,
) -> LLMResponse:
    """
    Make a call to the Google Gemini API.

    Args:
        model: The model to use (e.g., "gemini-1.5-pro").
        messages: List of messages in the conversation.
        config: Optional configuration for the call.
        json_mode: If True, request JSON output format.

    Returns:
        LLMResponse containing the model's response.

    Raises:
        ValueError: If API key is not set.
        google.generativeai.GoogleAPIError: If the API call fails.
    """
    _configure_client()
    config = config or LLMConfig()

    # Build generation config
    generation_config = genai.GenerationConfig(
        temperature=config.temperature,
        max_output_tokens=config.max_tokens,
        top_p=config.top_p,
    )

    if json_mode:
        generation_config.response_mime_type = "application/json"

    # Create model instance
    gemini_model = genai.GenerativeModel(
        model_name=model,
        generation_config=generation_config,
    )

    # Convert messages to Gemini format
    # Gemini uses "user" and "model" roles, and handles system via system_instruction
    system_instruction = None
    gemini_messages: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "system":
            system_instruction = msg.content
        elif msg.role == "user":
            gemini_messages.append({"role": "user", "parts": [msg.content]})
        elif msg.role == "assistant":
            gemini_messages.append({"role": "model", "parts": [msg.content]})

    # If there's a system instruction, create a new model with it
    if system_instruction:
        gemini_model = genai.GenerativeModel(
            model_name=model,
            generation_config=generation_config,
            system_instruction=system_instruction,
        )

    # Start chat and send messages
    chat = gemini_model.start_chat(history=gemini_messages[:-1] if gemini_messages else [])

    # Send the last user message
    if gemini_messages:
        last_message = gemini_messages[-1]
        response = chat.send_message(last_message["parts"][0])
    else:
        # No messages, just generate
        response = gemini_model.generate_content("")

    content = response.text if response.text else ""

    # Extract usage if available
    usage = {}
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        usage = {
            "prompt_tokens": response.usage_metadata.prompt_token_count or 0,
            "completion_tokens": response.usage_metadata.candidates_token_count or 0,
            "total_tokens": response.usage_metadata.total_token_count or 0,
        }

    return LLMResponse(
        content=content,
        raw_response=response,
        model=model,
        usage=usage,
        finish_reason="stop",  # Gemini doesn't provide this directly
    )


def call_gemini_json(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
) -> tuple[dict[str, Any], LLMResponse]:
    """
    Make a call to Gemini and parse the response as JSON.

    Args:
        model: The model to use.
        messages: List of messages in the conversation.
        config: Optional configuration for the call.

    Returns:
        Tuple of (parsed JSON dict, LLMResponse).

    Raises:
        json.JSONDecodeError: If the response is not valid JSON.
    """
    response = call_gemini(
        model=model,
        messages=messages,
        config=config,
        json_mode=True,
    )

    data = json.loads(response.content)
    return data, response
