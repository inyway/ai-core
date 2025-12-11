"""
Unified LLM client interface.

This module provides a single entry point for all LLM calls, abstracting away
the differences between providers (OpenAI, Anthropic, Gemini).

Usage:
    from ai_core.llm import call_llm_json, LLMMessage

    messages = [
        LLMMessage(role="system", content="You are a helpful assistant."),
        LLMMessage(role="user", content="Analyze this text."),
    ]

    # Simple JSON response
    result = call_llm_json(model="gpt-4o", messages=messages)

    # With output schema validation
    from dataclasses import dataclass

    @dataclass
    class Analysis:
        sentiment: str
        confidence: float

    result = call_llm_json(model="gpt-4o", messages=messages, schema=Analysis)
"""

import json
from dataclasses import asdict, fields, is_dataclass
from typing import Any, TypeVar, get_type_hints

from ai_core.llm.schemas import (
    LLMConfig,
    LLMJSONResponse,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    get_provider_for_model,
)

T = TypeVar("T")


def _dataclass_to_json_schema(cls: type) -> dict[str, Any]:
    """
    Convert a dataclass to a JSON schema for structured outputs.

    This creates a schema that can be used with OpenAI's structured outputs feature.

    Args:
        cls: A dataclass class.

    Returns:
        JSON schema dictionary.
    """
    if not is_dataclass(cls):
        raise ValueError(f"{cls} is not a dataclass")

    type_hints = get_type_hints(cls)
    properties: dict[str, Any] = {}
    required: list[str] = []

    type_map = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }

    for field in fields(cls):
        field_type = type_hints.get(field.name, str)

        # Handle basic types
        if field_type in type_map:
            properties[field.name] = type_map[field_type]
        # Handle Optional types
        elif hasattr(field_type, "__origin__"):
            origin = getattr(field_type, "__origin__", None)
            if origin is list:
                args = getattr(field_type, "__args__", (str,))
                item_type = args[0] if args else str
                item_schema = type_map.get(item_type, {"type": "string"})
                properties[field.name] = {"type": "array", "items": item_schema}
            elif origin is dict:
                properties[field.name] = {"type": "object"}
            else:
                properties[field.name] = {"type": "string"}
        else:
            properties[field.name] = {"type": "string"}

        # All fields are required unless they have a default
        if field.default is field.default_factory:
            required.append(field.name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _instantiate_dataclass(cls: type[T], data: dict[str, Any]) -> T:
    """
    Create a dataclass instance from a dictionary.

    Args:
        cls: The dataclass class to instantiate.
        data: The data to populate the instance.

    Returns:
        An instance of the dataclass.
    """
    if not is_dataclass(cls):
        raise ValueError(f"{cls} is not a dataclass")

    # Only pass fields that exist in the dataclass
    valid_fields = {f.name for f in fields(cls)}
    filtered_data = {k: v for k, v in data.items() if k in valid_fields}

    return cls(**filtered_data)


def call_llm(
    model: str,
    messages: list[LLMMessage],
    config: LLMConfig | None = None,
) -> LLMResponse:
    """
    Make a call to an LLM provider.

    This function automatically routes to the correct provider based on the model name.

    Args:
        model: The model to use (e.g., "gpt-4o", "claude-3-5-sonnet-latest", "gemini-1.5-pro").
        messages: List of messages in the conversation.
        config: Optional configuration for the call.

    Returns:
        LLMResponse containing the model's response.

    Raises:
        ValueError: If the model is not recognized or API key is not set.

    Example:
        >>> messages = [LLMMessage(role="user", content="Hello!")]
        >>> response = call_llm("gpt-4o", messages)
        >>> print(response.content)
    """
    provider = get_provider_for_model(model)

    if provider == LLMProvider.OPENAI:
        from ai_core.llm.provider_openai import call_openai

        return call_openai(model=model, messages=messages, config=config)

    elif provider == LLMProvider.ANTHROPIC:
        from ai_core.llm.provider_anthropic import call_anthropic

        return call_anthropic(model=model, messages=messages, config=config)

    elif provider == LLMProvider.GEMINI:
        from ai_core.llm.provider_gemini import call_gemini

        return call_gemini(model=model, messages=messages, config=config)

    else:
        raise ValueError(f"Unsupported provider: {provider}")


def call_llm_json(
    model: str,
    messages: list[LLMMessage],
    schema: type[T] | None = None,
    config: LLMConfig | None = None,
) -> LLMJSONResponse:
    """
    Make an LLM call and parse the response as structured JSON.

    This is the primary interface for domain modules. It handles:
    - Provider routing based on model name
    - JSON mode/structured output configuration
    - Response parsing and optional schema validation

    Args:
        model: The model to use (e.g., "gpt-4o", "claude-3-5-sonnet-latest").
        messages: List of messages in the conversation. Should include instructions
            for the expected JSON format in the system or user message.
        schema: Optional dataclass type for the expected output. If provided,
            the response will be validated and converted to this type.
        config: Optional configuration for the call (temperature, max_tokens, etc.).

    Returns:
        LLMJSONResponse with:
        - data: Parsed JSON as dict, or dataclass instance if schema provided
        - raw_content: The raw text response
        - response: The underlying LLMResponse

    Raises:
        ValueError: If the model is not recognized or API key is not set.
        json.JSONDecodeError: If the response is not valid JSON.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class Sentiment:
        ...     label: str
        ...     score: float
        >>>
        >>> messages = [
        ...     LLMMessage(role="system", content="Analyze sentiment. Return JSON."),
        ...     LLMMessage(role="user", content="I love this product!"),
        ... ]
        >>> result = call_llm_json("gpt-4o", messages, schema=Sentiment)
        >>> print(result.data.label)  # "positive"
    """
    provider = get_provider_for_model(model)

    # Convert schema to JSON schema if provided (for OpenAI structured outputs)
    json_schema = None
    if schema is not None and is_dataclass(schema):
        json_schema = _dataclass_to_json_schema(schema)

    # Route to appropriate provider
    if provider == LLMProvider.OPENAI:
        from ai_core.llm.provider_openai import call_openai_json

        data, response = call_openai_json(
            model=model,
            messages=messages,
            config=config,
            json_schema=json_schema,
        )

    elif provider == LLMProvider.ANTHROPIC:
        from ai_core.llm.provider_anthropic import call_anthropic_json

        data, response = call_anthropic_json(
            model=model,
            messages=messages,
            config=config,
        )

    elif provider == LLMProvider.GEMINI:
        from ai_core.llm.provider_gemini import call_gemini_json

        data, response = call_gemini_json(
            model=model,
            messages=messages,
            config=config,
        )

    else:
        raise ValueError(f"Unsupported provider: {provider}")

    # Convert to dataclass if schema provided
    if schema is not None and is_dataclass(schema):
        data = _instantiate_dataclass(schema, data)

    return LLMJSONResponse(
        data=data,
        raw_content=response.content,
        response=response,
    )
