"""
Common schemas and types for the LLM abstraction layer.

This module defines the data structures used across all LLM providers,
ensuring a consistent interface regardless of which provider is used.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


@dataclass(frozen=True)
class LLMMessage:
    """
    A single message in an LLM conversation.

    Attributes:
        role: The role of the message sender ("system", "user", or "assistant").
        content: The text content of the message.
    """

    role: Literal["system", "user", "assistant"]
    content: str

    def to_dict(self) -> dict[str, str]:
        """Convert to dictionary format for API calls."""
        return {"role": self.role, "content": self.content}


@dataclass
class LLMConfig:
    """
    Configuration for LLM calls.

    Attributes:
        temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
        max_tokens: Maximum tokens in the response.
        top_p: Nucleus sampling parameter.
        timeout: Request timeout in seconds.
    """

    temperature: float = 0.7
    max_tokens: int = 4096
    top_p: float = 1.0
    timeout: float = 60.0


@dataclass
class LLMResponse:
    """
    Response from an LLM call.

    Attributes:
        content: The text content of the response.
        raw_response: The raw response object from the provider (for debugging).
        model: The actual model used (may differ from requested if aliased).
        usage: Token usage statistics.
        finish_reason: Why the model stopped generating (e.g., "stop", "length").
    """

    content: str
    raw_response: Any = field(default=None, repr=False)
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""


@dataclass
class LLMJSONResponse:
    """
    Response from an LLM call that returns structured JSON.

    Attributes:
        data: The parsed JSON data as a dictionary or dataclass instance.
        raw_content: The raw text content before parsing.
        response: The underlying LLMResponse.
    """

    data: dict[str, Any] | Any
    raw_content: str
    response: LLMResponse


# Model name to provider mapping
# This allows users to just specify "gpt-4o" without knowing the provider
MODEL_PROVIDER_MAP: dict[str, LLMProvider] = {
    # OpenAI models
    "gpt-4o": LLMProvider.OPENAI,
    "gpt-4o-mini": LLMProvider.OPENAI,
    "gpt-4-turbo": LLMProvider.OPENAI,
    "gpt-4": LLMProvider.OPENAI,
    "gpt-3.5-turbo": LLMProvider.OPENAI,
    "o1": LLMProvider.OPENAI,
    "o1-mini": LLMProvider.OPENAI,
    "o1-preview": LLMProvider.OPENAI,
    "o3-mini": LLMProvider.OPENAI,
    # Anthropic models
    "claude-3-5-sonnet-latest": LLMProvider.ANTHROPIC,
    "claude-3-5-sonnet-20241022": LLMProvider.ANTHROPIC,
    "claude-3-5-haiku-latest": LLMProvider.ANTHROPIC,
    "claude-3-opus-latest": LLMProvider.ANTHROPIC,
    "claude-sonnet-4-20250514": LLMProvider.ANTHROPIC,
    "claude-opus-4-20250514": LLMProvider.ANTHROPIC,
    # Gemini models
    "gemini-2.0-flash": LLMProvider.GEMINI,
    "gemini-2.0-flash-lite": LLMProvider.GEMINI,
    "gemini-1.5-pro": LLMProvider.GEMINI,
    "gemini-1.5-flash": LLMProvider.GEMINI,
}


def get_provider_for_model(model: str) -> LLMProvider:
    """
    Determine the provider for a given model name.

    Args:
        model: The model name (e.g., "gpt-4o", "claude-3-5-sonnet-latest").

    Returns:
        The LLMProvider enum value.

    Raises:
        ValueError: If the model is not recognized.
    """
    if model in MODEL_PROVIDER_MAP:
        return MODEL_PROVIDER_MAP[model]

    # Fallback: try to infer from model name prefix
    model_lower = model.lower()
    if model_lower.startswith(("gpt-", "o1", "o3")):
        return LLMProvider.OPENAI
    if model_lower.startswith("claude"):
        return LLMProvider.ANTHROPIC
    if model_lower.startswith("gemini"):
        return LLMProvider.GEMINI

    raise ValueError(
        f"Unknown model: {model}. "
        f"Supported models: {list(MODEL_PROVIDER_MAP.keys())}"
    )
