"""
Text summarization module.

This module provides functions for summarizing text content using LLMs.
"""

from ai_core.llm import LLMConfig, LLMMessage, call_llm_json
from ai_core.text.datatypes import SummarizationInput, SummarizationOutput

# Default model for summarization
DEFAULT_MODEL = "gpt-4o-mini"


def summarize(
    input: SummarizationInput,
    model: str = DEFAULT_MODEL,
    config: LLMConfig | None = None,
) -> SummarizationOutput:
    """
    Summarize the provided text.

    Args:
        input: SummarizationInput containing the text and configuration.
        model: The LLM model to use.
        config: Optional LLM configuration.

    Returns:
        SummarizationOutput with the summary and key points.

    Raises:
        NotImplementedError: This function is not yet implemented.
    """
    # TODO: Implement summarization logic
    raise NotImplementedError("summarize() is not yet implemented")
