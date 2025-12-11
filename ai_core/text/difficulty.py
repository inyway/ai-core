"""
Text difficulty assessment module.

This module provides functions for assessing the difficulty level of text
using CEFR (Common European Framework of Reference) levels.
"""

from ai_core.llm.client import call_llm_json
from ai_core.llm.schemas import LLMMessage
from ai_core.text.datatypes import DifficultyInput, DifficultyOutput

# System prompt for difficulty evaluation
SYSTEM_PROMPT = """You are a difficulty evaluator for Korean and English sentences.
Return CEFR level (A1–C2), a confidence score (0–1), and short reasoning.

Respond with JSON:
{"level": "A1"|"A2"|"B1"|"B2"|"C1"|"C2", "confidence": 0.0-1.0, "reasoning": "..."}"""


def evaluate_difficulty(input: DifficultyInput) -> DifficultyOutput:
    """
    Evaluate the difficulty level of a text.

    Args:
        input: DifficultyInput containing text and language hint.

    Returns:
        DifficultyOutput with level (A1-C2), confidence (0-1), and reasoning.

    Example:
        >>> result = evaluate_difficulty(DifficultyInput(text="Hello world"))
        >>> print(result.level)  # "A1"
    """
    messages = [
        LLMMessage(role="system", content=SYSTEM_PROMPT),
        LLMMessage(
            role="user",
            content=f"Language: {input.language}\n\nText: {input.text}",
        ),
    ]

    # Try schema-based parsing first
    try:
        result = call_llm_json(
            model="gpt-4o-mini",
            messages=messages,
            schema=DifficultyOutput,
        )
        # If schema worked, result.data is already a DifficultyOutput instance
        if isinstance(result.data, DifficultyOutput):
            return result.data
        # Fallback: result.data is a dict
        return DifficultyOutput(
            level=result.data.get("level", "B1"),
            confidence=float(result.data.get("confidence", 0.5)),
            reasoning=result.data.get("reasoning", ""),
        )
    except Exception:
        # Fallback: call without schema and parse dict manually
        result = call_llm_json(model="gpt-4o-mini", messages=messages)
        data = result.data
        return DifficultyOutput(
            level=data.get("level", "B1"),
            confidence=float(data.get("confidence", 0.5)),
            reasoning=data.get("reasoning", ""),
        )
