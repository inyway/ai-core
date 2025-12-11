"""
JSON formatting utilities.

This module provides helpers for working with JSON in LLM interactions,
including parsing potentially malformed JSON and formatting for prompts.
"""

import json
import re
from typing import Any


def format_json(data: Any, indent: int = 2) -> str:
    """
    Format data as a pretty-printed JSON string.

    Args:
        data: The data to format (dict, list, or any JSON-serializable type).
        indent: Number of spaces for indentation.

    Returns:
        Formatted JSON string.

    Example:
        >>> data = {"name": "test", "score": 95}
        >>> print(format_json(data))
        {
          "name": "test",
          "score": 95
        }
    """
    return json.dumps(data, indent=indent, ensure_ascii=False)


def parse_json_response(text: str) -> dict[str, Any]:
    """
    Parse JSON from an LLM response, handling common issues.

    LLMs sometimes return JSON with:
    - Markdown code blocks (```json ... ```)
    - Leading/trailing text
    - Minor formatting issues

    This function attempts to extract and parse valid JSON from such responses.

    Args:
        text: The raw text response from an LLM.

    Returns:
        Parsed JSON as a dictionary.

    Raises:
        json.JSONDecodeError: If no valid JSON can be extracted.

    Example:
        >>> text = '''Here's the analysis:
        ... ```json
        ... {"score": 85, "level": "B2"}
        ... ```
        ... '''
        >>> result = parse_json_response(text)
        >>> print(result)
        {'score': 85, 'level': 'B2'}
    """
    # First, try direct parsing
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from markdown code blocks
    code_block_pattern = r"```(?:json)?\s*\n?([\s\S]*?)\n?```"
    matches = re.findall(code_block_pattern, text)
    if matches:
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

    # Try to find JSON object by braces
    brace_pattern = r"\{[\s\S]*\}"
    matches = re.findall(brace_pattern, text)
    if matches:
        # Try each match, starting with the longest (most likely to be complete)
        for match in sorted(matches, key=len, reverse=True):
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue

    # If all else fails, raise an error
    raise json.JSONDecodeError(
        f"Could not extract valid JSON from response",
        text,
        0,
    )


def extract_json_array(text: str) -> list[Any]:
    """
    Extract a JSON array from an LLM response.

    Similar to parse_json_response but specifically for array responses.

    Args:
        text: The raw text response from an LLM.

    Returns:
        Parsed JSON as a list.

    Raises:
        json.JSONDecodeError: If no valid JSON array can be extracted.
    """
    # First, try direct parsing
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Try to extract from code blocks
    code_block_pattern = r"```(?:json)?\s*\n?([\s\S]*?)\n?```"
    matches = re.findall(code_block_pattern, text)
    if matches:
        for match in matches:
            try:
                result = json.loads(match.strip())
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                continue

    # Try to find JSON array by brackets
    bracket_pattern = r"\[[\s\S]*\]"
    matches = re.findall(bracket_pattern, text)
    if matches:
        for match in sorted(matches, key=len, reverse=True):
            try:
                result = json.loads(match)
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError(
        f"Could not extract valid JSON array from response",
        text,
        0,
    )
