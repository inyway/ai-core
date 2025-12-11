"""
Text analysis module.

Provides text analysis utilities including:
- Difficulty assessment (CEFR levels)

Usage:
    from ai_core.text import DifficultyInput, DifficultyOutput, evaluate_difficulty

    result = evaluate_difficulty(DifficultyInput(text="Hello, how are you?"))
    print(result.level)       # e.g., "A1"
    print(result.confidence)  # e.g., 0.95
    print(result.reasoning)   # e.g., "Simple greeting..."
"""

from ai_core.text.datatypes import DifficultyInput, DifficultyOutput
from ai_core.text.difficulty import evaluate_difficulty

__all__ = ["DifficultyInput", "DifficultyOutput", "evaluate_difficulty"]
