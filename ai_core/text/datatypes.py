"""
Data types for text analysis.

This module defines the input and output dataclasses used by text analysis
functions such as difficulty assessment.
"""

from dataclasses import dataclass


@dataclass
class DifficultyInput:
    """
    Input for text difficulty assessment.

    Attributes:
        text: The text content to analyze for difficulty.
        language: Language hint ("en", "ko", or "auto" for auto-detection).
    """

    text: str
    language: str = "auto"


@dataclass
class DifficultyOutput:
    """
    Output from text difficulty assessment.

    Attributes:
        level: CEFR level (A1, A2, B1, B2, C1, C2).
        confidence: Confidence score from 0.0 to 1.0.
        reasoning: Brief explanation of the assessment.
    """

    level: str
    confidence: float
    reasoning: str
