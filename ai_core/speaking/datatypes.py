"""
Data types for speaking evaluation.

This module defines the input and output dataclasses used by speaking
evaluation functions for OPIC and SPAC assessments.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class SpeakingRubricType(str, Enum):
    """Supported speaking evaluation rubric types."""

    OPIC = "opic"
    SPAC = "spac"


class OPICLevel(str, Enum):
    """
    OPIC (Oral Proficiency Interview by Computer) level scale.

    Levels from lowest to highest proficiency.
    """

    NL = "NL"  # Novice Low
    NM = "NM"  # Novice Mid
    NH = "NH"  # Novice High
    IL = "IL"  # Intermediate Low
    IM = "IM"  # Intermediate Mid (1, 2, 3 sub-levels)
    IH = "IH"  # Intermediate High
    AL = "AL"  # Advanced Low


@dataclass
class SpeakingEvalInput:
    """
    Input for speaking evaluation.

    Attributes:
        audio_transcript: The transcribed text of the spoken response.
        question: The prompt/question that was asked.
        rubric_type: Type of rubric to use ("opic" or "spac").
        audio_url: Optional URL to the audio file for additional analysis.
        context: Optional additional context about the evaluation scenario.
        target_level: Optional expected/target proficiency level for comparison.
    """

    audio_transcript: str
    question: str
    rubric_type: Literal["opic", "spac"] = "opic"
    audio_url: str | None = None
    context: str | None = None
    target_level: str | None = None

    def __post_init__(self) -> None:
        """Validate input after initialization."""
        if not self.audio_transcript or not self.audio_transcript.strip():
            raise ValueError("audio_transcript cannot be empty")
        if not self.question or not self.question.strip():
            raise ValueError("question cannot be empty")


@dataclass
class SpeakingCriterionScore:
    """
    Score for a single evaluation criterion.

    Attributes:
        criterion: Name of the criterion (e.g., "fluency", "vocabulary").
        score: Numeric score (typically 1-5 or 1-10).
        max_score: Maximum possible score for this criterion.
        feedback: Specific feedback for this criterion.
    """

    criterion: str
    score: float
    max_score: float
    feedback: str = ""


@dataclass
class SpeakingEvalOutput:
    """
    Output from speaking evaluation.

    Attributes:
        level: The assigned proficiency level (e.g., "IM2" for OPIC).
        level_description: Human-readable description of the level.
        overall_score: Numeric overall score.
        max_score: Maximum possible overall score.
        criterion_scores: Breakdown of scores by criterion.
        strengths: List of identified strengths in the response.
        weaknesses: List of areas for improvement.
        feedback: Overall feedback and suggestions.
        confidence: Confidence score from 0.0 to 1.0.
    """

    level: str
    level_description: str
    overall_score: float
    max_score: float
    criterion_scores: list[SpeakingCriterionScore] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    feedback: str = ""
    confidence: float = 0.0

    @classmethod
    def from_llm_response(cls, data: dict) -> "SpeakingEvalOutput":
        """
        Create a SpeakingEvalOutput from an LLM JSON response.

        Args:
            data: Dictionary from LLM response.

        Returns:
            SpeakingEvalOutput instance.
        """
        criterion_scores = [
            SpeakingCriterionScore(
                criterion=cs.get("criterion", ""),
                score=float(cs.get("score", 0)),
                max_score=float(cs.get("max_score", 5)),
                feedback=cs.get("feedback", ""),
            )
            for cs in data.get("criterion_scores", [])
        ]

        return cls(
            level=data.get("level", ""),
            level_description=data.get("level_description", ""),
            overall_score=float(data.get("overall_score", 0)),
            max_score=float(data.get("max_score", 100)),
            criterion_scores=criterion_scores,
            strengths=data.get("strengths", []),
            weaknesses=data.get("weaknesses", []),
            feedback=data.get("feedback", ""),
            confidence=float(data.get("confidence", 0.5)),
        )
