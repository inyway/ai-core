"""
Data types for SEO/GEO scoring.

This module defines the input and output dataclasses used by SEO
and GEO (Generative Engine Optimization) scoring functions.
"""

from dataclasses import dataclass, field


@dataclass
class GeoScoreInput:
    """
    Input for GEO (Generative Engine Optimization) scoring.

    GEO scoring evaluates how well content is optimized for AI-powered
    search engines and generative AI systems.

    Attributes:
        content: The text content to analyze.
        target_keywords: List of target keywords/phrases to optimize for.
        url: Optional URL of the page for additional context.
        meta_description: Optional meta description of the page.
        title: Optional page title.
        competitor_urls: Optional list of competitor URLs for comparison.
    """

    content: str
    target_keywords: list[str] = field(default_factory=list)
    url: str | None = None
    meta_description: str | None = None
    title: str | None = None
    competitor_urls: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate input after initialization."""
        if not self.content or not self.content.strip():
            raise ValueError("content cannot be empty")


@dataclass
class GeoScoreCriterion:
    """
    Score for a single GEO evaluation criterion.

    Attributes:
        criterion: Name of the criterion.
        score: Numeric score (0-100).
        feedback: Specific feedback for this criterion.
        suggestions: List of improvement suggestions.
    """

    criterion: str
    score: float
    feedback: str = ""
    suggestions: list[str] = field(default_factory=list)


@dataclass
class GeoScoreOutput:
    """
    Output from GEO scoring.

    Attributes:
        score: Overall GEO score (0-100).
        grade: Letter grade (A, B, C, D, F).
        criterion_scores: Breakdown of scores by criterion.
        keyword_coverage: Analysis of keyword usage.
        strengths: List of content strengths for GEO.
        weaknesses: List of areas needing improvement.
        recommendations: Prioritized list of recommendations.
        confidence: Confidence score from 0.0 to 1.0.
    """

    score: float
    grade: str
    criterion_scores: list[GeoScoreCriterion] = field(default_factory=list)
    keyword_coverage: dict[str, float] = field(default_factory=dict)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    confidence: float = 0.0

    @classmethod
    def from_llm_response(cls, data: dict) -> "GeoScoreOutput":
        """
        Create a GeoScoreOutput from an LLM JSON response.

        Args:
            data: Dictionary from LLM response.

        Returns:
            GeoScoreOutput instance.
        """
        criterion_scores = [
            GeoScoreCriterion(
                criterion=cs.get("criterion", ""),
                score=float(cs.get("score", 0)),
                feedback=cs.get("feedback", ""),
                suggestions=cs.get("suggestions", []),
            )
            for cs in data.get("criterion_scores", [])
        ]

        return cls(
            score=float(data.get("score", 0)),
            grade=data.get("grade", "C"),
            criterion_scores=criterion_scores,
            keyword_coverage=data.get("keyword_coverage", {}),
            strengths=data.get("strengths", []),
            weaknesses=data.get("weaknesses", []),
            recommendations=data.get("recommendations", []),
            confidence=float(data.get("confidence", 0.5)),
        )
