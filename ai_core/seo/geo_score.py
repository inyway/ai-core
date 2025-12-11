"""
GEO (Generative Engine Optimization) scoring module.

This module provides functions for evaluating content optimization
for AI-powered search engines and generative AI systems.
"""

from ai_core.llm import LLMConfig, LLMMessage, call_llm_json
from ai_core.seo.datatypes import GeoScoreInput, GeoScoreOutput

# Default model for GEO scoring
DEFAULT_MODEL = "gpt-4o-mini"

GEO_SYSTEM_PROMPT = """You are an expert in GEO (Generative Engine Optimization) and SEO.

Your task is to analyze content and evaluate how well it is optimized for AI-powered search engines
and generative AI systems like ChatGPT, Perplexity, and Google's AI Overview.

## GEO Evaluation Criteria

1. **Content Quality** (0-100): Accuracy, depth, comprehensiveness
2. **Structure & Organization** (0-100): Clear headings, logical flow, scanability
3. **Answer Completeness** (0-100): Directly answers common questions
4. **Authority Signals** (0-100): Citations, expertise indicators, E-E-A-T signals
5. **Keyword Optimization** (0-100): Natural keyword usage, semantic coverage
6. **Readability** (0-100): Clear language, appropriate complexity

## Grading Scale
- A: 90-100 (Excellent GEO optimization)
- B: 80-89 (Good optimization with minor improvements needed)
- C: 70-79 (Average optimization)
- D: 60-69 (Below average, significant improvements needed)
- F: Below 60 (Poor optimization)

## Response Format

Respond with a JSON object:
{
  "score": 0-100,
  "grade": "A" | "B" | "C" | "D" | "F",
  "criterion_scores": [
    {"criterion": "content_quality", "score": 0-100, "feedback": "...", "suggestions": ["..."]},
    {"criterion": "structure", "score": 0-100, "feedback": "...", "suggestions": ["..."]},
    {"criterion": "answer_completeness", "score": 0-100, "feedback": "...", "suggestions": ["..."]},
    {"criterion": "authority_signals", "score": 0-100, "feedback": "...", "suggestions": ["..."]},
    {"criterion": "keyword_optimization", "score": 0-100, "feedback": "...", "suggestions": ["..."]},
    {"criterion": "readability", "score": 0-100, "feedback": "...", "suggestions": ["..."]}
  ],
  "keyword_coverage": {"keyword1": 0.0-1.0, "keyword2": 0.0-1.0},
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "recommendations": ["Top priority recommendation 1", "Recommendation 2"],
  "confidence": 0.0-1.0
}"""


def score_geo(
    input: GeoScoreInput,
    model: str = DEFAULT_MODEL,
    config: LLMConfig | None = None,
) -> GeoScoreOutput:
    """
    Score content for GEO (Generative Engine Optimization).

    This function evaluates how well content is optimized for AI-powered
    search engines and provides actionable recommendations.

    Args:
        input: GeoScoreInput containing the content and target keywords.
        model: The LLM model to use. Defaults to "gpt-4o-mini".
        config: Optional LLM configuration.

    Returns:
        GeoScoreOutput with scores, grades, and recommendations.

    Raises:
        ValueError: If input content is empty.

    Example:
        >>> input = GeoScoreInput(
        ...     content="Your article content here...",
        ...     target_keywords=["python", "machine learning"],
        ... )
        >>> result = score_geo(input)
        >>> print(f"GEO Score: {result.score}, Grade: {result.grade}")
        GEO Score: 78, Grade: C
    """
    if config is None:
        config = LLMConfig(temperature=0.3, max_tokens=2048)

    # Build user message
    user_content = f"""Analyze this content for GEO optimization:

Content:
{input.content}

Target Keywords: {', '.join(input.target_keywords) if input.target_keywords else 'None specified'}
"""

    if input.title:
        user_content += f"\nPage Title: {input.title}"
    if input.meta_description:
        user_content += f"\nMeta Description: {input.meta_description}"
    if input.url:
        user_content += f"\nURL: {input.url}"

    messages = [
        LLMMessage(role="system", content=GEO_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_content),
    ]

    result = call_llm_json(model=model, messages=messages, config=config)

    return GeoScoreOutput.from_llm_response(result.data)
