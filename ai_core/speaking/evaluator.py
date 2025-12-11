"""
Speaking evaluation module.

This module provides the main evaluation function for OPIC and SPAC
speaking assessments.
"""

from ai_core.llm import LLMConfig, LLMMessage, call_llm_json
from ai_core.speaking.datatypes import SpeakingEvalInput, SpeakingEvalOutput
from ai_core.speaking.rubric import OPIC_RUBRIC, SPAC_RUBRIC

# Default model for speaking evaluation
DEFAULT_MODEL = "gpt-4o"


def _get_rubric_prompt(rubric_type: str) -> str:
    """Get the appropriate rubric prompt based on type."""
    if rubric_type == "opic":
        return OPIC_RUBRIC
    elif rubric_type == "spac":
        return SPAC_RUBRIC
    else:
        raise ValueError(f"Unknown rubric type: {rubric_type}")


def evaluate_speaking(
    input: SpeakingEvalInput,
    model: str = DEFAULT_MODEL,
    config: LLMConfig | None = None,
) -> SpeakingEvalOutput:
    """
    Evaluate a speaking response using the specified rubric.

    This function analyzes the transcribed speech against the selected rubric
    (OPIC or SPAC) and provides detailed feedback including level assignment,
    criterion-specific scores, strengths, and areas for improvement.

    Args:
        input: SpeakingEvalInput containing the transcript and evaluation context.
        model: The LLM model to use. Defaults to "gpt-4o" for best quality.
        config: Optional LLM configuration.

    Returns:
        SpeakingEvalOutput with level, scores, and detailed feedback.

    Raises:
        ValueError: If input is invalid or rubric type is unknown.

    Example:
        >>> input = SpeakingEvalInput(
        ...     audio_transcript="I think travel is very important...",
        ...     question="Tell me about your favorite travel experience.",
        ...     rubric_type="opic",
        ... )
        >>> result = evaluate_speaking(input)
        >>> print(f"Level: {result.level}")
        Level: IM2
    """
    # Use lower temperature for consistent evaluations
    if config is None:
        config = LLMConfig(temperature=0.2, max_tokens=2048)

    rubric_prompt = _get_rubric_prompt(input.rubric_type)

    # Build user message
    user_content = f"""Evaluate the following speaking response:

Question: {input.question}

Response transcript:
{input.audio_transcript}
"""
    if input.context:
        user_content += f"\nAdditional context: {input.context}"

    if input.target_level:
        user_content += f"\nTarget level for comparison: {input.target_level}"

    messages = [
        LLMMessage(role="system", content=rubric_prompt),
        LLMMessage(role="user", content=user_content),
    ]

    # Call LLM and get JSON response
    result = call_llm_json(model=model, messages=messages, config=config)

    return SpeakingEvalOutput.from_llm_response(result.data)
