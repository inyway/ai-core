"""
Speaking evaluation module.

Provides speaking evaluation for OPIC and SPAC assessments.

Usage:
    from ai_core.speaking import SpeakingEvalInput, evaluate_speaking

    result = evaluate_speaking(SpeakingEvalInput(
        audio_transcript="...",
        question="...",
        rubric_type="opic",
    ))
"""

from ai_core.speaking.datatypes import SpeakingEvalInput, SpeakingEvalOutput
from ai_core.speaking.evaluator import evaluate_speaking

__all__ = ["SpeakingEvalInput", "SpeakingEvalOutput", "evaluate_speaking"]
