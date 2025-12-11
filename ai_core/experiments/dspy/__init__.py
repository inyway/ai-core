"""
DSPy modules for ai-core skill optimization.

This package provides DSPy-based optimization for ai-core skills,
enabling automated prompt tuning and few-shot learning.

Available modules:
- content_optimizer: Optimize Content Classifier
- difficulty_optimizer: Optimize Difficulty Evaluator (TODO)
"""

from ai_core.experiments.dspy.content_optimizer import (
    optimize_content_model,
    eval_dspy_content_model,
)

__all__ = ["optimize_content_model", "eval_dspy_content_model"]
