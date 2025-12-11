"""
DSPy Optimizer for Content Classification.

This module provides functions to optimize and evaluate the content classifier
using DSPy's teleprompters (prompt optimizers).
"""

import os
from typing import Any

import dspy

from ai_core.experiments.dspy.content_module import (
    ContentClassifyModule,
    ContentClassifyChainOfThought,
)
from ai_core.experiments.dspy.content_dataset import (
    build_content_dataset,
    build_train_val_split,
)


def _configure_dspy() -> None:
    """Configure DSPy with OpenAI LM."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set")

    lm = dspy.LM(model="openai/gpt-4o-mini", api_key=api_key)
    dspy.configure(lm=lm)


def content_accuracy_metric(example: dspy.Example, prediction: dspy.Prediction) -> float:
    """
    Compute accuracy metric for content classification.

    Returns 1.0 if prediction matches expected, 0.0 otherwise.
    """
    expected = example.main_type.strip().lower()
    predicted = prediction.main_type.strip().lower() if prediction.main_type else ""

    return 1.0 if expected == predicted else 0.0


def optimize_content_model(
    use_chain_of_thought: bool = False,
    max_bootstrapped_demos: int = 4,
    max_labeled_demos: int = 4,
) -> dspy.Module:
    """
    Optimize the content classification model using DSPy BootstrapFewShot.

    This function:
    1. Configures DSPy with OpenAI
    2. Builds training data from the dev set
    3. Uses BootstrapFewShot to optimize few-shot examples
    4. Returns the compiled (optimized) module

    Args:
        use_chain_of_thought: If True, use ChainOfThought module instead of Predict
        max_bootstrapped_demos: Max number of bootstrapped demonstrations
        max_labeled_demos: Max number of labeled demonstrations

    Returns:
        Compiled DSPy module with optimized prompts
    """
    _configure_dspy()

    # Build dataset
    trainset, valset = build_train_val_split(train_ratio=0.7)

    # Create base module
    if use_chain_of_thought:
        base_module = ContentClassifyChainOfThought()
    else:
        base_module = ContentClassifyModule()

    # Configure teleprompter
    teleprompter = dspy.BootstrapFewShot(
        metric=content_accuracy_metric,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
    )

    # Compile (optimize) the module
    compiled_module = teleprompter.compile(
        base_module,
        trainset=trainset,
    )

    return compiled_module


def eval_dspy_content_model(
    model: dspy.Module | None = None,
    use_base_model: bool = False,
) -> dict[str, Any]:
    """
    Evaluate a DSPy content classification model.

    Args:
        model: The DSPy module to evaluate. If None, creates a new base module.
        use_base_model: If True and model is None, use unoptimized base model.

    Returns:
        Dictionary with evaluation results:
        - accuracy: float (0-1)
        - total: int
        - correct: int
        - details: list of per-example results
    """
    _configure_dspy()

    # Use provided model or create new one
    if model is None:
        model = ContentClassifyModule()

    # Build full dataset for evaluation
    dataset = build_content_dataset()

    correct = 0
    total = len(dataset)
    details = []

    for example in dataset:
        try:
            prediction = model(url=example.url, text=example.text)
            predicted = prediction.main_type.strip().lower() if prediction.main_type else "other"
            expected = example.main_type.strip().lower()

            is_correct = predicted == expected
            if is_correct:
                correct += 1

            details.append({
                "url": example.url,
                "text_preview": example.text[:100] + "..." if len(example.text) > 100 else example.text,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
            })

        except Exception as e:
            details.append({
                "url": example.url,
                "text_preview": example.text[:100] + "...",
                "expected": example.main_type,
                "predicted": None,
                "correct": False,
                "error": str(e),
            })

    accuracy = correct / total if total > 0 else 0.0

    return {
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "details": details,
    }


def run_optimization_and_eval() -> dict[str, Any]:
    """
    Run full optimization and evaluation pipeline.

    Returns:
        Dictionary with:
        - base_accuracy: Accuracy of unoptimized model
        - optimized_accuracy: Accuracy of optimized model
        - improvement: Difference (optimized - base)
        - base_details: Per-example results for base model
        - optimized_details: Per-example results for optimized model
    """
    _configure_dspy()

    # Evaluate base model
    print("Evaluating base model...")
    base_results = eval_dspy_content_model(model=ContentClassifyModule())

    # Optimize model
    print("Optimizing model with BootstrapFewShot...")
    optimized_model = optimize_content_model()

    # Evaluate optimized model
    print("Evaluating optimized model...")
    optimized_results = eval_dspy_content_model(model=optimized_model)

    improvement = optimized_results["accuracy"] - base_results["accuracy"]

    return {
        "base_accuracy": base_results["accuracy"],
        "optimized_accuracy": optimized_results["accuracy"],
        "improvement": improvement,
        "base_details": base_results["details"],
        "optimized_details": optimized_results["details"],
    }
