#!/usr/bin/env python3
"""
Run all evaluations for ai-core.

This script runs all baseline evaluations, saves results to JSON,
and prints a summary to stdout.

Usage:
    python ai_core/experiments/run_all_evals.py

Output:
    - eval_results.json (in current working directory)
    - Summary printed to stdout
"""

import json
import os
from datetime import datetime, timezone

from ai_core.experiments.eval_runner import (
    eval_difficulty_baseline,
    eval_content_baseline,
)


def run_dspy_content_eval() -> dict | None:
    """
    Run DSPy-based content classification evaluation.

    Returns None if DSPy is not installed or optimization fails.
    """
    try:
        from ai_core.experiments.dspy.content_optimizer import (
            optimize_content_model,
            eval_dspy_content_model,
        )

        print("      Optimizing model with DSPy BootstrapFewShot...")
        optimized_model = optimize_content_model()

        print("      Evaluating optimized model...")
        dspy_result = eval_dspy_content_model(model=optimized_model)

        return {
            "accuracy": dspy_result["accuracy"],
            "total": dspy_result["total"],
            "correct": dspy_result["correct"],
        }

    except ImportError:
        print("      [SKIP] DSPy not installed. Install with: pip install dspy-ai")
        return None
    except Exception as e:
        print(f"      [ERROR] DSPy evaluation failed: {e}")
        return None


def main() -> None:
    """Run all evaluations and save results."""
    print("=" * 60)
    print("AI-Core Evaluation Runner")
    print("=" * 60)
    print()

    timestamp = datetime.now(timezone.utc).isoformat()
    results: dict[str, dict] = {}

    total_evals = 3  # difficulty_baseline, content_baseline, content_dspy
    current_eval = 0

    # --- Difficulty Baseline ---
    current_eval += 1
    print(f"[{current_eval}/{total_evals}] Running difficulty_baseline evaluation...")
    difficulty_result = eval_difficulty_baseline()
    results["difficulty_baseline"] = difficulty_result

    print(f"      Accuracy: {difficulty_result['accuracy']:.2%}")
    print(f"      Correct:  {difficulty_result['correct']}/{difficulty_result['total']}")
    print()

    # --- Content Classifier Baseline ---
    current_eval += 1
    print(f"[{current_eval}/{total_evals}] Running content_baseline evaluation...")
    content_result = eval_content_baseline()
    results["content_baseline"] = content_result

    print(f"      Accuracy: {content_result['accuracy']:.2%}")
    print(f"      Correct:  {content_result['correct']}/{content_result['total']}")
    print()

    # --- Content Classifier DSPy ---
    current_eval += 1
    print(f"[{current_eval}/{total_evals}] Running content_dspy evaluation...")
    dspy_result = run_dspy_content_eval()
    if dspy_result:
        results["content_dspy"] = dspy_result
        print(f"      Accuracy: {dspy_result['accuracy']:.2%}")
        print(f"      Correct:  {dspy_result['correct']}/{dspy_result['total']}")

        # Calculate improvement
        baseline_acc = content_result["accuracy"]
        dspy_acc = dspy_result["accuracy"]
        improvement = dspy_acc - baseline_acc
        print(f"      Improvement over baseline: {improvement:+.2%}")
    print()

    # --- Build final record ---
    record = {
        "timestamp": timestamp,
        "results": results,
    }

    # --- Save to JSON ---
    output_path = "eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    # --- Print Summary ---
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Timestamp: {timestamp}")
    print()

    for eval_name, eval_result in results.items():
        accuracy = eval_result.get("accuracy", 0)
        total = eval_result.get("total", 0)
        correct = eval_result.get("correct", 0)
        print(f"  {eval_name}:")
        print(f"    - Accuracy: {accuracy:.2%}")
        print(f"    - Correct:  {correct}/{total}")

        # Show misclassified examples (for baseline evals with details)
        details = eval_result.get("details", [])
        misclassified = [d for d in details if not d.get("correct", False)]
        if misclassified:
            print(f"    - Misclassified: {len(misclassified)}")
            for m in misclassified[:3]:  # Show first 3
                if "expected" in m:
                    print(f"        [{m.get('id', '?')}] expected={m['expected']}, got={m.get('predicted')}")
                elif "expected_main_type" in m:
                    print(f"        [{m.get('id', '?')}] expected={m['expected_main_type']}, got={m.get('predicted_main_type')}")
            if len(misclassified) > 3:
                print(f"        ... and {len(misclassified) - 3} more")
        print()

    print(f"Results saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
