"""
Experiments module.

Provides utilities for running evaluation experiments and benchmarks
across different AI models and configurations.

Usage:
    from ai_core.experiments import EvalRunner, eval_difficulty_baseline

    # Run difficulty baseline evaluation
    results = eval_difficulty_baseline()
    print(f"Accuracy: {results['accuracy']:.2%}")

    # Or use the generic EvalRunner
    runner = EvalRunner(name="my_eval", eval_fn=my_function)
    results = runner.run()
"""

from ai_core.experiments.eval_runner import EvalRunner, eval_difficulty_baseline

__all__ = ["EvalRunner", "eval_difficulty_baseline"]
