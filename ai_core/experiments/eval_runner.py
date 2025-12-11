"""
Evaluation runner for experiments.

This module provides utilities for running evaluation experiments
across different models and configurations, tracking results,
and comparing performance.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Generic, TypeVar

from ai_core.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================================
# Difficulty Baseline Evaluation
# =============================================================================

# Dev set: (text, language, expected_level)
DIFFICULTY_DEV_SET: list[tuple[str, str, str]] = [
    # A1 - Very basic
    ("Hello.", "en", "A1"),
    ("I am a student.", "en", "A1"),
    ("안녕하세요.", "ko", "A1"),
    ("오늘 날씨가 좋아요.", "ko", "A1"),
    # A2 - Elementary
    ("I went to the store yesterday and bought some apples.", "en", "A2"),
    ("저는 어제 친구를 만났어요. 우리는 커피를 마셨어요.", "ko", "A2"),
    # B1 - Intermediate
    ("Although I was tired, I decided to finish my homework before going to bed.", "en", "B1"),
    ("요즘 운동을 시작했는데, 처음에는 힘들었지만 점점 익숙해지고 있어요.", "ko", "B1"),
    # B2 - Upper Intermediate
    (
        "The impact of social media on mental health has been widely debated, "
        "with researchers suggesting both positive and negative effects.",
        "en",
        "B2",
    ),
    (
        "현대 사회에서 기술의 발전이 인간관계에 미치는 영향에 대해 "
        "다양한 관점에서 논의가 이루어지고 있습니다.",
        "ko",
        "B2",
    ),
    # C1 - Advanced
    (
        "Notwithstanding the inherent complexities of implementing sustainable urban planning, "
        "municipalities must prioritize environmental considerations to mitigate long-term ecological damage.",
        "en",
        "C1",
    ),
    (
        "기후 변화에 대응하기 위한 국제적 협력의 필요성이 대두되고 있으나, "
        "각국의 경제적 이해관계로 인해 실질적인 합의 도출에 어려움을 겪고 있는 실정이다.",
        "ko",
        "C1",
    ),
    # C2 - Mastery
    (
        "The epistemological underpinnings of post-structuralist discourse fundamentally "
        "challenge the notion of objective truth, positing instead that meaning is perpetually "
        "deferred through an infinite chain of signifiers.",
        "en",
        "C2",
    ),
    (
        "해체주의적 관점에서 텍스트의 의미는 저자의 의도와 무관하게 독자의 해석에 의해 "
        "끊임없이 재구성되며, 이는 전통적인 형이상학적 이분법의 해체를 전제로 한다.",
        "ko",
        "C2",
    ),
]


def eval_difficulty_baseline() -> dict[str, Any]:
    """
    Run baseline evaluation for the difficulty assessment skill.

    Iterates over a small dev set of difficulty examples,
    calls evaluate_difficulty() for each, and computes accuracy.

    Returns:
        dict with keys:
            - accuracy: float (0.0 ~ 1.0)
            - total: int
            - correct: int
            - details: list[dict] with per-example results
    """
    from ai_core.text.datatypes import DifficultyInput
    from ai_core.text.difficulty import evaluate_difficulty

    details: list[dict[str, Any]] = []
    correct = 0
    total = len(DIFFICULTY_DEV_SET)

    for i, (text, language, expected_level) in enumerate(DIFFICULTY_DEV_SET):
        sample_id = f"diff_{i:03d}"
        try:
            result = evaluate_difficulty(DifficultyInput(text=text, language=language))
            predicted_level = result.level
            is_correct = predicted_level == expected_level

            if is_correct:
                correct += 1

            details.append({
                "id": sample_id,
                "text": text[:80] + "..." if len(text) > 80 else text,
                "language": language,
                "expected": expected_level,
                "predicted": predicted_level,
                "correct": is_correct,
                "confidence": result.confidence,
                "reasoning": result.reasoning,
            })

            logger.info(
                f"[{sample_id}] expected={expected_level}, predicted={predicted_level}, "
                f"correct={is_correct}"
            )

        except Exception as e:
            logger.error(f"[{sample_id}] Error: {e}")
            details.append({
                "id": sample_id,
                "text": text[:80] + "..." if len(text) > 80 else text,
                "language": language,
                "expected": expected_level,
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


# =============================================================================
# Content Classifier Baseline Evaluation
# =============================================================================


def eval_content_baseline() -> dict[str, Any]:
    """
    Run baseline evaluation for the content classification skill.

    Iterates over the content dev set, calls classify_content() for each,
    and computes accuracy based on main_type matching.

    Returns:
        dict with keys:
            - accuracy: float (0.0 ~ 1.0)
            - total: int
            - correct: int
            - details: list[dict] with per-example results
    """
    from ai_core.content import classify_content
    from ai_core.content.eval_set import DEV_SET

    details: list[dict[str, Any]] = []
    correct = 0
    total = len(DEV_SET)

    for i, example in enumerate(DEV_SET):
        sample_id = f"content_{i:03d}"
        try:
            result = classify_content(example.input)
            predicted_main_type = result.main_type
            expected_main_type = example.expected_main_type
            is_correct = predicted_main_type == expected_main_type

            if is_correct:
                correct += 1

            details.append({
                "id": sample_id,
                "url": example.input.url,
                "expected_main_type": expected_main_type,
                "predicted_main_type": predicted_main_type,
                "subtype": result.subtype,
                "confidence": result.confidence,
                "reasoning": result.reasoning,
                "correct": is_correct,
            })

            logger.info(
                f"[{sample_id}] expected={expected_main_type}, predicted={predicted_main_type}, "
                f"correct={is_correct}"
            )

        except Exception as e:
            logger.error(f"[{sample_id}] Error: {e}")
            details.append({
                "id": sample_id,
                "url": example.input.url,
                "expected_main_type": example.expected_main_type,
                "predicted_main_type": None,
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


# =============================================================================
# Generic EvalRunner Class
# =============================================================================

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass
class EvalSample(Generic[InputT, OutputT]):
    """
    A single evaluation sample with input, expected output, and actual output.

    Attributes:
        id: Unique identifier for this sample.
        input: The input data.
        expected: The expected/ground-truth output (if available).
        actual: The actual output from the model.
        metadata: Additional metadata about this sample.
    """

    id: str
    input: InputT
    expected: OutputT | None = None
    actual: OutputT | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """
    Result of an evaluation run.

    Attributes:
        name: Name of the evaluation run.
        model: The model used.
        timestamp: When the evaluation was run.
        samples: List of evaluated samples.
        metrics: Computed metrics (accuracy, etc.).
        config: Configuration used for the run.
    """

    name: str
    model: str
    timestamp: datetime
    samples: list[EvalSample] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


class EvalRunner(Generic[InputT, OutputT]):
    """
    Runner for evaluation experiments.

    This class provides a framework for:
    - Loading evaluation datasets
    - Running evaluations across different models
    - Computing metrics
    - Comparing results

    Example:
        >>> from ai_core.text import DifficultyInput, evaluate_difficulty
        >>>
        >>> runner = EvalRunner[DifficultyInput, DifficultyOutput](
        ...     name="difficulty_eval",
        ...     eval_fn=evaluate_difficulty,
        ... )
        >>> runner.add_sample(
        ...     id="sample_1",
        ...     input=DifficultyInput(text="Hello world"),
        ...     expected=DifficultyOutput(level="A1", ...),
        ... )
        >>> results = runner.run(model="gpt-4o")
    """

    def __init__(
        self,
        name: str,
        eval_fn: Callable[[InputT], OutputT] | None = None,
    ) -> None:
        """
        Initialize the evaluation runner.

        Args:
            name: Name of this evaluation run.
            eval_fn: The evaluation function to use.
        """
        self.name = name
        self.eval_fn = eval_fn
        self.samples: list[EvalSample[InputT, OutputT]] = []
        self.results: list[EvalResult] = []

    def add_sample(
        self,
        id: str,
        input: InputT,
        expected: OutputT | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Add a sample to the evaluation set.

        Args:
            id: Unique identifier for the sample.
            input: The input data.
            expected: Optional expected output for comparison.
            metadata: Optional additional metadata.
        """
        sample = EvalSample(
            id=id,
            input=input,
            expected=expected,
            metadata=metadata or {},
        )
        self.samples.append(sample)

    def load_samples(self, samples: list[dict[str, Any]]) -> None:
        """
        Load multiple samples from a list of dictionaries.

        Args:
            samples: List of sample dictionaries with 'id', 'input',
                and optionally 'expected' and 'metadata' keys.
        """
        for sample_dict in samples:
            self.add_sample(
                id=sample_dict["id"],
                input=sample_dict["input"],
                expected=sample_dict.get("expected"),
                metadata=sample_dict.get("metadata", {}),
            )

    def run(
        self,
        model: str = "gpt-4o",
        config: dict[str, Any] | None = None,
    ) -> EvalResult:
        """
        Run the evaluation on all samples.

        Args:
            model: The model to use for evaluation.
            config: Optional configuration to pass to the eval function.

        Returns:
            EvalResult containing all samples and computed metrics.

        Raises:
            ValueError: If no eval_fn is set.
        """
        if self.eval_fn is None:
            raise ValueError("No evaluation function set. Set eval_fn before running.")

        logger.info(f"Starting evaluation: {self.name} with model: {model}")

        result = EvalResult(
            name=self.name,
            model=model,
            timestamp=datetime.now(),
            config=config or {},
        )

        for i, sample in enumerate(self.samples):
            logger.debug(f"Evaluating sample {i + 1}/{len(self.samples)}: {sample.id}")

            try:
                # Run evaluation
                actual = self.eval_fn(sample.input)
                sample.actual = actual
                result.samples.append(sample)

            except Exception as e:
                logger.error(f"Error evaluating sample {sample.id}: {e}")
                sample.metadata["error"] = str(e)
                result.samples.append(sample)

        # Compute metrics (to be implemented by subclasses or metric functions)
        result.metrics = self._compute_metrics(result.samples)

        self.results.append(result)
        logger.info(f"Evaluation complete. Metrics: {result.metrics}")

        return result

    def _compute_metrics(
        self,
        samples: list[EvalSample[InputT, OutputT]],
    ) -> dict[str, float]:
        """
        Compute metrics from evaluation samples.

        Override this method to implement custom metrics.

        Args:
            samples: List of evaluated samples.

        Returns:
            Dictionary of metric names to values.
        """
        # Basic metrics - count successful evaluations
        total = len(samples)
        successful = sum(1 for s in samples if s.actual is not None)
        errors = sum(1 for s in samples if "error" in s.metadata)

        return {
            "total_samples": float(total),
            "successful": float(successful),
            "errors": float(errors),
            "success_rate": successful / total if total > 0 else 0.0,
        }
