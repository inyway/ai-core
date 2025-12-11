"""
DSPy Dataset for Content Classification.

Converts ai_core.content.eval_set.DEV_SET into DSPy-compatible examples.
"""

import dspy

from ai_core.content.eval_set import DEV_SET


def build_content_dataset() -> list[dspy.Example]:
    """
    Build a DSPy dataset from the content evaluation dev set.

    Returns:
        List of DSPy Example objects with url, text as inputs
        and main_type as the target output.
    """
    examples = []

    for ex in DEV_SET:
        example = dspy.Example(
            url=ex.input.url,
            text=ex.input.text,
            main_type=ex.expected_main_type,
        ).with_inputs("url", "text")

        examples.append(example)

    return examples


def build_train_val_split(
    train_ratio: float = 0.7,
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """
    Split the dataset into training and validation sets.

    Args:
        train_ratio: Fraction of data to use for training (default 0.7)

    Returns:
        Tuple of (train_set, val_set)
    """
    examples = build_content_dataset()
    split_idx = int(len(examples) * train_ratio)

    return examples[:split_idx], examples[split_idx:]
