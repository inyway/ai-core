"""
DSPy Module for Content Classification.

This module wraps the content classification signature into a callable DSPy module.
"""

import dspy

from ai_core.experiments.dspy.content_signature import ContentClassifySignature


class ContentClassifyModule(dspy.Module):
    """
    DSPy module for content classification.

    This module uses the ContentClassifySignature to predict the main_type
    of web page content. Can be optimized using DSPy teleprompters.
    """

    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(ContentClassifySignature)

    def forward(self, url: str, text: str) -> dspy.Prediction:
        """
        Classify content given URL and text.

        Args:
            url: URL of the web page
            text: Main text content from the page

        Returns:
            DSPy Prediction with main_type field
        """
        return self.predict(url=url, text=text)


class ContentClassifyChainOfThought(dspy.Module):
    """
    DSPy module for content classification with chain-of-thought reasoning.

    Uses ChainOfThought for better reasoning about ambiguous content.
    """

    def __init__(self):
        super().__init__()
        self.predict = dspy.ChainOfThought(ContentClassifySignature)

    def forward(self, url: str, text: str) -> dspy.Prediction:
        """
        Classify content with reasoning.

        Args:
            url: URL of the web page
            text: Main text content from the page

        Returns:
            DSPy Prediction with main_type and reasoning
        """
        return self.predict(url=url, text=text)
