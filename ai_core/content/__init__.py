"""
Content classification module.

Provides a hybrid rule-based + LLM content classifier for categorizing
web pages by type (blog, product, landing, documentation, legal, media).

Usage:
    from ai_core.content import ContentClassifyInput, classify_content

    result = classify_content(ContentClassifyInput(
        url="https://example.com/blog/how-to-use-ai",
        title="How to Use AI",
        text="This is a comprehensive guide..."
    ))
    print(result.main_type)   # "blog"
    print(result.subtype)     # "tutorial" or "guide"
    print(result.confidence)  # 0.88
"""

from ai_core.content.datatypes import ContentClassifyInput, ContentClassifyOutput
from ai_core.content.classifier import classify_content

__all__ = ["ContentClassifyInput", "ContentClassifyOutput", "classify_content"]
