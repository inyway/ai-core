"""
Data types for content classification.

This module defines the input and output dataclasses used by the
content classifier to categorize web pages.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ContentClassifyInput:
    """
    Input for content classification.

    Attributes:
        url: The URL of the page being classified.
        title: Page title (from <title> tag or og:title).
        text: Main extracted content text from the page.
        meta: Optional dictionary of meta tags and other metadata.
        schema_type: Schema.org type if available (e.g., "Article", "Product").
    """

    url: str
    title: str | None
    text: str
    meta: dict[str, Any] | None = None
    schema_type: str | None = None


@dataclass
class ContentClassifyOutput:
    """
    Output from content classification.

    Attributes:
        main_type: High-level content type.
            One of: blog, product, landing, documentation, legal, media, other
        subtype: More specific category within the main type.
            - blog: tutorial, guide, review, news, opinion, other
            - product: detail, category, cart_checkout, other
            - landing: homepage, about, contact, pricing, features, other
            - documentation: api_docs, help_center, faq, other
            - legal: privacy, terms, cookies, other
            - media: gallery, portfolio, case_study, other
        confidence: Confidence score from 0.0 to 1.0.
        reasoning: Short explanation for the classification decision.
    """

    main_type: str
    subtype: str
    confidence: float
    reasoning: str


# Valid main types for validation
VALID_MAIN_TYPES = {"blog", "product", "landing", "documentation", "legal", "media", "other"}

# Valid subtypes per main type
VALID_SUBTYPES: dict[str, set[str]] = {
    "blog": {"tutorial", "guide", "review", "news", "opinion", "other"},
    "product": {"detail", "category", "cart_checkout", "other"},
    "landing": {"homepage", "about", "contact", "pricing", "features", "other"},
    "documentation": {"api_docs", "help_center", "faq", "other"},
    "legal": {"privacy", "terms", "cookies", "other"},
    "media": {"gallery", "portfolio", "case_study", "other"},
    "other": {"other"},
}
