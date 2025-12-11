"""
DSPy Signature for Content Classification.

Defines the input/output schema for DSPy-based content classification.
"""

import dspy


class ContentClassifySignature(dspy.Signature):
    """
    Classify web page content into a main content type.

    Given a URL and text content from a web page, determine the primary
    content type category.

    Valid main_type values:
    - blog: Articles, posts, tutorials, guides, news, reviews
    - product: E-commerce product pages, category listings
    - landing: Homepages, about pages, contact, pricing
    - documentation: API docs, help centers, FAQs
    - legal: Privacy policies, terms of service
    - media: Galleries, portfolios, case studies
    - other: Uncategorized content
    """

    url: str = dspy.InputField(desc="URL of the web page")
    text: str = dspy.InputField(desc="Main text content extracted from the page")
    main_type: str = dspy.OutputField(
        desc="Content type: blog, product, landing, documentation, legal, media, or other"
    )
