"""
Content classifier module.

This module provides a hybrid rule-based + LLM content classifier
for categorizing web pages by type (blog, product, landing, etc.).
"""

import re
from urllib.parse import urlparse

from ai_core.content.datatypes import ContentClassifyInput, ContentClassifyOutput
from ai_core.llm.client import call_llm_json
from ai_core.llm.schemas import LLMMessage


# =============================================================================
# System Prompt for LLM Classification
# =============================================================================

CLASSIFIER_SYSTEM_PROMPT = """You are a content classification engine for a website crawler.

Given a URL, title, main text, and optional schema/meta information,
classify the page into:

main_type: one of [blog, product, landing, documentation, legal, media, other]
subtype: a more specific category such as:
  - blog: tutorial, guide, review, news, opinion, other
  - product: detail, category, cart_checkout, other
  - landing: homepage, about, contact, pricing, features, other
  - documentation: api_docs, help_center, faq, other
  - legal: privacy, terms, cookies, other
  - media: gallery, portfolio, case_study, other

Guidelines:
- "blog" includes articles, posts, tutorials, guides, news, reviews
- "product" includes e-commerce product pages, category listings, cart/checkout
- "landing" includes homepages, about pages, contact, pricing, feature pages
- "documentation" includes API docs, help centers, FAQs, technical docs
- "legal" includes privacy policies, terms of service, cookie policies
- "media" includes galleries, portfolios, case studies, video pages

Respond with JSON only:
{"main_type": "...", "subtype": "...", "confidence": 0.0-1.0, "reasoning": "short explanation"}"""


# =============================================================================
# Rule-Based Fast Path
# =============================================================================

def _normalize_url_path(url: str) -> str:
    """Extract and normalize the URL path for pattern matching."""
    try:
        parsed = urlparse(url)
        path = parsed.path.lower().strip("/")
        return path
    except Exception:
        return ""


def rule_based_guess(input: ContentClassifyInput) -> ContentClassifyOutput | None:
    """
    Attempt to classify content using simple rule-based heuristics.

    Returns a ContentClassifyOutput with high confidence (0.9) if rules match,
    or None if no confident match is found.

    Rules are applied in order of specificity:
    1. Schema.org type hints (very reliable)
    2. Legal pages (URL patterns)
    3. Documentation pages (URL patterns)
    4. Blog pages (URL patterns)
    5. Product pages (URL patterns)
    6. Homepage detection
    """
    url = input.url.lower()
    path = _normalize_url_path(input.url)
    schema = (input.schema_type or "").lower()

    # --- Schema.org based classification (most reliable) ---
    if schema:
        # Product schema
        if "product" in schema:
            return ContentClassifyOutput(
                main_type="product",
                subtype="detail",
                confidence=0.95,
                reasoning=f"Schema.org type '{input.schema_type}' indicates product page",
            )
        # Article/Blog schema
        if any(t in schema for t in ["article", "blogposting", "newsarticle", "technicalarticle"]):
            subtype = "news" if "news" in schema else "other"
            return ContentClassifyOutput(
                main_type="blog",
                subtype=subtype,
                confidence=0.95,
                reasoning=f"Schema.org type '{input.schema_type}' indicates blog/article",
            )
        # FAQ schema
        if "faqpage" in schema:
            return ContentClassifyOutput(
                main_type="documentation",
                subtype="faq",
                confidence=0.95,
                reasoning=f"Schema.org type '{input.schema_type}' indicates FAQ page",
            )

    # --- Legal pages (high confidence URL patterns) ---
    legal_patterns = [
        (r"privacy[-_]?policy|/privacy", "privacy"),
        (r"terms[-_]?(of[-_]?service|and[-_]?conditions|of[-_]?use)|/terms", "terms"),
        (r"cookie[-_]?policy|/cookies", "cookies"),
        (r"/legal", "other"),
    ]
    for pattern, subtype in legal_patterns:
        if re.search(pattern, url):
            return ContentClassifyOutput(
                main_type="legal",
                subtype=subtype,
                confidence=0.92,
                reasoning=f"URL pattern matches legal/{subtype} page",
            )

    # --- Documentation pages ---
    doc_patterns = [
        (r"/docs?/|/documentation", "api_docs"),
        (r"/api[-_]?docs?|/api[-_]?reference", "api_docs"),
        (r"/help[-_]?center|/support|/help", "help_center"),
        (r"/faq|/frequently[-_]?asked", "faq"),
    ]
    for pattern, subtype in doc_patterns:
        if re.search(pattern, url):
            return ContentClassifyOutput(
                main_type="documentation",
                subtype=subtype,
                confidence=0.90,
                reasoning=f"URL pattern matches documentation/{subtype}",
            )

    # --- Blog pages ---
    blog_patterns = [
        (r"/blog/|/posts?/|/articles?/", None),
        (r"/news/|/press/", "news"),
        (r"/tutorials?/|/how[-_]?to", "tutorial"),
        (r"/guides?/", "guide"),
        (r"/reviews?/", "review"),
    ]
    for pattern, subtype in blog_patterns:
        if re.search(pattern, url):
            # Try to infer subtype from URL if not specified
            inferred_subtype = subtype
            if inferred_subtype is None:
                if "tutorial" in url or "how-to" in url:
                    inferred_subtype = "tutorial"
                elif "guide" in url:
                    inferred_subtype = "guide"
                elif "review" in url:
                    inferred_subtype = "review"
                elif "news" in url:
                    inferred_subtype = "news"
                else:
                    inferred_subtype = "other"
            return ContentClassifyOutput(
                main_type="blog",
                subtype=inferred_subtype,
                confidence=0.88,
                reasoning=f"URL pattern matches blog content",
            )

    # --- Product pages ---
    product_patterns = [
        (r"/products?/|/shop/|/store/", "detail"),
        (r"/category/|/categories/|/collections?/", "category"),
        (r"/cart|/checkout|/basket", "cart_checkout"),
    ]
    for pattern, subtype in product_patterns:
        if re.search(pattern, url):
            return ContentClassifyOutput(
                main_type="product",
                subtype=subtype,
                confidence=0.88,
                reasoning=f"URL pattern matches product/{subtype}",
            )

    # --- Landing pages ---
    # Homepage detection
    if path in ("", "home", "index", "index.html"):
        return ContentClassifyOutput(
            main_type="landing",
            subtype="homepage",
            confidence=0.90,
            reasoning="URL indicates homepage",
        )

    landing_patterns = [
        (r"/about[-_]?us?|/about$", "about"),
        (r"/contact[-_]?us?|/contact$", "contact"),
        (r"/pricing|/plans", "pricing"),
        (r"/features?$", "features"),
    ]
    for pattern, subtype in landing_patterns:
        if re.search(pattern, url):
            return ContentClassifyOutput(
                main_type="landing",
                subtype=subtype,
                confidence=0.88,
                reasoning=f"URL pattern matches landing/{subtype}",
            )

    # --- Media pages ---
    media_patterns = [
        (r"/gallery|/photos?|/images?", "gallery"),
        (r"/portfolio", "portfolio"),
        (r"/case[-_]?stud(y|ies)", "case_study"),
    ]
    for pattern, subtype in media_patterns:
        if re.search(pattern, url):
            return ContentClassifyOutput(
                main_type="media",
                subtype=subtype,
                confidence=0.85,
                reasoning=f"URL pattern matches media/{subtype}",
            )

    # No confident rule-based match
    return None


# =============================================================================
# LLM-Based Classification
# =============================================================================

def _build_llm_prompt(input: ContentClassifyInput) -> str:
    """Build the user prompt for LLM classification."""
    # Truncate text to avoid token limits
    max_text_length = 1800
    truncated_text = input.text[:max_text_length]
    if len(input.text) > max_text_length:
        truncated_text += "..."

    parts = [
        f"URL: {input.url}",
    ]

    if input.title:
        parts.append(f"Title: {input.title}")

    if input.schema_type:
        parts.append(f"Schema.org type: {input.schema_type}")

    if input.meta:
        # Include relevant meta info
        meta_str = ", ".join(f"{k}: {v}" for k, v in list(input.meta.items())[:5])
        if meta_str:
            parts.append(f"Meta: {meta_str}")

    parts.append(f"\nContent:\n{truncated_text}")

    return "\n".join(parts)


def _llm_classify(input: ContentClassifyInput) -> ContentClassifyOutput:
    """
    Classify content using LLM when rules are not confident.

    Returns a ContentClassifyOutput from LLM response,
    or a fallback "other" classification if LLM fails.
    """
    try:
        messages = [
            LLMMessage(role="system", content=CLASSIFIER_SYSTEM_PROMPT),
            LLMMessage(role="user", content=_build_llm_prompt(input)),
        ]

        result = call_llm_json(
            model="gpt-4o-mini",
            messages=messages,
            schema=ContentClassifyOutput,
        )

        # Handle both dataclass instance and dict responses
        if isinstance(result.data, ContentClassifyOutput):
            return result.data

        # Dict response - construct manually with safe defaults
        data = result.data
        return ContentClassifyOutput(
            main_type=data.get("main_type", "other"),
            subtype=data.get("subtype", "other"),
            confidence=float(data.get("confidence", 0.5)),
            reasoning=data.get("reasoning", "LLM classification"),
        )

    except Exception as e:
        # Fallback on any error
        return ContentClassifyOutput(
            main_type="other",
            subtype="other",
            confidence=0.0,
            reasoning=f"LLM classification failed: {str(e)}",
        )


# =============================================================================
# Main Classification Function
# =============================================================================

def classify_content(input: ContentClassifyInput) -> ContentClassifyOutput:
    """
    Classify web page content into a structured type.

    Uses a hybrid approach:
    1. First attempts rule-based classification using URL patterns and schema hints
    2. Falls back to LLM classification for ambiguous cases

    Args:
        input: ContentClassifyInput with url, title, text, and optional metadata.

    Returns:
        ContentClassifyOutput with main_type, subtype, confidence, and reasoning.

    Example:
        >>> from ai_core.content import ContentClassifyInput, classify_content
        >>> result = classify_content(ContentClassifyInput(
        ...     url="https://example.com/blog/how-to-use-ai",
        ...     title="How to Use AI",
        ...     text="This is a comprehensive guide to using AI..."
        ... ))
        >>> print(result.main_type, result.subtype)
        blog tutorial
    """
    # Step 1: Try rule-based classification
    rule_result = rule_based_guess(input)
    if rule_result is not None:
        return rule_result

    # Step 2: Fall back to LLM classification
    return _llm_classify(input)
