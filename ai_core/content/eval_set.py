"""
Evaluation dev set for content classification.

This module provides a small set of examples for testing and evaluating
the content classifier.
"""

from dataclasses import dataclass

from ai_core.content.datatypes import ContentClassifyInput


@dataclass
class ContentExample:
    """A single evaluation example with expected classification."""

    input: ContentClassifyInput
    expected_main_type: str
    expected_subtype: str | None = None  # Optional for stricter testing


# Development set for testing content classifier
DEV_SET: list[ContentExample] = [
    # --- Blog examples ---
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/blog/how-to-use-our-product",
            title="How to Use Our Product - A Complete Guide",
            text="This is a step-by-step guide that will walk you through "
            "setting up and using our product effectively. First, you need to...",
        ),
        expected_main_type="blog",
        expected_subtype="guide",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://techblog.example.com/posts/2024/ai-trends",
            title="Top AI Trends to Watch in 2024",
            text="The artificial intelligence landscape is evolving rapidly. "
            "In this article, we explore the most significant trends...",
            schema_type="Article",
        ),
        expected_main_type="blog",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/news/company-raises-funding",
            title="Company Raises $50M in Series B",
            text="Today we announced that we have raised $50 million in Series B funding...",
            schema_type="NewsArticle",
        ),
        expected_main_type="blog",
        expected_subtype="news",
    ),
    # --- Product examples ---
    ContentExample(
        input=ContentClassifyInput(
            url="https://shop.example.com/products/wireless-headphones-pro",
            title="Wireless Headphones Pro - Shop",
            text="Experience premium sound quality with our Wireless Headphones Pro. "
            "Features include noise cancellation, 30-hour battery life, and...",
            schema_type="Product",
        ),
        expected_main_type="product",
        expected_subtype="detail",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/category/electronics",
            title="Electronics - Browse All Products",
            text="Browse our selection of electronics including phones, laptops, "
            "tablets, and accessories. Filter by price, brand, or rating.",
        ),
        expected_main_type="product",
        expected_subtype="category",
    ),
    # --- Landing examples ---
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/",
            title="Example - The Best Solution for Your Business",
            text="Transform your business with our all-in-one platform. "
            "Trusted by 10,000+ companies worldwide. Start free trial today.",
        ),
        expected_main_type="landing",
        expected_subtype="homepage",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/pricing",
            title="Pricing Plans - Example",
            text="Choose the plan that's right for you. Free: $0/mo, "
            "Pro: $29/mo, Enterprise: Contact us. All plans include...",
        ),
        expected_main_type="landing",
        expected_subtype="pricing",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/about-us",
            title="About Us - Our Story",
            text="Founded in 2020, we set out to solve the biggest challenges "
            "in the industry. Our team of experts brings decades of experience...",
        ),
        expected_main_type="landing",
        expected_subtype="about",
    ),
    # --- Documentation examples ---
    ContentExample(
        input=ContentClassifyInput(
            url="https://docs.example.com/api/authentication",
            title="Authentication - API Reference",
            text="This endpoint authenticates users and returns an access token. "
            "POST /api/v1/auth/login. Request body: { email, password }...",
        ),
        expected_main_type="documentation",
        expected_subtype="api_docs",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/help-center/getting-started",
            title="Getting Started - Help Center",
            text="Welcome to our help center! This guide will help you get started "
            "with your new account. Step 1: Create your profile...",
        ),
        expected_main_type="documentation",
        expected_subtype="help_center",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/faq",
            title="Frequently Asked Questions",
            text="Q: How do I reset my password? A: Click on 'Forgot Password'... "
            "Q: What payment methods do you accept? A: We accept all major...",
            schema_type="FAQPage",
        ),
        expected_main_type="documentation",
        expected_subtype="faq",
    ),
    # --- Legal examples ---
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/privacy-policy",
            title="Privacy Policy",
            text="This Privacy Policy describes how we collect, use, and share "
            "your personal information when you use our services...",
        ),
        expected_main_type="legal",
        expected_subtype="privacy",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/terms-of-service",
            title="Terms of Service",
            text="By accessing or using our services, you agree to be bound by "
            "these Terms of Service. Please read them carefully...",
        ),
        expected_main_type="legal",
        expected_subtype="terms",
    ),
    # --- Media examples ---
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/case-studies/acme-corp",
            title="Case Study: How ACME Corp Increased Revenue by 200%",
            text="Learn how ACME Corp used our platform to transform their business. "
            "Challenge: ACME was struggling with... Solution: We implemented...",
        ),
        expected_main_type="media",
        expected_subtype="case_study",
    ),
    ContentExample(
        input=ContentClassifyInput(
            url="https://example.com/portfolio/web-design",
            title="Web Design Portfolio - Our Best Work",
            text="Browse our portfolio of web design projects. Each project showcases "
            "our commitment to beautiful, functional design...",
        ),
        expected_main_type="media",
        expected_subtype="portfolio",
    ),
]
