"""
SEO/GEO scoring module.

Provides utilities for SEO optimization and GEO (Generative Engine Optimization) scoring.

Usage:
    from ai_core.seo import GeoScoreInput, score_geo

    result = score_geo(GeoScoreInput(content="...", target_keywords=["..."]))
    print(result.score)
"""

from ai_core.seo.datatypes import GeoScoreInput, GeoScoreOutput
from ai_core.seo.geo_score import score_geo

__all__ = ["GeoScoreInput", "GeoScoreOutput", "score_geo"]
