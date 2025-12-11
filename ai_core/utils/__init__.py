"""
Shared utilities module.

Provides common utilities used across all ai_core modules:
- Logging configuration
- JSON formatting helpers
"""

from ai_core.utils.logger import get_logger
from ai_core.utils.format_json import format_json, parse_json_response

__all__ = ["get_logger", "format_json", "parse_json_response"]
