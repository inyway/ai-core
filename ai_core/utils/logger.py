"""
Logging utilities for ai_core.

This module provides a consistent logging configuration across all
ai_core modules.
"""

import logging
import sys
from typing import Literal

# Default log format
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Module-level logger cache
_loggers: dict[str, logging.Logger] = {}


def get_logger(
    name: str,
    level: int | str = logging.INFO,
    format_string: str = LOG_FORMAT,
) -> logging.Logger:
    """
    Get or create a logger with consistent configuration.

    This function ensures all ai_core modules use the same logging format
    and configuration.

    Args:
        name: The logger name (typically __name__ from the calling module).
        level: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        format_string: The format string for log messages.

    Returns:
        Configured logging.Logger instance.

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing started")
        >>> logger.debug("Debug details")
    """
    # Return cached logger if available
    if name in _loggers:
        return _loggers[name]

    # Create new logger
    logger = logging.getLogger(name)

    # Convert string level to int if needed
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    logger.setLevel(level)

    # Only add handler if none exist
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(format_string, datefmt=LOG_DATE_FORMAT)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # Cache and return
    _loggers[name] = logger
    return logger


def set_log_level(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    logger_name: str | None = None,
) -> None:
    """
    Set the log level for ai_core loggers.

    Args:
        level: The logging level to set.
        logger_name: Optional specific logger name. If None, sets for all ai_core loggers.

    Example:
        >>> set_log_level("DEBUG")  # Enable debug logging globally
        >>> set_log_level("WARNING", "ai_core.llm")  # Set specific module
    """
    log_level = getattr(logging, level, logging.INFO)

    if logger_name:
        if logger_name in _loggers:
            _loggers[logger_name].setLevel(log_level)
    else:
        # Set for all cached loggers
        for logger in _loggers.values():
            logger.setLevel(log_level)

        # Also set for the root ai_core logger
        logging.getLogger("ai_core").setLevel(log_level)
