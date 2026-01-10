"""Logging configuration for relief_slicer.

This module provides a simple logging setup that:
- Outputs to stdout for terminal visibility
- Uses INFO level by default, DEBUG when --debug flag is passed
- Uses a clean format that looks like print() statements

Usage:
    from relief_slicer.logging_config import configure_logging, get_logger
    
    # In CLI entry point
    configure_logging(debug=args.debug)
    
    # In any module
    logger = get_logger(__name__)
    logger.info("Processing slice %d", slice_index)
    logger.debug("Detailed: bounds=%s", bounds)  # Only shown with --debug
"""

from __future__ import annotations

import logging
import sys


def configure_logging(debug: bool = False) -> None:
    """Configure logging for the relief_slicer package.
    
    Args:
        debug: If True, set level to DEBUG; otherwise INFO.
    """
    level = logging.DEBUG if debug else logging.INFO
    
    # Use a clean format that looks like print statements
    formatter = logging.Formatter("%(message)s")
    
    # Single handler to stdout
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    
    # Configure the package root logger
    root_logger = logging.getLogger("relief_slicer")
    root_logger.setLevel(level)
    
    # Avoid duplicate handlers if called multiple times
    if not root_logger.handlers:
        root_logger.addHandler(handler)
    
    # Prevent propagation to root logger (avoids duplicate output)
    root_logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Get a logger for the given module name.
    
    This ensures all loggers are children of 'relief_slicer' so they
    inherit the configuration from configure_logging().
    
    Args:
        name: Module name, typically __name__.
        
    Returns:
        Logger instance.
        
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Hello")
    """
    # Ensure the name is under the relief_slicer namespace
    if not name.startswith("relief_slicer"):
        name = f"relief_slicer.{name}"
    return logging.getLogger(name)
