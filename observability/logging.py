"""
Structured logging configuration for NeuralOps.

Design Decision: Using structlog with JSON output for production-grade
structured logging. This enables easy parsing by log aggregation systems
like ELK, Splunk, or CloudWatch.
"""

import os
import sys
import structlog


def configure_logging(json_output: bool = None) -> None:
    """
    Configure structlog for the application.
    
    Args:
        json_output: Force JSON output. If None, auto-detect based on environment.
    """
    if json_output is None:
        # Use JSON in production, human-readable in development
        json_output = os.getenv("ENVIRONMENT", "development") == "production"
    
    # Define processors
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]
    
    if json_output:
        # Production: JSON output
        processors = shared_processors + [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer()
        ]
    else:
        # Development: Human-readable output
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True)
        ]
    
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            int(os.getenv("LOG_LEVEL", "20"))  # Default INFO
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = None) -> structlog.BoundLogger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured structlog logger
    """
    return structlog.get_logger(name)
