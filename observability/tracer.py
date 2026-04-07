"""
OpenTelemetry tracing wrapper (optional).

Design Decision: Making tracing optional and non-blocking. If OTLP endpoint
is configured, traces are sent; otherwise, operations are no-ops.
This allows the system to run without a trace collector.
"""

import os
from functools import wraps
from typing import Any, Callable, Optional
from contextlib import contextmanager
import structlog

logger = structlog.get_logger(__name__)

# Check if OpenTelemetry is available and configured
OTLP_ENDPOINT = os.getenv("OTLP_ENDPOINT")
_tracer = None


def _init_tracer():
    """Initialize OpenTelemetry tracer if configured."""
    global _tracer
    
    if not OTLP_ENDPOINT:
        return None
    
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        
        # Create resource
        resource = Resource.create({
            "service.name": "neuralops",
            "service.version": "1.0.0"
        })
        
        # Create tracer provider
        provider = TracerProvider(resource=resource)
        
        # Add OTLP exporter
        exporter = OTLPSpanExporter(endpoint=OTLP_ENDPOINT)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        
        # Set global tracer provider
        trace.set_tracer_provider(provider)
        
        _tracer = trace.get_tracer("neuralops")
        logger.info("opentelemetry_initialized", endpoint=OTLP_ENDPOINT)
        
        return _tracer
        
    except ImportError:
        logger.warning("opentelemetry_not_installed")
        return None
    except Exception as e:
        logger.error("opentelemetry_init_failed", error=str(e))
        return None


def get_tracer():
    """Get the configured tracer or None if not available."""
    global _tracer
    if _tracer is None:
        _tracer = _init_tracer()
    return _tracer


@contextmanager
def trace_span(
    name: str,
    attributes: Optional[dict[str, Any]] = None,
    record_exception: bool = True
):
    """
    Context manager for creating trace spans.
    
    If tracing is not configured, this is a no-op.
    
    Args:
        name: Span name
        attributes: Optional span attributes
        record_exception: Whether to record exceptions in the span
        
    Yields:
        The span object (or None if tracing disabled)
    """
    tracer = get_tracer()
    
    if tracer is None:
        yield None
        return
    
    try:
        from opentelemetry import trace
        
        with tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
            
            try:
                yield span
            except Exception as e:
                if record_exception:
                    span.record_exception(e)
                    span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                raise
                
    except Exception as e:
        logger.debug("tracing_span_error", error=str(e))
        yield None


def traced(
    name: Optional[str] = None,
    attributes: Optional[dict[str, Any]] = None
) -> Callable:
    """
    Decorator for tracing function execution.
    
    Args:
        name: Optional span name (defaults to function name)
        attributes: Optional span attributes
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        span_name = name or func.__name__
        
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            with trace_span(span_name, attributes):
                return await func(*args, **kwargs)
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            with trace_span(span_name, attributes):
                return func(*args, **kwargs)
        
        # Return appropriate wrapper based on function type
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator
