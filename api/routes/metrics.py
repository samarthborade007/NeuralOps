"""
Prometheus metrics endpoint.

Exposes metrics in Prometheus text format for scraping.
"""

from fastapi import APIRouter, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import structlog

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
async def get_metrics() -> Response:
    """
    Prometheus metrics endpoint.
    
    Returns metrics in Prometheus text exposition format.
    Scrape this endpoint with Prometheus (typically every 15s).
    """
    try:
        metrics_output = generate_latest()
        
        return Response(
            content=metrics_output,
            media_type=CONTENT_TYPE_LATEST
        )
        
    except Exception as e:
        logger.error("metrics_generation_error", error=str(e))
        return Response(
            content=f"# Error generating metrics: {str(e)}",
            media_type="text/plain",
            status_code=500
        )
