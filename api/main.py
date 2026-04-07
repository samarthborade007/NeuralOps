"""
FastAPI application entry point.

Design Decision: Using lifespan context manager for startup/shutdown logic.
This ensures proper initialization of logging, metrics, and dependencies
before the app starts accepting requests.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import structlog

from api.middleware.logging import LoggingMiddleware, configure_logging
from api.routes import agents_router, memory_router, metrics_router
from observability.metrics import active_runs

# Configure logging first
configure_logging()

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    
    Handles startup and shutdown events.
    """
    # Startup
    logger.info(
        "neuralops_starting",
        version="1.0.0",
        environment=os.getenv("ENVIRONMENT", "development")
    )
    
    # Verify critical dependencies
    await _check_dependencies()
    
    yield
    
    # Shutdown
    logger.info("neuralops_shutting_down")


async def _check_dependencies():
    """Check if critical dependencies are available."""
    import httpx
    
    # Check Redis
    try:
        from queue.tasks import get_redis_client
        r = get_redis_client()
        r.ping()
        logger.info("dependency_check_passed", service="redis")
    except Exception as e:
        logger.warning("dependency_check_failed", service="redis", error=str(e))
    
    # Check Qdrant
    try:
        qdrant_host = os.getenv("QDRANT_HOST", "localhost")
        qdrant_port = os.getenv("QDRANT_PORT", "6333")
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"http://{qdrant_host}:{qdrant_port}/health")
            if response.status_code == 200:
                logger.info("dependency_check_passed", service="qdrant")
            else:
                logger.warning("dependency_check_failed", service="qdrant", status=response.status_code)
    except Exception as e:
        logger.warning("dependency_check_failed", service="qdrant", error=str(e))


# Create FastAPI application
app = FastAPI(
    title="NeuralOps",
    description="""
    Multi-Agent LLM Orchestration Framework
    
    NeuralOps provides a production-grade platform for running stateful,
    multi-agent LLM workflows with persistent memory, dynamic tool routing,
    and comprehensive observability.
    
    ## Features
    
    - **Stateful Agents**: LangGraph-powered graph execution with checkpointing
    - **Dynamic Tool Routing**: Intelligent selection of tools per sub-task
    - **Persistent Memory**: Qdrant vector store for long-term context
    - **Async Execution**: Celery + Redis for scalable task processing
    - **Full Observability**: Prometheus metrics and Grafana dashboards
    
    ## Quick Start
    
    1. POST `/agents/run` with your task
    2. Poll `GET /agents/{run_id}/status` until complete
    3. View results and metrics in Grafana
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add logging middleware
app.add_middleware(LoggingMiddleware)

# Include routers
app.include_router(agents_router)
app.include_router(memory_router)
app.include_router(metrics_router)


# Health check endpoint
@app.get("/health", tags=["health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns basic health status. Use this for container health checks
    and load balancer probes.
    """
    return {
        "status": "healthy",
        "service": "neuralops",
        "version": "1.0.0"
    }


# Ready check endpoint (includes dependency checks)
@app.get("/ready", tags=["health"])
async def ready_check():
    """
    Readiness check endpoint.
    
    Verifies that the service is ready to handle requests by checking
    critical dependencies.
    """
    checks = {}
    all_healthy = True
    
    # Check Redis
    try:
        from queue.tasks import get_redis_client
        r = get_redis_client()
        r.ping()
        checks["redis"] = "healthy"
    except Exception as e:
        checks["redis"] = f"unhealthy: {str(e)}"
        all_healthy = False
    
    # Check Qdrant
    try:
        from memory.qdrant_client import get_qdrant_client
        client = get_qdrant_client()
        healthy = await client.health_check()
        checks["qdrant"] = "healthy" if healthy else "unhealthy"
        if not healthy:
            all_healthy = False
    except Exception as e:
        checks["qdrant"] = f"unhealthy: {str(e)}"
        all_healthy = False
    
    status_code = 200 if all_healthy else 503
    
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if all_healthy else "not_ready",
            "checks": checks
        }
    )


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Global exception handler for unhandled exceptions.
    
    Ensures all errors return a structured JSON response.
    """
    logger.exception(
        "unhandled_exception",
        path=request.url.path,
        method=request.method,
        error=str(exc)
    )
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": str(exc) if os.getenv("DEBUG") else "An unexpected error occurred",
            "path": request.url.path
        }
    )


# Run with uvicorn for development
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("DEBUG", "false").lower() == "true",
        log_level="info"
    )
