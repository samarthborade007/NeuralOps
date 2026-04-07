"""
Celery worker entrypoint.

Run with: celery -A queue.worker worker --loglevel=info
"""

import os
import structlog

# Configure logging before importing Celery
from observability.logging import configure_logging
configure_logging()

logger = structlog.get_logger(__name__)

# Import the Celery app
from queue.celery_app import celery_app

# Import tasks to register them
from queue import tasks  # noqa: F401

logger.info(
    "celery_worker_starting",
    broker=os.getenv("REDIS_HOST", "localhost"),
    concurrency=celery_app.conf.worker_concurrency
)

# This allows running: python -m queue.worker
if __name__ == "__main__":
    celery_app.worker_main(["worker", "--loglevel=info", "--concurrency=4"])
