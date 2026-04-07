"""
Celery application configuration.

Design Decision: Using Redis as both broker and result backend for simplicity
and performance. Redis provides fast enqueue/dequeue and built-in result
expiration. Separate broker DB (0) from result DB (1) for isolation.
"""

import os
from celery import Celery
import structlog

logger = structlog.get_logger(__name__)

# Redis configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")

# Build Redis URLs
if REDIS_PASSWORD:
    BROKER_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/0"
    BACKEND_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/1"
else:
    BROKER_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"
    BACKEND_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/1"

# Create Celery app
celery_app = Celery(
    "neuralops",
    broker=BROKER_URL,
    backend=BACKEND_URL,
    include=["queue.tasks"]
)

# Celery configuration
celery_app.conf.update(
    # Task settings
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    
    # Result backend settings
    result_expires=3600,  # 1 hour
    result_extended=True,  # Store task info (name, args, etc.)
    
    # Task execution settings
    task_acks_late=True,  # Ack after task completion (for reliability)
    task_reject_on_worker_lost=True,  # Reject if worker dies
    task_time_limit=600,  # Hard limit: 10 minutes
    task_soft_time_limit=300,  # Soft limit: 5 minutes
    
    # Worker settings
    worker_prefetch_multiplier=1,  # Fetch one task at a time (for fairness)
    worker_concurrency=4,  # 4 concurrent workers
    worker_max_tasks_per_child=100,  # Restart worker after 100 tasks (memory leak prevention)
    
    # Beat scheduler settings (for periodic tasks)
    beat_schedule={
        "expire-old-memories": {
            "task": "queue.tasks.expire_memories_task",
            "schedule": 86400.0,  # Daily
        },
    },
    
    # Monitoring
    worker_send_task_events=True,
    task_send_sent_event=True,
)


# Optional: Configure for flower monitoring
celery_app.conf.update(
    result_backend=BACKEND_URL,
)


logger.info(
    "celery_app_configured",
    broker=REDIS_HOST,
    broker_port=REDIS_PORT
)
