"""
Celery task definitions for agent execution.

Design Decision: Tasks are self-contained and handle their own error recovery.
State is stored in Redis with TTL for status polling. The main task compiles
and runs the LangGraph, storing intermediate state for resumability.
"""

import os
import json
import asyncio
from datetime import datetime
from typing import Any
import redis
import structlog

from queue.celery_app import celery_app
from observability.metrics import queue_wait_seconds, active_runs

logger = structlog.get_logger(__name__)

# Redis client for status storage
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")

_redis_client = None


def get_redis_client() -> redis.Redis:
    """Get or create Redis client for status storage."""
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis(
            host=REDIS_HOST,
            port=int(REDIS_PORT),
            password=REDIS_PASSWORD or None,
            db=2,  # Separate DB for status
            decode_responses=True
        )
    return _redis_client


def set_run_status(
    run_id: str,
    status: str,
    result: dict | None = None,
    error: str | None = None,
    ttl: int = 3600
) -> None:
    """
    Store run status in Redis.
    
    Args:
        run_id: Unique run identifier
        status: Status string (pending, running, complete, failed)
        result: Optional result data
        error: Optional error message
        ttl: Time-to-live in seconds (default 1 hour)
    """
    r = get_redis_client()
    
    status_data = {
        "run_id": run_id,
        "status": status,
        "updated_at": datetime.utcnow().isoformat(),
    }
    
    if result is not None:
        status_data["result"] = result
    if error is not None:
        status_data["error"] = error
    
    r.setex(
        f"run:{run_id}:status",
        ttl,
        json.dumps(status_data)
    )


def get_run_status(run_id: str) -> dict | None:
    """
    Get run status from Redis.
    
    Args:
        run_id: Unique run identifier
        
    Returns:
        Status dict or None if not found
    """
    r = get_redis_client()
    data = r.get(f"run:{run_id}:status")
    
    if data:
        return json.loads(data)
    return None


@celery_app.task(
    bind=True,
    name="queue.tasks.agent_run_task",
    max_retries=3,
    soft_time_limit=300,
    time_limit=600,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=60
)
def agent_run_task(
    self,
    run_id: str,
    task: str,
    config: dict
) -> dict:
    """
    Execute an agent run as a Celery task.
    
    This is the main entry point for async agent execution. It:
    1. Compiles the LangGraph
    2. Invokes with the task
    3. Stores results in Redis
    4. Returns serialized final state
    
    Args:
        self: Celery task instance (for retries)
        run_id: Unique identifier for this run
        task: User's task/query
        config: Execution configuration (model, max_retries, etc.)
        
    Returns:
        Serialized final agent state
    """
    import time
    from datetime import datetime
    
    logger.info(
        "agent_task_started",
        run_id=run_id,
        task=task[:100],
        retry=self.request.retries
    )
    
    # Track queue wait time
    enqueue_time = config.get("enqueue_time")
    if enqueue_time:
        wait_time = time.time() - enqueue_time
        queue_wait_seconds.observe(wait_time)
        logger.info("queue_wait_time", run_id=run_id, wait_seconds=wait_time)
    
    # Update status to running
    set_run_status(run_id, "running")
    
    try:
        # Run the async graph in a new event loop
        result = asyncio.run(_run_agent_async(run_id, task, config))
        
        # Serialize result for storage
        serialized = _serialize_state(result)
        
        # Store result
        set_run_status(
            run_id,
            "complete",
            result=serialized,
            ttl=3600  # 1 hour
        )
        
        logger.info(
            "agent_task_completed",
            run_id=run_id,
            sub_tasks_completed=len(result.get("results", [])),
            has_error=bool(result.get("error"))
        )
        
        return serialized
        
    except Exception as e:
        logger.exception("agent_task_failed", run_id=run_id, error=str(e))
        
        set_run_status(
            run_id,
            "failed",
            error=str(e),
            ttl=3600
        )
        
        # Re-raise for Celery retry logic
        raise


async def _run_agent_async(
    run_id: str,
    task: str,
    config: dict
) -> dict:
    """
    Async wrapper for running the agent graph.
    """
    from agents.graph import run_agent
    
    model_name = config.get("model", "gpt-4o")
    user_id = config.get("user_id")
    
    result = await run_agent(
        task=task,
        run_id=run_id,
        model_name=model_name,
        user_id=user_id,
        config=config
    )
    
    return dict(result)


def _serialize_state(state: dict) -> dict:
    """
    Serialize agent state for JSON storage.
    
    Handles datetime objects and other non-JSON-serializable types.
    """
    import json
    
    def serialize_value(v):
        if isinstance(v, datetime):
            return v.isoformat()
        elif isinstance(v, dict):
            return {k: serialize_value(val) for k, val in v.items()}
        elif isinstance(v, list):
            return [serialize_value(item) for item in v]
        else:
            return v
    
    return serialize_value(state)


@celery_app.task(
    name="queue.tasks.expire_memories_task",
    soft_time_limit=300,
    time_limit=600
)
def expire_memories_task() -> dict:
    """
    Periodic task to expire old memories.
    
    Called daily by Celery beat to clean up memories older than TTL.
    
    Returns:
        Dict with deletion count
    """
    logger.info("expire_memories_task_started")
    
    try:
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        deleted = asyncio.run(manager.expire_old_memories())
        
        logger.info("expire_memories_task_completed", deleted=deleted)
        return {"deleted": deleted}
        
    except Exception as e:
        logger.error("expire_memories_task_failed", error=str(e))
        return {"deleted": 0, "error": str(e)}


@celery_app.task(name="queue.tasks.health_check_task")
def health_check_task() -> dict:
    """
    Simple health check task for monitoring.
    
    Returns:
        Dict with timestamp and worker info
    """
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "worker": celery_app.control.inspect().active_queues()
    }


# Helper functions for API use

def enqueue_agent_run(
    run_id: str,
    task: str,
    config: dict
) -> str:
    """
    Enqueue an agent run and return immediately.
    
    Args:
        run_id: Unique run identifier
        task: User's task
        config: Execution configuration
        
    Returns:
        Celery task ID
    """
    import time
    
    # Add enqueue timestamp for queue wait tracking
    config["enqueue_time"] = time.time()
    
    # Set initial status
    set_run_status(run_id, "pending")
    
    # Enqueue task
    result = agent_run_task.delay(run_id, task, config)
    
    logger.info(
        "agent_run_enqueued",
        run_id=run_id,
        celery_task_id=result.id
    )
    
    return result.id


def cancel_agent_run(run_id: str, celery_task_id: str) -> bool:
    """
    Attempt to cancel a pending agent run.
    
    Args:
        run_id: Unique run identifier
        celery_task_id: Celery task ID
        
    Returns:
        True if revocation was sent
    """
    try:
        celery_app.control.revoke(celery_task_id, terminate=True)
        set_run_status(run_id, "cancelled")
        
        logger.info(
            "agent_run_cancelled",
            run_id=run_id,
            celery_task_id=celery_task_id
        )
        return True
        
    except Exception as e:
        logger.error("cancel_failed", run_id=run_id, error=str(e))
        return False


def get_queue_depth() -> int:
    """Get the number of pending tasks in the queue."""
    try:
        r = get_redis_client()
        # Celery uses 'celery' as default queue name
        return r.llen("celery")
    except Exception:
        return 0
