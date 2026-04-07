"""
Agent execution routes.

Endpoints for running agents, checking status, and managing runs.
"""

import uuid
import time
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
import structlog

from queue.tasks import (
    enqueue_agent_run,
    get_run_status,
    cancel_agent_run,
    get_queue_depth
)
from observability.metrics import queue_depth

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/agents", tags=["agents"])


# Request/Response Models

class AgentRunRequest(BaseModel):
    """Request body for starting an agent run."""
    task: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The task for the agent to complete"
    )
    config: Optional[dict] = Field(
        default_factory=dict,
        description="Execution configuration"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "task": "Research the latest advancements in agentic AI frameworks and summarize the top 3",
                "config": {
                    "model": "gpt-4o",
                    "max_retries": 3
                }
            }
        }


class AgentRunResponse(BaseModel):
    """Response for agent run creation."""
    run_id: str = Field(..., description="Unique identifier for this run")
    status: str = Field(..., description="Current status (pending)")
    estimated_seconds: int = Field(..., description="Estimated completion time")
    
    class Config:
        json_schema_extra = {
            "example": {
                "run_id": "run_abc123",
                "status": "pending",
                "estimated_seconds": 30
            }
        }


class AgentStatusResponse(BaseModel):
    """Response for agent status check."""
    run_id: str
    status: str = Field(..., description="pending|running|complete|failed|cancelled")
    result: Optional[dict] = Field(None, description="Result data if complete")
    error: Optional[str] = Field(None, description="Error message if failed")
    updated_at: Optional[str] = Field(None, description="Last status update time")


class AgentRunSummary(BaseModel):
    """Summary of an agent run for listing."""
    run_id: str
    status: str
    task_preview: str
    created_at: Optional[str] = None


class AgentCancelResponse(BaseModel):
    """Response for cancel request."""
    run_id: str
    cancelled: bool
    message: str


# Routes

@router.post("/run", response_model=AgentRunResponse)
async def run_agent(request: AgentRunRequest) -> AgentRunResponse:
    """
    Start a new agent run.
    
    The agent will be queued for execution and you can poll for status
    using the returned run_id.
    
    **Config options:**
    - `model`: LLM model to use (gpt-4o or claude-3-5-sonnet)
    - `max_retries`: Maximum retry attempts (default: 3)
    - `user_id`: Optional user identifier for memory scoping
    """
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    
    # Prepare config
    config = request.config or {}
    config.setdefault("model", "gpt-4o")
    config.setdefault("max_retries", 3)
    
    logger.info(
        "agent_run_requested",
        run_id=run_id,
        task=request.task[:100],
        model=config.get("model")
    )
    
    try:
        # Enqueue the task
        celery_task_id = enqueue_agent_run(
            run_id=run_id,
            task=request.task,
            config=config
        )
        
        # Store celery task ID for potential cancellation
        # (in production, you'd store this in Redis)
        
        # Estimate completion time based on task complexity
        estimated_seconds = _estimate_completion_time(request.task, config)
        
        # Update queue depth metric
        queue_depth.set(get_queue_depth())
        
        return AgentRunResponse(
            run_id=run_id,
            status="pending",
            estimated_seconds=estimated_seconds
        )
        
    except Exception as e:
        logger.exception("agent_run_enqueue_failed", run_id=run_id, error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Failed to enqueue agent run: {str(e)}"
        )


@router.get("/{run_id}/status", response_model=AgentStatusResponse)
async def get_agent_status(run_id: str) -> AgentStatusResponse:
    """
    Get the status of an agent run.
    
    Poll this endpoint to check if the run is complete.
    """
    logger.debug("status_check", run_id=run_id)
    
    status_data = get_run_status(run_id)
    
    if status_data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Run not found: {run_id}"
        )
    
    return AgentStatusResponse(
        run_id=status_data.get("run_id", run_id),
        status=status_data.get("status", "unknown"),
        result=status_data.get("result"),
        error=status_data.get("error"),
        updated_at=status_data.get("updated_at")
    )


@router.post("/{run_id}/cancel", response_model=AgentCancelResponse)
async def cancel_agent_run_endpoint(run_id: str) -> AgentCancelResponse:
    """
    Cancel a pending or running agent.
    
    Only pending runs can be reliably cancelled. Running tasks may
    continue until their current operation completes.
    """
    logger.info("cancel_requested", run_id=run_id)
    
    status_data = get_run_status(run_id)
    
    if status_data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Run not found: {run_id}"
        )
    
    current_status = status_data.get("status")
    
    if current_status in ("complete", "failed", "cancelled"):
        return AgentCancelResponse(
            run_id=run_id,
            cancelled=False,
            message=f"Cannot cancel run with status: {current_status}"
        )
    
    # For now, we just update the status
    # In production, you'd also revoke the Celery task
    from queue.tasks import set_run_status
    set_run_status(run_id, "cancelled")
    
    return AgentCancelResponse(
        run_id=run_id,
        cancelled=True,
        message="Run cancellation requested"
    )


@router.get("/runs", response_model=list[AgentRunSummary])
async def list_runs(
    limit: int = Query(20, ge=1, le=100, description="Maximum number of runs to return"),
    status: Optional[str] = Query(None, description="Filter by status")
) -> list[AgentRunSummary]:
    """
    List recent agent runs.
    
    Returns the most recent runs with status and task preview.
    """
    # In production, this would query from a proper database
    # For now, we'll scan Redis keys (not efficient at scale)
    
    import redis
    from queue.tasks import get_redis_client
    
    try:
        r = get_redis_client()
        keys = r.keys("run:*:status")
        
        runs = []
        for key in keys[:limit * 2]:  # Fetch extra for filtering
            data = r.get(key)
            if data:
                import json
                status_data = json.loads(data)
                
                # Filter by status if specified
                if status and status_data.get("status") != status:
                    continue
                
                # Extract task preview from result if available
                task_preview = ""
                result = status_data.get("result", {})
                if isinstance(result, dict):
                    task_preview = result.get("task", "")[:100]
                
                runs.append(AgentRunSummary(
                    run_id=status_data.get("run_id", key.split(":")[1]),
                    status=status_data.get("status", "unknown"),
                    task_preview=task_preview,
                    created_at=status_data.get("updated_at")
                ))
                
                if len(runs) >= limit:
                    break
        
        return runs
        
    except Exception as e:
        logger.error("list_runs_failed", error=str(e))
        return []


def _estimate_completion_time(task: str, config: dict) -> int:
    """
    Estimate completion time based on task complexity.
    
    This is a simple heuristic - in production you'd use historical data.
    """
    base_time = 15  # Base 15 seconds
    
    # Longer tasks take more time
    if len(task) > 500:
        base_time += 10
    if len(task) > 1000:
        base_time += 15
    
    # Keywords that indicate complexity
    complex_keywords = ["research", "benchmark", "compare", "analyze", "code"]
    for keyword in complex_keywords:
        if keyword in task.lower():
            base_time += 5
    
    # Model affects time (Claude tends to be slightly slower)
    model = config.get("model", "gpt-4o")
    if "claude" in model:
        base_time += 5
    
    return min(base_time, 120)  # Cap at 2 minutes
