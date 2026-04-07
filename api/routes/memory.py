"""
Memory management routes.

Endpoints for searching and managing agent memory.
"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
import structlog

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/memory", tags=["memory"])


# Request/Response Models

class MemorySearchRequest(BaseModel):
    """Request for memory search."""
    query: str = Field(..., min_length=1, max_length=1000)
    user_id: Optional[str] = Field(None, description="Filter by user ID")
    limit: int = Field(5, ge=1, le=20)
    min_score: float = Field(0.5, ge=0.0, le=1.0)


class MemoryResult(BaseModel):
    """Single memory search result."""
    id: str
    score: float
    task: str
    result: str
    tool_used: Optional[str] = None
    run_id: Optional[str] = None
    timestamp: Optional[str] = None


class MemorySearchResponse(BaseModel):
    """Response for memory search."""
    query: str
    results: list[MemoryResult]
    total_found: int


class MemoryStatsResponse(BaseModel):
    """Response for memory statistics."""
    total_vectors: int
    qdrant_healthy: bool
    collection: str
    error: Optional[str] = None


class MemoryDeleteResponse(BaseModel):
    """Response for memory deletion."""
    deleted: bool
    message: str


# Routes

@router.get("/search", response_model=MemorySearchResponse)
async def search_memory(
    query: str = Query(..., min_length=1, max_length=1000, description="Search query"),
    user_id: Optional[str] = Query(None, description="Filter by user ID"),
    limit: int = Query(5, ge=1, le=20, description="Maximum results"),
    min_score: float = Query(0.5, ge=0.0, le=1.0, description="Minimum similarity score")
) -> MemorySearchResponse:
    """
    Search agent memory for relevant past results.
    
    Uses semantic similarity to find memories related to the query.
    """
    logger.info(
        "memory_search_requested",
        query=query[:100],
        user_id=user_id,
        limit=limit
    )
    
    try:
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        results = await manager.retrieve(
            query=query,
            user_id=user_id,
            limit=limit,
            min_score=min_score
        )
        
        memory_results = []
        for r in results:
            payload = r.get("payload", {})
            memory_results.append(MemoryResult(
                id=r.get("id", "unknown"),
                score=r.get("score", 0.0),
                task=payload.get("task", ""),
                result=payload.get("result", "")[:500],  # Truncate long results
                tool_used=payload.get("tool_used"),
                run_id=payload.get("run_id"),
                timestamp=payload.get("timestamp")
            ))
        
        return MemorySearchResponse(
            query=query,
            results=memory_results,
            total_found=len(memory_results)
        )
        
    except ConnectionError as e:
        logger.error("memory_search_connection_error", error=str(e))
        raise HTTPException(
            status_code=503,
            detail="Memory service unavailable"
        )
    except Exception as e:
        logger.exception("memory_search_error", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Memory search failed: {str(e)}"
        )


@router.get("/stats", response_model=MemoryStatsResponse)
async def get_memory_stats() -> MemoryStatsResponse:
    """
    Get memory store statistics.
    
    Returns vector count and health status.
    """
    try:
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        stats = await manager.get_stats()
        
        return MemoryStatsResponse(**stats)
        
    except Exception as e:
        logger.error("memory_stats_error", error=str(e))
        return MemoryStatsResponse(
            total_vectors=0,
            qdrant_healthy=False,
            collection="neuralops_memory",
            error=str(e)
        )


@router.delete("/{agent_id}", response_model=MemoryDeleteResponse)
async def delete_agent_memory(agent_id: str) -> MemoryDeleteResponse:
    """
    Delete all memories for a specific agent/user.
    
    Use with caution - this permanently removes memory data.
    """
    logger.warning("memory_delete_requested", agent_id=agent_id)
    
    try:
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        
        # Check if it's a run_id or user_id
        if agent_id.startswith("run_"):
            success = await manager.delete_by_run(agent_id)
            scope = "run"
        else:
            success = await manager.delete_by_user(agent_id)
            scope = "user"
        
        if success:
            return MemoryDeleteResponse(
                deleted=True,
                message=f"Memories for {scope} '{agent_id}' deleted"
            )
        else:
            return MemoryDeleteResponse(
                deleted=False,
                message=f"No memories found or deletion failed for {scope} '{agent_id}'"
            )
            
    except ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Memory service unavailable"
        )
    except Exception as e:
        logger.exception("memory_delete_error", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Memory deletion failed: {str(e)}"
        )


@router.post("/expire", response_model=MemoryDeleteResponse)
async def expire_old_memories(
    ttl_days: int = Query(7, ge=1, le=90, description="Delete memories older than this many days")
) -> MemoryDeleteResponse:
    """
    Manually trigger memory expiration.
    
    Deletes memories older than the specified TTL.
    This is also run automatically by Celery beat.
    """
    logger.info("manual_memory_expiration_requested", ttl_days=ttl_days)
    
    try:
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        deleted = await manager.expire_old_memories(ttl_days)
        
        return MemoryDeleteResponse(
            deleted=True,
            message=f"Expired {deleted} memories older than {ttl_days} days"
        )
        
    except Exception as e:
        logger.exception("memory_expiration_error", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Memory expiration failed: {str(e)}"
        )
