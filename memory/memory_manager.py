"""
Memory Manager: High-level interface for storing and retrieving agent memories.

Design Decision: Combining embeddings + Qdrant into a clean async interface.
Memories include full metadata for filtering by user, time, and run context.
Automatic expiration via Celery beat task (7-day TTL by default).
"""

import os
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional
import structlog

from memory.embeddings import get_embedding
from memory.qdrant_client import get_qdrant_client, QdrantClient
from observability.metrics import memory_vectors_total

logger = structlog.get_logger(__name__)

# Default memory TTL (7 days)
DEFAULT_TTL_DAYS = 7


class MemoryManager:
    """
    High-level manager for agent memory operations.
    
    Provides store, retrieve, and expire operations with automatic
    embedding generation and metadata management.
    """
    
    def __init__(self, qdrant_client: Optional[QdrantClient] = None):
        """
        Initialize memory manager.
        
        Args:
            qdrant_client: Optional custom Qdrant client
        """
        self.qdrant = qdrant_client or get_qdrant_client()
    
    async def store(
        self,
        text: str,
        payload: dict[str, Any],
        run_id: str,
        ttl_days: int = DEFAULT_TTL_DAYS
    ) -> str:
        """
        Store a memory (text + metadata) in the vector store.
        
        Args:
            text: Text content to embed and store
            payload: Metadata to store with the memory
            run_id: ID of the agent run
            ttl_days: Time-to-live in days (for expiration)
            
        Returns:
            ID of the stored memory
        """
        memory_id = f"mem_{run_id}_{uuid.uuid4().hex[:8]}"
        
        logger.info(
            "memory_store_start",
            memory_id=memory_id,
            run_id=run_id,
            text_length=len(text)
        )
        
        try:
            # Generate embedding
            embedding = await get_embedding(text)
            
            # Add metadata
            full_payload = {
                **payload,
                "memory_id": memory_id,
                "stored_at": datetime.utcnow().isoformat(),
                "expires_at": (datetime.utcnow() + timedelta(days=ttl_days)).isoformat(),
                "ttl_days": ttl_days
            }
            
            # Store in Qdrant
            await self.qdrant.upsert(
                id=memory_id,
                vector=embedding,
                payload=full_payload
            )
            
            # Update metrics
            try:
                count = await self.qdrant.count()
                memory_vectors_total.set(count)
            except Exception:
                pass  # Metrics update is non-critical
            
            logger.info(
                "memory_store_complete",
                memory_id=memory_id,
                run_id=run_id
            )
            
            return memory_id
            
        except Exception as e:
            logger.error(
                "memory_store_error",
                memory_id=memory_id,
                run_id=run_id,
                error=str(e)
            )
            raise
    
    async def retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        limit: int = 5,
        min_score: float = 0.5
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant memories based on semantic similarity.
        
        Args:
            query: Query text to search for
            user_id: Optional user ID to filter results
            limit: Maximum number of results
            min_score: Minimum similarity score (0-1)
            
        Returns:
            List of memory results with scores and payloads
        """
        logger.info(
            "memory_retrieve_start",
            query=query[:100],
            user_id=user_id,
            limit=limit
        )
        
        try:
            # Generate query embedding
            query_embedding = await get_embedding(query)
            
            # Build filter
            filter_conditions = None
            if user_id:
                filter_conditions = {
                    "must": [
                        {"key": "user_id", "match": {"value": user_id}}
                    ]
                }
            
            # Search
            results = await self.qdrant.search(
                vector=query_embedding,
                limit=limit,
                score_threshold=min_score,
                filter=filter_conditions
            )
            
            logger.info(
                "memory_retrieve_complete",
                results_count=len(results),
                query=query[:50]
            )
            
            return results
            
        except Exception as e:
            logger.error("memory_retrieve_error", error=str(e))
            return []
    
    async def delete_by_run(self, run_id: str) -> bool:
        """
        Delete all memories associated with a specific run.
        
        Args:
            run_id: ID of the agent run
            
        Returns:
            True if successful
        """
        logger.info("memory_delete_by_run", run_id=run_id)
        
        try:
            await self.qdrant.delete_by_filter({
                "must": [
                    {"key": "run_id", "match": {"value": run_id}}
                ]
            })
            return True
        except Exception as e:
            logger.error("memory_delete_by_run_error", run_id=run_id, error=str(e))
            return False
    
    async def delete_by_user(self, user_id: str) -> bool:
        """
        Delete all memories associated with a specific user.
        
        Args:
            user_id: User ID
            
        Returns:
            True if successful
        """
        logger.info("memory_delete_by_user", user_id=user_id)
        
        try:
            await self.qdrant.delete_by_filter({
                "must": [
                    {"key": "user_id", "match": {"value": user_id}}
                ]
            })
            return True
        except Exception as e:
            logger.error("memory_delete_by_user_error", user_id=user_id, error=str(e))
            return False
    
    async def expire_old_memories(self, ttl_days: int = DEFAULT_TTL_DAYS) -> int:
        """
        Delete memories older than the specified TTL.
        
        This should be called periodically (e.g., via Celery beat).
        
        Args:
            ttl_days: Age threshold in days
            
        Returns:
            Number of memories deleted (approximate)
        """
        cutoff = datetime.utcnow() - timedelta(days=ttl_days)
        cutoff_str = cutoff.isoformat()
        
        logger.info(
            "memory_expire_start",
            ttl_days=ttl_days,
            cutoff=cutoff_str
        )
        
        try:
            # Get count before deletion
            count_before = await self.qdrant.count()
            
            # Delete expired memories
            await self.qdrant.delete_by_filter({
                "must": [
                    {
                        "key": "stored_at",
                        "range": {
                            "lt": cutoff_str
                        }
                    }
                ]
            })
            
            # Get count after deletion
            count_after = await self.qdrant.count()
            deleted = count_before - count_after
            
            # Update metrics
            memory_vectors_total.set(count_after)
            
            logger.info(
                "memory_expire_complete",
                deleted=deleted,
                remaining=count_after
            )
            
            return deleted
            
        except Exception as e:
            logger.error("memory_expire_error", error=str(e))
            return 0
    
    async def get_stats(self) -> dict[str, Any]:
        """
        Get memory store statistics.
        
        Returns:
            Dict with vector count and other stats
        """
        try:
            count = await self.qdrant.count()
            healthy = await self.qdrant.health_check()
            
            return {
                "total_vectors": count,
                "qdrant_healthy": healthy,
                "collection": self.qdrant.collection_name
            }
        except Exception as e:
            logger.error("memory_stats_error", error=str(e))
            return {
                "total_vectors": 0,
                "qdrant_healthy": False,
                "error": str(e)
            }


# Convenience functions for direct use
async def store_memory(
    text: str,
    payload: dict[str, Any],
    run_id: str
) -> str:
    """Store a memory using the default manager."""
    manager = MemoryManager()
    return await manager.store(text, payload, run_id)


async def search_memories(
    query: str,
    user_id: Optional[str] = None,
    limit: int = 5
) -> list[dict[str, Any]]:
    """Search memories using the default manager."""
    manager = MemoryManager()
    return await manager.retrieve(query, user_id, limit)
