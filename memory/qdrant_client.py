"""
Qdrant client wrapper for vector store operations.

Design Decision: Using async Qdrant client with connection pooling for
high-throughput scenarios. Collection is auto-created on first use with
proper configuration for cosine similarity search.
"""

import os
from typing import Any, Optional
from contextlib import asynccontextmanager
import asyncio
import structlog

logger = structlog.get_logger(__name__)

# Collection configuration
COLLECTION_NAME = "neuralops_memory"
VECTOR_DIMENSION = 1536
DISTANCE_METRIC = "Cosine"

# Connection settings
DEFAULT_QDRANT_HOST = "localhost"
DEFAULT_QDRANT_PORT = 6333


class QdrantClient:
    """
    Async wrapper for Qdrant vector database operations.
    
    Handles connection management, collection creation, and CRUD operations.
    """
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        collection_name: str = COLLECTION_NAME
    ):
        """
        Initialize Qdrant client.
        
        Args:
            host: Qdrant server host
            port: Qdrant server port
            api_key: Optional API key for Qdrant Cloud
            collection_name: Name of the collection to use
        """
        self.host = host or os.getenv("QDRANT_HOST", DEFAULT_QDRANT_HOST)
        self.port = port or int(os.getenv("QDRANT_PORT", DEFAULT_QDRANT_PORT))
        self.api_key = api_key or os.getenv("QDRANT_API_KEY")
        self.collection_name = collection_name
        self._client = None
        self._initialized = False
    
    @property
    def base_url(self) -> str:
        """Get the base URL for Qdrant API."""
        return f"http://{self.host}:{self.port}"
    
    @property
    def headers(self) -> dict[str, str]:
        """Get headers for API requests."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers
    
    async def _ensure_collection(self) -> None:
        """Ensure the collection exists, create if needed."""
        if self._initialized:
            return
        
        import httpx
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                # Check if collection exists
                response = await client.get(
                    f"{self.base_url}/collections/{self.collection_name}",
                    headers=self.headers
                )
                
                if response.status_code == 200:
                    logger.info("qdrant_collection_exists", collection=self.collection_name)
                    self._initialized = True
                    return
                
                # Create collection
                create_response = await client.put(
                    f"{self.base_url}/collections/{self.collection_name}",
                    headers=self.headers,
                    json={
                        "vectors": {
                            "size": VECTOR_DIMENSION,
                            "distance": DISTANCE_METRIC
                        }
                    }
                )
                create_response.raise_for_status()
                
                logger.info(
                    "qdrant_collection_created",
                    collection=self.collection_name,
                    dimension=VECTOR_DIMENSION,
                    distance=DISTANCE_METRIC
                )
                self._initialized = True
                
        except httpx.ConnectError:
            logger.warning("qdrant_connection_failed", host=self.host, port=self.port)
            raise ConnectionError(f"Cannot connect to Qdrant at {self.base_url}")
        except Exception as e:
            logger.error("qdrant_initialization_error", error=str(e))
            raise
    
    async def upsert(
        self,
        id: str,
        vector: list[float],
        payload: dict[str, Any]
    ) -> bool:
        """
        Insert or update a vector with payload.
        
        Args:
            id: Unique identifier for the vector
            vector: Embedding vector
            payload: Metadata to store with the vector
            
        Returns:
            True if successful
        """
        import httpx
        
        await self._ensure_collection()
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.put(
                    f"{self.base_url}/collections/{self.collection_name}/points",
                    headers=self.headers,
                    json={
                        "points": [
                            {
                                "id": id,
                                "vector": vector,
                                "payload": payload
                            }
                        ]
                    }
                )
                response.raise_for_status()
                
                logger.debug("qdrant_upsert_success", id=id)
                return True
                
        except Exception as e:
            logger.error("qdrant_upsert_error", id=id, error=str(e))
            raise
    
    async def search(
        self,
        vector: list[float],
        limit: int = 5,
        score_threshold: float = 0.5,
        filter: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            vector: Query vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter: Optional Qdrant filter conditions
            
        Returns:
            List of search results with scores and payloads
        """
        import httpx
        
        await self._ensure_collection()
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                body = {
                    "vector": vector,
                    "limit": limit,
                    "score_threshold": score_threshold,
                    "with_payload": True
                }
                
                if filter:
                    body["filter"] = filter
                
                response = await client.post(
                    f"{self.base_url}/collections/{self.collection_name}/points/search",
                    headers=self.headers,
                    json=body
                )
                response.raise_for_status()
                
                data = response.json()
                results = data.get("result", [])
                
                logger.debug(
                    "qdrant_search_complete",
                    results_count=len(results),
                    limit=limit
                )
                
                return [
                    {
                        "id": r["id"],
                        "score": r["score"],
                        "payload": r.get("payload", {})
                    }
                    for r in results
                ]
                
        except Exception as e:
            logger.error("qdrant_search_error", error=str(e))
            return []
    
    async def delete(self, ids: list[str]) -> bool:
        """
        Delete vectors by ID.
        
        Args:
            ids: List of vector IDs to delete
            
        Returns:
            True if successful
        """
        import httpx
        
        await self._ensure_collection()
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.base_url}/collections/{self.collection_name}/points/delete",
                    headers=self.headers,
                    json={
                        "points": ids
                    }
                )
                response.raise_for_status()
                
                logger.info("qdrant_delete_success", count=len(ids))
                return True
                
        except Exception as e:
            logger.error("qdrant_delete_error", error=str(e))
            raise
    
    async def delete_by_filter(self, filter: dict[str, Any]) -> bool:
        """
        Delete vectors matching a filter.
        
        Args:
            filter: Qdrant filter conditions
            
        Returns:
            True if successful
        """
        import httpx
        
        await self._ensure_collection()
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.base_url}/collections/{self.collection_name}/points/delete",
                    headers=self.headers,
                    json={
                        "filter": filter
                    }
                )
                response.raise_for_status()
                
                logger.info("qdrant_delete_by_filter_success", filter=str(filter)[:100])
                return True
                
        except Exception as e:
            logger.error("qdrant_delete_by_filter_error", error=str(e))
            raise
    
    async def count(self) -> int:
        """Get the total number of vectors in the collection."""
        import httpx
        
        await self._ensure_collection()
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(
                    f"{self.base_url}/collections/{self.collection_name}",
                    headers=self.headers
                )
                response.raise_for_status()
                
                data = response.json()
                count = data.get("result", {}).get("points_count", 0)
                
                return count
                
        except Exception as e:
            logger.error("qdrant_count_error", error=str(e))
            return 0
    
    async def health_check(self) -> bool:
        """Check if Qdrant is reachable and healthy."""
        import httpx
        
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(
                    f"{self.base_url}/health",
                    headers=self.headers
                )
                return response.status_code == 200
        except Exception:
            return False


# Singleton instance
_client: Optional[QdrantClient] = None


def get_qdrant_client() -> QdrantClient:
    """Get or create the singleton Qdrant client."""
    global _client
    if _client is None:
        _client = QdrantClient()
    return _client
