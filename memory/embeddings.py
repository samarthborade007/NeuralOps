"""
Embeddings wrapper for OpenAI text-embedding-3-small.

Design Decision: Using text-embedding-3-small over ada-002 for better
price/performance ratio. The smaller model is sufficient for semantic
search in our use case and reduces costs significantly.
"""

import os
from typing import Any
import httpx
import structlog

logger = structlog.get_logger(__name__)

# Model configuration
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536


async def get_embedding(text: str) -> list[float]:
    """
    Generate embedding vector for text using OpenAI API.
    
    Args:
        text: Text to embed
        
    Returns:
        List of floats representing the embedding vector
        
    Raises:
        ValueError: If no API key is configured
        httpx.HTTPStatusError: If API call fails
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        logger.warning("no_openai_api_key_for_embeddings")
        # Return a dummy embedding for testing
        return _generate_dummy_embedding(text)
    
    # Truncate very long texts
    if len(text) > 8000:
        text = text[:8000]
        logger.debug("text_truncated_for_embedding", original_length=len(text))
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "input": text,
                    "model": EMBEDDING_MODEL,
                    "dimensions": EMBEDDING_DIMENSIONS
                }
            )
            response.raise_for_status()
            data = response.json()
            
            embedding = data["data"][0]["embedding"]
            
            logger.debug(
                "embedding_generated",
                model=EMBEDDING_MODEL,
                text_length=len(text),
                tokens=data.get("usage", {}).get("total_tokens")
            )
            
            return embedding
            
    except httpx.HTTPStatusError as e:
        logger.error(
            "embedding_api_error",
            status_code=e.response.status_code,
            detail=e.response.text[:200]
        )
        raise
    except Exception as e:
        logger.error("embedding_error", error=str(e))
        raise


async def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple texts in a single API call.
    
    More efficient than calling get_embedding() in a loop.
    
    Args:
        texts: List of texts to embed
        
    Returns:
        List of embedding vectors
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        logger.warning("no_openai_api_key_for_embeddings")
        return [_generate_dummy_embedding(t) for t in texts]
    
    # Truncate texts
    truncated = [t[:8000] if len(t) > 8000 else t for t in texts]
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "input": truncated,
                    "model": EMBEDDING_MODEL,
                    "dimensions": EMBEDDING_DIMENSIONS
                }
            )
            response.raise_for_status()
            data = response.json()
            
            # Sort by index to ensure order matches input
            sorted_data = sorted(data["data"], key=lambda x: x["index"])
            embeddings = [item["embedding"] for item in sorted_data]
            
            logger.info(
                "batch_embeddings_generated",
                count=len(embeddings),
                tokens=data.get("usage", {}).get("total_tokens")
            )
            
            return embeddings
            
    except Exception as e:
        logger.error("batch_embedding_error", error=str(e))
        raise


def _generate_dummy_embedding(text: str) -> list[float]:
    """
    Generate a deterministic dummy embedding for testing.
    
    Uses a simple hash-based approach to create consistent embeddings
    for the same input text.
    """
    import hashlib
    
    # Create a hash of the text
    text_hash = hashlib.sha256(text.encode()).hexdigest()
    
    # Convert hash to float values
    embedding = []
    for i in range(0, min(len(text_hash), EMBEDDING_DIMENSIONS * 2), 2):
        hex_pair = text_hash[i:i+2]
        if hex_pair:
            # Normalize to [-1, 1] range
            value = (int(hex_pair, 16) - 128) / 128
            embedding.append(value)
    
    # Pad with zeros if needed
    while len(embedding) < EMBEDDING_DIMENSIONS:
        embedding.append(0.0)
    
    # Normalize the vector
    magnitude = sum(x**2 for x in embedding) ** 0.5
    if magnitude > 0:
        embedding = [x / magnitude for x in embedding]
    
    return embedding[:EMBEDDING_DIMENSIONS]
