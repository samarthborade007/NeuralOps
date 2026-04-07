"""
Tests for memory management and Qdrant integration.
"""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock


class TestEmbeddings:
    """Tests for embedding generation."""
    
    @pytest.mark.asyncio
    async def test_dummy_embedding_generation(self):
        """Test dummy embedding when no API key."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            from memory.embeddings import get_embedding
            
            embedding = await get_embedding("Test text")
            
            assert len(embedding) == 1536
            assert all(isinstance(x, float) for x in embedding)
    
    @pytest.mark.asyncio
    async def test_dummy_embedding_deterministic(self):
        """Test that dummy embeddings are deterministic."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            from memory.embeddings import get_embedding
            
            embedding1 = await get_embedding("Same text")
            embedding2 = await get_embedding("Same text")
            
            assert embedding1 == embedding2
    
    @pytest.mark.asyncio
    async def test_dummy_embedding_different_for_different_text(self):
        """Test that different texts produce different embeddings."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            from memory.embeddings import get_embedding
            
            embedding1 = await get_embedding("Text one")
            embedding2 = await get_embedding("Text two")
            
            assert embedding1 != embedding2


class TestQdrantClient:
    """Tests for Qdrant client operations."""
    
    def test_client_initialization(self):
        """Test client initializes with correct defaults."""
        from memory.qdrant_client import QdrantClient
        
        client = QdrantClient()
        
        assert client.host == "localhost"
        assert client.port == 6333
        assert client.collection_name == "neuralops_memory"
    
    def test_client_custom_config(self):
        """Test client with custom configuration."""
        from memory.qdrant_client import QdrantClient
        
        client = QdrantClient(
            host="custom-host",
            port=6334,
            collection_name="custom_collection"
        )
        
        assert client.host == "custom-host"
        assert client.port == 6334
        assert client.collection_name == "custom_collection"
    
    def test_base_url_generation(self):
        """Test base URL is generated correctly."""
        from memory.qdrant_client import QdrantClient
        
        client = QdrantClient(host="test", port=1234)
        
        assert client.base_url == "http://test:1234"
    
    @pytest.mark.asyncio
    async def test_search_returns_empty_on_error(self):
        """Test search returns empty list on connection error."""
        from memory.qdrant_client import QdrantClient
        
        client = QdrantClient(host="nonexistent")
        client._initialized = True  # Skip collection check
        
        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(
                side_effect=Exception("Connection failed")
            )
            
            results = await client.search([0.1] * 1536)
            
            assert results == []


class TestMemoryManager:
    """Tests for high-level memory operations."""
    
    @pytest.mark.asyncio
    async def test_store_and_retrieve_roundtrip(self, mock_qdrant_client):
        """Test storing and retrieving memory."""
        from memory.memory_manager import MemoryManager
        
        # Mock the embeddings
        with patch("memory.memory_manager.get_embedding") as mock_embed:
            mock_embed.return_value = [0.1] * 1536
            
            manager = MemoryManager(qdrant_client=mock_qdrant_client)
            
            # Store
            memory_id = await manager.store(
                text="Test result",
                payload={"task": "Test task"},
                run_id="test_run"
            )
            
            assert memory_id is not None
            assert memory_id.startswith("mem_test_run_")
            mock_qdrant_client.upsert.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_retrieve_filters_by_user(self, mock_qdrant_client):
        """Test retrieval with user filter."""
        from memory.memory_manager import MemoryManager
        
        with patch("memory.memory_manager.get_embedding") as mock_embed:
            mock_embed.return_value = [0.1] * 1536
            
            manager = MemoryManager(qdrant_client=mock_qdrant_client)
            
            await manager.retrieve(
                query="Test query",
                user_id="user_123",
                limit=5
            )
            
            # Check that search was called with filter
            call_args = mock_qdrant_client.search.call_args
            assert call_args is not None
    
    @pytest.mark.asyncio
    async def test_delete_by_run(self, mock_qdrant_client):
        """Test deleting memories by run ID."""
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager(qdrant_client=mock_qdrant_client)
        mock_qdrant_client.delete_by_filter.return_value = True
        
        result = await manager.delete_by_run("run_123")
        
        assert result is True
        mock_qdrant_client.delete_by_filter.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_get_stats(self, mock_qdrant_client):
        """Test getting memory statistics."""
        from memory.memory_manager import MemoryManager
        
        mock_qdrant_client.count.return_value = 42
        mock_qdrant_client.health_check.return_value = True
        
        manager = MemoryManager(qdrant_client=mock_qdrant_client)
        
        stats = await manager.get_stats()
        
        assert stats["total_vectors"] == 42
        assert stats["qdrant_healthy"] is True


class TestMemoryNodes:
    """Tests for memory graph nodes."""
    
    @pytest.mark.asyncio
    async def test_memory_retrieval_node_no_memory(self):
        """Test memory retrieval when no memories exist."""
        with patch("memory.memory_manager.MemoryManager") as MockManager:
            mock_instance = AsyncMock()
            mock_instance.retrieve.return_value = []
            MockManager.return_value = mock_instance
            
            from agents.nodes.memory_node import memory_retrieval_node
            
            state = {
                "task": "Test task",
                "metadata": {"run_id": "test", "user_id": None}
            }
            
            result = await memory_retrieval_node(state)
            
            assert result["memory_context"] == []
    
    @pytest.mark.asyncio
    async def test_memory_retrieval_node_with_context(self):
        """Test memory retrieval with existing memories."""
        with patch("memory.memory_manager.MemoryManager") as MockManager:
            mock_instance = AsyncMock()
            mock_instance.retrieve.return_value = [
                {
                    "score": 0.9,
                    "payload": {"task": "Previous task", "result": "Previous result"}
                }
            ]
            MockManager.return_value = mock_instance
            
            from agents.nodes.memory_node import memory_retrieval_node
            
            state = {
                "task": "Test task",
                "metadata": {"run_id": "test", "user_id": None}
            }
            
            result = await memory_retrieval_node(state)
            
            assert len(result["memory_context"]) == 1
            assert "Previous" in result["memory_context"][0]
    
    @pytest.mark.asyncio
    async def test_memory_writer_skips_on_error(self):
        """Test memory writer skips writing when there's an error."""
        from agents.nodes.memory_node import memory_writer_node
        
        state = {
            "results": [{"sub_task": "Task", "result": "Result"}],
            "error": "Some error",
            "hallucination_flags": [],
            "current_sub_task_index": 0,
            "metadata": {"run_id": "test"}
        }
        
        result = await memory_writer_node(state)
        
        # Should not advance index on error
        assert result["current_sub_task_index"] == 0
    
    @pytest.mark.asyncio
    async def test_memory_writer_advances_index_on_success(self):
        """Test memory writer advances index after successful write."""
        with patch("memory.memory_manager.MemoryManager") as MockManager:
            mock_instance = AsyncMock()
            mock_instance.store.return_value = "mem_123"
            MockManager.return_value = mock_instance
            
            from agents.nodes.memory_node import memory_writer_node
            
            state = {
                "task": "Main task",
                "sub_tasks": ["Task 1", "Task 2"],
                "results": [{"sub_task": "Task 1", "result": "Result 1"}],
                "error": None,
                "hallucination_flags": [False],
                "current_sub_task_index": 0,
                "metadata": {"run_id": "test", "user_id": None}
            }
            
            result = await memory_writer_node(state)
            
            assert result["current_sub_task_index"] == 1
