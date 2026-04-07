"""
Pytest configuration and fixtures for NeuralOps tests.
"""

import os
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

# Set test environment variables before imports
os.environ["REDIS_HOST"] = "localhost"
os.environ["REDIS_PORT"] = "6379"
os.environ["QDRANT_HOST"] = "localhost"
os.environ["QDRANT_PORT"] = "6333"
os.environ["ENVIRONMENT"] = "test"


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    return {
        "choices": [
            {
                "message": {
                    "content": '{"sub_tasks": ["Task 1", "Task 2"], "reasoning": "Test reasoning"}'
                }
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150
        }
    }


@pytest.fixture
def mock_anthropic_response():
    """Mock Anthropic API response."""
    return {
        "content": [
            {
                "text": '{"sub_tasks": ["Task 1", "Task 2"], "reasoning": "Test reasoning"}'
            }
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50
        }
    }


@pytest.fixture
def mock_httpx_client():
    """Mock httpx AsyncClient for API calls."""
    with patch("httpx.AsyncClient") as mock:
        client_instance = AsyncMock()
        mock.return_value.__aenter__.return_value = client_instance
        mock.return_value.__aexit__.return_value = None
        yield client_instance


@pytest.fixture
def mock_redis_client():
    """Mock Redis client."""
    mock = MagicMock()
    mock.ping.return_value = True
    mock.setex.return_value = True
    mock.get.return_value = None
    mock.keys.return_value = []
    mock.llen.return_value = 0
    return mock


@pytest.fixture
def mock_qdrant_client():
    """Mock Qdrant client."""
    mock = AsyncMock()
    mock.health_check.return_value = True
    mock.count.return_value = 100
    mock.search.return_value = []
    mock.upsert.return_value = True
    return mock


@pytest.fixture
def sample_agent_state():
    """Create a sample agent state for testing."""
    from agents.state import create_initial_state
    return create_initial_state(
        task="Test task",
        run_id="test_run_123",
        model_name="gpt-4o"
    )


@pytest.fixture
def sample_state_with_subtasks(sample_agent_state):
    """Agent state with sub-tasks populated."""
    return {
        **sample_agent_state,
        "sub_tasks": ["Research topic", "Summarize findings", "Generate report"],
        "current_sub_task_index": 0
    }


@pytest.fixture
def sample_state_with_results(sample_state_with_subtasks):
    """Agent state with results populated."""
    from agents.state import SubTaskResult
    return {
        **sample_state_with_subtasks,
        "results": [
            SubTaskResult(
                sub_task="Research topic",
                tool_used="web_search",
                result="Found relevant information about AI agents.",
                is_hallucination=False,
                confidence=0.95,
                validation_reason="Content verified",
                token_count=200,
                latency_ms=1500.0
            )
        ],
        "current_sub_task_index": 1
    }


# Test client fixture for FastAPI
@pytest.fixture
def test_client():
    """Create a test client for FastAPI app."""
    from fastapi.testclient import TestClient
    
    # Mock Redis before importing app
    with patch("queue.tasks.get_redis_client") as mock_redis:
        mock_redis.return_value = MagicMock(
            ping=MagicMock(return_value=True),
            get=MagicMock(return_value=None),
            setex=MagicMock(return_value=True),
            keys=MagicMock(return_value=[]),
            llen=MagicMock(return_value=0)
        )
        
        from api.main import app
        client = TestClient(app)
        yield client
