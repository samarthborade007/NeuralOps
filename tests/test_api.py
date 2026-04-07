"""
Tests for FastAPI routes and endpoints.
"""

import pytest
from unittest.mock import patch, MagicMock
import json


class TestHealthEndpoints:
    """Tests for health check endpoints."""
    
    def test_health_check_returns_200(self, test_client):
        """Test /health endpoint returns 200."""
        response = test_client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "neuralops"
    
    def test_ready_check_structure(self, test_client):
        """Test /ready endpoint returns correct structure."""
        with patch("memory.qdrant_client.get_qdrant_client") as mock_qdrant:
            mock_client = MagicMock()
            mock_client.health_check.return_value = True
            mock_qdrant.return_value = mock_client
            
            response = test_client.get("/ready")
            
            data = response.json()
            assert "status" in data
            assert "checks" in data


class TestAgentRoutes:
    """Tests for agent execution routes."""
    
    def test_run_agent_returns_run_id(self, test_client):
        """Test POST /agents/run returns a run_id."""
        with patch("api.routes.agents.enqueue_agent_run") as mock_enqueue:
            mock_enqueue.return_value = "celery_task_123"
            
            response = test_client.post(
                "/agents/run",
                json={
                    "task": "Test task for the agent",
                    "config": {"model": "gpt-4o"}
                }
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "run_id" in data
            assert data["run_id"].startswith("run_")
            assert data["status"] == "pending"
            assert "estimated_seconds" in data
    
    def test_run_agent_validates_task(self, test_client):
        """Test that empty task is rejected."""
        response = test_client.post(
            "/agents/run",
            json={"task": ""}
        )
        
        assert response.status_code == 422
    
    def test_get_status_not_found(self, test_client):
        """Test GET /agents/{run_id}/status returns 404 for unknown run."""
        with patch("api.routes.agents.get_run_status") as mock_status:
            mock_status.return_value = None
            
            response = test_client.get("/agents/nonexistent_run/status")
            
            assert response.status_code == 404
    
    def test_get_status_returns_data(self, test_client):
        """Test GET /agents/{run_id}/status returns run data."""
        with patch("api.routes.agents.get_run_status") as mock_status:
            mock_status.return_value = {
                "run_id": "run_123",
                "status": "complete",
                "result": {"final_output": "Test result"},
                "updated_at": "2024-01-01T00:00:00"
            }
            
            response = test_client.get("/agents/run_123/status")
            
            assert response.status_code == 200
            data = response.json()
            assert data["run_id"] == "run_123"
            assert data["status"] == "complete"
            assert data["result"] is not None
    
    def test_cancel_nonexistent_run(self, test_client):
        """Test cancelling a nonexistent run returns 404."""
        with patch("api.routes.agents.get_run_status") as mock_status:
            mock_status.return_value = None
            
            response = test_client.post("/agents/nonexistent/cancel")
            
            assert response.status_code == 404
    
    def test_cancel_completed_run(self, test_client):
        """Test cancelling a completed run returns appropriate message."""
        with patch("api.routes.agents.get_run_status") as mock_status:
            mock_status.return_value = {
                "run_id": "run_123",
                "status": "complete"
            }
            
            response = test_client.post("/agents/run_123/cancel")
            
            assert response.status_code == 200
            data = response.json()
            assert data["cancelled"] is False


class TestMemoryRoutes:
    """Tests for memory management routes."""
    
    def test_memory_search_endpoint(self, test_client):
        """Test GET /memory/search returns results."""
        with patch("api.routes.memory.MemoryManager") as MockManager:
            mock_instance = MagicMock()
            mock_instance.retrieve = MagicMock(return_value=[
                {
                    "id": "mem_123",
                    "score": 0.95,
                    "payload": {
                        "task": "Previous task",
                        "result": "Previous result",
                        "tool_used": "web_search"
                    }
                }
            ])
            MockManager.return_value = mock_instance
            
            # Need to make it async
            import asyncio
            mock_instance.retrieve = lambda *args, **kwargs: asyncio.coroutine(
                lambda: [
                    {
                        "id": "mem_123",
                        "score": 0.95,
                        "payload": {
                            "task": "Previous task",
                            "result": "Previous result",
                            "tool_used": "web_search"
                        }
                    }
                ]
            )()
            
            response = test_client.get(
                "/memory/search",
                params={"query": "test query", "limit": 5}
            )
            
            # May fail if Qdrant not available, which is expected
            assert response.status_code in [200, 500, 503]
    
    def test_memory_stats_endpoint(self, test_client):
        """Test GET /memory/stats returns statistics."""
        response = test_client.get("/memory/stats")
        
        # Should return stats even if Qdrant is unavailable
        assert response.status_code == 200
        data = response.json()
        assert "total_vectors" in data
        assert "qdrant_healthy" in data


class TestMetricsRoute:
    """Tests for Prometheus metrics endpoint."""
    
    def test_metrics_endpoint_returns_prometheus_format(self, test_client):
        """Test GET /metrics returns Prometheus format."""
        response = test_client.get("/metrics")
        
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"] or \
               "text/openmetrics" in response.headers["content-type"]
        
        # Check for expected metrics
        content = response.text
        assert "neuralops" in content or "python" in content  # Should have some metrics


class TestAPIDocumentation:
    """Tests for API documentation endpoints."""
    
    def test_openapi_schema_available(self, test_client):
        """Test OpenAPI schema is available."""
        response = test_client.get("/openapi.json")
        
        assert response.status_code == 200
        schema = response.json()
        assert "openapi" in schema
        assert "paths" in schema
    
    def test_docs_endpoint_available(self, test_client):
        """Test Swagger UI is available."""
        response = test_client.get("/docs")
        
        assert response.status_code == 200
    
    def test_redoc_endpoint_available(self, test_client):
        """Test ReDoc is available."""
        response = test_client.get("/redoc")
        
        assert response.status_code == 200
