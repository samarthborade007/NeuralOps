"""
Tests for LangGraph agent graph compilation and execution.
"""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock


class TestGraphCompilation:
    """Tests for graph building and compilation."""
    
    def test_build_graph_creates_state_graph(self):
        """Test that build_graph returns a StateGraph."""
        from agents.graph import build_graph
        
        graph = build_graph()
        
        assert graph is not None
        assert hasattr(graph, "add_node")
        assert hasattr(graph, "add_edge")
    
    def test_compile_graph_without_checkpointer(self):
        """Test graph compilation without checkpointer."""
        from agents.graph import compile_graph
        
        compiled = compile_graph(checkpointer=False)
        
        assert compiled is not None
        assert hasattr(compiled, "invoke")
        assert hasattr(compiled, "ainvoke")
    
    def test_compile_graph_with_checkpointer(self):
        """Test graph compilation with memory checkpointer."""
        from agents.graph import compile_graph
        
        compiled = compile_graph(checkpointer=True)
        
        assert compiled is not None
    
    def test_graph_has_all_required_nodes(self):
        """Test that the graph contains all required nodes."""
        from agents.graph import build_graph
        
        graph = build_graph()
        
        # Check that all expected nodes are added
        # The nodes dict is accessible through the builder
        expected_nodes = [
            "memory_retrieval",
            "planner", 
            "router",
            "executor",
            "validator",
            "memory_writer",
            "error_handler",
            "completion"
        ]
        
        for node_name in expected_nodes:
            assert node_name in graph.nodes, f"Missing node: {node_name}"


class TestRoutingDecisions:
    """Tests for conditional edge routing logic."""
    
    def test_should_retry_on_error(self):
        """Test that errors trigger retry when under limit."""
        from agents.graph import should_retry_or_continue
        
        state = {
            "sub_tasks": ["task1", "task2"],
            "current_sub_task_index": 0,
            "error": "Some error",
            "retry_count": 1,
            "hallucination_flags": [],
            "metadata": {"run_id": "test"}
        }
        
        result = should_retry_or_continue(state)
        
        assert result == "executor"
    
    def test_should_error_when_max_retries_exceeded(self):
        """Test that max retries triggers error handler."""
        from agents.graph import should_retry_or_continue
        
        state = {
            "sub_tasks": ["task1"],
            "current_sub_task_index": 0,
            "error": None,
            "retry_count": 3,
            "hallucination_flags": [],
            "metadata": {"run_id": "test"}
        }
        
        result = should_retry_or_continue(state)
        
        assert result == "error_handler"
    
    def test_should_complete_when_all_tasks_done(self):
        """Test completion when all sub-tasks are processed."""
        from agents.graph import should_retry_or_continue
        
        state = {
            "sub_tasks": ["task1", "task2"],
            "current_sub_task_index": 2,  # Past the end
            "error": None,
            "retry_count": 0,
            "hallucination_flags": [],
            "metadata": {"run_id": "test"}
        }
        
        result = should_retry_or_continue(state)
        
        assert result == "complete"
    
    def test_should_retry_on_hallucination(self):
        """Test that hallucination flags trigger retry."""
        from agents.graph import should_retry_or_continue
        
        state = {
            "sub_tasks": ["task1"],
            "current_sub_task_index": 0,
            "error": None,
            "retry_count": 0,
            "hallucination_flags": [True],
            "metadata": {"run_id": "test"}
        }
        
        result = should_retry_or_continue(state)
        
        assert result == "executor"


class TestAgentState:
    """Tests for agent state management."""
    
    def test_create_initial_state(self):
        """Test creating initial agent state."""
        from agents.state import create_initial_state
        
        state = create_initial_state(
            task="Test task",
            run_id="run_123",
            model_name="gpt-4o",
            user_id="user_456"
        )
        
        assert state["task"] == "Test task"
        assert state["sub_tasks"] == []
        assert state["retry_count"] == 0
        assert state["metadata"]["run_id"] == "run_123"
        assert state["metadata"]["model_name"] == "gpt-4o"
        assert state["metadata"]["user_id"] == "user_456"
    
    def test_state_defaults(self):
        """Test that state has correct default values."""
        from agents.state import create_initial_state
        
        state = create_initial_state(
            task="Test",
            run_id="123"
        )
        
        assert state["error"] is None
        assert state["final_output"] is None
        assert state["memory_context"] == []
        assert state["results"] == []
        assert state["tool_calls"] == []
        assert state["hallucination_flags"] == []


class TestErrorHandling:
    """Tests for error handling in the graph."""
    
    @pytest.mark.asyncio
    async def test_error_handler_node(self):
        """Test error handler node generates failure message."""
        from agents.graph import error_handler_node
        
        state = {
            "error": "Test error",
            "retry_count": 3,
            "results": [{"sub_task": "Task 1", "result": "Partial result"}],
            "metadata": {"run_id": "test_123"}
        }
        
        result = await error_handler_node(state)
        
        assert "failed" in result["final_output"].lower()
        assert "3 retries" in result["final_output"]
        assert result["error"] == "Test error"
    
    @pytest.mark.asyncio
    async def test_completion_node(self):
        """Test completion node aggregates results."""
        from agents.graph import completion_node
        
        state = {
            "task": "Test task",
            "results": [
                {"sub_task": "Task 1", "tool_used": "web_search", "result": "Result 1"},
                {"sub_task": "Task 2", "tool_used": "summarizer", "result": "Result 2"}
            ],
            "metadata": {"run_id": "test_123", "total_tokens": 500}
        }
        
        result = await completion_node(state)
        
        assert "Task: Test task" in result["final_output"]
        assert "Task 1" in result["final_output"]
        assert "Task 2" in result["final_output"]
        assert result["error"] is None
        assert result["metadata"]["completed_at"] is not None
