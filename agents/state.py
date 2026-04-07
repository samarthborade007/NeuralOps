"""
AgentState: Core state definition for the NeuralOps multi-agent system.

Design Decision: Using TypedDict over dataclass/Pydantic for LangGraph compatibility.
LangGraph's StateGraph requires TypedDict for proper state merging and type inference.
We use Annotated with operator.add for fields that accumulate across node executions.
"""

from typing import TypedDict, Annotated, Any
from operator import add
from datetime import datetime


class ToolCall(TypedDict):
    """Record of a single tool invocation."""
    tool_name: str
    input: str
    output: str | None
    error: str | None
    latency_ms: float
    timestamp: str


class SubTaskResult(TypedDict):
    """Result from executing a single sub-task."""
    sub_task: str
    tool_used: str
    result: str
    is_hallucination: bool
    confidence: float
    validation_reason: str
    token_count: int
    latency_ms: float


class AgentMetadata(TypedDict):
    """Metadata tracking for the agent run."""
    run_id: str
    started_at: str
    completed_at: str | None
    total_tokens: int
    model_name: str
    user_id: str | None


class AgentState(TypedDict, total=False):
    """
    Complete state for a NeuralOps agent run.
    
    Fields with Annotated[..., add] accumulate values across node executions.
    LangGraph merges these using the add operator (list concatenation).
    
    Fields:
        task: Original user task/query
        sub_tasks: Planner output - list of atomic sub-tasks
        results: Executor results per sub-task (accumulates)
        memory_context: Retrieved context from Qdrant vector store
        current_tool: Currently active tool for routing
        current_sub_task_index: Index of sub-task being processed
        tool_calls: Full history of tool invocations (accumulates)
        hallucination_flags: Validator output per result (accumulates)
        error: Error message triggering rollback/retry
        retry_count: Current retry attempt (max 3)
        metadata: Run tracking information
        final_output: Aggregated final response to user
    """
    # Input
    task: str
    
    # Planner output
    sub_tasks: list[str]
    
    # Executor state
    current_sub_task_index: int
    current_tool: str
    
    # Results (accumulate across nodes)
    results: Annotated[list[SubTaskResult], add]
    tool_calls: Annotated[list[ToolCall], add]
    hallucination_flags: Annotated[list[bool], add]
    
    # Memory
    memory_context: list[str]
    
    # Error handling
    error: str | None
    retry_count: int
    
    # Metadata
    metadata: AgentMetadata
    
    # Output
    final_output: str | None


def create_initial_state(
    task: str,
    run_id: str,
    model_name: str = "gpt-4o",
    user_id: str | None = None
) -> AgentState:
    """
    Factory function to create a properly initialized AgentState.
    
    Args:
        task: The user's task/query
        run_id: Unique identifier for this run
        model_name: LLM model to use
        user_id: Optional user identifier
        
    Returns:
        Fully initialized AgentState ready for graph execution
    """
    return AgentState(
        task=task,
        sub_tasks=[],
        current_sub_task_index=0,
        current_tool="",
        results=[],
        tool_calls=[],
        hallucination_flags=[],
        memory_context=[],
        error=None,
        retry_count=0,
        metadata=AgentMetadata(
            run_id=run_id,
            started_at=datetime.utcnow().isoformat(),
            completed_at=None,
            total_tokens=0,
            model_name=model_name,
            user_id=user_id
        ),
        final_output=None
    )
