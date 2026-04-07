"""
LangGraph StateGraph definition for NeuralOps multi-agent system.

Design Decision: Using conditional edges with explicit routing functions rather than
LangChain's built-in routing. This gives us full control over retry logic and
allows for fine-grained observability at each decision point.

Graph Flow:
    START → memory_retrieval → planner → router → executor → validator
    → memory_writer → [conditional: retry/error/continue/end]
"""

import asyncio
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agents.state import AgentState
from agents.nodes.memory_node import memory_retrieval_node, memory_writer_node
from agents.nodes.planner import planner_node
from agents.nodes.router import router_node
from agents.nodes.executor import executor_node
from agents.nodes.validator import validator_node
from observability.metrics import (
    agent_runs_total,
    active_runs,
    run_duration_seconds
)

import structlog
import time

logger = structlog.get_logger(__name__)


# Type alias for routing decisions
RouteDecision = Literal["executor", "error_handler", "complete"]


def should_retry_or_continue(state: AgentState) -> RouteDecision:
    """
    Conditional edge logic after validation.
    
    Decision tree:
    1. If error or hallucination AND retry_count < 3 → retry (back to executor)
    2. If retry_count >= 3 → error_handler (graceful failure)
    3. If all sub-tasks complete → complete
    4. Otherwise → continue to next sub-task (executor)
    """
    current_idx = state.get("current_sub_task_index", 0)
    sub_tasks = state.get("sub_tasks", [])
    error = state.get("error")
    retry_count = state.get("retry_count", 0)
    hallucination_flags = state.get("hallucination_flags", [])
    
    # Check for recent hallucination
    has_recent_hallucination = (
        hallucination_flags and 
        hallucination_flags[-1] is True
    )
    
    # Retry logic
    if (error or has_recent_hallucination) and retry_count < 3:
        logger.warning(
            "triggering_retry",
            error=error,
            hallucination=has_recent_hallucination,
            retry_count=retry_count,
            run_id=state.get("metadata", {}).get("run_id")
        )
        return "executor"  # Will increment retry_count in executor
    
    # Max retries exceeded
    if retry_count >= 3:
        logger.error(
            "max_retries_exceeded",
            run_id=state.get("metadata", {}).get("run_id")
        )
        return "error_handler"
    
    # All sub-tasks complete
    if current_idx >= len(sub_tasks):
        return "complete"
    
    # More sub-tasks to process
    return "executor"


def should_continue_planning(state: AgentState) -> Literal["router", "complete"]:
    """Check if we have sub-tasks to process after planning."""
    sub_tasks = state.get("sub_tasks", [])
    if not sub_tasks:
        logger.warning(
            "no_subtasks_generated",
            run_id=state.get("metadata", {}).get("run_id")
        )
        return "complete"
    return "router"


async def error_handler_node(state: AgentState) -> dict:
    """
    Graceful failure node - aggregates errors and generates failure response.
    """
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    error = state.get("error", "Unknown error")
    retry_count = state.get("retry_count", 0)
    
    logger.error(
        "agent_run_failed",
        run_id=run_id,
        error=error,
        retry_count=retry_count,
        completed_results=len(state.get("results", []))
    )
    
    # Aggregate partial results if any
    partial_results = state.get("results", [])
    
    return {
        "final_output": f"Agent run failed after {retry_count} retries. "
                       f"Error: {error}. "
                       f"Partial results: {len(partial_results)} sub-tasks completed.",
        "error": error
    }


async def completion_node(state: AgentState) -> dict:
    """
    Final node - aggregates all results into final output.
    """
    from datetime import datetime
    
    results = state.get("results", [])
    task = state.get("task", "")
    metadata = state.get("metadata", {})
    
    # Aggregate results into coherent output
    aggregated = []
    for i, result in enumerate(results, 1):
        aggregated.append(
            f"## Sub-task {i}: {result.get('sub_task', 'N/A')}\n"
            f"**Tool used:** {result.get('tool_used', 'N/A')}\n"
            f"**Result:**\n{result.get('result', 'No result')}\n"
        )
    
    final_output = (
        f"# Task: {task}\n\n"
        f"{''.join(aggregated)}\n"
        f"---\n"
        f"*Completed {len(results)} sub-tasks*"
    )
    
    # Update metadata with completion time
    updated_metadata = {**metadata, "completed_at": datetime.utcnow().isoformat()}
    
    logger.info(
        "agent_run_completed",
        run_id=metadata.get("run_id"),
        sub_tasks_completed=len(results),
        total_tokens=metadata.get("total_tokens", 0)
    )
    
    return {
        "final_output": final_output,
        "metadata": updated_metadata,
        "error": None
    }


def build_graph() -> StateGraph:
    """
    Construct the NeuralOps agent graph.
    
    Returns:
        Uncompiled StateGraph (call .compile() to get runnable)
    """
    # Initialize graph with AgentState schema
    graph = StateGraph(AgentState)
    
    # Add all nodes
    graph.add_node("memory_retrieval", memory_retrieval_node)
    graph.add_node("planner", planner_node)
    graph.add_node("router", router_node)
    graph.add_node("executor", executor_node)
    graph.add_node("validator", validator_node)
    graph.add_node("memory_writer", memory_writer_node)
    graph.add_node("error_handler", error_handler_node)
    graph.add_node("completion", completion_node)
    
    # Define edges
    # START → memory_retrieval → planner
    graph.add_edge(START, "memory_retrieval")
    graph.add_edge("memory_retrieval", "planner")
    
    # planner → conditional (router or complete if no tasks)
    graph.add_conditional_edges(
        "planner",
        should_continue_planning,
        {
            "router": "router",
            "complete": "completion"
        }
    )
    
    # router → executor
    graph.add_edge("router", "executor")
    
    # executor → validator
    graph.add_edge("executor", "validator")
    
    # validator → memory_writer
    graph.add_edge("validator", "memory_writer")
    
    # memory_writer → conditional (retry, error, continue, or complete)
    graph.add_conditional_edges(
        "memory_writer",
        should_retry_or_continue,
        {
            "executor": "router",  # Go back through router for next tool selection
            "error_handler": "error_handler",
            "complete": "completion"
        }
    )
    
    # Terminal nodes
    graph.add_edge("error_handler", END)
    graph.add_edge("completion", END)
    
    return graph


def compile_graph(checkpointer: bool = True):
    """
    Build and compile the agent graph.
    
    Args:
        checkpointer: Whether to enable mid-run persistence with MemorySaver
        
    Returns:
        Compiled LangGraph ready for invocation
    """
    graph = build_graph()
    
    if checkpointer:
        memory = MemorySaver()
        compiled = graph.compile(checkpointer=memory)
    else:
        compiled = graph.compile()
    
    logger.info("graph_compiled", checkpointer_enabled=checkpointer)
    return compiled


async def run_agent(
    task: str,
    run_id: str,
    model_name: str = "gpt-4o",
    user_id: str | None = None,
    config: dict | None = None
) -> AgentState:
    """
    High-level function to run the full agent pipeline.
    
    Args:
        task: User's task/query
        run_id: Unique identifier for this run
        model_name: LLM model to use (gpt-4o or claude-3-5-sonnet)
        user_id: Optional user identifier
        config: Additional configuration options
        
    Returns:
        Final AgentState with results
    """
    from agents.state import create_initial_state
    
    start_time = time.time()
    active_runs.inc()
    
    try:
        # Create initial state
        initial_state = create_initial_state(
            task=task,
            run_id=run_id,
            model_name=model_name,
            user_id=user_id
        )
        
        # Compile graph
        compiled_graph = compile_graph(checkpointer=True)
        
        # Configure thread for checkpointing
        graph_config = {
            "configurable": {
                "thread_id": run_id
            }
        }
        
        # Run the graph
        final_state = await compiled_graph.ainvoke(initial_state, graph_config)
        
        # Track success
        agent_runs_total.labels(status="complete").inc()
        
        return final_state
        
    except Exception as e:
        logger.exception("agent_run_exception", run_id=run_id, error=str(e))
        agent_runs_total.labels(status="failed").inc()
        raise
        
    finally:
        active_runs.dec()
        duration = time.time() - start_time
        run_duration_seconds.observe(duration)
        logger.info("agent_run_finished", run_id=run_id, duration_seconds=duration)


# Export compiled graph for direct usage
def get_compiled_graph():
    """Get a pre-compiled graph instance."""
    return compile_graph(checkpointer=True)
