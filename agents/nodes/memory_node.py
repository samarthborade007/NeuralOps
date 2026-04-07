"""
Memory Nodes: Read and write to Qdrant vector store for persistent memory.

Design Decision: Separating memory retrieval and writing into distinct nodes
allows for cleaner graph flow and independent optimization. Memory retrieval
happens at the start (context injection), writing at the end of each sub-task.
"""

import os
from typing import Any
from datetime import datetime
import structlog

from agents.state import AgentState

logger = structlog.get_logger(__name__)


async def memory_retrieval_node(state: AgentState) -> dict[str, Any]:
    """
    Retrieve relevant context from Qdrant vector store.
    
    Searches for past results similar to the current task to provide
    context for planning and execution.
    
    Args:
        state: Current agent state with task
        
    Returns:
        Partial state update with memory_context
    """
    task = state.get("task", "")
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    user_id = state.get("metadata", {}).get("user_id")
    
    logger.info("memory_retrieval_start", run_id=run_id, task=task[:100])
    
    try:
        # Import here to avoid circular imports and allow graceful failure
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        
        # Search for relevant context
        memories = await manager.retrieve(
            query=task,
            user_id=user_id,
            limit=5
        )
        
        # Extract context strings from search results
        context = []
        for mem in memories:
            payload = mem.get("payload", {})
            score = mem.get("score", 0)
            
            if score > 0.7:  # Only use high-relevance memories
                context.append(
                    f"[Previous task: {payload.get('task', 'N/A')[:50]}] "
                    f"{payload.get('result', '')[:200]}"
                )
        
        logger.info(
            "memory_retrieval_complete",
            run_id=run_id,
            memories_found=len(memories),
            context_used=len(context)
        )
        
        return {"memory_context": context}
        
    except ImportError:
        logger.warning("memory_manager_not_available", run_id=run_id)
        return {"memory_context": []}
    except Exception as e:
        logger.error("memory_retrieval_error", run_id=run_id, error=str(e))
        return {"memory_context": []}


async def memory_writer_node(state: AgentState) -> dict[str, Any]:
    """
    Store the current result in Qdrant vector store.
    
    Embeds and stores the most recent execution result for future retrieval.
    Only stores successful results (no hallucinations, no errors).
    
    Args:
        state: Current agent state with results
        
    Returns:
        Partial state update (advances current_sub_task_index)
    """
    results = state.get("results", [])
    sub_tasks = state.get("sub_tasks", [])
    current_idx = state.get("current_sub_task_index", 0)
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    user_id = state.get("metadata", {}).get("user_id")
    task = state.get("task", "")
    hallucination_flags = state.get("hallucination_flags", [])
    error = state.get("error")
    
    # Don't store if there was an error or hallucination
    if error:
        logger.info("memory_writer_skipped_error", run_id=run_id, error=error)
        return {"current_sub_task_index": current_idx}  # Don't advance index on error
    
    if hallucination_flags and hallucination_flags[-1]:
        logger.info("memory_writer_skipped_hallucination", run_id=run_id)
        return {"current_sub_task_index": current_idx}
    
    if not results:
        logger.warning("memory_writer_no_results", run_id=run_id)
        return {"current_sub_task_index": current_idx + 1}
    
    latest_result = results[-1]
    
    logger.info(
        "memory_writer_start",
        run_id=run_id,
        sub_task=latest_result.get("sub_task", "")[:50]
    )
    
    try:
        from memory.memory_manager import MemoryManager
        
        manager = MemoryManager()
        
        # Build memory payload
        memory_data = {
            "task": task,
            "sub_task": latest_result.get("sub_task", ""),
            "result": latest_result.get("result", "")[:2000],  # Truncate long results
            "tool_used": latest_result.get("tool_used", ""),
            "run_id": run_id,
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        # Combine sub-task and result for embedding
        text_to_embed = f"{memory_data['sub_task']}\n\n{memory_data['result']}"
        
        await manager.store(
            text=text_to_embed,
            payload=memory_data,
            run_id=run_id
        )
        
        logger.info("memory_writer_complete", run_id=run_id)
        
    except ImportError:
        logger.warning("memory_manager_not_available", run_id=run_id)
    except Exception as e:
        # Memory write failures are non-fatal
        logger.error("memory_writer_error", run_id=run_id, error=str(e))
    
    # Advance to next sub-task
    return {"current_sub_task_index": current_idx + 1}
