"""
Executor Node: Runs the selected tool with the current sub-task.

Design Decision: Using a tool registry pattern with unified async interface.
All tools return a dict with standardized fields (result, error, tool).
Execution is wrapped with timing and error handling for observability.
"""

import os
import time
from typing import Any
from datetime import datetime
import httpx
import structlog

from agents.state import AgentState, ToolCall, SubTaskResult
from agents.tools import TOOL_REGISTRY
from observability.metrics import tool_latency_seconds, tool_calls_total, tokens_total

logger = structlog.get_logger(__name__)


async def executor_node(state: AgentState) -> dict[str, Any]:
    """
    Execute the selected tool for the current sub-task.
    
    Args:
        state: Current agent state with current_tool and sub_tasks
        
    Returns:
        Partial state update with results and tool_calls
    """
    sub_tasks = state.get("sub_tasks", [])
    current_idx = state.get("current_sub_task_index", 0)
    current_tool = state.get("current_tool", "direct_llm")
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    error = state.get("error")
    retry_count = state.get("retry_count", 0)
    
    # Handle retry - increment counter and clear error
    if error:
        retry_count += 1
        logger.info(
            "executor_retry",
            run_id=run_id,
            retry_count=retry_count,
            previous_error=error
        )
    
    if current_idx >= len(sub_tasks):
        logger.warning("executor_no_more_subtasks", run_id=run_id)
        return {
            "error": "No more sub-tasks to execute",
            "retry_count": retry_count
        }
    
    current_subtask = sub_tasks[current_idx]
    
    logger.info(
        "executor_node_start",
        run_id=run_id,
        subtask_index=current_idx,
        tool=current_tool,
        subtask=current_subtask[:100]
    )
    
    start_time = time.time()
    timestamp = datetime.utcnow().isoformat()
    
    try:
        # Execute the appropriate tool
        if current_tool == "direct_llm":
            result = await _execute_direct_llm(current_subtask, state)
        elif current_tool in TOOL_REGISTRY:
            tool_func = TOOL_REGISTRY[current_tool]
            result = await tool_func(current_subtask)
        else:
            logger.error("unknown_tool", tool=current_tool, run_id=run_id)
            result = {"result": None, "error": f"Unknown tool: {current_tool}", "tool": current_tool}
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Track metrics
        tool_latency_seconds.labels(tool_name=current_tool).observe(latency_ms / 1000)
        tool_calls_total.labels(tool_name=current_tool).inc()
        
        # Build tool call record
        tool_call = ToolCall(
            tool_name=current_tool,
            input=current_subtask,
            output=str(result.get("result") or result.get("stdout") or result.get("summary") or "")[:1000],
            error=result.get("error"),
            latency_ms=latency_ms,
            timestamp=timestamp
        )
        
        # Build result record (validation will be done by validator node)
        sub_task_result = SubTaskResult(
            sub_task=current_subtask,
            tool_used=current_tool,
            result=_format_tool_result(result),
            is_hallucination=False,  # Will be set by validator
            confidence=1.0,  # Will be set by validator
            validation_reason="",  # Will be set by validator
            token_count=result.get("token_usage", {}).get("total_tokens", 0),
            latency_ms=latency_ms
        )
        
        logger.info(
            "executor_node_complete",
            run_id=run_id,
            tool=current_tool,
            latency_ms=latency_ms,
            has_error=bool(result.get("error"))
        )
        
        # If tool execution had an error, set it
        if result.get("error"):
            return {
                "results": [sub_task_result],
                "tool_calls": [tool_call],
                "error": result["error"],
                "retry_count": retry_count
            }
        
        return {
            "results": [sub_task_result],
            "tool_calls": [tool_call],
            "error": None,
            "retry_count": retry_count
        }
        
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        
        logger.exception(
            "executor_node_exception",
            run_id=run_id,
            tool=current_tool,
            error=str(e)
        )
        
        tool_call = ToolCall(
            tool_name=current_tool,
            input=current_subtask,
            output=None,
            error=str(e),
            latency_ms=latency_ms,
            timestamp=timestamp
        )
        
        return {
            "tool_calls": [tool_call],
            "error": str(e),
            "retry_count": retry_count
        }


async def _execute_direct_llm(subtask: str, state: AgentState) -> dict[str, Any]:
    """
    Execute sub-task using direct LLM call.
    
    This is used when no specific tool is appropriate - the LLM handles
    the task through reasoning and text generation.
    """
    model_name = state.get("metadata", {}).get("model_name", "gpt-4o")
    memory_context = state.get("memory_context", [])
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    
    # Build context
    context_parts = []
    if memory_context:
        context_parts.append("Relevant context from memory:")
        context_parts.extend(f"- {ctx}" for ctx in memory_context[:3])
    
    # Get previous results for context
    previous_results = state.get("results", [])
    if previous_results:
        context_parts.append("\nPrevious sub-task results:")
        for r in previous_results[-3:]:
            context_parts.append(f"- {r.get('sub_task', 'N/A')}: {r.get('result', 'N/A')[:200]}")
    
    context_str = "\n".join(context_parts) if context_parts else ""
    
    system_prompt = """You are an expert AI assistant completing a sub-task as part of a larger workflow.

Provide a thorough, accurate response to the sub-task. Be specific and actionable.
If the sub-task requires analysis or reasoning, show your thought process."""

    user_prompt = f"{subtask}\n\n{context_str}" if context_str else subtask
    
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if openai_key and model_name.startswith("gpt"):
        return await _call_openai(system_prompt, user_prompt, model_name, openai_key, run_id)
    elif anthropic_key and model_name.startswith("claude"):
        return await _call_anthropic(system_prompt, user_prompt, model_name, anthropic_key, run_id)
    elif openai_key:
        return await _call_openai(system_prompt, user_prompt, "gpt-4o", openai_key, run_id)
    elif anthropic_key:
        return await _call_anthropic(system_prompt, user_prompt, "claude-3-5-sonnet-20241022", anthropic_key, run_id)
    else:
        return {
            "result": f"[No LLM available] Sub-task: {subtask}",
            "error": "No LLM API keys configured",
            "tool": "direct_llm"
        }


async def _call_openai(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Make OpenAI API call."""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "max_tokens": 2000,
                    "temperature": 0.7
                }
            )
            response.raise_for_status()
            data = response.json()
            
            usage = data.get("usage", {})
            tokens_total.labels(node="executor", model=model).inc(
                usage.get("total_tokens", 0)
            )
            
            return {
                "result": data["choices"][0]["message"]["content"],
                "token_usage": usage,
                "error": None,
                "tool": "direct_llm"
            }
            
    except Exception as e:
        logger.error("openai_executor_error", run_id=run_id, error=str(e))
        return {
            "result": None,
            "error": str(e),
            "tool": "direct_llm"
        }


async def _call_anthropic(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Make Anthropic API call."""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "max_tokens": 2000,
                    "system": system_prompt,
                    "messages": [
                        {"role": "user", "content": user_prompt}
                    ]
                }
            )
            response.raise_for_status()
            data = response.json()
            
            usage = data.get("usage", {})
            total = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            tokens_total.labels(node="executor", model=model).inc(total)
            
            return {
                "result": data["content"][0]["text"],
                "token_usage": {"total_tokens": total, **usage},
                "error": None,
                "tool": "direct_llm"
            }
            
    except Exception as e:
        logger.error("anthropic_executor_error", run_id=run_id, error=str(e))
        return {
            "result": None,
            "error": str(e),
            "tool": "direct_llm"
        }


def _format_tool_result(result: dict[str, Any]) -> str:
    """Format tool result into a readable string."""
    # Handle different tool output formats
    if "summary" in result:
        return result["summary"]
    elif "stdout" in result:
        output = result["stdout"]
        if result.get("stderr"):
            output += f"\n\nStderr:\n{result['stderr']}"
        return output
    elif "answer" in result and result["answer"]:
        # Web search with answer
        answer = result["answer"]
        if result.get("results"):
            sources = "\n".join(
                f"- [{r['title']}]({r['url']})" 
                for r in result["results"][:3]
            )
            answer += f"\n\nSources:\n{sources}"
        return answer
    elif "results" in result and result["results"]:
        # Web search without answer
        return "\n\n".join(
            f"**{r['title']}**\n{r['content']}\n[{r['url']}]"
            for r in result["results"][:5]
        )
    elif "result" in result:
        return str(result["result"])
    else:
        return str(result)
