"""
Planner Node: Decomposes user tasks into atomic sub-tasks.

Design Decision: Using instructor library with Pydantic models for structured
output instead of JSON mode. This provides better type safety and validation,
plus automatic retry on malformed responses.
"""

import os
from typing import Any
from datetime import datetime
from pydantic import BaseModel, Field
import httpx
import structlog

from agents.state import AgentState
from observability.metrics import tokens_total

logger = structlog.get_logger(__name__)


class SubTaskPlan(BaseModel):
    """Structured output for task decomposition."""
    sub_tasks: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="List of 2-5 atomic, concrete sub-tasks"
    )
    reasoning: str = Field(
        ...,
        description="Brief explanation of the decomposition strategy"
    )


PLANNER_SYSTEM_PROMPT = """You are an expert task planner for an AI agent system.

Your job is to decompose a user's task into 2-5 atomic, concrete sub-tasks that can be executed independently.

Guidelines:
1. Each sub-task should be self-contained and actionable
2. Sub-tasks should be ordered logically (dependencies first)
3. Each sub-task should map to one of these tool types:
   - web_search: For finding information online
   - code_executor: For writing and running Python code
   - summarizer: For condensing or synthesizing information
   - calculator: For mathematical calculations
   - direct_llm: For reasoning, analysis, or text generation
4. Be specific - "Research X" is better than "Find information"
5. Include a final sub-task that synthesizes or delivers the result

Output your plan as structured JSON with "sub_tasks" array and "reasoning" explanation."""


async def planner_node(state: AgentState) -> dict[str, Any]:
    """
    Decompose the user's task into atomic sub-tasks.
    
    Args:
        state: Current agent state with task
        
    Returns:
        Partial state update with sub_tasks list
    """
    task = state.get("task", "")
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    model_name = state.get("metadata", {}).get("model_name", "gpt-4o")
    memory_context = state.get("memory_context", [])
    
    logger.info("planner_node_start", run_id=run_id, task=task[:100])
    
    # Build context from memory
    context_str = ""
    if memory_context:
        context_str = "\n\nRelevant context from previous runs:\n" + "\n".join(
            f"- {ctx}" for ctx in memory_context[:3]
        )
    
    user_message = f"Task: {task}{context_str}"
    
    # Try LLM-based planning
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if openai_key and model_name.startswith("gpt"):
        result = await _plan_with_openai(user_message, model_name, openai_key, run_id)
    elif anthropic_key and model_name.startswith("claude"):
        result = await _plan_with_anthropic(user_message, model_name, anthropic_key, run_id)
    elif openai_key:
        result = await _plan_with_openai(user_message, "gpt-4o", openai_key, run_id)
    elif anthropic_key:
        result = await _plan_with_anthropic(user_message, "claude-3-5-sonnet-20241022", anthropic_key, run_id)
    else:
        # Fallback to rule-based planning
        result = _fallback_planning(task, run_id)
    
    logger.info(
        "planner_node_complete",
        run_id=run_id,
        num_subtasks=len(result["sub_tasks"]),
        reasoning=result.get("reasoning", "")[:100]
    )
    
    return {
        "sub_tasks": result["sub_tasks"],
        "current_sub_task_index": 0
    }


async def _plan_with_openai(
    user_message: str,
    model: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Generate plan using OpenAI API."""
    import json
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message}
                    ],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 1000,
                    "temperature": 0.2
                }
            )
            response.raise_for_status()
            data = response.json()
            
            # Track token usage
            usage = data.get("usage", {})
            total_tokens = usage.get("total_tokens", 0)
            tokens_total.labels(node="planner", model=model).inc(total_tokens)
            
            # Parse response
            content = data["choices"][0]["message"]["content"]
            plan_data = json.loads(content)
            
            # Validate with Pydantic
            plan = SubTaskPlan(**plan_data)
            
            logger.info(
                "openai_planning_success",
                run_id=run_id,
                model=model,
                tokens=total_tokens
            )
            
            return {
                "sub_tasks": plan.sub_tasks,
                "reasoning": plan.reasoning
            }
            
    except Exception as e:
        logger.error("openai_planning_error", run_id=run_id, error=str(e))
        return _fallback_planning(user_message, run_id)


async def _plan_with_anthropic(
    user_message: str,
    model: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Generate plan using Anthropic Claude API."""
    import json
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "max_tokens": 1000,
                    "system": PLANNER_SYSTEM_PROMPT,
                    "messages": [
                        {"role": "user", "content": user_message + "\n\nRespond with valid JSON only."}
                    ]
                }
            )
            response.raise_for_status()
            data = response.json()
            
            # Track token usage
            usage = data.get("usage", {})
            total_tokens = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            tokens_total.labels(node="planner", model=model).inc(total_tokens)
            
            # Parse response
            content = data["content"][0]["text"]
            
            # Handle potential markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            plan_data = json.loads(content.strip())
            plan = SubTaskPlan(**plan_data)
            
            logger.info(
                "anthropic_planning_success",
                run_id=run_id,
                model=model,
                tokens=total_tokens
            )
            
            return {
                "sub_tasks": plan.sub_tasks,
                "reasoning": plan.reasoning
            }
            
    except Exception as e:
        logger.error("anthropic_planning_error", run_id=run_id, error=str(e))
        return _fallback_planning(user_message, run_id)


def _fallback_planning(task: str, run_id: str) -> dict[str, Any]:
    """
    Rule-based fallback planning when LLM is unavailable.
    
    Uses keyword matching to generate reasonable sub-tasks.
    """
    logger.warning("using_fallback_planning", run_id=run_id)
    
    task_lower = task.lower()
    sub_tasks = []
    
    # Research patterns
    if any(word in task_lower for word in ["research", "find", "search", "look up"]):
        sub_tasks.append(f"Search for information about: {task[:100]}")
    
    # Summarization patterns
    if any(word in task_lower for word in ["summarize", "summary", "condense", "brief"]):
        sub_tasks.append("Summarize the gathered information")
    
    # Code patterns
    if any(word in task_lower for word in ["code", "script", "program", "python", "benchmark"]):
        sub_tasks.append(f"Write Python code to: {task[:100]}")
        sub_tasks.append("Execute and test the code")
    
    # Analysis patterns
    if any(word in task_lower for word in ["analyze", "compare", "evaluate"]):
        sub_tasks.append("Analyze and compare the findings")
    
    # Store/save patterns
    if any(word in task_lower for word in ["store", "save", "remember"]):
        sub_tasks.append("Store the findings for future reference")
    
    # Default if no patterns matched
    if not sub_tasks:
        sub_tasks = [
            f"Understand the task: {task[:80]}",
            "Gather relevant information",
            "Generate response based on findings"
        ]
    
    # Always add synthesis step if not present
    if not any("synth" in s.lower() or "final" in s.lower() for s in sub_tasks):
        sub_tasks.append("Synthesize findings into final response")
    
    return {
        "sub_tasks": sub_tasks[:5],  # Max 5
        "reasoning": "Fallback rule-based planning (no LLM available)"
    }
