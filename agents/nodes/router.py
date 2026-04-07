"""
Router Node: Dynamic tool selection for each sub-task.

Design Decision: Using a lightweight LLM call with few-shot examples for
classification rather than a complex classifier. This keeps the routing
fast and interpretable, with confidence scores for fallback logic.
"""

import os
from typing import Any, Literal
from pydantic import BaseModel, Field
import httpx
import structlog

from agents.state import AgentState
from observability.metrics import tokens_total

logger = structlog.get_logger(__name__)

# Available tools
ToolType = Literal["web_search", "code_executor", "summarizer", "calculator", "direct_llm"]

AVAILABLE_TOOLS = {
    "web_search": "Search the web for current information, news, documentation",
    "code_executor": "Write and execute Python code for computations, data processing, benchmarks",
    "summarizer": "Condense, summarize, or synthesize text content",
    "calculator": "Perform mathematical calculations and computations",
    "direct_llm": "General reasoning, analysis, text generation, question answering"
}


class ToolSelection(BaseModel):
    """Structured output for tool selection."""
    tool: ToolType = Field(..., description="Selected tool name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in selection (0-1)")
    reasoning: str = Field(..., description="Brief explanation for the selection")


ROUTER_SYSTEM_PROMPT = """You are a tool routing expert for an AI agent system.

Given a sub-task, select the most appropriate tool from the available options.

Available tools:
- web_search: Search the web for current information, news, documentation, external data
- code_executor: Write and execute Python code for computations, data processing, benchmarks, scripts
- summarizer: Condense, summarize, or synthesize text content
- calculator: Perform mathematical calculations (arithmetic, algebra, formulas)
- direct_llm: General reasoning, analysis, creative writing, question answering

Few-shot examples:

Sub-task: "Find the latest papers on transformer architectures"
Tool: web_search
Confidence: 0.95
Reasoning: This requires searching for current external information.

Sub-task: "Calculate the compound interest on $1000 at 5% for 10 years"
Tool: calculator
Confidence: 0.92
Reasoning: This is a mathematical calculation.

Sub-task: "Write a script to benchmark sorting algorithms"
Tool: code_executor
Confidence: 0.98
Reasoning: This requires writing and executing Python code.

Sub-task: "Summarize the key findings from the research"
Tool: summarizer
Confidence: 0.90
Reasoning: This requires condensing information.

Sub-task: "Explain the implications of quantum computing"
Tool: direct_llm
Confidence: 0.85
Reasoning: This requires reasoning and explanation, not external data or code.

Output your selection as JSON with "tool", "confidence", and "reasoning" fields."""


async def router_node(state: AgentState) -> dict[str, Any]:
    """
    Select the best tool for the current sub-task.
    
    Args:
        state: Current agent state
        
    Returns:
        Partial state update with current_tool
    """
    sub_tasks = state.get("sub_tasks", [])
    current_idx = state.get("current_sub_task_index", 0)
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    
    if current_idx >= len(sub_tasks):
        logger.warning("router_no_more_subtasks", run_id=run_id, current_idx=current_idx)
        return {"current_tool": "direct_llm"}
    
    current_subtask = sub_tasks[current_idx]
    
    logger.info(
        "router_node_start",
        run_id=run_id,
        subtask_index=current_idx,
        subtask=current_subtask[:100]
    )
    
    # Try LLM-based routing
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if openai_key:
        # Use GPT-4o-mini for fast, cheap routing
        result = await _route_with_openai(current_subtask, openai_key, run_id)
    elif anthropic_key:
        # Use Claude Haiku for fast routing
        result = await _route_with_anthropic(current_subtask, anthropic_key, run_id)
    else:
        # Fallback to rule-based routing
        result = _fallback_routing(current_subtask, run_id)
    
    # Apply confidence threshold
    selected_tool = result["tool"]
    confidence = result.get("confidence", 1.0)
    
    if confidence < 0.7:
        logger.info(
            "low_confidence_routing",
            run_id=run_id,
            original_tool=selected_tool,
            confidence=confidence,
            falling_back_to="direct_llm"
        )
        selected_tool = "direct_llm"
    
    logger.info(
        "router_node_complete",
        run_id=run_id,
        selected_tool=selected_tool,
        confidence=confidence,
        reasoning=result.get("reasoning", "")[:100]
    )
    
    return {"current_tool": selected_tool}


async def _route_with_openai(
    subtask: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Route using OpenAI API (GPT-4o-mini for cost efficiency)."""
    import json
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Sub-task: {subtask}"}
                    ],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 200,
                    "temperature": 0.1
                }
            )
            response.raise_for_status()
            data = response.json()
            
            # Track tokens
            usage = data.get("usage", {})
            tokens_total.labels(node="router", model="gpt-4o-mini").inc(
                usage.get("total_tokens", 0)
            )
            
            content = data["choices"][0]["message"]["content"]
            route_data = json.loads(content)
            
            # Validate
            selection = ToolSelection(**route_data)
            
            return {
                "tool": selection.tool,
                "confidence": selection.confidence,
                "reasoning": selection.reasoning
            }
            
    except Exception as e:
        logger.error("openai_routing_error", run_id=run_id, error=str(e))
        return _fallback_routing(subtask, run_id)


async def _route_with_anthropic(
    subtask: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Route using Anthropic Claude API."""
    import json
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "claude-3-5-haiku-20241022",
                    "max_tokens": 200,
                    "system": ROUTER_SYSTEM_PROMPT,
                    "messages": [
                        {"role": "user", "content": f"Sub-task: {subtask}\n\nRespond with valid JSON only."}
                    ]
                }
            )
            response.raise_for_status()
            data = response.json()
            
            # Track tokens
            usage = data.get("usage", {})
            tokens_total.labels(node="router", model="claude-3-5-haiku").inc(
                usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            )
            
            content = data["content"][0]["text"]
            
            # Handle markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            route_data = json.loads(content.strip())
            selection = ToolSelection(**route_data)
            
            return {
                "tool": selection.tool,
                "confidence": selection.confidence,
                "reasoning": selection.reasoning
            }
            
    except Exception as e:
        logger.error("anthropic_routing_error", run_id=run_id, error=str(e))
        return _fallback_routing(subtask, run_id)


def _fallback_routing(subtask: str, run_id: str) -> dict[str, Any]:
    """
    Rule-based fallback routing when LLM is unavailable.
    """
    logger.warning("using_fallback_routing", run_id=run_id)
    
    subtask_lower = subtask.lower()
    
    # Web search patterns
    if any(word in subtask_lower for word in [
        "search", "find", "look up", "research", "latest", "current", "news"
    ]):
        return {"tool": "web_search", "confidence": 0.85, "reasoning": "Contains search keywords"}
    
    # Code execution patterns
    if any(word in subtask_lower for word in [
        "code", "script", "program", "python", "execute", "run", "benchmark",
        "write a", "create a", "implement", "function"
    ]):
        return {"tool": "code_executor", "confidence": 0.90, "reasoning": "Contains code keywords"}
    
    # Calculator patterns
    if any(word in subtask_lower for word in [
        "calculate", "compute", "math", "formula", "equation", "arithmetic",
        "percentage", "percent", "sum", "average"
    ]):
        return {"tool": "calculator", "confidence": 0.88, "reasoning": "Contains math keywords"}
    
    # Summarizer patterns
    if any(word in subtask_lower for word in [
        "summarize", "summary", "condense", "brief", "key points", "synthesize"
    ]):
        return {"tool": "summarizer", "confidence": 0.87, "reasoning": "Contains summary keywords"}
    
    # Default to direct LLM
    return {"tool": "direct_llm", "confidence": 0.75, "reasoning": "No specific tool pattern matched"}
