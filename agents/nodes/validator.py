"""
Validator Node: Checks output quality and flags potential hallucinations.

Design Decision: Using a separate LLM call as a "judge" to evaluate the
executor's output against the original task. This catches obvious errors
and hallucinations before they propagate. Uses GPT-4o-mini for cost efficiency.
"""

import os
from typing import Any
from pydantic import BaseModel, Field
import httpx
import structlog

from agents.state import AgentState
from observability.metrics import hallucinations_total, tokens_total

logger = structlog.get_logger(__name__)


class ValidationResult(BaseModel):
    """Structured output for validation judgment."""
    is_hallucination: bool = Field(
        ...,
        description="Whether the output contains hallucinations or factual errors"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence in the validation judgment (0-1)"
    )
    reason: str = Field(
        ...,
        description="Brief explanation of the validation decision"
    )
    quality_score: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Overall quality score of the output (0-1)"
    )


VALIDATOR_SYSTEM_PROMPT = """You are an expert output validator for an AI agent system.

Your job is to evaluate whether an AI agent's output for a given sub-task:
1. Contains hallucinations or factual errors
2. Actually addresses the sub-task
3. Is of sufficient quality

Validation criteria:
- Hallucination: Output claims facts that are likely false or unverifiable
- Off-topic: Output doesn't address the sub-task
- Incomplete: Output is too brief or missing key information
- Self-contradiction: Output contradicts itself

Be conservative - only flag as hallucination if you're confident there's an error.
Code outputs should be checked for syntax errors and obvious logic issues.

Output your judgment as JSON with:
- is_hallucination: boolean
- confidence: float (0-1)
- reason: string explanation
- quality_score: float (0-1)"""


async def validator_node(state: AgentState) -> dict[str, Any]:
    """
    Validate the most recent execution result.
    
    Args:
        state: Current agent state with results
        
    Returns:
        Partial state update with hallucination_flags and potentially error
    """
    results = state.get("results", [])
    run_id = state.get("metadata", {}).get("run_id", "unknown")
    
    if not results:
        logger.warning("validator_no_results", run_id=run_id)
        return {"hallucination_flags": [False]}
    
    # Get the most recent result to validate
    latest_result = results[-1]
    sub_task = latest_result.get("sub_task", "")
    result_text = latest_result.get("result", "")
    tool_used = latest_result.get("tool_used", "unknown")
    
    logger.info(
        "validator_node_start",
        run_id=run_id,
        tool_used=tool_used,
        result_length=len(result_text)
    )
    
    # Quick checks that don't need LLM
    
    # Empty result is always a problem
    if not result_text or len(result_text.strip()) < 10:
        logger.warning("validator_empty_result", run_id=run_id)
        return {
            "hallucination_flags": [True],
            "error": "Empty or insufficient result"
        }
    
    # Error strings in output
    if any(err in result_text.lower() for err in ["error:", "exception:", "traceback"]):
        if tool_used == "code_executor":
            # Code errors should trigger retry
            logger.warning("validator_code_error", run_id=run_id)
            return {
                "hallucination_flags": [True],
                "error": "Code execution error detected"
            }
    
    # For simple tools, skip LLM validation
    if tool_used == "calculator":
        # Calculator has deterministic output, trust it
        return {"hallucination_flags": [False]}
    
    # LLM-based validation for complex outputs
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if openai_key:
        validation = await _validate_with_openai(sub_task, result_text, openai_key, run_id)
    elif anthropic_key:
        validation = await _validate_with_anthropic(sub_task, result_text, anthropic_key, run_id)
    else:
        # No LLM available - do basic heuristic validation
        validation = _fallback_validation(sub_task, result_text, run_id)
    
    is_hallucination = validation.get("is_hallucination", False)
    confidence = validation.get("confidence", 1.0)
    reason = validation.get("reason", "")
    quality_score = validation.get("quality_score", 0.8)
    
    logger.info(
        "validator_node_complete",
        run_id=run_id,
        is_hallucination=is_hallucination,
        confidence=confidence,
        quality_score=quality_score,
        reason=reason[:100]
    )
    
    # Track hallucinations
    if is_hallucination:
        hallucinations_total.inc()
    
    # Update the result with validation info
    updated_result = {
        **latest_result,
        "is_hallucination": is_hallucination,
        "confidence": confidence,
        "validation_reason": reason
    }
    
    # Build return state
    return_state = {
        "hallucination_flags": [is_hallucination]
    }
    
    if is_hallucination and confidence > 0.7:
        return_state["error"] = f"Hallucination detected: {reason}"
    
    return return_state


async def _validate_with_openai(
    sub_task: str,
    result: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Validate using OpenAI GPT-4o-mini."""
    import json
    
    user_message = f"""Sub-task: {sub_task}

Agent output:
{result[:3000]}

Evaluate this output for hallucinations, relevance, and quality."""

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message}
                    ],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 300,
                    "temperature": 0.1
                }
            )
            response.raise_for_status()
            data = response.json()
            
            usage = data.get("usage", {})
            tokens_total.labels(node="validator", model="gpt-4o-mini").inc(
                usage.get("total_tokens", 0)
            )
            
            content = data["choices"][0]["message"]["content"]
            validation_data = json.loads(content)
            
            return ValidationResult(**validation_data).model_dump()
            
    except Exception as e:
        logger.error("openai_validation_error", run_id=run_id, error=str(e))
        return _fallback_validation(sub_task, result, run_id)


async def _validate_with_anthropic(
    sub_task: str,
    result: str,
    api_key: str,
    run_id: str
) -> dict[str, Any]:
    """Validate using Anthropic Claude."""
    import json
    
    user_message = f"""Sub-task: {sub_task}

Agent output:
{result[:3000]}

Evaluate this output. Respond with valid JSON only."""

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
                    "model": "claude-3-5-haiku-20241022",
                    "max_tokens": 300,
                    "system": VALIDATOR_SYSTEM_PROMPT,
                    "messages": [
                        {"role": "user", "content": user_message}
                    ]
                }
            )
            response.raise_for_status()
            data = response.json()
            
            usage = data.get("usage", {})
            tokens_total.labels(node="validator", model="claude-3-5-haiku").inc(
                usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            )
            
            content = data["content"][0]["text"]
            
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            validation_data = json.loads(content.strip())
            return ValidationResult(**validation_data).model_dump()
            
    except Exception as e:
        logger.error("anthropic_validation_error", run_id=run_id, error=str(e))
        return _fallback_validation(sub_task, result, run_id)


def _fallback_validation(sub_task: str, result: str, run_id: str) -> dict[str, Any]:
    """
    Heuristic-based fallback validation when LLM is unavailable.
    """
    logger.warning("using_fallback_validation", run_id=run_id)
    
    issues = []
    quality_score = 0.8
    
    # Check for common hallucination patterns
    suspicious_phrases = [
        "i don't have access",
        "i cannot",
        "as an ai",
        "i apologize",
        "i'm not able to",
        "please note that",
        "it's important to note"
    ]
    
    result_lower = result.lower()
    for phrase in suspicious_phrases:
        if phrase in result_lower:
            issues.append(f"Contains hedging phrase: '{phrase}'")
            quality_score -= 0.1
    
    # Check if result is too short
    if len(result) < 50:
        issues.append("Result is very short")
        quality_score -= 0.2
    
    # Check if result mentions the task
    task_words = set(sub_task.lower().split())
    result_words = set(result_lower.split())
    overlap = task_words & result_words
    
    if len(overlap) < min(3, len(task_words) // 2):
        issues.append("Low relevance to sub-task")
        quality_score -= 0.15
    
    is_hallucination = len(issues) >= 2 or quality_score < 0.5
    
    return {
        "is_hallucination": is_hallucination,
        "confidence": 0.6,  # Lower confidence for heuristic validation
        "reason": "; ".join(issues) if issues else "Passed heuristic validation",
        "quality_score": max(0.0, quality_score)
    }
