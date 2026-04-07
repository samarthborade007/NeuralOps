"""
LLM-based text summarization tool.

Design Decision: Supporting multiple LLM backends (OpenAI GPT-4o, Claude)
with a unified interface. Uses structured output for consistent summary format.
Falls back to extractive summarization if LLM is unavailable.
"""

import os
import asyncio
from typing import Any, Literal
import httpx
import structlog

logger = structlog.get_logger(__name__)

# Summarization prompt template
SUMMARIZATION_PROMPT = """You are an expert summarizer. Create a concise, informative summary of the following text.

Guidelines:
- Capture the key points and main ideas
- Maintain factual accuracy
- Use clear, professional language
- Target length: {target_length}

Text to summarize:
{text}

Provide your summary:"""


async def summarizer_tool(
    text: str,
    target_length: Literal["brief", "moderate", "detailed"] = "moderate",
    model: str = "gpt-4o"
) -> dict[str, Any]:
    """
    Summarize text using LLM.
    
    Args:
        text: Text to summarize
        target_length: Desired summary length - "brief" (~50 words), 
                      "moderate" (~150 words), "detailed" (~300 words)
        model: LLM model to use (gpt-4o or claude-3-5-sonnet)
        
    Returns:
        Dict with summary, original length, summary length, and model used
    """
    logger.info(
        "summarizer_invoked",
        text_length=len(text),
        target_length=target_length,
        model=model
    )
    
    # Check for API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not openai_key and not anthropic_key:
        logger.warning("no_llm_api_keys", using_extractive=True)
        return await _extractive_summarize(text, target_length)
    
    # Select model and API
    if model.startswith("gpt") and openai_key:
        return await _openai_summarize(text, target_length, model, openai_key)
    elif model.startswith("claude") and anthropic_key:
        return await _anthropic_summarize(text, target_length, model, anthropic_key)
    elif openai_key:
        return await _openai_summarize(text, target_length, "gpt-4o", openai_key)
    else:
        return await _anthropic_summarize(text, target_length, "claude-3-5-sonnet-20241022", anthropic_key)


async def _openai_summarize(
    text: str,
    target_length: str,
    model: str,
    api_key: str
) -> dict[str, Any]:
    """Summarize using OpenAI API."""
    length_map = {
        "brief": "approximately 50 words",
        "moderate": "approximately 150 words", 
        "detailed": "approximately 300 words"
    }
    
    prompt = SUMMARIZATION_PROMPT.format(
        text=text[:10000],  # Truncate very long texts
        target_length=length_map[target_length]
    )
    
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
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": 500,
                    "temperature": 0.3
                }
            )
            response.raise_for_status()
            data = response.json()
            
            summary = data["choices"][0]["message"]["content"]
            token_usage = data.get("usage", {})
            
            logger.info(
                "openai_summarization_complete",
                model=model,
                input_tokens=token_usage.get("prompt_tokens"),
                output_tokens=token_usage.get("completion_tokens")
            )
            
            return {
                "summary": summary,
                "original_length": len(text),
                "summary_length": len(summary),
                "model": model,
                "token_usage": token_usage,
                "error": None,
                "tool": "summarizer"
            }
            
    except httpx.HTTPStatusError as e:
        logger.error("openai_http_error", status_code=e.response.status_code)
        return await _extractive_summarize(text, target_length)
    except Exception as e:
        logger.error("openai_summarization_error", error=str(e))
        return await _extractive_summarize(text, target_length)


async def _anthropic_summarize(
    text: str,
    target_length: str,
    model: str,
    api_key: str
) -> dict[str, Any]:
    """Summarize using Anthropic Claude API."""
    length_map = {
        "brief": "approximately 50 words",
        "moderate": "approximately 150 words",
        "detailed": "approximately 300 words"
    }
    
    prompt = SUMMARIZATION_PROMPT.format(
        text=text[:10000],
        target_length=length_map[target_length]
    )
    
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
                    "max_tokens": 500,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ]
                }
            )
            response.raise_for_status()
            data = response.json()
            
            summary = data["content"][0]["text"]
            
            logger.info(
                "anthropic_summarization_complete",
                model=model,
                input_tokens=data.get("usage", {}).get("input_tokens"),
                output_tokens=data.get("usage", {}).get("output_tokens")
            )
            
            return {
                "summary": summary,
                "original_length": len(text),
                "summary_length": len(summary),
                "model": model,
                "token_usage": data.get("usage", {}),
                "error": None,
                "tool": "summarizer"
            }
            
    except httpx.HTTPStatusError as e:
        logger.error("anthropic_http_error", status_code=e.response.status_code)
        return await _extractive_summarize(text, target_length)
    except Exception as e:
        logger.error("anthropic_summarization_error", error=str(e))
        return await _extractive_summarize(text, target_length)


async def _extractive_summarize(text: str, target_length: str) -> dict[str, Any]:
    """
    Fallback extractive summarization when LLM is unavailable.
    
    Uses simple sentence scoring based on word frequency and position.
    """
    import re
    from collections import Counter
    
    # Simulate async operation
    await asyncio.sleep(0.1)
    
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    
    if len(sentences) <= 3:
        summary = text[:500]
    else:
        # Word frequency scoring
        words = re.findall(r'\b\w+\b', text.lower())
        word_freq = Counter(words)
        
        # Score sentences
        sentence_scores = []
        for i, sentence in enumerate(sentences):
            sentence_words = re.findall(r'\b\w+\b', sentence.lower())
            score = sum(word_freq[w] for w in sentence_words) / (len(sentence_words) + 1)
            
            # Boost first sentences (often contain key info)
            if i < 3:
                score *= 1.5
            
            sentence_scores.append((score, i, sentence))
        
        # Select top sentences based on target length
        num_sentences = {
            "brief": 2,
            "moderate": 4,
            "detailed": 6
        }[target_length]
        
        top_sentences = sorted(sentence_scores, reverse=True)[:num_sentences]
        # Reorder by original position
        top_sentences.sort(key=lambda x: x[1])
        
        summary = " ".join(s[2] for s in top_sentences)
    
    logger.info(
        "extractive_summarization_complete",
        original_sentences=len(sentences),
        summary_sentences=len(re.split(r'(?<=[.!?])\s+', summary))
    )
    
    return {
        "summary": summary,
        "original_length": len(text),
        "summary_length": len(summary),
        "model": "extractive",
        "token_usage": {},
        "error": None,
        "tool": "summarizer",
        "_fallback": True
    }
