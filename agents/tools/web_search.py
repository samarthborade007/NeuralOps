"""
Web search tool using Tavily API.

Design Decision: Using Tavily over SerpAPI because it's designed specifically
for AI agents - returns clean, structured results with relevance scores and
automatic content extraction. Falls back to a mock for testing/demos.
"""

import os
import asyncio
from typing import Any
import httpx
import structlog

logger = structlog.get_logger(__name__)

TAVILY_API_URL = "https://api.tavily.com/search"


async def web_search_tool(query: str, max_results: int = 5) -> dict[str, Any]:
    """
    Search the web using Tavily API.
    
    Args:
        query: Search query string
        max_results: Maximum number of results to return (default 5)
        
    Returns:
        Dict with search results, including titles, URLs, and content snippets
    """
    api_key = os.getenv("TAVILY_API_KEY")
    
    logger.info("web_search_invoked", query=query[:100], max_results=max_results)
    
    if not api_key:
        logger.warning("tavily_api_key_missing", using_mock=True)
        return await _mock_web_search(query, max_results)
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                TAVILY_API_URL,
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "include_answer": True,
                    "include_raw_content": False,
                    "max_results": max_results,
                }
            )
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("results", []):
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "score": item.get("score", 0.0),
                })
            
            logger.info(
                "web_search_success",
                query=query[:50],
                num_results=len(results)
            )
            
            return {
                "query": query,
                "answer": data.get("answer"),
                "results": results,
                "error": None,
                "tool": "web_search"
            }
            
    except httpx.HTTPStatusError as e:
        logger.error("web_search_http_error", status_code=e.response.status_code)
        return {
            "query": query,
            "answer": None,
            "results": [],
            "error": f"HTTP error: {e.response.status_code}",
            "tool": "web_search"
        }
    except Exception as e:
        logger.error("web_search_error", error=str(e))
        return {
            "query": query,
            "answer": None,
            "results": [],
            "error": str(e),
            "tool": "web_search"
        }


async def _mock_web_search(query: str, max_results: int) -> dict[str, Any]:
    """
    Mock web search for testing/demos when Tavily API key is not available.
    Returns realistic-looking fake results based on query content.
    """
    # Simulate network latency
    await asyncio.sleep(0.5)
    
    query_lower = query.lower()
    
    # Generate contextual mock results
    if "agentic" in query_lower or "agent" in query_lower:
        results = [
            {
                "title": "Agentic AI: The Next Frontier in Autonomous Systems",
                "url": "https://example.com/agentic-ai-frameworks",
                "content": "Agentic AI frameworks like LangGraph, AutoGen, and CrewAI are revolutionizing "
                          "how we build autonomous systems. These frameworks enable multi-agent collaboration, "
                          "tool use, and stateful reasoning.",
                "score": 0.95
            },
            {
                "title": "LangGraph vs AutoGen: A Comprehensive Comparison",
                "url": "https://example.com/langgraph-vs-autogen",
                "content": "LangGraph excels at stateful graph-based workflows with fine-grained control, "
                          "while AutoGen focuses on multi-agent conversations. Both support tool calling "
                          "and memory persistence.",
                "score": 0.88
            },
            {
                "title": "Building Production AI Agents in 2024",
                "url": "https://example.com/production-ai-agents",
                "content": "Key considerations for production agents: observability, fault tolerance, "
                          "memory management, and cost optimization. LangGraph's checkpointing enables "
                          "mid-run persistence and recovery.",
                "score": 0.82
            }
        ]
        answer = ("Agentic AI frameworks enable autonomous task execution through multi-agent systems. "
                 "Leading frameworks include LangGraph (stateful graphs), AutoGen (conversations), "
                 "and CrewAI (role-based agents).")
    
    elif "python" in query_lower or "code" in query_lower:
        results = [
            {
                "title": "Python Best Practices for AI Applications",
                "url": "https://example.com/python-ai-best-practices",
                "content": "Modern Python AI development emphasizes async/await patterns, type hints, "
                          "and structured logging. Use asyncio for concurrent LLM calls and Pydantic "
                          "for data validation.",
                "score": 0.91
            },
            {
                "title": "Safe Code Execution in AI Systems",
                "url": "https://example.com/safe-code-execution",
                "content": "Sandboxing code execution is critical for AI agents. Use subprocess isolation, "
                          "resource limits, and timeout controls to prevent runaway processes.",
                "score": 0.85
            }
        ]
        answer = "Python is the dominant language for AI development, with frameworks like LangChain and LangGraph."
    
    else:
        # Generic results
        results = [
            {
                "title": f"Search Results for: {query[:50]}",
                "url": "https://example.com/search-result-1",
                "content": f"Relevant information about {query[:30]}. This is a mock result for testing purposes.",
                "score": 0.75
            },
            {
                "title": "Related Topics and Further Reading",
                "url": "https://example.com/related-topics",
                "content": "Additional context and related information available.",
                "score": 0.60
            }
        ]
        answer = f"Information about {query[:50]} from multiple sources."
    
    logger.info("mock_web_search_used", query=query[:50], num_results=len(results))
    
    return {
        "query": query,
        "answer": answer,
        "results": results[:max_results],
        "error": None,
        "tool": "web_search",
        "_mock": True
    }
