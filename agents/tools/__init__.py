"""NeuralOps Agent Tools."""

from agents.tools.calculator import calculator_tool
from agents.tools.web_search import web_search_tool
from agents.tools.code_executor import code_executor_tool
from agents.tools.summarizer import summarizer_tool

__all__ = [
    "calculator_tool",
    "web_search_tool", 
    "code_executor_tool",
    "summarizer_tool"
]

# Tool registry for dynamic routing
TOOL_REGISTRY = {
    "calculator": calculator_tool,
    "web_search": web_search_tool,
    "code_executor": code_executor_tool,
    "summarizer": summarizer_tool,
}
