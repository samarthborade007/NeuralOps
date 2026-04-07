"""
Calculator tool for mathematical operations.

Design Decision: Using Python's ast module for safe expression evaluation
instead of eval(). This prevents code injection while still allowing
complex mathematical expressions including variables and functions.
"""

import ast
import math
import operator
from typing import Any
import structlog

logger = structlog.get_logger(__name__)

# Allowed operators for safe evaluation
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Allowed math functions
SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
    "pi": math.pi,
    "e": math.e,
}


class SafeEvaluator(ast.NodeVisitor):
    """Safe AST evaluator for mathematical expressions."""
    
    def __init__(self, variables: dict[str, float] | None = None):
        self.variables = variables or {}
    
    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
    
    def visit_Name(self, node: ast.Name) -> Any:
        name = node.id
        if name in self.variables:
            return self.variables[name]
        if name in SAFE_FUNCTIONS:
            return SAFE_FUNCTIONS[name]
        raise ValueError(f"Unknown variable or function: {name}")
    
    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return SAFE_OPERATORS[op_type](left, right)
    
    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = self.visit(node.operand)
        return SAFE_OPERATORS[op_type](operand)
    
    def visit_Call(self, node: ast.Call) -> Any:
        func = self.visit(node.func)
        if not callable(func):
            raise ValueError(f"Not a callable: {func}")
        args = [self.visit(arg) for arg in node.args]
        return func(*args)
    
    def visit_Expr(self, node: ast.Expr) -> Any:
        return self.visit(node.value)
    
    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_eval(expression: str, variables: dict[str, float] | None = None) -> float:
    """
    Safely evaluate a mathematical expression.
    
    Args:
        expression: Mathematical expression string
        variables: Optional dict of variable name to value
        
    Returns:
        Result of the expression
        
    Raises:
        ValueError: If expression contains unsafe operations
    """
    try:
        tree = ast.parse(expression, mode='eval')
        evaluator = SafeEvaluator(variables)
        return evaluator.visit(tree.body)
    except SyntaxError as e:
        raise ValueError(f"Invalid expression syntax: {e}")


async def calculator_tool(query: str) -> dict[str, Any]:
    """
    Execute mathematical calculations safely.
    
    Args:
        query: Mathematical expression or word problem
        
    Returns:
        Dict with result, expression used, and any errors
        
    Examples:
        - "2 + 2" → {"result": 4, "expression": "2 + 2"}
        - "sqrt(16) + 5" → {"result": 9.0, "expression": "sqrt(16) + 5"}
        - "calculate the area of a circle with radius 5" → extracts r=5, uses pi*r**2
    """
    import re
    
    logger.info("calculator_invoked", query=query[:100])
    
    try:
        # Try direct evaluation first
        expression = query.strip()
        
        # Extract numbers from word problems
        if not any(c.isdigit() for c in expression[:20]) or any(
            word in expression.lower() 
            for word in ["calculate", "compute", "what is", "find"]
        ):
            # This is a word problem - extract mathematical expression
            expression = _extract_math_expression(query)
        
        result = safe_eval(expression)
        
        logger.info(
            "calculator_success",
            expression=expression,
            result=result
        )
        
        return {
            "result": result,
            "expression": expression,
            "error": None,
            "tool": "calculator"
        }
        
    except Exception as e:
        logger.error("calculator_error", error=str(e), query=query[:100])
        return {
            "result": None,
            "expression": query,
            "error": str(e),
            "tool": "calculator"
        }


def _extract_math_expression(text: str) -> str:
    """
    Extract mathematical expression from natural language.
    
    This is a simple extraction - for complex word problems,
    we'd want to use an LLM for parsing.
    """
    import re
    
    text_lower = text.lower()
    
    # Area of circle
    if "area" in text_lower and "circle" in text_lower:
        match = re.search(r'radius[:\s]+(\d+\.?\d*)', text_lower)
        if match:
            r = match.group(1)
            return f"pi * {r} ** 2"
    
    # Area of rectangle
    if "area" in text_lower and "rectangle" in text_lower:
        numbers = re.findall(r'\d+\.?\d*', text)
        if len(numbers) >= 2:
            return f"{numbers[0]} * {numbers[1]}"
    
    # Percentage calculations
    if "percent" in text_lower or "%" in text:
        match = re.search(r'(\d+\.?\d*)\s*%?\s*(?:of|percent)\s*(?:of)?\s*(\d+\.?\d*)', text_lower)
        if match:
            return f"({match.group(1)} / 100) * {match.group(2)}"
    
    # Default: try to extract just the math part
    # Remove common words and keep mathematical content
    cleaned = re.sub(
        r'(calculate|compute|what is|find|the|value of|equal to)',
        '',
        text_lower
    ).strip()
    
    # If we still have something that looks like math, return it
    if re.search(r'\d', cleaned):
        return cleaned
    
    # Last resort: return original
    return text
