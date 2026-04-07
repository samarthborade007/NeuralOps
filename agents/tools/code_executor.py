"""
Safe Python code execution tool.

Design Decision: Using subprocess with strict sandboxing instead of exec().
- Isolated process with resource limits (CPU time, memory)
- Timeout enforcement
- Restricted imports via AST analysis
- No filesystem writes allowed
- Captures stdout/stderr cleanly
"""

import asyncio
import ast
import os
import subprocess
import sys
import tempfile
import textwrap
from typing import Any
import structlog

logger = structlog.get_logger(__name__)

# Maximum execution time in seconds
MAX_EXECUTION_TIME = 30

# Maximum output size in bytes
MAX_OUTPUT_SIZE = 100_000

# Forbidden imports that could be dangerous
FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "pathlib",
    "socket", "requests", "urllib", "http",
    "pickle", "marshal", "shelve",
    "ctypes", "multiprocessing",
    "importlib", "__import__",
}

# Allowed imports for safe execution
ALLOWED_IMPORTS = {
    "math", "random", "datetime", "time", "json",
    "re", "collections", "itertools", "functools",
    "statistics", "decimal", "fractions",
    "typing", "dataclasses", "enum",
    "numpy", "pandas",  # Common data science libraries
}


class CodeSecurityChecker(ast.NodeVisitor):
    """AST visitor to check code for security issues."""
    
    def __init__(self):
        self.issues: list[str] = []
        self.imports: set[str] = set()
    
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            module = alias.name.split('.')[0]
            self.imports.add(module)
            if module in FORBIDDEN_IMPORTS:
                self.issues.append(f"Forbidden import: {module}")
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            module = node.module.split('.')[0]
            self.imports.add(module)
            if module in FORBIDDEN_IMPORTS:
                self.issues.append(f"Forbidden import: {module}")
        self.generic_visit(node)
    
    def visit_Call(self, node: ast.Call) -> None:
        # Check for dangerous function calls
        if isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec", "compile", "open", "__import__"):
                self.issues.append(f"Forbidden function call: {node.func.id}")
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr in ("system", "popen", "spawn"):
                self.issues.append(f"Forbidden method call: {node.func.attr}")
        self.generic_visit(node)
    
    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Check for accessing dangerous attributes
        if node.attr.startswith("_"):
            self.issues.append(f"Access to private attribute: {node.attr}")
        self.generic_visit(node)


def check_code_security(code: str) -> tuple[bool, list[str]]:
    """
    Analyze code for security issues using AST.
    
    Args:
        code: Python code string
        
    Returns:
        Tuple of (is_safe, list_of_issues)
    """
    try:
        tree = ast.parse(code)
        checker = CodeSecurityChecker()
        checker.visit(tree)
        return len(checker.issues) == 0, checker.issues
    except SyntaxError as e:
        return False, [f"Syntax error: {e}"]


def create_sandbox_wrapper(code: str) -> str:
    """
    Wrap user code in a sandboxed execution environment.
    """
    # Prepend safety restrictions
    wrapper = textwrap.dedent("""
    import sys
    import resource
    
    # Set resource limits
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))  # 10 seconds CPU time
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))  # 256MB memory
    
    # Restrict file operations
    import builtins
    original_open = builtins.open
    def restricted_open(*args, **kwargs):
        raise PermissionError("File operations are not allowed")
    builtins.open = restricted_open
    
    # Execute user code
    """)
    
    return wrapper + code


async def code_executor_tool(code: str, description: str = "") -> dict[str, Any]:
    """
    Safely execute Python code in a sandboxed subprocess.
    
    Args:
        code: Python code to execute
        description: Optional description of what the code does
        
    Returns:
        Dict with stdout, stderr, return_code, and any errors
    """
    logger.info(
        "code_executor_invoked",
        code_length=len(code),
        description=description[:50] if description else "N/A"
    )
    
    # Security check
    is_safe, security_issues = check_code_security(code)
    if not is_safe:
        logger.warning("code_security_violation", issues=security_issues)
        return {
            "stdout": "",
            "stderr": "",
            "return_code": -1,
            "error": f"Security check failed: {'; '.join(security_issues)}",
            "executed": False,
            "tool": "code_executor"
        }
    
    try:
        # Write code to temporary file
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.py',
            delete=False
        ) as f:
            # For macOS, skip resource limits (not available)
            if sys.platform == "darwin":
                f.write(code)
            else:
                f.write(create_sandbox_wrapper(code))
            temp_path = f.name
        
        try:
            # Execute in subprocess with timeout
            result = await asyncio.wait_for(
                asyncio.create_subprocess_exec(
                    sys.executable, temp_path,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=tempfile.gettempdir(),
                    env={
                        "PATH": os.environ.get("PATH", ""),
                        "PYTHONPATH": "",
                        "HOME": tempfile.gettempdir(),
                    }
                ),
                timeout=5.0  # Quick timeout for subprocess creation
            )
            
            stdout, stderr = await asyncio.wait_for(
                result.communicate(),
                timeout=MAX_EXECUTION_TIME
            )
            
            stdout_str = stdout.decode('utf-8', errors='replace')[:MAX_OUTPUT_SIZE]
            stderr_str = stderr.decode('utf-8', errors='replace')[:MAX_OUTPUT_SIZE]
            
            logger.info(
                "code_execution_complete",
                return_code=result.returncode,
                stdout_length=len(stdout_str),
                stderr_length=len(stderr_str)
            )
            
            return {
                "stdout": stdout_str,
                "stderr": stderr_str,
                "return_code": result.returncode,
                "error": None if result.returncode == 0 else stderr_str,
                "executed": True,
                "tool": "code_executor"
            }
            
        finally:
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except Exception:
                pass
                
    except asyncio.TimeoutError:
        logger.error("code_execution_timeout", timeout=MAX_EXECUTION_TIME)
        return {
            "stdout": "",
            "stderr": "",
            "return_code": -1,
            "error": f"Execution timed out after {MAX_EXECUTION_TIME} seconds",
            "executed": False,
            "tool": "code_executor"
        }
    except Exception as e:
        logger.error("code_execution_error", error=str(e))
        return {
            "stdout": "",
            "stderr": "",
            "return_code": -1,
            "error": str(e),
            "executed": False,
            "tool": "code_executor"
        }


async def generate_and_execute(task: str, llm_client=None) -> dict[str, Any]:
    """
    Generate code from a task description and execute it.
    
    This is a higher-level function that uses an LLM to generate code
    from a natural language task, then executes it.
    
    Args:
        task: Natural language description of what code should do
        llm_client: Optional LLM client for code generation
        
    Returns:
        Dict with generated code and execution results
    """
    # Default template for simple tasks without LLM
    if llm_client is None:
        logger.info("generate_and_execute_no_llm", task=task[:50])
        
        # Simple pattern matching for common tasks
        if "benchmark" in task.lower():
            code = textwrap.dedent('''
            import time
            
            def benchmark_function(func, iterations=100):
                """Simple benchmark runner."""
                times = []
                for _ in range(iterations):
                    start = time.perf_counter()
                    func()
                    times.append(time.perf_counter() - start)
                return {
                    "avg_ms": sum(times) / len(times) * 1000,
                    "min_ms": min(times) * 1000,
                    "max_ms": max(times) * 1000,
                    "iterations": iterations
                }
            
            # Example benchmark
            def sample_task():
                return sum(range(1000))
            
            results = benchmark_function(sample_task)
            print(f"Benchmark Results:")
            print(f"  Average: {results['avg_ms']:.3f}ms")
            print(f"  Min: {results['min_ms']:.3f}ms")
            print(f"  Max: {results['max_ms']:.3f}ms")
            ''')
        else:
            code = f'print("Task: {task[:100]}")\nprint("Code generation requires LLM client")'
        
        execution_result = await code_executor_tool(code, task)
        return {
            "task": task,
            "generated_code": code,
            **execution_result
        }
    
    # With LLM client, generate proper code
    # (This would call the LLM - implementation depends on client interface)
    raise NotImplementedError("LLM-based code generation not yet implemented")
