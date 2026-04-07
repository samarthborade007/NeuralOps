"""
Prometheus metrics definitions for NeuralOps.

Design Decision: Using prometheus_client directly rather than a wrapper.
All metrics are defined at module level for consistency and to avoid
duplicate registration errors.
"""

from prometheus_client import Counter, Histogram, Gauge

# =============================================================================
# COUNTERS
# =============================================================================

agent_runs_total = Counter(
    "neuralops_agent_runs_total",
    "Total number of agent runs by status",
    ["status"]  # "complete" | "failed"
)

tokens_total = Counter(
    "neuralops_tokens_total",
    "Total tokens consumed by node and model",
    ["node", "model"]  # node: planner/router/executor/validator, model: gpt-4o/claude-3-5-sonnet
)

hallucinations_total = Counter(
    "neuralops_hallucinations_total",
    "Total number of hallucination flags raised"
)

tool_calls_total = Counter(
    "neuralops_tool_calls_total",
    "Total tool calls by tool name",
    ["tool_name"]  # web_search/code_executor/summarizer/calculator/direct_llm
)


# =============================================================================
# HISTOGRAMS
# =============================================================================

# Bucket definitions for latency histograms
LATENCY_BUCKETS = (0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, float("inf"))
QUEUE_WAIT_BUCKETS = (0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, float("inf"))

run_duration_seconds = Histogram(
    "neuralops_run_duration_seconds",
    "Full agent run wall time in seconds",
    buckets=LATENCY_BUCKETS
)

tool_latency_seconds = Histogram(
    "neuralops_tool_latency_seconds",
    "Per-tool execution latency in seconds",
    ["tool_name"],
    buckets=LATENCY_BUCKETS
)

queue_wait_seconds = Histogram(
    "neuralops_queue_wait_seconds",
    "Time from enqueue to task start in seconds",
    buckets=QUEUE_WAIT_BUCKETS
)


# =============================================================================
# GAUGES
# =============================================================================

active_runs = Gauge(
    "neuralops_active_runs",
    "Currently running agents"
)

queue_depth = Gauge(
    "neuralops_queue_depth",
    "Pending tasks in Celery queue"
)

memory_vectors_total = Gauge(
    "neuralops_memory_vectors_total",
    "Total vectors stored in Qdrant"
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def record_token_usage(node: str, model: str, count: int) -> None:
    """Record token usage for a specific node and model."""
    tokens_total.labels(node=node, model=model).inc(count)


def record_tool_call(tool_name: str, latency_seconds: float) -> None:
    """Record a tool call with its latency."""
    tool_calls_total.labels(tool_name=tool_name).inc()
    tool_latency_seconds.labels(tool_name=tool_name).observe(latency_seconds)


def record_run_complete(success: bool, duration_seconds: float) -> None:
    """Record completion of an agent run."""
    status = "complete" if success else "failed"
    agent_runs_total.labels(status=status).inc()
    run_duration_seconds.observe(duration_seconds)
