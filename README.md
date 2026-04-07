# NeuralOps

**Production-Grade Multi-Agent LLM Orchestration Framework**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)

NeuralOps is a stateful multi-agent system built with LangGraph that enables dynamic tool-routing, persistent long-term memory, and comprehensive observability for agentic AI workflows.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              NeuralOps                                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│   │   FastAPI    │────│    Celery    │────│    Redis     │              │
│   │   (API)      │    │   (Queue)    │    │   (Broker)   │              │
│   └──────────────┘    └──────────────┘    └──────────────┘              │
│          │                   │                                           │
│          ▼                   ▼                                           │
│   ┌──────────────────────────────────────────────────────────┐          │
│   │                    LangGraph Agent                        │          │
│   │  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐         │          │
│   │  │Memory  │─▶│Planner │─▶│Router  │─▶│Executor│──┐      │          │
│   │  │Retrieval│  │        │  │        │  │        │  │      │          │
│   │  └────────┘  └────────┘  └────────┘  └────────┘  │      │          │
│   │       ▲                                    │      │      │          │
│   │       │      ┌────────┐  ┌────────┐  ◀────┘      │      │          │
│   │       └──────│Memory  │◀─│Validator│◀────────────┘      │          │
│   │              │Writer  │  │        │                      │          │
│   │              └────────┘  └────────┘                      │          │
│   └──────────────────────────────────────────────────────────┘          │
│          │                                                               │
│          ▼                                                               │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│   │    Qdrant    │    │ Prometheus   │    │   Grafana    │              │
│   │  (Memory)    │    │  (Metrics)   │    │ (Dashboard)  │              │
│   └──────────────┘    └──────────────┘    └──────────────┘              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Features

- **Stateful Agent Execution**: LangGraph-powered graph with checkpointing for mid-run persistence and recovery
- **Dynamic Tool Routing**: Intelligent selection of tools per sub-task using LLM classification
- **Persistent Memory**: Qdrant vector store for long-term context retrieval across agent runs
- **Async Task Queue**: Celery + Redis handling 1,000+ concurrent agent runs
- **Hallucination Detection**: Validator node with LLM judge to flag and retry suspicious outputs
- **Full Observability**: Prometheus metrics + Grafana dashboards for token spend, latency, and hallucination tracking
- **Multi-Model Support**: GPT-4o and Claude 3.5 Sonnet with dynamic switching

## Quick Start

### Prerequisites

- Docker & Docker Compose
- OpenAI API key and/or Anthropic API key

### 1. Clone and Configure

```bash
git clone https://github.com/samarthborade007/NeuralOps.git
cd NeuralOps

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
nano .env
```

### 2. Start the Stack

```bash
docker-compose up -d
```

### 3. Run Your First Agent

```bash
curl -X POST http://localhost:8000/agents/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Research the latest advancements in agentic AI frameworks and summarize the top 3",
    "config": {"model": "gpt-4o"}
  }'
```

### 4. Check Status

```bash
curl http://localhost:8000/agents/{run_id}/status
```

### 5. View Metrics

Open [http://localhost:3000](http://localhost:3000) for Grafana dashboard (admin/neuralops)

## API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/agents/run` | Start a new agent run |
| GET | `/agents/{run_id}/status` | Get run status and results |
| POST | `/agents/{run_id}/cancel` | Cancel a pending run |
| GET | `/agents/runs` | List recent runs |
| GET | `/memory/search?query=...` | Search agent memory |
| GET | `/memory/stats` | Get memory statistics |
| DELETE | `/memory/{agent_id}` | Delete agent memories |
| GET | `/metrics` | Prometheus metrics |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness check (includes dependencies) |

### Request/Response Examples

**Start Agent Run:**
```json
POST /agents/run
{
  "task": "Research and summarize recent AI developments",
  "config": {
    "model": "gpt-4o",
    "max_retries": 3
  }
}

Response:
{
  "run_id": "run_abc123def456",
  "status": "pending",
  "estimated_seconds": 30
}
```

**Get Status:**
```json
GET /agents/run_abc123def456/status

Response:
{
  "run_id": "run_abc123def456",
  "status": "complete",
  "result": {
    "task": "Research and summarize recent AI developments",
    "sub_tasks": ["Search for recent AI news", "Summarize findings"],
    "results": [...],
    "final_output": "# Task: Research...\n\n## Sub-task 1..."
  }
}
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key | Yes* |
| `ANTHROPIC_API_KEY` | Anthropic API key | Yes* |
| `TAVILY_API_KEY` | Tavily API key for web search | No |
| `REDIS_HOST` | Redis hostname | No (default: localhost) |
| `REDIS_PORT` | Redis port | No (default: 6379) |
| `QDRANT_HOST` | Qdrant hostname | No (default: localhost) |
| `QDRANT_PORT` | Qdrant port | No (default: 6333) |
| `ENVIRONMENT` | Environment (development/production) | No |
| `LOG_LEVEL` | Log level (10=DEBUG, 20=INFO) | No (default: 20) |

*At least one LLM API key is required

## Agent Graph Flow

```
START
  │
  ▼
┌─────────────────┐
│ Memory Retrieval│  Fetch relevant past context from Qdrant
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Planner      │  Decompose task into 2-5 atomic sub-tasks
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Router      │  Select best tool for current sub-task
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Executor     │  Run selected tool (web_search, code, summarizer, etc.)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Validator     │  Check output quality, flag hallucinations
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Memory Writer   │  Store result embeddings to Qdrant
└────────┬────────┘
         │
         ▼
    ┌────┴────┐
    │Decision │
    └────┬────┘
         │
    ┌────┼────────────────┐
    │    │                │
    ▼    ▼                ▼
 Retry  Error         Complete
 (≤3)   Handler         │
    │    │              │
    └────┼──────────────┘
         │
         ▼
        END
```

## Available Tools

| Tool | Description |
|------|-------------|
| `web_search` | Search the web using Tavily API (or mock for testing) |
| `code_executor` | Safe Python code execution in sandboxed subprocess |
| `summarizer` | LLM-based text summarization |
| `calculator` | Safe mathematical expression evaluation |
| `direct_llm` | General reasoning and text generation |

## Metrics

NeuralOps exposes the following Prometheus metrics at `/metrics`:

| Metric | Type | Description |
|--------|------|-------------|
| `neuralops_agent_runs_total` | Counter | Total runs by status (complete/failed) |
| `neuralops_tokens_total` | Counter | Tokens consumed by node and model |
| `neuralops_hallucinations_total` | Counter | Hallucination flags raised |
| `neuralops_tool_calls_total` | Counter | Tool calls by tool name |
| `neuralops_run_duration_seconds` | Histogram | Full run wall time |
| `neuralops_tool_latency_seconds` | Histogram | Per-tool latency |
| `neuralops_queue_wait_seconds` | Histogram | Queue wait time |
| `neuralops_active_runs` | Gauge | Currently running agents |
| `neuralops_queue_depth` | Gauge | Pending Celery tasks |
| `neuralops_memory_vectors_total` | Gauge | Total vectors in Qdrant |

## Development

### Local Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Start Redis and Qdrant (via Docker)
docker-compose up -d redis qdrant

# Run API server
uvicorn api.main:app --reload

# Run Celery worker (separate terminal)
celery -A queue.celery_app worker --loglevel=info

# Run Celery beat (separate terminal)
celery -A queue.celery_app beat --loglevel=info
```

### Running Tests

```bash
pytest tests/ -v
```

### Project Structure

```
neuralops/
├── api/                    # FastAPI application
│   ├── main.py            # App entry point
│   ├── routes/            # API endpoints
│   └── middleware/        # Request logging
├── agents/                 # LangGraph agent
│   ├── graph.py           # StateGraph definition
│   ├── state.py           # AgentState TypedDict
│   ├── nodes/             # Graph nodes
│   └── tools/             # Tool implementations
├── memory/                 # Vector store
│   ├── embeddings.py      # OpenAI embeddings
│   ├── qdrant_client.py   # Qdrant wrapper
│   └── memory_manager.py  # High-level memory ops
├── queue/                  # Task queue
│   ├── celery_app.py      # Celery config
│   └── tasks.py           # Task definitions
├── observability/          # Monitoring
│   ├── metrics.py         # Prometheus metrics
│   ├── logging.py         # Structured logging
│   └── grafana/           # Dashboard JSON
├── tests/                  # Pytest tests
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Design Decisions

1. **LangGraph over LangChain Agents**: Chose LangGraph for explicit control over state transitions and better debuggability of complex multi-step workflows.

2. **Separate Validator Node**: Added a dedicated validation step with LLM judge to catch hallucinations before they propagate, enabling automatic retry.

3. **Celery for Task Queue**: Selected Celery over RQ/Dramatiq for mature ecosystem, built-in retry logic, and Celery beat for periodic tasks (memory expiration).

4. **Qdrant over Pinecone/Weaviate**: Chose Qdrant for easy self-hosting via Docker, no cloud dependency, and simple HTTP API.

5. **Prometheus + Grafana**: Industry-standard observability stack that scales well and integrates with existing infrastructure.

6. **Structured Logging with structlog**: JSON output enables easy parsing by log aggregation systems (ELK, Splunk, CloudWatch).

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.

## License

MIT License - see [LICENSE](LICENSE) for details.

---

Built with ❤️ by [Samarth Borade](https://github.com/samarthborade007)
