# AtlasGraph

AtlasGraph is a stateful multi-agent travel orchestrator built with LangGraph and MCP, featuring a dynamic Supervisor agent, input Guardrails, PostgreSQL state persistence, and Human-In-The-Loop (HITL) approval flows. The project includes a FastAPI frontend, a custom stdio weather MCP server, and client helpers to demonstrate how agents, supervisors, and guardrails compose into a safe, reviewable planning pipeline.

- **Repository:** https://github.com/teja123git/AtlasGraph

## Live Demo

- **URL:** https://atlasgraph-cs5d.onrender.com/
- **Note:** Hosted on Render's free tier; the instance may take **~50 seconds** to wake up on a cold start.

## Benchmark Results

All benchmarks run on Groq's free tier (`$0` billed; paid-tier cost equivalents use published Groq token rates).

### Controlled A/B Benchmarks (Current Architecture)

| Experiment | Metric | Baseline | Optimized | Reduction | Model |
| --- | --- | ---: | ---: | ---: | --- |
| **Adaptive Routing vs. All-Agent** *(same `10` mixed prompts: 4 weather, 3 hotel, 3 full-trip)* | Avg LLM Calls | `4.00` | `2.60` | **-35.0%** | `openai/gpt-oss-120b` |
| **Adaptive Routing vs. All-Agent** *(same `10` mixed prompts)* | Avg Total Tokens | `11,993` | `5,858` | **-51.2%** | `openai/gpt-oss-120b` |
| **Adaptive Routing vs. All-Agent** *(same `10` mixed prompts)* | Est. Cost / 1K req | `$6.18` | `$3.08` | **-50.2%** | `openai/gpt-oss-120b` |
| **Adaptive Routing vs. All-Agent** *(same `10` mixed prompts)* | Mean / `p50` Latency | `73.59s` / `72.98s` | `35.70s` / `22.94s` | **-51.5%** / **-68.6%** | `openai/gpt-oss-120b` |
| **Parallel vs. Sequential Specialists** *(same `5` full-trip prompts, after flight fix)* | Mean / `p95` Latency | `61.72s` / `73.12s` | `52.52s` / `62.85s` | **-14.9%** / **-14.0%** | `openai/gpt-oss-20b` |
| **Total Full-Trip Optimization** *(before flight fix + sequential → after fix + parallel)* | Mean Latency | `89.45s` *(n=3)* | `52.52s` *(n=5)* | **-41.3%** | `openai/gpt-oss-20b` |
| **Flight Data Reliability** *(local `airportsdata` + live `/v1/flights`)* | Fallback Rate | `100.0%` | `0.0%` | **-100%** | — |
| **Routing Accuracy** *(mixed `10`-prompt set)* | Exact Match | — | **`10/10` (`100.0%`)** | — | `openai/gpt-oss-120b` |
| **Direct HITL Approval** *(no revision feedback)* | Extra LLM Calls | `1` | **`0`** | **-100%** | — |

### Guardrail Accuracy Baseline (`eval_metrics.py`)

*Baseline measured prior to merging the guardrail and supervisor calls.*

| Benchmark | Metric | Result | Model |
| --- | --- | --- | --- |
| **Guardrail Accuracy** (`10` valid + `10` off-topic/unsafe) | Precision / Recall / Block Rate / Accuracy | **100.0%** (`TP=10, FP=0, TN=10, FN=0`; `0.0%` false blocks) | `openai/gpt-oss-120b` |

*(Context truncation is enabled in `backend.py` so specialist outputs fit cleanly within Groq's free `8,000 TPM` limit. Live per-request LLM calls, tokens, latency, and estimated cost are displayed directly in the UI.)*

Key ideas:
- Multi-agent coordination using LangGraph and MCP
- Supervisor agent to manage complex workflows
- Input guardrails to validate user requests
- Human-in-the-loop approval for generated plans

Contents
- `app.py`: FastAPI web frontend and API endpoints
- `backend.py`: core agent orchestration / travel-planner logic
- `mcp_client.py`: client helpers to interact with the MCP server
- `custom_weather_mcp_server.py`: custom stdio MCP server for weather checks
- `eval_metrics.py`: evaluation script for guardrail accuracy and supervisor efficiency
- `.env.example`: template for required API keys and configuration
- `templates/`, `static/`: frontend UI assets (HTML, JS, CSS)

Features
- Interactive web UI for sending travel planning prompts
- Endpoint for drafting travel plans and separate approval endpoint
- Example MCP server demonstrating domain adapters (weather, checkpoints)

Prerequisites
- Python 3.10+ (recommended)
- Git (to clone the repo)
- A virtual environment tool (venv) or similar

Quick start (Windows)

1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1    # PowerShell
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Run the FastAPI app (development)

```powershell
# option A (run module)
python app.py

# option B (uvicorn)
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

4. Open the web UI

Visit http://127.0.0.1:8000 in your browser to use the AtlasGraph frontend.

Running the MCP server (example)
- The repository includes `custom_weather_mcp_server.py` as an example MCP server. Run it in a separate terminal if you want to experiment with custom adapters used by the demo.

```powershell
# start example MCP server (if needed)
python custom_weather_mcp_server.py
```

API Endpoints
- `POST /api/travel` — create or resume a travel planning thread. JSON: `{ "message": "<user prompt>", "thread_id": "optional-thread-id" }`
- `POST /api/travel/approve` — approve or request revisions for a draft. JSON: `{ "thread_id": "<id>", "approved": true|false, "feedback": "optional" }`
- `GET /health` — basic health check and features list

Configuration & environment
- Copy `.env.example` to `.env` and fill in your API keys and PostgreSQL `DATABASE_URL`.
- Secrets and API keys are not included in the repo. LangSmith tracing defaults to the `AtlasGraph` project when `LANGSMITH_PROJECT` is not explicitly set.

Evaluation
- Run `python eval_metrics.py` (with valid keys in `.env`) to benchmark guardrail accuracy (precision, recall, block rate) and supervisor efficiency (`llm_calls` and latency reduction for single-intent vs. full-trip prompts).
- Pass `--efficiency-only` to run only the supervisor efficiency benchmark.

Docker / Render Deployment
- The included `Dockerfile` installs `uv`/`uvx` (required by the AviationStack MCP server) and starts Uvicorn bound to `0.0.0.0:${PORT:-8000}`.
- On Render, deploy as a **Web Service (Docker)** pointing to this repository and configure the environment variables from `.env.example` in the Render dashboard.

Development notes
- The project keeps synchronous convenience wrappers in `backend.py` while running an async FastAPI server — `nest_asyncio` is applied in `app.py` to allow the sync helpers to call async MCP helpers.
- Tests are not included; to experiment, interact with the web UI or call the API endpoints directly.

Contributing
- Contributions are welcome. Please open issues or pull requests for bug fixes, documentation improvements, or new adapter examples.

License
- This repository follows the license in the `LICENSE` file.

Acknowledgements
- Built as a demonstration of LangGraph + MCP patterns with supervisor and guardrail concepts.

Contact
- For questions or suggestions, open an issue or contact the repository owner.
