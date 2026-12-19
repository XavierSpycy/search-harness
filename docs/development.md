# Development Guide

[中文](development.zh-CN.md) · [README](https://github.com/XavierSpycy/search-harness/blob/main/README.md)

Day-to-day setup, testing, extension, and release of SearchHarness. For the design rationale ("why"), see [DESIGN.zh-CN.md](https://github.com/XavierSpycy/search-harness/blob/main/DESIGN.zh-CN.md) (Chinese); for the slime training environment, see [infra.zh-CN.md](infra.zh-CN.md) (Chinese).

## Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Running Locally](#running-locally)
- [Tests](#tests)
- [Continuous Integration](#continuous-integration)
- [Documentation Site](#documentation-site)
- [Training & Experiments](#training--experiments)
- [Extending the Framework](#extending-the-framework)
- [Project Layout](#project-layout)
- [Release Process](#release-process)

## Installation

Python **>= 3.10**.

| Extra | Purpose |
|---|---|
| `dev` | pytest, pytest-cov, ruff |
| `server` | FastAPI + uvicorn (serving mode) |
| `experiments` | numpy, datasets (data pipelines, reward scripts) |
| `mcp` | MCP adapter (`MCPServer.discover_skills`) |
| `docs` | mkdocs-material + mkdocstrings |

```bash
pip install -e ".[dev,server,experiments,mcp]"   # full development setup
```

`slime` is deliberately **not** a pip dependency — the training environment is built from source by `infra/build_slime_env.sh` (see [infra.zh-CN.md](infra.zh-CN.md) §3).

## Configuration

Two entry points, deliberately separate:

| Entry point | Use | Properties |
|---|---|---|
| `get_config(key)` | non-sensitive config | pluggable provider (YamlProvider included), `reload()` hot reload, read at graph runtime |
| `get_env(key)` | secrets | environment variables (fed by `.env`), stable per process |

Secrets never enter git: `.env` is untracked, `.env.example` is the committed key manifest.

```bash
python3 scripts/env.py from-example   # init .env on a new machine (refuses to overwrite existing secrets)
python3 scripts/env.py to-example     # sync the key manifest after config changes
```

Tests do not depend on your `.env`: `tests/conftest.py` injects dummy API keys (`HARNESS_LLM_API_KEY`). A test that verifies the missing-key contract overrides them explicitly with `monkeypatch`.

## Running Locally

One-shot CLI:

```bash
pip install -e .   # generate the search-harness console script
search-harness --input "What's the weather today?" --model deepseek-flash
# or without the console script:
python -m search_harness --input "What's the weather today?"
# multi-turn conversation JSON: {"messages": [{"role": "user", "content": "..."}, ...]}
```

Server mode:

```bash
uvicorn search_harness.server:app --port 8000
```

| Endpoint | Purpose |
|---|---|
| `POST /search` | SSE stream (`chunk` events → terminal `done`/`error`); optional `benchmark` (hotpotqa/simpleqa/browsercomp), `max_iters` (1–50) |
| `GET /health` | liveness |
| `GET /metrics` | Prometheus text format |

Request bodies are strictly validated (`extra="forbid"`). Client-facing errors are sanitized to a generic summary + `error_id`; the full exception goes only to server logs. Graceful shutdown drains in-flight requests (`HARNESS_SHUTDOWN_TIMEOUT`, default 30s) before closing LLM/search/crawl connections.

Embedding the graph in Python (training mode) is shown in the [quickstart](quickstart.md) (Chinese).

## Tests

```bash
pip install -e ".[dev,server,experiments,mcp]"
python3 -m pytest tests --cov=search_harness --cov-report=term-missing --cov-fail-under=90
ruff check src tests experiments
```

- **Everything runs offline.** The LLM side is a scripted `httpx.MockTransport`; search/crawl use fakes or the local Meilisearch fixture; no API keys or network access are required.
- **e2e** (`tests/test_e2e.py`) starts a real uvicorn subprocess on a random port and exercises what in-process `TestClient` cannot: the real SIGTERM drain path, real SSE transport, `/metrics` scraping. Kept deliberately small (~5s); uvicorn re-raises SIGTERM after a clean shutdown, so exit code -15 is expected there.
- **Coverage is a hard gate at 90%** (currently ~96%). Platform-specific branches use `# pragma: no cover` instead of fake tests.
- Test environment is deterministic: dummy keys are injected by the autouse fixture, retry backoff is zeroed, breaker and metrics registries are reset per test.

## Continuous Integration

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | What it enforces |
|---|---|
| test | Python **3.10 / 3.11 / 3.12** matrix: `ruff check` + `pytest` with the 90% coverage gate |
| docs | `mkdocs build --strict` (zero warnings) |

Dependencies are updated weekly by dependabot (targeting `dev`). `mcp` major bumps are ignored until the 2.x API migration (`FastMCP` → `MCPServer`) is done; `versioning-strategy: increase-if-necessary` keeps other major constraints from being widened silently.

## Documentation Site

```bash
pip install -e ".[docs,server,mcp]"
mkdocs serve                 # local preview
mkdocs build --strict        # same check CI runs
```

To publish: `mkdocs gh-deploy --force` recreates the `gh-pages` branch, then set **Settings → Pages → Source** to `gh-pages`. Pages cannot serve the MkDocs sources from `main` — the built artifact must be deployed. (The site is Chinese; API pages are generated from docstrings by mkdocstrings.)

## Training & Experiments

The training side is wired to slime: both the Search-R1-style pipeline (text special-token action space) and the SearchGym pipeline launch rollout training; scoring (`experiments/rewards.py`) is shared with online evaluation.

```bash
# Build the slime training env (CUDA toolchain, sglang, Megatron, slime).
# Full walkthrough: docs/infra.zh-CN.md §3. Re-runs are safe (marker files).
BASE_DIR=/path/to/base CONDA_INIT=/path/to/conda.sh bash infra/build_slime_env.sh
bash infra/bootstrap_data.sh

# Smoke run (2 GRPO iterations, no checkpoints)
python experiments/train.py --smoke --base $BASE_DIR \
    --model $BASE_DIR/models/Qwen2.5-3B --num-gpus 1 --conda-init $CONDA_INIT
```

**Trace output in training**: training traces are emitted at **100% (no sampling)** — backward passes need every trajectory. Set `TRACE_OUTPUT_DIR` before any large run: each process writes its own `traces_pid{pid}.jsonl` (ray workers must not share one file). Without it, traces fall back to the logger and end up in ray logs, which reach GB scale on a full run. Serving-side traces are different: sampled by `SHADOW_SAMPLING_RATE`, and capped per line (default 8 MB, three-stage truncation) because they are a side product that must never hurt the request path.

## Extending the Framework

**Search engine** — subclass `BaseSearchEngine` and implement `_search`; **crawl engine** — implement `_extract`. The base class's `search`/`extract` are the final entry points and provide retry + circuit-breaking automatically. Keep a long-lived `AsyncClient` (released in `close()`), and pass keyword-only `timeout` / `transport` / `retry_policy` / `breaker_registry` / `allow_private_urls`. Declare `requires_public_urls = False` for offline, trusted corpora (e.g. Meilisearch) to opt out of SSRF validation.

**Node** — subclass `BaseNode`, implement `async forward(payload) -> payload`. Judgment lives in nodes; `when(payload)` routing stays a pure, unit-testable function on the graph.

**Skill** — `Skill(name, description, parameters, handler, instructions)` fed to `SkillPolicyNode`. Sources: local definition, `python_sandbox_skill()`, or `MCPServer.discover_skills()`. Progressive disclosure keeps the declaration in context and injects instructions only on invocation.

**Config provider** — implement the provider interface and plug it into `get_config`.

**Versioning rules** — SemVer; breaking changes are called out in the GitHub Release notes and get a version bump. Trace schema v1 only adds fields; structural changes must bump `schema_version`, and old readers must fail explicitly.

## Project Layout

```
search-harness/
├── src/search_harness/            # framework core (shipped in the wheel)
│   ├── graph/                     #   Graph / Runner / rollout / Graph DSL / forks / replay / shadow / trace I/O / training bridge
│   ├── llm/                       #   BaseClient + ChatCompletionsClient (raw HTTP + SSE) + recording + schemas + latest_reminder
│   ├── engines/                   #   search (Brave/DeepSeek/Meilisearch/mock) and crawl (Jina/Firecrawl/DeepSeek/Meilisearch)
│   ├── nodes/                     #   reasoning (intent/reflect/answer), tools (search/fetch), context
│   ├── config/                    #   get_config (pluggable provider, hot reload) / get_env (secrets)
│   ├── rl/                        #   reward functions + RewardCache
│   ├── runtime/                   #   resilience (retry/circuit breaker) + metrics + lifecycle + urls
│   ├── skills/                    #   Skill nodes + sandbox (subprocess/rlimits) + MCP adapter
│   ├── pipelines.py               #   default agentic-search graph + benchmark prompts
│   ├── cli.py                     #   CLI entry point (simple rewrite→search→answer with DeepSeek Search; --input/--model/--debug)
│   └── server.py                  #   serving entry point (FastAPI + SSE + /metrics)
├── experiments/                   # research layer (in-repo, not shipped in the wheel)
│   ├── baselines/search_r1/       #   Search-R1-style baseline
│   ├── searchgym_pipeline/        #   SearchGym data pipeline orchestration
│   ├── rewards.py / eval.py       #   shared scoring (training + serving)
│   ├── opsd.py / prepare_*.py     #   offline data preparation
│   ├── slime_generate*.py         #   slime custom generate adapters
│   └── train.py                   #   slime training launcher
├── infra/                         # env build / data bootstrap / pinned env snapshot
├── scripts/env.py                 # .env ⇄ .env.example
├── tests/                         # unit + e2e (real uvicorn subprocess)
├── docs/ + mkdocs.yml             # documentation site (mkdocs-material + mkdocstrings)
└── .github/                       # CI matrix (3.10–3.12) + dependabot
```

## Release Process

1. Bump `version` in `pyproject.toml` and prepare the release notes for this version.
2. Merge `dev` into `main` (`git merge --squash dev` keeps `main` as one summary commit while `dev` retains the full history).
3. Tag and push:

   ```bash
   git tag -a v0.X.Y -m "0.X.Y: <one-line summary>"
   git push origin v0.X.Y
   ```
