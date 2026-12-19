# SearchHarness: "Train as You Serve, Serve as You Train" — an Agentic Search Framework

[中文](README.zh-CN.md)

One graph executor, one scoring layer, one trajectory format — for serving, experiments, and RL training of search agents.

Search agents answer questions by searching and reading the web. SearchHarness is the execution core they share across serving, experiments and training.

## Why this exists

Search-agent research has a reproducibility problem that is mostly engineering. A baseline is not a method but a codebase: prompt wording, retry behavior, truncation policy, evidence rendering and scoring ship together, so comparing two papers usually compares two implementations. Training and serving are written twice, and drift between them quietly turns the model toward the training scorer. Trajectories are collected after the fact, so the fields training needs are exactly the ones nobody recorded.

There is a second audience with the opposite problem. Most teams are not training at all; they want a working search app, and their real moat is private tooling. They need a way to turn internal search, knowledge bases and business systems into actions an agent can call.

Both audiences need the same thing: one execution core that can serve, collect and train.

## The idea

Serving, experimentation and training are the same sequence of actions at different scales. One core, four lives:

- **Serve.** Real requests run through the graph; each interaction can become a complete trajectory.
- **Collect.** Those trajectories are the data asset — scoring, offline analysis and training all consume them.
- **Train.** Grouped rollouts use the same graph semantics, engines and scoring code.
- **Deploy.** The trained checkpoint replaces the model endpoint; the graph, tools and ruler stay put.

Shared on purpose: the wire protocol, engines, scoring layer, trace format. The training integration adds one adapter boundary; how it is drawn, and what it costs, is part of the design notes.

## Design in five lines

- **Protocols, not SDKs.** Any OpenAI-compatible endpoint; hand-written HTTP + SSE; search and page fetching behind one interface each.
- **The loop is an object.** Judgment lives in nodes, routing lives in the graph; `max_iters` is the only guardrail, and failures become state instead of exceptions.
- **Observation by construction.** Every step and every model call is recorded with attribution; replay and shadow experiments follow from it.
- **One ruler.** Training and serving share scoring and engines; the same code measures both.
- **Production behavior in the core.** Retry, circuit breaking, URL validation, shutdown and metrics are defaults, not deployment patches.

The [design notes](DESIGN.zh-CN.md) walk through each choice, its rationale and its cost — plus the training and application integrations, in Chinese.

## Shape of the system

```text
┌──────────────────────────────────────────────────────────┐
│ Interface        SSE service · Python library · MCP      │
├──────────────────────────────────────────────────────────┤
│ Orchestration    Graph / Runner · training adapters      │
├──────────────────────────────────────────────────────────┤
│ Capability       LLM client · search · crawl · skills    │
├──────────────────────────────────────────────────────────┤
│ Data             trajectories · replay / forks · rewards │
├──────────────────────────────────────────────────────────┤
│ Training         Megatron + SGLang (via slime)           │
└──────────────────────────────────────────────────────────┘
```

Two wrappers around one core — an SSE service and a Python library — with interchangeable providers for model, search, crawl and tools; trajectories, replay and rewards underneath; Megatron + SGLang via slime at the bottom.

## Try the CLI

```bash
pip install -e .
export HARNESS_LLM_API_KEY="<your DeepSeek API key>"   # used by LLM + DeepSeek Search

search-harness --input "What's the latest news in Shanghai today?"
search-harness --input '{"messages": [
  {"role": "user", "content": "Who wrote One Hundred Years of Solitude?"},
  {"role": "assistant", "content": "Gabriel García Márquez."},
  {"role": "user", "content": "What are his other major works?"}
]}'
search-harness --input "..." --debug   # per-stage timings on stderr
```

The CLI runs the lightweight `rewrite → search → answer` graph with `deepseek-flash` by default (override with `--model`), DeepSeek Search, thinking disabled and `latest_reminder` enabled. `python -m search_harness ...` is equivalent if the console script is not installed. See the [quickstart](docs/quickstart.md) for input formats and details (Chinese).

## Status

- One offline test suite with a coverage gate, CI on Python 3.10–3.12, and a real-process e2e for shutdown and SSE.
- Implemented methods: GRPO, a Search-R1-style baseline, the SearchGym pipeline and agent, and OPSD v1/v2.
- **Not yet:** no large-scale training results; the orchestration seam remains; one trainer is integrated; the sandbox is not a security boundary. The full list lives in the [design notes](DESIGN.zh-CN.md).

## Start here

- [Design notes](DESIGN.zh-CN.md) — the long story: pain points, five design choices (with code), training and application integrations, shadow experiments, limitations, roadmap (Chinese)
- [Development Guide](docs/development.md) — installation, tests, CI, extension points, release process
- [Quickstart](docs/quickstart.md) — CLI, run the service, embed the library, sampling and replay (Chinese)
- [Production deployment](docs/production.md) — environment variables, gateway boundaries, shutdown, sandbox (Chinese)
- [Observability](docs/observability.md) — trace schema and migration policy, metric names, retry/breaker semantics (Chinese)
- [Releases](docs/releases.md) — SemVer, changelog policy, breaking changes
- Training environment: [infra.zh-CN.md](docs/infra.zh-CN.md) (Chinese)
