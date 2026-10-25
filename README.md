# SearchHarness: "Train as You Serve, Serve as You Train" — an Agentic Search Framework

[中文](README.zh-CN.md)

## Table of Contents

- [Motivation](#motivation)
- [Design Philosophy](#design-philosophy)
  - [Core Idea: Train as You Serve, Serve as You Train](#core-idea-train-as-you-serve-serve-as-you-train)
  - [Core Features](#core-features)
- [Developer Guide](#developer-guide)
  - [Setup](#setup)
  - [Keeping Secrets Out of Git](#keeping-secrets-out-of-git)
  - [Experiments & Training](#experiments--training)
  - [Tests](#tests)
- [Project Layout](#project-layout)

## Motivation

**Research side: every lab keeps reinventing the wheel.**

Search agents are one of the hottest fields right now — paper after paper, each carrying its own training framework, its own loop implementation, its own scoring code. Want to reproduce one? Spend two weeks first deciphering someone else's engineering. Want to compare two? The baselines often stand on two incompatible codebases — **you cannot tell whether the difference comes from the method or from the implementation**. Innovation time, mostly spent on wheels.

SearchHarness ends this with a unified Graph executor: the best baselines converge into one repository — the same engines, the same graph, the same scoring, so **comparisons between methods are clean for the first time**. Reproduction becomes configuration, comparison becomes switching, innovation becomes addition; every converged paper means the next researcher sets up one less environment. That is the virtuous cycle.

**App side: most people are not training at all.**

More teams just want a working search app — maybe a single LLM call and a search backend; their real moat is their private tooling: internal search, domain knowledge bases, business systems. Through the MCP and Skill layers, those tools are absorbed seamlessly — one Skill declaration turns a private tool into an action the Agent can invoke. One framework: launch a service today, run experiments tomorrow, plug in training the day after — no need to switch foundations.

**Two forces meet in the same Graph**: researchers gain real tools and real data, builders gain frontier methods — that is what SearchHarness exists to carry.

## Design Philosophy

### Core Idea: Train as You Serve, Serve as You Train

SearchHarness brings the **training** and **serving** of search agents into one framework:

- **Serve**: the Agent goes live, facing real users — every interaction naturally sediments into a complete trajectory with per-call LLM records
- **Collect**: online trajectories become a unified data asset — SFT data, preference pairs, automated scoring, human annotation and evaluation all derive from the same trajectories
- **Train**: the same graph executor runs grouped rollouts, plugs in reward functions, updates the policy
- **Deploy**: the trained checkpoint replaces the LLM call sites, the Agent returns to service, and the next cycle begins

Any developer can build on it — swap LLM backends (vLLM / SGLang / any OpenAI-compatible endpoint), swap search engines, define custom nodes and skills — while the training and serving sides always share the same engines, the same graph executor, and the same scoring code. That is "train as you serve, serve as you train."

### Core Features

#### Two Forms

Training rollouts and serving execution are, at heart, the same sequence of actions: the same graph, the same nodes, the same engines. Put them in two codebases and drift is only a matter of time — prompts edited separately, loop logic quietly forking. SearchHarness keeps the execution logic in exactly one place: start an SSE service with it, embed it in Python for batch rollouts with it — different wrappers, one core. The graph you ran experiments on yesterday is the graph serving users today.

**Training mode** (embed in Python, run rollouts)

```python
import asyncio

from search_harness.graph import Runner

from search_harness.pipelines import (
    build_agentic_search_graph,
    default_client,
    default_search,
    default_crawl,
)

async def main():
    client = default_client()
    graph = build_agentic_search_graph(client, default_search(), default_crawl())
    trajectory = await Runner(graph, max_iters=15).run({"query": "What are Geoffrey Hinton's most important contributions to deep learning?"})
    print(trajectory.final_payload["answer"])
    print([s.node for s in trajectory.steps])      # node trajectory
    print(len(trajectory.llm_calls))               # per-call LLM records
    await client.close()

asyncio.run(main())
```

**Serving mode** (start an SSE service)

```bash
uvicorn search_harness.server:app --port 8000
```

```bash
curl -N -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the weather in Shanghai today?"}'
# → SSE: chunks stream the answer, a done event carries trajectory metadata (steps/rounds/termination)
```

#### Swapping Backends = Changing Config

**The protocol is the interface** — depend on the wire protocol, not any SDK.

There is one de facto industry standard for LLM serving: vLLM, SGLang, Ollama, and every vendor expose OpenAI-compatible endpoints. The most stable abstraction is therefore not an SDK but the wire protocol itself. SearchHarness's client is hand-written raw HTTP + SSE — zero dependencies, fully transparent, trivial to customize; search and page-fetching follow the same pattern, each with an abstract base class and vendors plugging in as providers. Pointing at your own model is a `base_url` change; swapping a search engine is implementing one interface. Business logic never learns who the provider is.

#### The Graph: the Only Orchestration Primitive

**Intelligence belongs to nodes, routing belongs to the graph**

An agent application is, at heart, a conditional control flow: when to search, when to reflect, when to answer. Rather than writing a bespoke loop for every agent, make the loop itself the primitive: nodes + conditional edges + priority routing, with `max_iters` as the guardrail. Structured pipelines and free agentic loops (the LLM picking its own tools) are two ways of drawing the same primitive. One deliberate division of labor keeps it simple: judgment lives in nodes (decisions are made there, business fields produced there), `when(payload)` stays a pure, unit-testable function on the graph. Changing a product flow means changing the graph, not the framework.

```python
graph = Graph()
graph.add_node("intent", IntentNode(client))
graph.add_edge("intent", "search", when=lambda p: p["need_search"], priority=1)  # conditional edge
graph.add_edge("intent", "answer")                                              # unconditional fallback
graph.add_edge("reflect", "search", when=lambda p: p["action"] == "search")     # loop edge
graph.set_entry("intent")
```

- **Routing semantics**: after a node completes, outgoing edges are evaluated by descending `priority`; the first edge whose `when(payload)` is true (or with no `when`) wins; no matching edge means natural termination
- **Loop protection**: `Runner(graph, max_iters=N)` as the backstop — truncated trajectories carry `terminated=False` (distinguishing natural termination from truncation, useful for RL data filtering)
- **`_meta`**: the Runner injects execution context (current node / step count) every step, readable by both routing and nodes
- **Failure is state**: environment errors (search exceptions / empty results) are written into the payload (`search_error` / `search_empty`) rather than raised — the trajectory completes, and the policy can learn to cope with failure

#### Trajectories: Training Data by Birth

**Observability by construction** — trajectories are not collected after the fact; they are a byproduct of execution.

Most frameworks bolt "LLM call recording" on afterwards — middleware, loggers, yet another collection script. SearchHarness makes observation a native product of the executor: every payload transition is recorded automatically; the full request and response of every LLM call is filed into the trajectory — with concurrent rollouts sharing one client, attribution is guaranteed by contextvars, never cross-wired. Grouped rollout lines up with GRPO's group structure, reward functions are pure functions over trajectories, and switching the scoring strategy means swapping one function. The training side receives ready-made data; the "write another recorder" task no longer exists.

```python
trajectory.steps        # [(node, payload, latency_ms), ...]
trajectory.llm_calls    # [(request_body, response_body), ...] — every LLM call (streaming included as chunk lists)
trajectory.terminated   # True = natural end / False = max_iters truncation
```

- **Concurrent attribution**: when multiple rollouts share one client, calls are attributed to their trajectory via contextvars (concurrency-safe, locked in by tests)
- **Recorder hook**: `ChatCompletionsClient(..., recorder=fn)` fires synchronously after every call (jsonl export / PRM scoring)
- **Grouped rollout**: `rollout(graph, payloads, n_per_prompt=G)` returns trajectories grouped by prompt — matching GRPO's group structure
- **Raw preservation**: `ChatResponse.raw` keeps the complete original response (logprobs included) for training-side recomputation

#### Tools: One Declaration Away

**The action space belongs to the node; the assembly is yours**

Private tooling comes in every shape: a piece of local code, a remote MCP service, an internal search system. They all fold into a single Skill declaration — name, description, parameters, implementation, instructions — and the action space then belongs to the node, with graph wiring left to the user's discretion. Context budgets stay under control: progressive disclosure keeps the declaration always in context and loads the detailed instructions only when the skill is invoked; the code sandbox is use-and-destroy with a concurrency cap, so every call is a clean (state, action) transition — which matters for RL reproducibility.

```python
skill = Skill(name="run_python", description="...", parameters={...},
              handler=..., instructions="...")      # progressive disclosure: description always in context,
policy = SkillPolicyNode(client, skills=[skill])    # instructions injected on invocation
```

- Three skill sources: define locally / `python_sandbox_skill()` (sandboxed execution) / `MCPServer.discover_skills()` (MCP discovery)
- The action space belongs to the **node**; how the graph is wired is the user's freedom

#### Training and Serving, One Ruler

The most insidious pitfall in agentic RL is scoring inconsistency between training and serving: two versions of the reward function, two sets of evaluation logic — the model can learn to please the training scorer instead of the user. SearchHarness's answer is layered identity: the scoring layer is one codebase (serving both the harness-native path and the slime training path), the engine layer is one set of implementations, the wire protocol is one convention; the orchestration layer is a deliberate dual implementation under slime's TITO constraint, and that boundary is documented explicitly. What the model learns in training is measured with the same ruler in serving.

Three layers of consistency:

| Layer | Status |
|----|------|
| Scoring (EM/F1/format rewards) | ✅ Shared — `experiments/rewards.py` serves both the harness-native path and the slime training path |
| Engines (search/crawl/LLM client) | ✅ Shared — training rollouts and online serving use the same engine implementations |
| Orchestration (agent loop) | ⚠️ Deliberately dual — training uses slime's native generate function (a trade-off under the TITO constraint), serving uses Graph/Runner |

## Developer Guide

### Documentation & Production

Full docs: `mkdocs serve` or the published site (`docs/` → GitHub Pages, see docs/releases.md). Highlights:

- [Production deployment](docs/production.md) — gateway responsibilities (auth/rate-limit/TLS), env vars, trace collection, graceful shutdown, sandbox boundaries
- [Observability](docs/observability.md) — trace schema & migration policy, `/metrics` list, retry/circuit-breaker semantics
- [Releases](docs/releases.md) — SemVer + Keep a Changelog, breaking changes (0.1.0 → 0.2.0)

### Setup

#### Installation

```bash
pip install -e ".[experiments,server]"   # framework + experiment deps + server deps
# optional extras: mcp (MCP adapter), dev (pytest)
```

#### Configuration

```bash
cp .env.example .env        # or: python3 scripts/env.py from-example
# fill in DEEPSEEK_API_KEY / SEARCHAPI_IO_API_KEY etc.
```

Two entry points for configuration:

| Entry point | Use | Properties |
|------|------|------|
| `get_config(key)` | non-sensitive config | pluggable provider underneath (YamlProvider included), `reload()` hot reload, read at graph runtime |
| `get_env(key)` | secrets | reads environment variables (supplied by .env), stable per process |

### Keeping Secrets Out of Git

Secrets live apart from code: `.env` is never committed; `.env.example` is the committed key manifest.

```bash
python3 scripts/env.py from-example          # init .env on a new machine (refuses to overwrite existing secrets)
python3 scripts/env.py to-example            # sync the key manifest after config changes
```

### Experiments & Training

The training side is wired up with slime: both the Search-R1-style pipeline (text special-token action space) and the SearchGym data pipeline can launch rollout training directly; training data is prepared in one step, and rewards share one codebase with online evaluation.

Full details on environment build and data bootstrap: **[INFRA.zh-CN.md](INFRA.zh-CN.md)** (in Chinese).

### Tests

```bash
pip install -e ".[dev,experiments]"
python3 -m pytest tests/
```

All tests run offline (the LLM side is simulated with `httpx.MockTransport`), covering: graph routing and truncation semantics, concurrent call attribution, environment failure handling, config hot reload, skill progressive disclosure, MCP integration (real subprocess server), the sandbox concurrency cap, and the server SSE flow end to end.

## Project Layout

```
search-harness/
├── src/search_harness/          # framework core (shipped in the wheel)
│   ├── graph/                   #   graph primitives: Graph / Runner / trajectories / grouped rollout
│   ├── llm/                     #   BaseClient + ChatCompletionsClient (raw POST + SSE) + schemas
│   ├── engines/                 #   search/ and crawl/ backend implementations
│   ├── nodes/                   #   reasoning (intent/reflect/answer) and tools (search/fetch)
│   ├── config/                  #   get_config (pluggable provider, hot reload) / get_env (secrets)
│   ├── skills.py                #   Skill / SkillPolicyNode / SkillNode (node-level action spaces)
│   ├── sandbox.py               #   PythonSandbox (subprocess + concurrency cap + timeout)
│   ├── mcp.py                   #   MCPServer: MCP tools → Skill
│   ├── rl/                      #   RewardFunction / RewardSum
│   ├── pipelines.py             #   standard agentic search graph assembly + benchmark prompts
│   └── server.py                #   serving-mode entrypoint (FastAPI + SSE)
├── experiments/                 # research layer (in-repo, not shipped in the wheel)
│   ├── baselines/search_r1/     #   Search-R1-style baseline (text special-token action space)
│   ├── searchgym_pipeline/      #   SearchGym data pipeline orchestration
│   ├── rewards.py               #   trajectory-level rewards (EM/F1/format), shared by training and serving
│   ├── opsd.py / prepare_*.py   #   offline data preparation
│   ├── slime_generate*.py       #   slime custom generate adapters
│   └── train.py                 #   slime training launcher
├── infra/                       # infrastructure scripts (env build / data bootstrap)
├── scripts/env.py               # .env ⇄ .env.example conversion
└── tests/                       # test suite
```
