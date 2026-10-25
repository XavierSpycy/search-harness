# SearchHarness："训练即服务，服务即训练"的 Agentic Search 框架

[English](README.md)

## 目录

- [动机](#动机)
- [设计哲学](#设计哲学)
  - [核心理念：训练即服务、服务即训练](#核心理念训练即服务服务即训练)
  - [核心特性](#核心特性)
- [开发指南](#开发指南)
  - [环境准备](#环境准备)
  - [环境变量脱敏](#环境变量脱敏)
  - [实验与训练](#实验与训练)
  - [测试](#测试)
- [项目结构](#项目结构)

## 动机

**研究侧：每一个实验室都在重复造轮子。** 

搜索 Agent 是当下最热的赛道之一——论文一篇接一篇，但每一篇都带着自己的训练框架、自己的循环实现、自己的评分代码。

想复现？先花两周读懂别人的工程；想对比？两个 baseline 往往站在两个互不兼容的代码底座上——**差异到底是方法带来的，还是实现带来的，说不清**。创新的时间，大半耗在了轮子上。

SearchHarness 用统一的 Graph 执行器终结这件事：优质论文的 baseline 收敛进同一个仓库——同样的引擎、同样的图、同样的打分，**方法之间的对比第一次是干净的**。复现变成配置，对比变成切换，创新变成加法；每收敛一篇新工作，下一个研究者就少搭一次环境。这是良性循环。

**应用侧：大多数人其实不训练。**

更多的团队想要的只是一个可用的搜索 App——也许只有一次 LLM 调用、一个搜索后端；他们真正的壁垒，是手里的私有工具：内部搜索、领域知识库、业务系统。

通过 MCP 与 Skill 层，这些工具被无缝吸纳进来——一个 Skill 声明，私有工具就变成 Agent 可调用的动作。同一套框架：今天起服务，明天做实验，后天接训练，不需要换底座。

**两股力量在同一个 Graph 里相遇**：研究者拿到真实工具与真实数据，应用者拿到前沿方法——于是就有了 SearchHarness。

## 设计哲学

### 核心理念：训练即服务、服务即训练

SearchHarness 把搜索 Agent 的**训练**与**服务**收进同一套框架：

- **服务**：Agent 直接上线，面对真实用户——每一次用户交互，都天然沉淀为一条带逐次 LLM 调用的完整 trajectory
- **采集**：线上 trajectory 沉淀为统一的数据资产——构造 SFT 数据与偏好对、自动化打分、人工标注与评测，都基于同一份轨迹
- **训练**：同一套图执行器跑分组 rollout、挂奖励函数、做策略更新
- **部署**：训练出的 checkpoint 换掉 LLM 调用处，Agent 回到服务，进入下一轮循环

任何开发者都可以基于它做二次开发——换 LLM 后端（vLLM / SGLang / 任意 OpenAI 兼容端点）、换搜索引擎、自定义节点与技能——训练与服务两侧始终共享同一套引擎、图执行器与打分代码。这就是"训练即服务，服务即训练"。

### 核心特性

#### 两种形态

训练 rollout 与服务执行，本质上是同一个动作序列：同一张图、同样的节点、同样的引擎。把两者放进两个代码库，漂移只是时间问题——prompt 各改各的，循环逻辑悄悄分叉。SearchHarness 让执行逻辑只存在一份：起 SSE 流式服务是它，嵌入 Python 做批量 rollout 也是它，包装不同，核心同源。昨天跑实验的图，就是今天线上跑的图。

**训练模式**（嵌入 Python，跑 rollout）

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
    trajectory = await Runner(graph, max_iters=15).run({"query": "Geoffrey Hinton 对深度学习最重要的贡献是什么？"})
    print(trajectory.final_payload["answer"])
    print([s.node for s in trajectory.steps])      # 节点轨迹
    print(len(trajectory.llm_calls))               # 逐次 LLM 调用记录
    await client.close()

asyncio.run(main())
```

**服务模式**（起 SSE 服务）

```bash
uvicorn search_harness.server:app --port 8000
```

```bash
curl -N -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "上海今天天气怎么样"}'
# → SSE：chunk 事件流式推送答案，done 事件携带轨迹元数据（steps/轮数/终止状态）
```

#### 换后端 = 改配置

**协议即接口**——依赖 wire 协议，而非任何 SDK。

LLM 服务有一个行业事实标准：vLLM、SGLang、Ollama、各家厂商，全部暴露 OpenAI 兼容端点。这意味着最稳的抽象不是某个 SDK，而是 wire 协议本身。SearchHarness 的客户端因此是手写的 raw HTTP + SSE——换来零依赖、完全透明、想改什么改什么；搜索与正文抓取同理，各自一个抽象基类，供应商以插件身份接入。接自己的模型改一个 `base_url`，换一个搜索引擎实现一个接口，业务逻辑不感知底层是谁。

#### 图：唯一的编排原语

**智能属于节点，路由属于图**

Agent 应用的本质是一个有条件的控制流：什么时候搜索、什么时候反思、什么时候回答。与其为每个 Agent 写一个专用循环，不如把循环本身做成原语：节点 + 条件边 + 优先级路由，`max_iters` 兜底。结构化管线和自由 agentic 循环（LLM 自己选工具）是同一种原语的两种构图。一个刻意的分工让这套原语保持简单：判断逻辑写在节点里、产出生意字段，`when(payload)` 保持纯函数、可单测。产品流程的调整是改图，不是改框架。

```python
graph = Graph()
graph.add_node("intent", IntentNode(client))
graph.add_edge("intent", "search", when=lambda p: p["need_search"], priority=1)  # 条件边
graph.add_edge("intent", "answer")                                              # 无条件兜底
graph.add_edge("reflect", "search", when=lambda p: p["action"] == "search")     # 循环边
graph.set_entry("intent")
```

- **路由语义**：节点执行完，按 `priority` 降序评估出边，第一条 `when(payload)` 为真（或无 `when`）者胜出；无匹配出边即自然终止
- **循环保护**：`Runner(graph, max_iters=N)` 兜底，截断时轨迹 `terminated=False`（区分自然终止与截断，对 RL 过滤数据有用）
- **`_meta`**：Runner 每步注入执行上下文（当前节点/步数），路由与节点均可读取
- **失败即状态**：环境异常（搜索报错/空结果）写入 payload（`search_error`/`search_empty`）而非抛异常——轨迹照常完成，策略可学习应对失败

#### 轨迹：生来就是训练数据

**观测内建**——轨迹不是事后采集，而是执行的副产物。

多数框架把"记录 LLM 调用"做成事后补丁——中间件、日志器、再写一个采集脚本。SearchHarness 把观测做成执行器的原生产物：每一步的 payload 转移自动记录；每一次 LLM 调用的完整请求与响应自动归入轨迹——多 rollout 共享一个 client 时，并发归因由 contextvar 保证，不会串轨。分组 rollout 的结构与 GRPO 的 group 天然对齐，奖励函数是轨迹的事后函数，换打分策略只换一个函数。训练侧拿到的是现成数据，"再写一个记录器"这个任务不存在了。

```python
trajectory.steps        # [(node, payload, latency_ms), ...]
trajectory.llm_calls    # [(request_body, response_body), ...] —— 每次 LLM 调用（含流式 chunk 列表）
trajectory.terminated   # True=自然终止 / False=max_iters 截断
```

- **并发归因**：多 rollout 共享一个 client 时，调用通过 contextvar 归因到所属轨迹（并发安全，有测试锁定）
- **recorder 钩子**：`ChatCompletionsClient(..., recorder=fn)`，每次调用完成后同步触发（写 jsonl / PRM 打分）
- **分组 rollout**：`rollout(graph, payloads, n_per_prompt=G)` 返回按 prompt 分组的轨迹——与 GRPO 的 group 结构天然对齐
- **raw 保留**：`ChatResponse.raw` 含完整原始响应（logprobs 等），满足训练侧重算需求

#### 工具：一个声明接进来

**动作空间属于节点，组装属于你**

不同团队的私有工具形态各异：一段本地代码、一个远程 MCP 服务、一个内部搜索系统。它们被统一为一个 Skill 声明——名字、描述、参数、实现、说明——动作空间随之属于节点，图怎么连由使用方决定。上下文预算因此可控：渐进式披露让声明常驻上下文，详细说明只在被调用时注入；代码沙盒用后即毁、并发受限，每次调用都是一次干净的 (state, action) 转移——这对 RL 环境的可复现性至关重要。

```python
skill = Skill(name="run_python", description="...", parameters={...},
              handler=..., instructions="...")      # 渐进式披露：description 常驻，instructions 按需注入
policy = SkillPolicyNode(client, skills=[skill])    # 节点绑定动作空间（自动生成 tools）
```

- 三种 skill 来源：本地定义 / `python_sandbox_skill()`（沙盒执行）/ `MCPServer.discover_skills()`（MCP 发现）
- 动作空间属于**节点**，图怎么连是使用方的自由

#### 训练与服务，同一把尺子

Agentic RL 最隐蔽的坑，是训练时和服务时的评分不一致：奖励函数两个版本、评估逻辑各写一套，模型可能学会了讨好训练评分器而非服务好用户。SearchHarness 的答案是分层同源：打分层是同一份代码（同时服务 harness 原生路径与 slime 训练路径），引擎层是同一批实现，wire 协议是同一个约定；编排层受 slime 的 TITO 约束是有意的双实现，但这一边界是显式记录在案的。训练中学到的行为，在服务里用同一把尺子衡量。

三个层次的一致性保证：

| 层 | 状态 |
|----|------|
| 打分层（EM/F1/格式奖励） | ✅ 同源——`experiments/rewards.py` 同时服务 harness 原生路径与 slime 训练路径 |
| 引擎层（search/crawl/LLM client） | ✅ 同源——训练 rollout 与线上服务共用同一批引擎实现 |
| 编排层（agent 循环） | ⚠️ 有意双实现——训练侧为 slime 原生 generate 函数（TITO 约束下的取舍），服务侧为 Graph/Runner |

## 开发指南

### 文档与生产部署

完整文档：`mkdocs serve` 或发布站点（`docs/` → GitHub Pages，见 docs/releases.md）。要点：

- [生产部署](docs/production.md) — 网关职责（鉴权/限流/TLS）、环境变量、trace 采集、优雅关闭、sandbox 边界
- [可观测性](docs/observability.md) — trace schema 与迁移政策、`/metrics` 清单、重试/熔断语义
- [发布与版本](docs/releases.md) — SemVer + Keep a Changelog、Breaking 变更（0.1.0 → 0.2.0）

### 环境准备

#### 安装

```bash
pip install -e ".[experiments,server]"   # 框架 + 实验依赖 + 服务依赖
# 可选 extra：mcp（MCP 适配）、dev（pytest）
```

#### 配置

```bash
cp .env.example .env        # 或 python3 scripts/env.py from-example
# 填入 DEEPSEEK_API_KEY / SEARCHAPI_IO_API_KEY 等
```

配置读取的两个入口：

| 入口 | 用途 | 特性 |
|------|------|------|
| `get_config(key)` | 非敏感配置 | 底层 provider 可替换（YamlProvider 已实现），`reload()` 热更新，图运行时实时读取 |
| `get_env(key)` | 密钥 | 读环境变量（.env 供给），进程级稳定 |

### 环境变量脱敏

密钥与代码分离：`.env` 永不入库，`.env.example` 是提交的 key 清单。

```bash
python3 scripts/env.py from-example          # 新机器初始化 .env（拒绝覆盖已有密钥）
python3 scripts/env.py to-example            # 配置变更后同步 key 清单
```

### 实验与训练

训练侧与 slime 已打通：Search-R1 风格（文本特殊 token 动作空间）与 SearchGym 数据管线两条路径都可以直接启动 rollout 训练；训练数据一键准备，奖励与评估共用同一套代码。

环境构建与数据引导的完整细节见 **[INFRA.zh-CN.md](INFRA.zh-CN.md)**。

### 测试

```bash
pip install -e ".[dev,experiments]"
python3 -m pytest tests/
```

测试全离线（LLM 侧用 `httpx.MockTransport` 仿真），覆盖：图路由与截断语义、并发调用归因、环境失败处理、配置热更新、skill 渐进式披露、MCP 集成（真实子进程服务端）、沙盒并发上限、服务 SSE 全流程。

## 项目结构

```
search-harness/
├── src/search_harness/          # 框架本体（随 wheel 分发）
│   ├── graph/                   #   图原语：Graph / Runner / 轨迹 / 分组 rollout
│   ├── llm/                     #   BaseClient + ChatCompletionsClient（raw POST + SSE）+ schemas
│   ├── engines/                 #   search/ 与 crawl/ 的后端实现
│   ├── nodes/                   #   reasoning（intent/reflect/answer）与 tools（search/fetch）
│   ├── config/                  #   get_config（可插拔 provider，热更新）/ get_env（secrets）
│   ├── skills.py                #   Skill / SkillPolicyNode / SkillNode（节点级动作空间）
│   ├── sandbox.py               #   PythonSandbox（subprocess + 并发上限 + 超时）
│   ├── mcp.py                   #   MCPServer：MCP tools → Skill
│   ├── rl/                      #   RewardFunction / RewardSum
│   ├── pipelines.py             #   标准 agentic search 图组装 + 基准 prompt 集
│   └── server.py                #   服务模式入口（FastAPI + SSE）
├── experiments/                 # 研究层（仓库内使用，不进 wheel）
│   ├── baselines/search_r1/     #   Search-R1 风格基线（文本特殊 token 动作空间）
│   ├── searchgym_pipeline/      #   SearchGym 数据管线的编排实现
│   ├── rewards.py               #   轨迹级奖励（EM/F1/格式），训练与服务双用
│   ├── opsd.py / prepare_*.py   #   离线数据准备
│   ├── slime_generate*.py       #   slime custom generate 适配层
│   └── train.py                 #   slime 训练启动器
├── infra/                       # 基建脚本（环境构建 / 数据引导）
├── scripts/env.py               # .env 与 .env.example 互转
└── tests/                       # 测试套件
```
