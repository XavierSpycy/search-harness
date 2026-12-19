# 开发指南

[English](development.md) · [README](https://github.com/XavierSpycy/search-harness/blob/main/README.zh-CN.md)

日常开发、测试、扩展与发布 SearchHarness 的完整说明。设计理念（"为什么"）见 [DESIGN.zh-CN.md](https://github.com/XavierSpycy/search-harness/blob/main/DESIGN.zh-CN.md)；slime 训练环境搭建见 [infra.zh-CN.md](infra.zh-CN.md)。

## 目录

- [安装](#安装)
- [配置](#配置)
- [本地运行](#本地运行)
- [测试](#测试)
- [持续集成](#持续集成)
- [文档站点](#文档站点)
- [训练与实验](#训练与实验)
- [扩展框架](#扩展框架)
- [项目结构](#项目结构)
- [发布流程](#发布流程)

## 安装

Python **>= 3.10**。

| Extra | 用途 |
|---|---|
| `dev` | pytest、pytest-cov、ruff |
| `server` | FastAPI + uvicorn（服务模式） |
| `experiments` | numpy、datasets（数据管线、奖励脚本） |
| `mcp` | MCP 适配（`MCPServer.discover_skills`） |
| `docs` | mkdocs-material + mkdocstrings |

```bash
pip install -e ".[dev,server,experiments,mcp]"   # 完整开发环境
```

`slime` 刻意**不是** pip 依赖——训练环境由 `infra/build_slime_env.sh` 从源码构建（见 [infra.zh-CN.md](infra.zh-CN.md) §3）。

## 配置

两个入口，刻意分离：

| 入口 | 用途 | 特性 |
|---|---|---|
| `get_config(key)` | 非敏感配置 | 底层 provider 可替换（YamlProvider 已实现），`reload()` 热更新，图运行时实时读取 |
| `get_env(key)` | 密钥 | 读环境变量（.env 供给），进程级稳定 |

密钥与代码分离：`.env` 永不入库，`.env.example` 是提交的 key 清单。

```bash
python3 scripts/env.py from-example   # 新机器初始化 .env（拒绝覆盖已有密钥）
python3 scripts/env.py to-example     # 配置变更后同步 key 清单
```

测试**不依赖**你本机的 `.env`：`tests/conftest.py` 会注入 dummy key（`HARNESS_LLM_API_KEY`）。验证"缺 key 报错"契约的测试用 `monkeypatch` 显式覆盖。

## 本地运行

命令行单次执行：

```bash
pip install -e .   # 让当前环境生成 search-harness 入口
search-harness --input "帮我查一下今天的天气" --model deepseek-flash
# 未安装入口时等价：
python -m search_harness --input "帮我查一下今天的天气"
# 多轮对话 JSON：{"messages": [{"role": "user", "content": "..."}, ...]}
```

服务模式：

```bash
uvicorn search_harness.server:app --port 8000
```

| 端点 | 用途 |
|---|---|
| `POST /search` | SSE 流（`chunk` 事件 → 终止性 `done`/`error`）；可选 `benchmark`（hotpotqa/simpleqa/browsercomp）、`max_iters`（1–50） |
| `GET /health` | 存活检查 |
| `GET /metrics` | Prometheus 文本格式 |

请求体严格校验（`extra="forbid"`）。面向客户端的错误统一脱敏为通用摘要 + `error_id`，完整异常只进服务端日志。优雅关闭先 drain in-flight 请求（`HARNESS_SHUTDOWN_TIMEOUT`，默认 30s），再依次关闭 LLM/搜索/抓取连接。

Python 内嵌图执行（训练模式）的示例见[快速开始](quickstart.md)。

## 测试

```bash
pip install -e ".[dev,server,experiments,mcp]"
python3 -m pytest tests --cov=search_harness --cov-report=term-missing --cov-fail-under=90
ruff check src tests experiments
```

- **全程离线**：LLM 侧是 scripted `httpx.MockTransport`；搜索/抓取用 fake 或本地 Meilisearch fixture；不需要 API key、不访问网络。
- **e2e**（`tests/test_e2e.py`）启动真实 uvicorn 子进程（随机端口 + health 轮询），覆盖 in-process `TestClient` 覆盖不到的行为：真实 SIGTERM drain 路径、真实 SSE 传输、`/metrics` 抓取。刻意保持少量（约 5s）；uvicorn 优雅关闭后会 re-raise SIGTERM，退出码 -15 是预期行为。
- **覆盖率是 90% 硬门槛**（当前约 96%）。平台专用分支用 `# pragma: no cover`，不做假测试凑数。
- 测试环境确定性：autouse fixture 注入 dummy key、退避归零、熔断与指标注册表每个测试清零。

## 持续集成

`.github/workflows/ci.yml` 在每次 push / PR 时运行：

| Job | 强制项 |
|---|---|
| test | Python **3.10 / 3.11 / 3.12** 矩阵：`ruff check` + `pytest`（90% 覆盖率门槛） |
| docs | `mkdocs build --strict`（零警告） |

依赖由 dependabot 每周更新（目标分支 `dev`）。`mcp` 的 major 升级在 2.x API 迁移（`FastMCP` → `MCPServer`）完成前被忽略；`versioning-strategy: increase-if-necessary` 防止其他 major 约束被静默放宽。

## 文档站点

```bash
pip install -e ".[docs,server,mcp]"
mkdocs serve                 # 本地预览
mkdocs build --strict        # 与 CI 相同的检查
```

发布：`mkdocs gh-deploy --force` 重建 `gh-pages` 分支，然后在 **Settings → Pages → Source** 选 `gh-pages`。Pages 无法直接服务 main 上的 MkDocs 源码——必须部署构建产物。（站点为中文；API 页由 mkdocstrings 从 docstring 生成。）

## 训练与实验

训练侧与 slime 已打通：Search-R1 风格管线（文本特殊 token 动作空间）与 SearchGym 管线都可直接启动 rollout 训练；打分层（`experiments/rewards.py`）与线上评估共用同一份代码。

```bash
# 构建 slime 训练环境（CUDA 工具链 / sglang / Megatron / slime）。
# 完整走查见 docs/infra.zh-CN.md §3；重跑安全（marker 断点续建）。
BASE_DIR=/path/to/base CONDA_INIT=/path/to/conda.sh bash infra/build_slime_env.sh
bash infra/bootstrap_data.sh

# 冒烟（2 个 GRPO iteration，不存 checkpoint）
python experiments/train.py --smoke --base $BASE_DIR \
    --model $BASE_DIR/models/Qwen2.5-3B --num-gpus 1 --conda-init $CONDA_INIT
```

**训练侧 trace**：**100% 全量发射（不采样）**——反向传播需要每一条轨迹。大规模训练前务必设置 `TRACE_OUTPUT_DIR`：每进程写独立 `traces_pid{pid}.jsonl`（ray worker 禁止共享同一文件）。未设置时退回 logger，trace 会进 ray 日志，full run 可达 GB 级。服务侧 trace 不同：按 `SHADOW_SAMPLING_RATE` 采样，且单行有大小上限（默认 8MB，三级截断）——它是绝不拖垮请求路径的旁路产物。

## 扩展框架

**搜索引擎** —— 继承 `BaseSearchEngine` 实现 `_search`；**抓取引擎** ——实现 `_extract`。基类的 `search`/`extract` 是最终入口，自动获得重试 + 熔断。持有长生命周期 `AsyncClient`（在 `close()` 释放），keyword-only 传入 `timeout` / `transport` / `retry_policy` / `breaker_registry` / `allow_private_urls`。离线受信语料（如 Meilisearch）声明 `requires_public_urls = False` 以豁免 SSRF 校验。

**节点** —— 继承 `BaseNode`，实现 `async forward(payload) -> payload`。判断逻辑写在节点里；`when(payload)` 路由保持纯函数、可单测。

**技能（Skill）** —— `Skill(name, description, parameters, handler, instructions)` 交给 `SkillPolicyNode`。三种来源：本地定义、`python_sandbox_skill()`、`MCPServer.discover_skills()`。渐进式披露让声明常驻上下文，详细说明只在被调用时注入。

**配置 provider** —— 实现 provider 接口并接入 `get_config`。

**版本规则** —— SemVer；Breaking 变更在 GitHub Release 说明中单独列出并升版本号。trace schema v1 只加字段；结构性变更必须升 `schema_version`，旧读者必须显式报错。

## 项目结构

```
search-harness/
├── src/search_harness/            # 框架本体（随 wheel 分发）
│   ├── graph/                     #   Graph / Runner / rollout / Graph DSL / fork 树 / replay / shadow / trace I/O / 训练桥
│   ├── llm/                       #   BaseClient + ChatCompletionsClient（raw HTTP + SSE）+ recording + schemas + latest_reminder
│   ├── engines/                   #   search（Brave/DeepSeek/Meilisearch/mock）与 crawl（Jina/Firecrawl/DeepSeek/Meilisearch）
│   ├── nodes/                     #   reasoning（intent/reflect/answer）、tools（search/fetch）、context
│   ├── config/                    #   get_config（可插拔 provider，热更新）/ get_env（secrets）
│   ├── rl/                        #   奖励函数 + RewardCache
│   ├── runtime/                   #   重试/熔断 + Prometheus 指标 + InFlightTracker + SSRF/URL 校验
│   ├── skills/                    #   Skill 节点 + PythonSandbox（子进程/rlimit）+ MCP 适配
│   ├── pipelines.py               #   标准 agentic search 图组装 + 基准 prompt 集
│   ├── cli.py                     #   命令行入口（简单 rewrite→search→answer，默认 DeepSeek 搜索；--input/--model/--debug）
│   └── server.py                  #   服务模式入口（FastAPI + SSE + /metrics）
├── experiments/                   # 研究层（仓库内使用，不进 wheel）
│   ├── baselines/search_r1/       #   Search-R1 风格基线
│   ├── searchgym_pipeline/        #   SearchGym 数据管线编排
│   ├── rewards.py / eval.py       #   共用打分层（训练 + 服务）
│   ├── opsd.py / prepare_*.py     #   离线数据准备
│   ├── slime_generate*.py         #   slime custom generate 适配层
│   └── train.py                   #   slime 训练启动器
├── infra/                         # 环境构建 / 数据引导 / 环境快照
├── scripts/env.py                 # .env 与 .env.example 互转
├── tests/                         # 单元 + e2e（真实 uvicorn 子进程）
├── docs/ + mkdocs.yml             # 文档站点（mkdocs-material + mkdocstrings）
└── .github/                       # CI 矩阵（3.10–3.12）+ dependabot
```

## 发布流程

1. 提升 `pyproject.toml` 的 `version`，整理本版本变更说明。
2. 合入 `main`（`git merge --squash dev` 让 main 保持一条汇总 commit，`dev` 保留完整历史）。
3. 打 tag 并推送：

   ```bash
   git tag -a v0.X.Y -m "0.X.Y: <一句话摘要>"
   git push origin v0.X.Y
   ```
