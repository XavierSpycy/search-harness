# search-harness

Agentic search 的实验平台：可替换的 LLM/搜索后端、图执行引擎、RL 训练友好的轨迹系统。

## 特性

- **图执行**：节点 + 边谓词（可序列化的 Expr DSL），意图 → 搜索 → 反思 → 抓取 → 回答的标准管线
- **多后端**：DeepSeek/OpenAI 兼容 LLM；Brave/DeepSeek Search/Meilisearch 搜索；Jina/Firecrawl/DeepSeek Fetch/Meili 抓取
- **trace 与 shadow 实验**：请求级采样、纯 JSON 行结构化日志（12-factor，服务不落盘）、tolerant 离线解析、replay fork 对比
- **RL 训练桥**：logprobs 采集、step→call 归因、序列折叠（`trajectory_segments`）、slime 胶水（单模型 tag 协议）
- **生产韧性**：统一重试 + 熔断（LLM 2 次 / 引擎 1 次重试，令牌+代数熔断状态机）、SSRF/URL 校验、sandbox 资源与密钥隔离、优雅关闭、Prometheus 指标
- **Graph DSL**：图结构 JSON 序列化 + `graph_identity` 稳定哈希（复现与 shadow 对比的必需上下文）

## 安装

```bash
pip install -e ".[dev,server,experiments,mcp]"
```

训练环境（slime）由 `infra/build_slime_env.sh` 构建，见 [infra.zh-CN.md](infra.zh-CN.md) §3。

## 架构

```text
┌─────────────┐   ┌──────────────┐   ┌──────────────────┐
│ FastAPI SSE │──▶│ Graph Runner │──▶│ Nodes            │
│ server      │   │ (图执行/轨迹) │   │ intent/reflect/  │
│ /search     │   └──────┬───────┘   │ answer/search/    │
│ /metrics    │          │           │ fetch/skills      │
└─────────────┘          ▼           └───────┬──────────┘
                  ┌──────────────┐            │
                  │ trace 发射    │   ┌────────┴─────────┐
                  │ (JSONL 日志)  │   │ LLM 客户端        │
                  └──────────────┘   │ (重试/熔断)       │
                                     │ 引擎 (重试/熔断/   │
                                     │  SSRF 校验)       │
                                     └──────────────────┘
```

离线侧：`read_trajectories(strict=False)` 从服务日志解析 → `replay_fork` 节点级对比 → `trajectory_segments` 折叠成训练序列（prompt mask=0、策略 token=1）。

## 关键原则

- **trace 是旁路产物**：发射失败只告警，绝不拖垮主路径（服务响应/训练 rollout）
- **schema 演进**：v1 内只加字段；破坏性变更必须升 `schema_version`（旧读者显式报错）
- **错误脱敏**：客户端只拿通用摘要 + error_id，完整异常只进服务端日志
