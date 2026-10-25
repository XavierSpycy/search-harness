# Changelog

本文件遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [SemVer](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.2.0] - 2026-10-25

### Added

- **统一重试 + 熔断层**（`resilience.py`）：指数退避重试（LLM 2 次 / 引擎 1 次，env 可配可关）、令牌+代数熔断状态机（per-provider 隔离、迟到完成不污染状态、取消释放探测槽）、异常归一化（408/429/5xx/超时/传输→transient；4xx/畸形响应→permanent，不计熔断）
- **LLM 客户端韧性**：`chat` 走统一执行；`chat_stream` 首块提交点（空 content 不关闭重试窗口）、EOF 无 [DONE] 视为流截断
- **引擎模板方法**：`BaseSearchEngine.search`/`BaseCrawlEngine.extract` 为最终入口，子类实现 `_search`/`_extract` 自动获得重试/熔断
- **Prometheus 指标**（`metrics.py`，纯标准库手写）：provider 请求/重试/耗时、熔断状态/trips、HTTP 计数/耗时、SSE 流时长、in-flight、trace 发射；`/metrics` 端点
- **服务端加固**：SearchRequest 字段约束（query 1-4096、max_iters 1-50、benchmark 白名单、未知字段 422）；SSE 错误脱敏（通用摘要 + error_id，完整异常只进服务端日志）；Exception handler 500 脱敏；SSE 断连显式 aclose 生成器
- **SSRF/URL 校验**（`urls.py`）：scheme 白名单、私网/链路本地/云元数据/过渡地址（NAT64/6to4/IPv4-compatible）拒绝、DNS 全地址公网校验 fail-closed、`allow_private` 逃生阀、resolver 注入
- **FetchNode 加固**：单轮并发上限 5、非法索引/URL 安全过滤、同轮去重 + 单轮上限 20（防付费抓取放大）、`requires_public_urls` 能力声明（Meili 离线语料豁免 DNS 校验）
- **sandbox 强化**：env 白名单精确匹配（不主动传递宿主机密）、`-I -B -u -X utf8`、POSIX rlimit（CPU 向上取整）、进程组终止（修 leader reap 后孙进程残留）、退出检测与管道收集解耦（修 3.10 挂起/3.11+ 假超时）、外部取消清理、输出截断标志
- **优雅关闭**：`InFlightTracker` drain（新请求 503 → 等待 → 超时取消 → 依次关闭依赖）
- **服务侧 trace 发射上限**：三级截断（llm_calls → steps payload 标记 → meta 精简）、`meta["emit_truncated"]` 标记、原 trajectory 绝不修改；训练侧不截断
- **训练侧 trace 落盘**（`emit_training_trace`）：100% 全量发射（不采样）；设 `TRACE_OUTPUT_DIR` 时落盘独立 JSONL（每进程一个文件，ray 场景防跨进程交错），ray 日志保持可检索；未设置退回 logger
- **CI 护栏**：3.10/3.11/3.12 matrix、coverage 90% 硬门槛、ruff lint、mkdocs strict build
- **文档站点**：mkdocs-material + mkdocstrings（中文），docs/（快速开始/生产部署/可观测性/发布）

### Changed

- **Breaking**：引擎子类契约从覆盖 `search`/`extract` 改为实现 `_search`/`_extract`
- **Breaking**：LLM/引擎异常从裸 httpx 异常归一化为 `TransientProviderError`/`PermanentProviderError`/`CircuitOpenError`
- **Breaking**：SearchRequest 严格校验（非法输入 422 而非静默接受）
- **Breaking**：SSE error 事件 `detail` 恒为 "internal server error"，新增 `error_id`
- **Breaking**：FetchNode 默认拒绝私网/元数据 URL
- 引擎改为长生命周期 AsyncClient（连接复用），构造参数新增 keyword-only `timeout`/`transport`/`retry_policy`/`breaker_registry`/`allow_private_urls`
- intent/reflect 节点对空 `tool_calls` 显式报错（原为 IndexError）

## [0.1.0] - 2026-08

### Added

- 首个可用版本：图执行、多后端 LLM/搜索/抓取、trace/采样/replay、训练桥（logprobs 采集、归因、折叠）、Graph DSL、fork 树、RewardCache、双语 README 与 INFRA 文档。
