# 生产部署

## 网关职责（本服务不重复实现）

鉴权、限流、TLS 终止、WAF 属于反代/网关基建，本服务有意不实现：

- **鉴权**：反代层加 API key/Bearer 校验后再转发
- **限流**：网关按 key/IP 限流（本服务只做请求字段约束：query 长度、max_iters 上下界）
- **TLS**：由网关终止，`__main__` 的 `0.0.0.0:8000` 仅开发用

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `HARNESS_LLM_API_KEY` | — | LLM 与 DeepSeek Search key（缺失时服务启动即失败） |
| `HARNESS_LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容 LLM 端点 base URL（如本地 `http://localhost:8000/v1`） |
| `HARNESS_LLM_MODEL` | `deepseek-flash` | 模型名 |
| `SHADOW_SAMPLING_RATE` | `0` | trace 采样率（0-1，非法值回退 0） |
| `HARNESS_RETRY_ENABLED` | `1` | 重试总开关 |
| `HARNESS_LLM_MAX_RETRIES` | `2` | LLM 最大重试次数 |
| `HARNESS_ENGINE_MAX_RETRIES` | `1` | 引擎最大重试次数 |
| `HARNESS_RETRY_BASE_DELAY` / `MAX_DELAY` / `JITTER` | `0.2` / `2.0` / `1.0` | 指数退避参数（秒） |
| `HARNESS_BREAKER_ENABLED` | `1` | 熔断开关 |
| `HARNESS_BREAKER_FAILURE_THRESHOLD` | `5` | 连续失败阈值 |
| `HARNESS_BREAKER_RECOVERY_SECONDS` | `30` | 打开后冷却 |
| `HARNESS_BREAKER_HALF_OPEN_MAX_CALLS` | `1` | 半开探测并发 |
| `HARNESS_SHUTDOWN_TIMEOUT` | `30` | 优雅关闭 drain 上限（`create_app(shutdown_timeout=...)` 优先） |
| `TRACE_OUTPUT_DIR` | （未设置） | 训练侧 trace 落盘目录（每进程一个文件） |

所有 env 非法值（负数/inf/NaN）告警后回退默认，绝不阻断启动。

## trace 采集

服务不落盘（12-factor）：`search_harness.trace` logger 输出纯 JSON 行到 stdout，由日志系统（重定向/采集器）负责收集。离线任务用 `read_trajectories(strict=False)` 从混合日志 tolerant 解析。

服务侧发射带大小上限（默认 8MB，三级截断，`meta["emit_truncated"]` 标记）；**训练侧 trace 不截断**（折叠需要完整 steps）。

训练侧 100% 全量发射（不采样）：设 `TRACE_OUTPUT_DIR` 时落盘独立 JSONL（每进程一个文件 `traces_pid{pid}.jsonl`，ray worker 跨进程写同一文件会交错损坏）；未设置时退回 logger（随 ray 日志收集，full run 会达到 GB 级——大规模训练前务必配置该目录）。

## /metrics 暴露风险

`/metrics` 无鉴权（网关职责）——包含 QPS/延迟/错误率，不包含查询内容。如需内网外暴露，务必在网关层限制访问。

## 优雅关闭

SIGTERM → 新请求 503 → 等待 in-flight 完成（`HARNESS_SHUTDOWN_TIMEOUT`）→ 超时取消 → 依次关闭 LLM/搜索/抓取连接。

## sandbox 边界

`PythonSandbox` 是 **best-effort 资源隔离**，不是安全边界：同 UID、无 namespace/seccomp，恶意代码可读写宿主用户的文件、读取宿主环境。只提供资源上限、进程组终止与"不主动传递"宿主机密。**不要把 `python_sandbox_skill()` 接进面向不可信用户的服务图**；如需真隔离，用容器/nsjail 包裹。

## 多实例

限流/熔断/metrics 状态是进程内的：多 worker 部署时熔断不跨进程共享，`/metrics` 需由 Prometheus 跨实例聚合。trace logger 配置幂等，多进程安全。
