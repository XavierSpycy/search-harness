# 可观测性

## trace（结构化日志）

每行一条纯 JSON（`event == "trace"`、`schema_version`）。字段：

- `meta`：trace_id、graph_hash（图定义稳定哈希）、业务元数据
- `initial_payload` / `steps[].payload`（每步快照）/ `final_payload`（与末步同对象时省略）
- `steps[].call_range`：LLM 调用归因（折叠训练序列的基础）
- `terminated` / `truncated`
- `llm_calls`：(请求, 响应) 二元组列表

**迁移政策**（`trace_io.py` docstring 为权威）：

- v1 内只加字段（additive），读侧 .get + 缺省
- 破坏性变更必须升 `schema_version`：旧读者显式抛 `TraceSchemaError`（tolerant 模式同样抛出，绝不静默跳过）
- v2 读者保持读 v1 能力（灰度：先升级读者再升级写者）
- reward 不落 trace（打分重算；昂贵打分器用 `rl.RewardCache` 侧缓存）
- 行契约：单行纯 JSON、必含 `event == "trace"`

## 指标（/metrics）

Prometheus 文本格式（`text/plain; version=0.0.4`），label 不含 URL/请求内容：

| 指标 | 类型 | 说明 |
|---|---|---|
| `search_harness_provider_requests_total` | counter | provider 逻辑请求（success/error/circuit_open/cancelled/unknown） |
| `search_harness_provider_retries_total` | counter | 重试尝试数 |
| `search_harness_provider_duration_seconds` | histogram | 逻辑请求墙钟耗时（含重试） |
| `search_harness_circuit_breaker_state` | gauge | 0 closed / 1 half_open / 2 open |
| `search_harness_circuit_breaker_trips_total` | counter | 熔断打开次数 |
| `search_harness_http_requests_total` | counter | HTTP 请求（path/status） |
| `search_harness_http_request_duration_seconds` | histogram | 到首字节耗时（/search 流时长看下面） |
| `search_harness_search_stream_duration_seconds` | histogram | SSE 流总时长（done/error/disconnect） |
| `search_harness_inflight_requests` | gauge | in-flight /search 数 |
| `search_harness_trace_emit_total` | counter | trace 发射（ok/truncated/failed） |
| `search_harness_trace_emit_bytes` | histogram | 发射字节数 |

## 重试与熔断

- **重试**：408/429/5xx/超时/传输错误按指数退避重试（LLM 2 次、引擎 1 次）；4xx 与畸形响应是 permanent（不重试、不计熔断）；未知异常原样上抛（不吞业务 bug）
- **熔断**：按 provider（LLM: base_url+model；引擎: 类名+base_url）隔离；连续 transient 失败达阈值打开，冷却后半开探测，成功关闭；令牌+代数机制保证迟到完成不污染状态
- **错误消息不含 URL/响应体**：客户端只拿通用摘要 + `error_id`（对应服务端日志）

## 告警建议

- `circuit_breaker_state == 2`：上游 provider 持续不可用
- `provider_requests_total{outcome="error"}` 突增且 retries 同步增长：上游抖动
- `trace_emit_total{outcome="failed"}` 非零：trace 序列化/发射系统性失败
- `search_stream_duration_seconds{outcome="disconnect"}` 占比高：客户端耐心不足或响应过慢
