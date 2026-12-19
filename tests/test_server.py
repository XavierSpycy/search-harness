import json
import sys

import httpx
from fastapi.testclient import TestClient
from helpers import capture_trace_logger, parse_sse

from search_harness.graph import read_trajectories
from search_harness.llm import ChatCompletionsClient
from search_harness.server import create_app


def scripted_transport():
    def handler(request):
        body = json.loads(request.content)
        if body.get("stream"):
            payload = (
                'data: {"choices":[{"delta":{"content":"流式"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"答案"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, content=payload.encode(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "understand_query",
                                        "arguments": json.dumps(
                                            {
                                                "rewritten_query": "重写的查询",
                                                "need_search": False,
                                                "intent": "闲聊",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    return httpx.MockTransport(handler)


def test_health():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        response = c.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_injected_search_engine_used():
    # 回归：路由函数曾遮蔽 create_app 的 search 参数，注入的引擎从未生效
    class FakeEngine:
        pass

    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    fake = FakeEngine()
    with TestClient(create_app(client=client, search=fake, crawl=None)) as c:
        assert c.app.state.search is fake


def test_search_sse_stream():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        response = c.post("/search", json={"query": "你好"})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        events = parse_sse(response.text)
        assert [e["type"] for e in events] == ["chunk", "chunk", "done"]
        assert "".join(e["content"] for e in events if e["type"] == "chunk") == "流式答案"
        done = events[-1]
        assert done["answer"] == "流式答案"
        assert done["steps"] == ["intent", "answer"]
        assert done["terminated"] is True


def test_shadow_trace_logged_when_sampled(tmp_path, monkeypatch):
    # 先显式配置：capture 恢复的是进入前的状态，本测试不能依赖
    # 同文件其他测试先跑过 configure_trace_logging（顺序独立性）
    from search_harness.graph import configure_trace_logging

    configure_trace_logging()
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "1")

    with capture_trace_logger() as stream:
        client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
        with TestClient(create_app(client=client, search=None, crawl=None)) as c:
            response = c.post("/search", json={"query": "你好"})
            assert response.status_code == 200
            done = parse_sse(response.text)[-1]
            assert done.get("trace_id")

    # 生产配置路径（lifespan 的 configure_trace_logging）确实执行过：
    # capture 恢复后，trace logger 应有标记 handler 且不传播
    from search_harness.graph.trace_io import trace_logger

    assert trace_logger.propagate is False
    assert any(
        getattr(h, "_trace_json_stdout_handler", False) and h.stream is sys.stdout
        for h in trace_logger.handlers
    )

    # 模拟"服务日志重定向后离线解析"：trace 行混在其他日志里，tolerant 读取
    service_log = tmp_path / "service.log"
    service_log.write_text(
        "INFO:uvicorn.access: GET /health 200\n" + stream.getvalue(),
        encoding="utf-8",
    )
    restored = list(read_trajectories(str(service_log), strict=False))
    assert len(restored) == 1
    assert restored[0].meta["trace_id"] == done["trace_id"]
    # 图定义标识必须等于服务图的结构哈希（结构只依赖节点名/边/谓词）
    from search_harness.graph import graph_identity
    from search_harness.pipelines import build_agentic_search_graph

    assert restored[0].meta["graph_hash"] == graph_identity(
        build_agentic_search_graph(None, None, None)
    )["graph_hash"]
    assert restored[0].final_payload["answer"] == "流式答案"
    assert [s.node for s in restored[0].steps] == ["intent", "answer"]
    # 采样请求开了快照：步骤 payload 非空
    assert all(s.payload for s in restored[0].steps)


def test_shadow_unsampled_no_trace(monkeypatch):
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "0")

    with capture_trace_logger() as stream:
        client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
        with TestClient(create_app(client=client, search=None, crawl=None)) as c:
            response = c.post("/search", json={"query": "你好"})
            assert response.status_code == 200
            done = parse_sse(response.text)[-1]
            assert done.get("trace_id") is None
            # 未采样请求不开快照，答案仍正常
            assert done["answer"] == "流式答案"

    assert stream.getvalue() == ""


def test_capture_snapshots_wiring(monkeypatch):
    # 用 spy 验证 Runner 的 capture_snapshots 接线：
    # 采样 → True，未采样 → False（未采样请求不付快照成本）
    import search_harness.server as server_module

    calls = {}
    real_runner = server_module.Runner

    def spy_runner(*args, **kwargs):
        calls["capture_snapshots"] = kwargs.get("capture_snapshots")
        return real_runner(*args, **kwargs)

    monkeypatch.setattr(server_module, "Runner", spy_runner)
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())

    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "1")
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        c.post("/search", json={"query": "你好"})
    assert calls["capture_snapshots"] is True

    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "0")
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        c.post("/search", json={"query": "你好"})
    assert calls["capture_snapshots"] is False


def test_runner_failure_yields_sanitized_error_event(caplog):
    def failing_handler(request):
        return httpx.Response(500, json={"error": "boom-secret-credential"})

    client = ChatCompletionsClient(
        api_key="test", base_url="http://test", transport=httpx.MockTransport(failing_handler)
    )
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        response = c.post("/search", json={"query": "你好"})
        assert response.status_code == 200

    events = parse_sse(response.text)
    # 执行失败以终止性 error 事件收尾，而非协议级断流；
    # 客户端只拿通用摘要 + error_id，上游报错文本绝不回传
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "internal_error"
    assert events[-1]["detail"] == "internal server error"
    assert events[-1]["error_id"]
    assert "boom-secret-credential" not in response.text
    # 完整异常只进服务端日志
    assert any("请求执行失败" in record.message for record in caplog.records)


def test_search_request_validation():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        # 空 query / 纯空白 / 超长
        assert c.post("/search", json={"query": ""}).status_code == 422
        assert c.post("/search", json={"query": "   "}).status_code == 422
        assert c.post("/search", json={"query": "x" * 5000}).status_code == 422
        # max_iters 越界
        assert c.post("/search", json={"query": "hi", "max_iters": 0}).status_code == 422
        assert c.post("/search", json={"query": "hi", "max_iters": 51}).status_code == 422
        # 非法 benchmark / 未知字段
        assert c.post("/search", json={"query": "hi", "benchmark": "unknown"}).status_code == 422
        assert c.post("/search", json={"query": "hi", "extra": 1}).status_code == 422
        # 合法请求不受影响（query 前后空白被 strip）
        response = c.post("/search", json={"query": " 你好 "})
        assert response.status_code == 200
        assert parse_sse(response.text)[-1]["type"] == "done"


def test_metrics_endpoint(monkeypatch):
    # 固定采样率：本测试的 trace_emit 断言不能依赖环境里的 SHADOW_SAMPLING_RATE
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "0")
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        c.post("/search", json={"query": "你好"})

        response = c.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        body = response.text
        # provider/http/trace 指标出现；label 不含 base_url
        assert "search_harness_provider_requests_total" in body
        assert "search_harness_http_requests_total" in body
        assert "search_harness_trace_emit_total" not in body  # 未采样不发射
        assert "http://test" not in body


def test_setup_failure_yields_error_event_and_metrics_balanced(monkeypatch):
    # 图构建抛异常（代码/配置错误）：SSE 以脱敏 error 收尾，
    # inflight gauge 归零、stream duration 记 error
    import search_harness.server as server_module
    from search_harness.runtime import metrics

    def boom(*args, **kwargs):
        raise RuntimeError("setup-boom-secret")

    monkeypatch.setattr(server_module, "build_agentic_search_graph", boom)
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        response = c.post("/search", json={"query": "你好"})
        assert response.status_code == 200

    events = parse_sse(response.text)
    assert events[-1]["type"] == "error"
    assert events[-1]["detail"] == "internal server error"
    assert "setup-boom-secret" not in response.text
    rendered = metrics.registry().render()
    assert "search_harness_inflight_requests 0" in rendered
    assert 'search_harness_search_stream_duration' in rendered
    assert 'outcome="error"' in rendered


def test_unhandled_exception_handler_sanitized():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    app = create_app(client=client, search=None, crawl=None)

    @app.get("/boom")
    async def boom():
        raise RuntimeError("leak-me-please")

    # raise_server_exceptions=False：验证 handler 产出的 500 响应本体，
    # 而不是 TestClient 把服务器异常重抛
    with TestClient(app, raise_server_exceptions=False) as c:
        response = c.get("/boom")
        assert response.status_code == 500
        body = response.json()
        assert body["error"]["detail"] == "internal server error"
        assert body["error"]["error_id"]
        assert "leak-me-please" not in response.text


def test_shadow_trace_truncated_under_small_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "1")
    big_answer = "答" * 5000

    def handler(request):
        body = json.loads(request.content)
        if body.get("stream"):
            payload = (
                f'data: {{"choices":[{{"delta":{{"content":"{big_answer}"}}}}]}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, content=payload.encode(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "understand_query",
                                        "arguments": json.dumps(
                                            {"rewritten_query": "q", "need_search": False}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    with capture_trace_logger() as stream:
        client = ChatCompletionsClient(
            api_key="test", base_url="http://test", transport=httpx.MockTransport(handler)
        )
        with TestClient(
            create_app(client=client, search=None, crawl=None, trace_max_bytes=2048)
        ) as c:
            response = c.post("/search", json={"query": "你好"})
            assert response.status_code == 200
            done = parse_sse(response.text)[-1]
            # 截断只影响 trace 旁路产物：响应本体完整
            assert done["type"] == "done"
            assert done["answer"] == big_answer

    # 发射的 trace 带截断标记，且可被 tolerant 解析
    data = json.loads(stream.getvalue().strip())
    assert data["meta"]["emit_truncated"] is True
    assert data["meta"]["emit_original_bytes"] > 2048
    log_file = tmp_path / "service.log"
    log_file.write_text(stream.getvalue(), encoding="utf-8")
    restored = list(read_trajectories(str(log_file), strict=False))
    assert len(restored) == 1
    assert restored[0].meta["emit_truncated"] is True
