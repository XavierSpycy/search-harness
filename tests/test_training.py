"""训练数据面测试：logprobs typed 采集、step→call 归因、序列折叠。"""
import asyncio
import json

import httpx

from search_harness.graph import (
    Graph,
    Runner,
    Trajectory,
    TurnRecorder,
    parse_action,
    sglang_logprobs_extractor,
    trajectory_from_dict,
    trajectory_segments,
    trajectory_to_dict,
)
from search_harness.graph.trace import StepRecord
from search_harness.llm import ChatCompletionsClient, Message
from search_harness.nodes import BaseNode

# ---- 探针实测的 DeepSeek OpenAI 兼容形状 ----

LOGPROBS_CONTENT = [
    {"token": "1", "logprob": -0.12, "bytes": [49], "top_logprobs": []},
    {"token": "+", "logprob": -0.01, "bytes": [43], "top_logprobs": []},
    {"token": "1", "logprob": -0.02, "bytes": [49], "top_logprobs": []},
]


def logprobs_response(content="1+1"):
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "logprobs": {"content": LOGPROBS_CONTENT},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def tool_call_response_without_logprobs():
    # 探针 3 实测：function-calling 生成的 token 不回传 logprobs
    return {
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
                                "name": "judge_evidence",
                                "arguments": json.dumps({"action": "answer", "reason": "ok"}),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
    }


def transport_with(factory):
    def handler(request):
        return httpx.Response(200, json=factory(json.loads(request.content)))

    return httpx.MockTransport(handler)


class StubTokenizer:
    def __init__(self):
        self.seen = []

    def apply_chat_template(self, messages, **kwargs):
        self.seen.append(messages)
        # prompt 长度 = 消息条数，便于断言
        return list(range(len(messages)))

    def encode(self, text):
        # 纯文本 prompt 长度 = 字符数，便于断言
        return list(range(len(text)))


# ---- A1/A2：logprobs typed 采集 ----


def test_client_parses_logprobs_and_finish_reason():
    client = ChatCompletionsClient(
        api_key="test", base_url="http://test", transport=transport_with(lambda b: logprobs_response())
    )
    response = asyncio.run(client.chat(messages=[Message.user("q")]))
    assert response.finish_reason == "stop"
    assert [t.token for t in response.logprobs] == ["1", "+", "1"]
    assert abs(response.logprobs[0].logprob - (-0.12)) < 1e-9
    assert response.logprobs[1].bytes == [43]
    assert response.logprobs[0].top_logprobs == []


def test_client_injects_logprobs_flag_and_kwargs_override():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=logprobs_response())

    client = ChatCompletionsClient(
        api_key="test", base_url="http://test", transport=httpx.MockTransport(handler), logprobs=True
    )
    asyncio.run(client.chat(messages=[Message.user("q")]))
    assert bodies[0]["logprobs"] is True
    # 显式 kwargs 覆盖客户端默认
    asyncio.run(client.chat(messages=[Message.user("q")], logprobs=False))
    assert bodies[1]["logprobs"] is False


def test_client_extra_body_merged_into_requests_and_kwargs_override():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=logprobs_response())

    client = ChatCompletionsClient(
        api_key="test",
        base_url="http://test",
        transport=httpx.MockTransport(handler),
        extra_body={"thinking": {"type": "disabled"}, "temperature": 0.2},
    )
    asyncio.run(client.chat(messages=[Message.user("q")]))
    assert bodies[0]["thinking"] == {"type": "disabled"}
    assert bodies[0]["temperature"] == 0.2
    # 显式 kwargs 覆盖 extra_body 默认
    asyncio.run(client.chat(messages=[Message.user("q")], temperature=0.7))
    assert bodies[1]["thinking"] == {"type": "disabled"}
    assert bodies[1]["temperature"] == 0.7


def test_tool_call_response_has_no_logprobs():
    client = ChatCompletionsClient(
        api_key="test",
        base_url="http://test",
        transport=transport_with(lambda b: tool_call_response_without_logprobs()),
        logprobs=True,
    )
    response = asyncio.run(client.chat(messages=[Message.user("q")]))
    assert response.tool_calls
    assert response.logprobs is None
    assert response.finish_reason == "tool_calls"


def test_logprobs_null_field_returns_none():
    # OpenAI/DeepSeek 在未返回 logprobs 时字段可能是显式 null：不得崩溃
    def null_logprobs_response():
        return {
            "choices": [
                {"message": {"role": "assistant", "content": "hi"}, "logprobs": None}
            ]
        }

    client = ChatCompletionsClient(
        api_key="test",
        base_url="http://test",
        transport=transport_with(lambda b: null_logprobs_response()),
        logprobs=True,
    )
    response = asyncio.run(client.chat(messages=[Message.user("q")]))
    assert response.logprobs is None

    # 折叠侧同样兜底：报 untrainable 而非崩溃
    from search_harness.graph import openai_logprobs_extractor

    assert openai_logprobs_extractor(null_logprobs_response()) is None


def test_malformed_logprob_entries_not_fabricated():
    # 缺失/非数值 logprob 的畸形条目：整段视为不可用，绝不伪造 0.0
    def malformed_response():
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "x"},
                    "logprobs": {
                        "content": [{"token": "x", "logprob": None}, {"token": "y"}]
                    },
                }
            ]
        }

    client = ChatCompletionsClient(
        api_key="test",
        base_url="http://test",
        transport=transport_with(lambda b: malformed_response()),
        logprobs=True,
    )
    response = asyncio.run(client.chat(messages=[Message.user("q")]))
    assert response.logprobs is None


def test_multi_step_attribution_offsets():
    # 两个节点各调用一次：第二步的归因偏移到全局 llm_calls 的正确位置
    client = echo_client()
    graph = Graph()
    graph.add_node("a", SingleCallNode(client))
    graph.add_node("b", SingleCallNode(client))
    graph.add_edge("a", "b")
    graph.set_entry("a")
    trajectory = asyncio.run(Runner(graph).run({"q": 1}))
    assert trajectory.steps[0].call_range == (0, 1)
    assert trajectory.steps[1].call_range == (1, 2)
    assert len(trajectory.llm_calls) == 2


def test_segments_streamed_call_reported_untrainable():
    # chat_stream 记录的是 chunk 列表：折叠不崩溃，报 untrainable，文本可拼接
    chunks = [
        {"choices": [{"delta": {"content": "hello"}}]},
        {"choices": [{"delta": {"content": " world"}}]},
    ]
    trajectory = Trajectory(
        steps=[StepRecord(node="answer", payload={}, latency_ms=1.0, call_range=(0, 1))],
        llm_calls=[({"messages": [{"role": "user", "content": "q"}]}, chunks)],
    )
    sequence = trajectory_segments(trajectory, StubTokenizer())
    assert len(sequence.segments) == 1
    segment = sequence.segments[0]
    assert segment.trainable is False
    assert segment.response_text == "hello world"
    assert sequence.untrainable_calls == [0]
    assert sequence.unattributed_calls == []


def test_segments_rejects_invalid_ranges():
    base = Trajectory(
        steps=[StepRecord(node="n", payload={}, latency_ms=1.0, call_range=(0, 1))],
        llm_calls=[({"messages": []}, logprobs_response())],
    )
    # 负起点（Python 负索引会静默指向末尾）
    base.steps[0].call_range = (-1, 1)
    try:
        trajectory_segments(base, StubTokenizer())
        raise AssertionError("should have raised")
    except ValueError:
        pass
    # 倒序区间
    base.steps[0].call_range = (2, 1)
    try:
        trajectory_segments(base, StubTokenizer())
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_segments_rejects_overlapping_ranges():
    trajectory = Trajectory(
        steps=[
            StepRecord(node="a", payload={}, latency_ms=1.0, call_range=(0, 2)),
            StepRecord(node="b", payload={}, latency_ms=1.0, call_range=(1, 2)),
        ],
        llm_calls=[
            ({"messages": []}, logprobs_response()),
            ({"messages": []}, logprobs_response()),
        ],
    )
    try:
        trajectory_segments(trajectory, StubTokenizer())
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_turn_recorder_finish_truncated_flag():
    recorder = TurnRecorder()
    recorder.record_turn(
        {"prompt": "p", "turn": 0},
        sglang_output([(-0.1, 5)], "x"),
    )
    trajectory = recorder.finish({"turn": 0}, terminated=False, truncated=True)
    assert trajectory.truncated is True
    assert trajectory.terminated is False


# ---- A3：step→call 归因 ----


class SingleCallNode(BaseNode):
    def __init__(self, client):
        self._client = client

    async def forward(self, payload):
        await self._client.chat(messages=[Message.user("a")])
        payload["done"] = True
        return payload


class DoubleCallNode(BaseNode):
    def __init__(self, client):
        self._client = client

    async def forward(self, payload):
        await self._client.chat(messages=[Message.user("a")])
        await self._client.chat(messages=[Message.user("b")])
        payload["done"] = True
        return payload


class PlainNode(BaseNode):
    async def forward(self, payload):
        payload["x"] = 1
        return payload


def echo_client():
    return ChatCompletionsClient(
        api_key="test", base_url="http://test", transport=transport_with(lambda b: logprobs_response())
    )


def make_graph(node):
    graph = Graph()
    graph.add_node("n", node)
    graph.set_entry("n")
    return graph


def test_call_range_covers_all_node_calls():
    trajectory = asyncio.run(Runner(make_graph(DoubleCallNode(echo_client()))).run({"q": 1}))
    assert len(trajectory.llm_calls) == 2
    assert trajectory.steps[0].call_range == (0, 2)


def test_tool_only_step_has_no_call_range():
    trajectory = asyncio.run(Runner(make_graph(PlainNode())).run({}))
    assert trajectory.llm_calls == []
    assert trajectory.steps[0].call_range is None


def test_on_output_hook_calls_in_range():
    client = echo_client()

    async def hook(node, payload):
        await client.chat(messages=[Message.user("injected")])

    trajectory = asyncio.run(
        Runner(make_graph(SingleCallNode(client)), on_output=hook).run({"q": 1})
    )
    # 节点 1 次 + 钩子 1 次，都归属本步
    assert trajectory.steps[0].call_range == (0, 2)


def test_call_range_roundtrip():
    trajectory = asyncio.run(Runner(make_graph(DoubleCallNode(echo_client()))).run({"q": 1}))
    restored = trajectory_from_dict(trajectory_to_dict(trajectory))
    assert restored.steps[0].call_range == (0, 2)
    # 旧行（无 call_range 键）缺省 None
    data = trajectory_to_dict(trajectory)
    for step in data["steps"]:
        step.pop("call_range")
    legacy = trajectory_from_dict(data)
    assert legacy.steps[0].call_range is None


# ---- B6：训练序列折叠 ----


def make_trajectory():
    calls = [
        ({"messages": [{"role": "user", "content": "q1"}]}, logprobs_response("a")),
        (
            {"messages": [{"role": "user", "content": "q2"}]},
            tool_call_response_without_logprobs(),
        ),
    ]
    steps = [
        StepRecord(node="intent", payload={}, latency_ms=1.0, call_range=(0, 1)),
        StepRecord(node="reflect", payload={}, latency_ms=1.0, call_range=(1, 2)),
    ]
    return Trajectory(steps=steps, llm_calls=calls, final_payload={})


def test_segments_fold_with_attribution():
    tokenizer = StubTokenizer()
    sequence = trajectory_segments(make_trajectory(), tokenizer)

    assert len(sequence.segments) == 2
    first, second = sequence.segments

    # 第一个调用可训练：prompt 1 条消息 → 1 个 token，响应 3 个 token
    assert first.step_index == 0 and first.call_index == 0
    assert first.trainable is True
    assert first.response_token_ids is None  # OpenAI 兼容形状不含 id
    assert len(first.response_logprobs) == 3
    assert first.response_token_count == 3
    assert first.response_text == "a"
    assert first.prompt_token_ids == [0]
    assert first.loss_mask == [0, 1, 1, 1]

    # 第二个调用（function-calling）不可训练：显式报告，不静默丢弃
    assert second.trainable is False
    assert second.response_token_count == 0
    assert second.loss_mask == [0]
    assert sequence.untrainable_calls == [1]
    assert sequence.unattributed_calls == []
    assert len(tokenizer.seen) == 2


def test_segments_unattributed_calls_reported():
    trajectory = Trajectory(
        steps=[StepRecord(node="n", payload={}, latency_ms=1.0, call_range=None)],
        llm_calls=[({"messages": []}, logprobs_response())],
    )
    sequence = trajectory_segments(trajectory, StubTokenizer())
    assert sequence.segments == []
    assert sequence.unattributed_calls == [0]
    assert sequence.untrainable_calls == []


def test_segments_call_range_out_of_bounds_raises():
    trajectory = Trajectory(
        steps=[StepRecord(node="n", payload={}, latency_ms=1.0, call_range=(0, 5))],
        llm_calls=[({"messages": []}, logprobs_response())],
    )
    try:
        trajectory_segments(trajectory, StubTokenizer())
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_segments_empty_trajectory():
    sequence = trajectory_segments(Trajectory(), StubTokenizer())
    assert sequence.segments == []
    assert sequence.untrainable_calls == []
    assert sequence.unattributed_calls == []


def test_segments_custom_extractor_for_engine_native_shape():
    # sglang 原生形状：[[log_prob, token_id], ...] —— 训练适配层注入
    def sglang_extractor(data):
        pairs = data.get("output_token_logprobs")
        if not pairs:
            return None
        return ([pair[1] for pair in pairs], [pair[0] for pair in pairs])

    trajectory = Trajectory(
        steps=[StepRecord(node="n", payload={}, latency_ms=1.0, call_range=(0, 1))],
        llm_calls=[
            (
                {"messages": [{"role": "user", "content": "q"}]},
                {"output_token_logprobs": [[-0.1, 5], [-0.2, 6]]},
            )
        ],
    )
    sequence = trajectory_segments(
        trajectory, StubTokenizer(), logprobs_extractor=sglang_extractor
    )
    segment = sequence.segments[0]
    assert segment.trainable is True
    assert segment.response_token_ids == [5, 6]
    assert segment.response_logprobs == [-0.1, -0.2]
    assert segment.loss_mask == [0, 1, 1]


# ---- 单模型 tag 协议 + 回合记录 ----


def test_parse_action():
    assert parse_action("<search>who is x</search>") == ("search", "who is x")
    assert parse_action("<answer>Paris</answer>") == ("answer", "Paris")
    assert parse_action("no tags here") == (None, "")
    # 与 slime 语义一致：取首个匹配标签
    assert parse_action("<answer>A</answer> tail <search>q</search>") == ("answer", "A")
    # 多行内容保留（DOTALL）
    assert parse_action("<answer>\nParis\nFrance\n</answer>") == ("answer", "Paris\nFrance")
    # 空内容
    assert parse_action("<answer></answer>") == ("answer", "")


def sglang_output(tokens, text):
    return {
        "text": text,
        "meta_info": {
            "output_token_logprobs": [[lp, tid] for lp, tid in tokens],
            "finish_reason": {"type": "stop"},
        },
    }


def test_turn_recorder_builds_trajectory():
    recorder = TurnRecorder()
    recorder.record_turn(
        {"prompt": "p1", "turn": 0, "action": "search", "query": "q1"},
        sglang_output([(-0.1, 5), (-0.2, 6)], "think<search>q1</search>"),
        latency_ms=1.0,
    )
    recorder.record_turn(
        {"prompt": "p2", "turn": 1, "action": "answer", "answer": "Paris"},
        sglang_output([(-0.3, 7)], "think<answer>Paris</answer>"),
        latency_ms=2.0,
    )
    trajectory = recorder.finish({"turn": 1, "action": "answer", "answer": "Paris"})

    assert [s.node for s in trajectory.steps] == ["policy", "policy"]
    assert trajectory.steps[0].call_range == (0, 1)
    assert trajectory.steps[1].call_range == (1, 2)
    assert len(trajectory.llm_calls) == 2
    body, output = trajectory.llm_calls[0]
    assert body == {"text": "p1"}
    assert output["meta_info"]["output_token_logprobs"][0] == [-0.1, 5]
    assert trajectory.terminated is True
    assert trajectory.final_payload["answer"] == "Paris"


def test_turn_recorder_snapshot_isolation():
    recorder = TurnRecorder()
    payload = {"prompt": "p1", "nested": {"a": 1}}
    recorder.record_turn(payload, sglang_output([(-0.1, 5)], "x"))
    # 调用方事后修改不影响已记录快照
    payload["nested"]["a"] = 99
    payload["extra"] = "late"
    assert recorder.trajectory.steps[0].payload["nested"] == {"a": 1}
    assert "extra" not in recorder.trajectory.steps[0].payload

    final = {"answer": "A"}
    trajectory = recorder.finish(final)
    final["answer"] = "mutated"
    assert trajectory.final_payload["answer"] == "A"


def test_turn_recorder_composes_with_segments():
    # 闭环：tag 回合 → Trajectory → 训练分段（token id 与 logprob 同源）
    recorder = TurnRecorder()
    recorder.record_turn(
        {"prompt": "p1", "turn": 0},
        sglang_output([(-0.1, 5), (-0.2, 6)], "think<search>q</search>"),
    )
    recorder.record_turn(
        {"prompt": "p2", "turn": 1},
        sglang_output([(-0.3, 7), (-0.4, 8)], "think<answer>Paris</answer>"),
    )
    trajectory = recorder.finish({"turn": 1})

    tokenizer = StubTokenizer()
    sequence = trajectory_segments(
        trajectory, tokenizer, logprobs_extractor=sglang_logprobs_extractor
    )
    assert len(sequence.segments) == 2
    assert sequence.untrainable_calls == []
    assert sequence.unattributed_calls == []
    first, second = sequence.segments
    assert first.response_token_ids == [5, 6]
    assert first.response_logprobs == [-0.1, -0.2]
    assert first.response_text == "think<search>q</search>"  # sglang 原生 text 字段
    assert second.response_token_ids == [7, 8]
    # prompt 侧 = body {"text": "p1"}（len=2 → stub 2 个 token）→ mask 0 覆盖
    assert first.prompt_token_ids == [0, 1]
    assert first.loss_mask == [0, 0, 1, 1]
    assert second.prompt_token_ids == [0, 1]
    assert second.loss_mask == [0, 0, 1, 1]
