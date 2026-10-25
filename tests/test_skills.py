import asyncio
import json

import httpx

from search_harness.graph import Graph, Runner
from search_harness.llm import ChatCompletionsClient, Message
from search_harness.skills import Skill, SkillNode, SkillPolicyNode


def scripted_transport(responses):
    counter = {"i": 0}

    def handler(request):
        idx = counter["i"]
        counter["i"] += 1
        return httpx.Response(200, json=responses[idx])

    return httpx.MockTransport(handler)


TOOL_CALL_RESPONSE = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "add", "arguments": json.dumps({"a": 1, "b": 2})},
                    }
                ],
            }
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

PLAIN_ANSWER_RESPONSE = {
    "choices": [{"message": {"role": "assistant", "content": "答案是 3"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


async def add_handler(arguments):
    return {"sum": arguments["a"] + arguments["b"]}


ADD_SKILL = Skill(
    name="add",
    description="计算两个整数之和",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
    handler=add_handler,
    instructions="把两个整数相加，返回它们的和。",
)


def make_skill_graph(client):
    graph = Graph()
    graph.add_node("policy", SkillPolicyNode(client, [ADD_SKILL]))
    graph.add_node("skill:add", SkillNode(ADD_SKILL))
    graph.set_entry("policy")
    graph.add_edge(
        "policy",
        "skill:add",
        when=lambda p: bool(p.get("skill_call")) and p["skill_call"]["name"] == "add",
        priority=1,
    )
    graph.add_edge("skill:add", "policy")
    return graph


def initial_payload():
    return {
        "messages": [
            Message.system("调用技能完成任务。"),
            Message.user("1+2 等于几？"),
        ]
    }


def test_skill_loop_end_to_end():
    client = ChatCompletionsClient(
        api_key="test", base_url="http://test",
        transport=scripted_transport([TOOL_CALL_RESPONSE, PLAIN_ANSWER_RESPONSE]),
    )
    graph = make_skill_graph(client)
    trajectory = asyncio.run(Runner(graph).run(initial_payload()))

    assert [s.node for s in trajectory.steps] == ["policy", "skill:add", "policy"]
    assert trajectory.terminated
    assert trajectory.final_payload["answer"] == "答案是 3"
    assert trajectory.final_payload["skill_calls"] == [
        {"name": "add", "arguments": {"a": 1, "b": 2}}
    ]


def test_progressive_disclosure():
    client = ChatCompletionsClient(
        api_key="test", base_url="http://test",
        transport=scripted_transport([TOOL_CALL_RESPONSE, PLAIN_ANSWER_RESPONSE]),
    )
    graph = make_skill_graph(client)
    trajectory = asyncio.run(Runner(graph).run(initial_payload()))

    first_request, second_request = [body for body, _ in trajectory.llm_calls]
    first_contents = [m.get("content") or "" for m in first_request["messages"]]
    second_contents = [m.get("content") or "" for m in second_request["messages"]]

    assert not any("把两个整数相加" in c for c in first_contents), "L2 说明不应出现在调用前"
    assert any("把两个整数相加" in c for c in second_contents), "L2 说明应随结果回灌"
    assert first_request["tools"][0]["function"]["name"] == "add"


def test_direct_answer_terminates():
    client = ChatCompletionsClient(
        api_key="test", base_url="http://test",
        transport=scripted_transport([PLAIN_ANSWER_RESPONSE]),
    )
    graph = make_skill_graph(client)
    trajectory = asyncio.run(Runner(graph).run(initial_payload()))

    assert [s.node for s in trajectory.steps] == ["policy"]
    assert trajectory.final_payload["answer"] == "答案是 3"
    assert trajectory.final_payload["skill_calls"] == []
