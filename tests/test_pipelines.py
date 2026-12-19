"""pipelines：benchmark prompt 注入、图结构、default_* 工厂的 env 契约。"""

import asyncio

import pytest

from search_harness.config import env as env_module
from search_harness.config.constant.prompts import INTENT_SYSTEM_PROMPT
from search_harness.engines.crawl import JinaReaderEngine
from search_harness.engines.search import DeepSeekSearchEngine
from search_harness.llm import ChatCompletionsClient
from search_harness.llm.latest_reminder import create_latest_reminder
from search_harness.pipelines import (
    BENCHMARK_PROMPTS,
    build_agentic_search_graph,
    build_simple_search_graph,
    default_client,
    default_crawl,
    default_search,
)


def test_benchmark_prompts_injected():
    for benchmark, prompts in BENCHMARK_PROMPTS.items():
        graph = build_agentic_search_graph(
            client=None, search=None, crawl=None, benchmark=benchmark
        )
        assert graph.get_node("intent")._system_prompt == prompts["intent"]
        assert graph.get_node("reflect")._system_prompt == prompts["reflect"]
        assert graph.get_node("answer")._system_prompt == prompts["answer"]


def test_unknown_benchmark_uses_default_prompts():
    # 未知 benchmark 查表为空：节点回退默认 prompt（当前行为，测试锁住它）
    graph = build_agentic_search_graph(client=None, search=None, crawl=None, benchmark="unknown")
    assert graph.get_node("intent")._system_prompt == INTENT_SYSTEM_PROMPT


def test_no_benchmark_uses_default_prompts():
    graph = build_agentic_search_graph(client=None, search=None, crawl=None)
    assert graph.get_node("intent")._system_prompt == INTENT_SYSTEM_PROMPT


def test_graph_structure():
    graph = build_agentic_search_graph(client=None, search=None, crawl=None)
    assert graph.entry == "intent"
    assert set(graph.node_names()) == {"intent", "search", "reflect", "fetch", "answer"}

    edges = graph.edge_entries()
    assert {(src, dst) for src, _, _, dst in edges} == {
        ("intent", "search"),
        ("intent", "answer"),
        ("search", "reflect"),
        ("fetch", "reflect"),
        ("reflect", "answer"),
        ("reflect", "search"),
        ("reflect", "fetch"),
    }
    # 优先级：intent 需要搜索时先走 search；reflect 的 search/fetch 边优先于兜底 answer
    intent_edges = {(dst, priority) for src, priority, _, dst in edges if src == "intent"}
    assert intent_edges == {("search", 1), ("answer", 0)}
    reflect_edges = {(dst, priority) for src, priority, _, dst in edges if src == "reflect"}
    assert reflect_edges == {("answer", 2), ("search", 1), ("fetch", 1), ("answer", 0)}


def test_simple_graph_structure():
    graph = build_simple_search_graph(client=None, search=None)
    assert graph.entry == "rewrite"
    assert set(graph.node_names()) == {"rewrite", "search", "answer"}
    edges = graph.edge_entries()
    assert {(src, dst) for src, _, _, dst in edges} == {
        ("rewrite", "search"),
        ("search", "answer"),
    }


def test_simple_graph_prompt_reminder_and_chunks():
    seen = []
    reminder = "2026-11-09,星期一,,Web,中文"
    graph = build_simple_search_graph(
        client=None,
        search=None,
        on_chunk=seen.append,
        answer_system_prompt="自定义回答提示",
        latest_reminder=reminder,
    )
    assert graph.get_node("rewrite")._latest_reminder == reminder
    assert graph.get_node("answer")._latest_reminder == reminder
    assert graph.get_node("answer")._system_prompt == "自定义回答提示"
    assert graph.get_node("answer")._on_chunk == seen.append


def test_graph_builders_enable_latest_reminder_by_default():
    simple = build_simple_search_graph(client=None, search=None)
    assert simple.get_node("rewrite")._latest_reminder is create_latest_reminder
    assert simple.get_node("answer")._latest_reminder is create_latest_reminder

    agentic = build_agentic_search_graph(client=None, search=None, crawl=None)
    for name in ("intent", "reflect", "answer"):
        assert agentic.get_node(name)._latest_reminder is create_latest_reminder

    disabled = build_simple_search_graph(client=None, search=None, latest_reminder=None)
    assert disabled.get_node("rewrite")._latest_reminder is None
    assert disabled.get_node("answer")._latest_reminder is None


def test_max_search_retries_encodes_into_edge_expr():
    graph = build_agentic_search_graph(
        client=None, search=None, crawl=None, max_search_retries=3
    )
    expr = [
        when
        for src, _, when, dst in graph.edge_entries()
        if src == "reflect" and dst == "answer" and when is not None
    ][0]
    assert expr.field == "search_failed_count"
    assert expr.cmp_op == "ge"
    assert expr.value == 3


def test_default_requires_env(monkeypatch):
    # 强制跳过 .env 加载：验证"缺失即报错"的契约不受本地 .env 干扰
    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.delenv("HARNESS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("HARNESS_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("HARNESS_LLM_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="HARNESS_LLM_API_KEY"):
        default_client()
    with pytest.raises(RuntimeError, match="HARNESS_LLM_API_KEY"):
        default_search()


def test_default_client_ignores_legacy_deepseek_key(monkeypatch):
    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.delenv("HARNESS_LLM_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "legacy-key")
    with pytest.raises(RuntimeError, match="HARNESS_LLM_API_KEY"):
        default_client()


def test_default_client_env_override(monkeypatch):
    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.setenv("HARNESS_LLM_API_KEY", "generic-key")
    monkeypatch.setenv("HARNESS_LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("HARNESS_LLM_MODEL", "qwen2.5-3b")

    client = default_client()
    assert client._base_url == "http://localhost:8000/v1"
    assert client._model == "qwen2.5-3b"
    asyncio.run(client.close())

    overridden = default_client(model="custom-model")
    assert overridden._model == "custom-model"
    asyncio.run(overridden.close())

    with_extra = default_client(extra_body={"thinking": {"type": "disabled"}})
    assert with_extra._extra_body == {"thinking": {"type": "disabled"}}
    asyncio.run(with_extra.close())


def test_default_factories_with_env(monkeypatch):
    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.setenv("HARNESS_LLM_API_KEY", "test-llm-key")
    monkeypatch.delenv("HARNESS_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("HARNESS_LLM_MODEL", raising=False)

    client = default_client()
    assert isinstance(client, ChatCompletionsClient)
    assert client._model == "deepseek-flash"
    asyncio.run(client.close())

    search = default_search()
    assert isinstance(search, DeepSeekSearchEngine)
    asyncio.run(search.close())

    crawl = default_crawl()
    assert isinstance(crawl, JinaReaderEngine)
    asyncio.run(crawl.close())


def test_answer_system_prompt_override():
    graph = build_agentic_search_graph(
        client=None,
        search=None,
        crawl=None,
        answer_system_prompt="自定义系统提示",
    )
    assert graph.get_node("answer")._system_prompt == "自定义系统提示"


def test_latest_reminder_passed_to_reasoning_nodes():
    reminder = "2026-11-09,星期一,,Web,中文"
    graph = build_agentic_search_graph(
        client=None, search=None, crawl=None, latest_reminder=reminder
    )
    for name in ("intent", "reflect", "answer"):
        assert graph.get_node(name)._latest_reminder == reminder
