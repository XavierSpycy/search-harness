"""pipelines：benchmark prompt 注入、图结构、default_* 工厂的 env 契约。"""

import asyncio

import pytest

from search_harness.config import env as env_module
from search_harness.config.constant.prompts import INTENT_SYSTEM_PROMPT
from search_harness.engines.crawl import JinaReaderEngine
from search_harness.engines.search import SearchapiSearchEngine
from search_harness.llm import ChatCompletionsClient
from search_harness.pipelines import (
    BENCHMARK_PROMPTS,
    build_agentic_search_graph,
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
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("SEARCHAPI_IO_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        default_client()
    with pytest.raises(RuntimeError, match="SEARCHAPI_IO_API_KEY"):
        default_search()


def test_default_factories_with_env(monkeypatch):
    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-llm-key")
    monkeypatch.setenv("SEARCHAPI_IO_API_KEY", "test-search-key")

    client = default_client()
    assert isinstance(client, ChatCompletionsClient)
    asyncio.run(client.close())

    search = default_search()
    assert isinstance(search, SearchapiSearchEngine)
    asyncio.run(search.close())

    crawl = default_crawl()
    assert isinstance(crawl, JinaReaderEngine)
    asyncio.run(crawl.close())
