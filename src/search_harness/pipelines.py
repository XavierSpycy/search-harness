from typing import Any, Dict, Optional

from search_harness.config import get_env
from search_harness.engines.crawl import JinaReaderEngine
from search_harness.engines.search import DeepSeekSearchEngine
from search_harness.graph import Expr, Graph
from search_harness.llm import ChatCompletionsClient
from search_harness.llm.latest_reminder import LatestReminder, create_latest_reminder
from search_harness.nodes import (
    AnswerNode,
    FetchNode,
    IntentNode,
    ReflectNode,
    RewriteQueryNode,
    SearchNode,
)

BENCHMARK_PROMPTS = {
    "hotpotqa": {
        "intent": "You are a query understanding module for multi-hop QA. Rewrite the question into search-friendly keywords and decide whether web search is needed. Use the understand_query tool.",
        "reflect": "You assess evidence sufficiency for a multi-hop question. Choose search for missing evidence, fetch for promising pages whose full content is needed, answer when evidence is sufficient. Use the judge_evidence tool.",
        "answer": "Answer the question concisely based on the provided evidence. Cite sources with [n]. If evidence is insufficient, say you cannot answer.",
    },
    "simpleqa": {
        "intent": "You are a query understanding module for short factual questions. Rewrite the question into search keywords and decide whether web search is needed. Use the understand_query tool.",
        "reflect": "You assess evidence sufficiency for a short factual question. Choose search for missing evidence, fetch for promising pages, answer when evidence is sufficient. Use the judge_evidence tool.",
        "answer": "Give the shortest possible factual answer (a few words only), based on the provided evidence.",
    },
    "browsercomp": {
        "intent": "You are a query understanding module for web browsing tasks. Rewrite the task into search keywords and decide whether web search is needed. Use the understand_query tool.",
        "reflect": "You assess evidence sufficiency for a web browsing task. Prefer fetch when a result looks like it contains the answer and its full page content is needed. Use the judge_evidence tool.",
        "answer": "Answer the task based on the provided evidence. Cite sources with [n]. If evidence is insufficient, say you cannot complete the task.",
    },
}


def build_agentic_search_graph(
    client,
    search,
    crawl,
    benchmark: Optional[str] = None,
    max_search_retries: int = 2,
    on_chunk=None,
    answer_system_prompt: Optional[str] = None,
    latest_reminder: Optional[LatestReminder] = create_latest_reminder,
) -> Graph:
    prompts = BENCHMARK_PROMPTS.get(benchmark, {}) if benchmark else {}

    graph = Graph()
    graph.add_node(
        "intent",
        IntentNode(
            client,
            system_prompt=prompts.get("intent"),
            latest_reminder=latest_reminder,
        ),
    )
    graph.add_node("search", SearchNode(search))
    graph.add_node(
        "reflect",
        ReflectNode(
            client,
            system_prompt=prompts.get("reflect"),
            latest_reminder=latest_reminder,
        ),
    )
    graph.add_node("fetch", FetchNode(crawl))
    graph.add_node(
        "answer",
        AnswerNode(
            client,
            system_prompt=answer_system_prompt or prompts.get("answer"),
            on_chunk=on_chunk,
            latest_reminder=latest_reminder,
        ),
    )

    graph.set_entry("intent")
    # 谓词一律用 Expr（可序列化进 Graph DSL）：运行时语义与 lambda 一致，
    # 且 trace 可记录完整图定义
    graph.add_edge("intent", "search", when=Expr.cmp("need_search", "truthy"), priority=1)
    graph.add_edge("intent", "answer")
    graph.add_edge("search", "reflect")
    graph.add_edge("fetch", "reflect")
    graph.add_edge(
        "reflect",
        "answer",
        when=Expr.cmp("search_failed_count", "ge", max_search_retries),
        priority=2,
    )
    graph.add_edge("reflect", "search", when=Expr.cmp("action", "eq", "search"), priority=1)
    graph.add_edge("reflect", "fetch", when=Expr.cmp("action", "eq", "fetch"), priority=1)
    graph.add_edge("reflect", "answer")
    return graph


def build_simple_search_graph(
    client,
    search,
    on_chunk=None,
    answer_system_prompt: Optional[str] = None,
    latest_reminder: Optional[LatestReminder] = create_latest_reminder,
) -> Graph:
    graph = Graph()
    graph.add_node(
        "rewrite",
        RewriteQueryNode(client, latest_reminder=latest_reminder),
    )
    graph.add_node("search", SearchNode(search))
    graph.add_node(
        "answer",
        AnswerNode(
            client,
            system_prompt=answer_system_prompt,
            on_chunk=on_chunk,
            latest_reminder=latest_reminder,
        ),
    )
    graph.set_entry("rewrite")
    graph.add_edge("rewrite", "search")
    graph.add_edge("search", "answer")
    return graph


def _require(key: str) -> str:
    value = get_env(key)
    if not value:
        raise RuntimeError(f"缺少环境变量 {key}，请检查 .env 文件")
    return value


def default_client(
    model: Optional[str] = None,
    *,
    extra_body: Optional[Dict[str, Any]] = None,
) -> ChatCompletionsClient:
    api_key = get_env("HARNESS_LLM_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 HARNESS_LLM_API_KEY，请检查 .env 文件")
    return ChatCompletionsClient(
        api_key=api_key,
        base_url=get_env("HARNESS_LLM_BASE_URL") or "https://api.deepseek.com",
        model=model or get_env("HARNESS_LLM_MODEL") or "deepseek-flash",
        extra_body=extra_body,
    )


def default_search() -> DeepSeekSearchEngine:
    return DeepSeekSearchEngine(api_key=_require("HARNESS_LLM_API_KEY"))


def default_crawl() -> JinaReaderEngine:
    return JinaReaderEngine()
