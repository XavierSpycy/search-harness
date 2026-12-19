# 快速开始

## CLI

在仓库目录安装后可单次运行（回答流式输出到 stdout；等待时可交互终端在 stderr 显示动态 `Thinking.` 指示，首个回答到达后变为 `Thought for N s`，非 TTY 自动关闭）：

```bash
pip install -e .   # 让当前环境生成 search-harness 入口

search-harness --input "帮我查一下今天的天气"
search-harness --input '{"query": "帮我查一下今天的天气"}' --model deepseek-flash
search-harness --input '{"messages": [
  {"role": "user", "content": "谁写了《百年孤独》？"},
  {"role": "assistant", "content": "加西亚·马尔克斯。"},
  {"role": "user", "content": "他还有哪些代表作？"}
]}'
# 未安装入口时等价：
python -m search_harness --input "帮我查一下今天的天气"
```

- `--input` 支持三种形式：
  - 纯查询文本；
  - 包含非空字符串字段 `query` 的 JSON 对象字符串；JSON 对象会原样作为 Runner 初始 payload（额外字段保留）；
  - 多轮对话 JSON：`{"messages": [...]}` 或直接 JSON 数组，消息角色仅支持 `user` / `assistant`，最后一条必须是 `user`（作为当前 `query`），之前消息作为 `history` 传给 rewrite / answer 节点。
- CLI 默认使用最简单的 `rewrite → search → answer` 图（2 次 LLM 调用 + 1 次 DeepSeek 搜索），搜索默认走 `DeepSeekSearchEngine`（`POST /v1/tools/search`，与 LLM 共用 `HARNESS_LLM_API_KEY`）；图构建器默认注入 `latest_reminder=create_latest_reminder` 让模型知道当前日期并把“今天/最新”等相对时间改写为具体日期；同时显式传入 DeepSeek `thinking: {"type": "disabled"}` 关闭推理模式以降低首包时延。需要 intent / reflect / fetch 循环时可在代码里使用 `build_agentic_search_graph`（服务端使用该完整图，不关闭思考模式）。
- `system` 消息不支持：各节点系统提示词由 SearchHarness 固定管理，无法通过 `--input` 覆盖。
- `--model` 覆盖 `HARNESS_LLM_MODEL`（默认 `deepseek-flash`）；其余配置沿用 `.env` / 环境变量（LLM 与 DeepSeek Search 共用 `HARNESS_LLM_API_KEY`）。
- `--debug` 在 stderr 输出各节点耗时、首个回答块耗时与总耗时（不影响 stdout 的回答流）。
- 未安装入口时可用 `python -m search_harness --input "..."`（与 `search-harness` 等价）；运行时错误输出到 stderr 并返回非零退出码。

### CLI 首包时延实测

测试条件：2026-12-19，macOS 本地网络，`deepseek-flash`，CLI 默认图（`rewrite → search → answer`，关闭思考模式，启用 `latest_reminder`）；10 条不同领域 query 串行执行。首包时延 = 从命令开始到 stdout 收到首个非空回答块，总耗时 = 完整回答输出结束。

| 领域 | Query | 首包 (ms) | 总耗时 (ms) |
|---|---|---:|---:|
| 科技 | 2026年人工智能芯片行业有哪些重要进展？ | 1131 | 4276 |
| 财经 | 最近美联储利率决议对全球市场有什么影响？ | 1228 | 10193 |
| 体育 | 2026年世界杯冠军是哪支球队？ | 1439 | 2913 |
| 娱乐 | 2026年有哪些值得关注的国产电影？ | 1272 | 6832 |
| 健康 | 冬季流感高发期应该如何预防？ | 1241 | 4596 |
| 天气 | 今天上海天气怎么样？ | 1226 | 2452 |
| 国际 | 2026年国际气候谈判最新进展是什么？ | 1109 | 4734 |
| 科学 | 詹姆斯·韦布空间望远镜最近有什么新发现？ | 1630 | 5307 |
| 文化 | 中国春节有哪些主要传统习俗？ | 1101 | 3869 |
| 汽车 | 2026年新能源汽车销量排名如何？ | 1272 | 4554 |

首包时延范围 1101–1630 ms（均值 1265 ms，中位数 1234 ms）；总耗时范围 2452–10193 ms（均值 4973 ms）。含相对时间的 query 会按 `latest_reminder` 自动解析为当前日期后再搜索。结果受网络与上游服务波动影响，可用 `--debug` 复测分阶段耗时。

## 服务端

```bash
# .env 里配置 HARNESS_LLM_API_KEY（服务端默认使用 DeepSeek Search，共用该 key）
# 换模型端点：设置 HARNESS_LLM_BASE_URL / HARNESS_LLM_MODEL（任何 OpenAI 兼容端点）
uvicorn search_harness.server:app --port 8000
```

SSE 流式请求：

```bash
curl -N -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "谁写了《百年孤独》？"}'
```

可选参数：`benchmark`（hotpotqa/simpleqa/browsercomp 的 prompt 集）、`max_iters`（1-50，默认 15）。

## 图执行（库调用）

```python
from search_harness.graph import Graph, Runner
from search_harness.nodes import IntentNode, SearchNode

graph = Graph()
graph.add_node("intent", IntentNode(client))
graph.add_node("search", SearchNode(engine))
graph.add_edge("intent", "search")
graph.set_entry("intent")

trajectory = await Runner(graph, max_iters=15).run({"query": "..."})
```

## DeepSeek 搜索/抓取与默认系统提示词（应用侧示例）

`DeepSeekSearchEngine` 与 `DeepSeekFetchEngine` 对接 DeepSeek 独立 Search/Fetch API
（`POST https://api.deepseek.com/v1/tools/search|fetch`），与 LLM 共用 DeepSeek 平台 API Key。
`DEEPSEEK_SYSTEM_PROMPT` 取自官方 [chat-demo](https://github.com/deepseek-ai/chat-demo)
的默认系统提示词（`该助手为DeepSeek，由深度求索公司创造。`），可直接作为回答节点的系统提示。

```python
import asyncio

from search_harness.config import DEEPSEEK_SYSTEM_PROMPT, get_env
from search_harness.engines.crawl import DeepSeekFetchEngine
from search_harness.engines.search import DeepSeekSearchEngine
from search_harness.graph import Runner
from search_harness.llm import ChatCompletionsClient
from search_harness.pipelines import build_agentic_search_graph


async def main():
    api_key = get_env("HARNESS_LLM_API_KEY")
    client = ChatCompletionsClient(
        api_key=api_key,
        base_url="https://api.deepseek.com",
        model="deepseek-flash",
    )
    search = DeepSeekSearchEngine(api_key=api_key)
    crawl = DeepSeekFetchEngine(api_key=api_key)
    graph = build_agentic_search_graph(
        client,
        search,
        crawl,
        answer_system_prompt=DEEPSEEK_SYSTEM_PROMPT,
    )
    try:
        trajectory = await Runner(graph, max_iters=15).run(
            {"query": "谁写了《百年孤独》？"}
        )
        print(trajectory.final_payload["answer"])
    finally:
        await client.close()
        await search.close()
        await crawl.close()


asyncio.run(main())
```

- `DeepSeekSearchEngine(need_content=True)` 让搜索结果直接携带网页正文（`SearchResult.content`）；`summary` 字段映射为 `SearchResult.snippet`。
- 图构建器默认在每个推理节点的 `user` 消息前注入 `latest_reminder`（格式 `<date>,<weekday>,<location>,<platform>,<language>`，如 `2026-11-09,星期一,新加坡,Web,中文`），默认使用 `create_latest_reminder` 每次 LLM 调用实时生成；需要位置、语言或平台时可传 `lambda: create_latest_reminder(location="新加坡", language="English", platform="App")`。该角色是 DeepSeek 扩展；使用非 DeepSeek 端点时传 `latest_reminder=None` 关闭，也可用 `Message.latest_reminder(...)` 手工构造。
- DeepSeek 的搜索语法（`site:`、`lang:`、`after:`、`before:`、`"精确短语"` 等）直接写在 `query` 里；`country_code` / `language_code` / `freshness` 不会发送。
- Search/Fetch 按成功请求计费，生产使用前请确认配额与 QPS；完整字段与错误码见 DeepSeek 官方文档。

## 采样与 trace

```bash
SHADOW_SAMPLING_RATE=0.1 uvicorn search_harness.server:app
```

命中采样的请求发射一行纯 JSON（`search_harness.trace` logger，stdout）。离线解析：

```python
from search_harness.graph import read_trajectories
trajectories = list(read_trajectories("service.log", strict=False))
```

## shadow 对比与 replay

```python
from search_harness.graph import replay_fork

baseline = trajectories[0]           # 旧图（基线）的轨迹
forked = await replay_fork(graph_v2, baseline, payload)  # 新图从分叉点重放
```

## 训练（slime）

```bash
python experiments/train.py --custom-generate-function-path slime_generate.generate \
  --custom-rm-path slime_generate.reward_func ...
```

训练 trace 经同一 logger 发射（`slime_generate` 内带防护，失败只告警）；`trajectory_segments` 折叠为训练序列。

## 测试与 CI

```bash
pytest tests --cov=search_harness --cov-fail-under=90
ruff check src tests experiments
```
