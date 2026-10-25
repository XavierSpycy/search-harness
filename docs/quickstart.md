# 快速开始

## 服务端

```bash
# .env 里配置 DEEPSEEK_API_KEY 与 SEARCHAPI_IO_API_KEY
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
