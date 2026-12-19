# SearchHarness：训练与服务共用执行核的 Agentic Search 框架

搜索 Agent 的训练、评测与部署面临一个结构性三角约束：**服务需要按真实请求执行，训练需要按 token 级归因产生梯度，实验需要控制变量以判断改动是否有效**。当这三件事由三套代码承担时，训练与服务漂移、方法比较不可复现、训练数据缺字段、生产行为事后补丁，就不再是偶发故障，而是默认结果。

SearchHarness 的目标是把它们收回同一个执行核：服务、采集、训练与部署共用同一套协议、图语义、引擎、打分和轨迹格式；训练器接入只保留一层显式的适配边界。本文依次讨论问题定义、系统架构、五个核心设计、影子实验、训练侧与应用侧的接入取舍，以及当前尚未解决的边界。

对外，SearchHarness 同时提供 CLI、SSE 服务、Python 库和 MCP 四种薄包装；四者共享同一套节点、引擎、打分与轨迹格式，区别只在入口形态和默认装配的图。

## 1. 问题定义：三角约束与设计不变量

在展开架构之前，先形式化要解决的问题。给定查询分布 $D$ 和策略 $\pi_\theta$，搜索 Agent 的一次执行是一条轨迹 $\tau = (s_0, a_0, o_0, \dots, s_T)$，其中动作 $a_t$ 是模型决策，观测 $o_t$ 来自搜索或抓取环境。

训练侧优化的是：

$$
\max_\theta \; \mathbb{E}_{q \sim D,\; \tau \sim \pi_\theta(\cdot \mid q)} \left[ R(\tau) \right]
$$

服务侧执行的却是同一策略在另一套工程栈中的实现。SearchHarness 要求的设计不变量是：

$$
\mathrm{Exec}_{\text{serve}}(\pi) \;\equiv\; \mathrm{Exec}_{\text{eval}}(\pi) \;\equiv\; \mathrm{Exec}_{\text{train}}(\pi) \qquad (\bmod\ \mathrm{Adapter}_{\text{train}})
$$

其中 $\equiv$ 表示协议、图语义、工具引擎、打分函数与轨迹 schema 逐项一致；$\bmod\ \mathrm{Adapter}_{\text{train}}$ 表示训练器所需的 token 级适配只允许出现在唯一一层边界内。打破这个不变量，会产生四类结构性问题。

### 1.1 基线即实现：方法比较不可复现

**基线是一个代码库。** 一篇搜索 Agent 论文的「方法」通常同时包含 prompt 措辞、检索器、重试策略、截断规则、证据渲染和评分实现。两篇论文都报告同一基准集上 4pp 提升，但第一篇换了检索器，第二篇改了 prompt 并收紧重试；即使分别复现，也无法判断提升来自哪一处。

这是「实现与结论一起交付」的必然结果：只要 prompt、重试、截断、打分和证据格式中任何一项没有被固定，比较的就不是方法，而是实现。

### 1.2 双循环漂移：训练与服务执行语义分叉

**训练一个循环，服务另一个循环。** prompt 在一处改，循环在另一处改，奖励在第三处改。上线一段时间后，很难回答「线上这个决策和训练时模型学到的决策是不是同一个东西」。

更隐蔽的是，这种漂移不会报错。模型只会缓慢地学会迎合训练侧的评分器，而服务侧的请求分布、工具行为和截断策略已经与训练时不同。

### 1.3 事后采集：训练数据字段缺失

**轨迹往往是事后采集的。** 这里挂一个中间件，那里写一个日志脚本；等到真正训练时才发现，需要的字段——某一步的完整证据、某次工具调用的原始响应、某个分支的决策依据——恰好是没人记录的那些。

字段缺失不是日志粒度问题，而是数据 schema 没有和训练目标一起设计。

### 1.4 生产加固滞后：可靠性行为事后补丁

**重试、限流、URL 校验、优雅关闭与指标，通常在研究代码冻结之后才补。** 这时改执行模型代价最高；更麻烦的是，此前收集的所有实验数据都来自没有这些行为的系统，无法用于比较加固前后的差异。

这四个问题的共同点是：它们都不是建模问题，而是执行语义放在哪里、由谁维护的问题。

### 1.5 最小形式模型：状态、图、轨迹与适配器

为了后面的讨论不悬空，先把执行核压缩成四个对象。

**状态与图。** 令 $S$ 为状态载荷空间；图 $G=(V,E,v_0)$，其中每个节点 $v\in V$ 对应一个状态转移

$$
f_v : S \rightarrow S
$$

每条边 $e=(u,w,p,\phi)$ 由源节点 $u$、目标节点 $w$、整数优先级 $p$ 和谓词 $\phi:S\rightarrow\{0,1\}$ 组成。Runner 在状态 $s_i$ 执行节点 $v_i$ 后，按优先级降序选择第一条满足条件的边；同优先级按注册顺序稳定选择：

$$
s_{i+1}=f_{v_i}(s_i),\qquad
v_{i+1}=\operatorname*{arg\,max}_{(v_i,w,p,\phi)\in E,\ \phi(s_{i+1})=1} p
$$

若不存在满足条件的边，则 $v_{i+1}=\bot$，轨迹自然结束；若已执行步数达到预算 $H$ 且仍有后继节点，则轨迹被截断，记为 `truncated=true, terminated=false`。这就是 `max_iters` 的全部语义——它不是一个隐藏异常，而是轨迹上的显式状态。

**轨迹与调用归因。** 一条轨迹由步骤序列与 LLM 调用序列组成：

$$
\mathcal{T}(\tau)=\left(v_i,\ s_i,\ \ell_i,\ [a_i,b_i)\right)_{i=0}^{T-1},\qquad
\mathcal{C}(\tau)=\left(c_j\right)_{j=0}^{M-1}
$$

其中 $\ell_i$ 是节点延迟，$[a_i,b_i)$ 是本步在 $\mathcal{C}$ 中的调用区间。正常运行时满足两个不变量：

- 每个调用区间满足 $0\le a_i\le b_i\le M$；
- 所有非空区间两两不相交，且一个调用若发生在第 $i$ 步内，就必然落在 $[a_i,b_i)$ 中。

这两个不变量是训练折叠的全部依赖，后面的 `trajectory_segments` 会在越界或重叠时直接报错，而不是猜测归属。

**打分与训练适配。** 奖励函数是一个从轨迹到标量的映射 $R:\mathcal{T}\rightarrow\mathbb{R}$；训练适配器是一个受约束的映射：

$$
A_{\text{train}}:\ (\mathcal{T},\ \text{Tokenizer},\ \text{LogprobExtractor}) \rightarrow \text{TrainingSequence}
$$

它的输入只允许包含轨迹、分词器和可插拔的 logprob 提取器；它的输出是带 `loss_mask` 的训练分段。除此之外，训练侧不允许再改写策略行为。

## 2. 系统架构：一个执行核，四层共享边界

既然问题出在执行语义的归属，解法不是再写一套框架，而是让服务、实验和训练共用同一个内核。

### 2.1 四种形态：服务、采集、训练与部署

服务、实验与训练是同一个动作序列在不同尺度下的形态。SearchHarness 的执行核有四种活法：

- **服务：** 真实请求经由图执行，每次交互都可以沉淀为完整轨迹。
- **采集：** 轨迹是直接的数据资产，打分、离线分析和训练都消费它。
- **训练：** 分组 rollout 使用同一套图语义、同一套引擎和同一套打分代码。
- **部署：** 训练出的检查点替换模型端点；图、工具和尺子都不动。

两个读者对应两种入口。**研究侧**需要可比较的基线和真实数据：基线收敛进同一个仓库，用同样的引擎、图与打分，比较才第一次干净。**应用侧**通常不训练，真正的壁垒是私有工具——内部搜索、领域知识库、业务系统；他们需要一个能把这些工具接进 Agent、同时保留训练路径的服务。

### 2.2 分层与共享边界

```text
┌──────────────────────────────────────────────────────────┐
│ 接口层        SSE 服务 · CLI · Python 库 · MCP            │
├──────────────────────────────────────────────────────────┤
│ 编排层        Graph / Runner · 训练适配器                 │
├──────────────────────────────────────────────────────────┤
│ 能力层        LLM 客户端 · 搜索 · 抓取 · 技能             │
├──────────────────────────────────────────────────────────┤
│ 数据层        轨迹 · 重放 / 分叉 · 奖励                   │
├──────────────────────────────────────────────────────────┤
│ 训练层        Megatron + SGLang（经 slime）               │
└──────────────────────────────────────────────────────────┘
```

各层的职责与共享契约如下：

| 层 | 具体对象 | 共享契约 | 允许的差异 |
|---|---|---|---|
| 接口层 | SSE 服务、CLI、Python 库、MCP | 同一 Graph / Runner、同一节点与引擎 | 传输形态、默认装配的图 |
| 编排层 | Graph、Runner、训练适配器 | 节点 `forward: S → S`、边谓词、轨迹 schema | 仅 token 级训练适配 |
| 能力层 | LLM 客户端、搜索引擎、抓取引擎、Skill | 统一协议与重试/熔断语义 | 供应商与模型端点 |
| 数据层 | 轨迹、重放 / 分叉、奖励 | 轨迹格式、奖励函数接口 | 离线分析脚本 |
| 训练层 | Megatron + SGLang（slime） | 只通过适配器读取轨迹与训练序列 | 训练器实现 |

前四层在服务、评测与训练之间共享；第五层只通过一层适配器接入。适配边界为什么画在那里、代价是什么，与训练器选型绑定，放在第五节。

### 2.3 执行主链路与调用归因

一次请求穿过执行核的路径是固定的，入口只改变起点和传输方式：

```text
请求（CLI / SSE / 库 / MCP）
  └─ 构造初始状态载荷
       └─ Runner.reset：浅拷贝状态载荷，初始化步骤与调用计数
            └─ 循环: step
                 ├─ 写入 _meta（current_node / step_count / max_iters）
                 ├─ 绑定当前调用 sink（ContextVar）
                 ├─ await node.forward(payload)
                 ├─ 可选 on_output 钩子（重放 / 训练注入）
                 ├─ 记录 StepRecord（快照、延迟、call_range）
                 └─ route：按优先级求值边谓词，得到下一节点
            └─ Trajectory（steps / llm_calls / initial_payload / meta）
                 ├─ 入口层流式返回
                 ├─ 采样命中时发射 trace
                 └─ 离线进入重放 / 分叉 / 奖励计算
```

这里有两个性能与正确性的分界点。第一，**未采样请求不做步骤快照**：服务端只有在请求入口命中 trace 采样时才开启快照，避免每一步对状态载荷做深拷贝；第二，**调用归因使用上下文变量而不是全局状态**：并发 rollout 共享同一个 LLM 客户端时，每次调用会落到当前协程所属的 Runner 的调用列表，避免串轨。

## 3. 核心设计：五个共享契约

共用一个内核不是口号，它落在五个具体选择上。

### 3.1 协议即接口：原始 HTTP/SSE 与流式语义

LLM 这一层没有耦合任何厂商 SDK，而是手写 HTTP + SSE 客户端，面向 OpenAI 兼容端点。原因有三点：

- vLLM、SGLang、Ollama 与各家商业 API 都讲同一种 wire 协议，协议比 SDK 稳定；
- 流式行为完全可见，多轮 Agent 对 token 边界和首块延迟敏感，SDK 的隐藏重试与缓冲会破坏语义；
- 没有依赖风险，升级模型端点只改一个 `base_url`。

请求体保持为一个可解释的 JSON 对象：

```text
{
  "model": model,
  "messages": [message, ...],
  "stream": bool,
  "tools": [...],            # 可选
  "response_format": {...},  # 可选
  **extra_body              # 供应商扩展，例如 thinking / reasoning 开关
}
```

`Message` 的序列化保留 `system`、`user`、`assistant`、`tool` 与 `latest_reminder` 五类角色；工具调用展开为 `tool_calls` 与 `tool_call_id`。`latest_reminder` 是 DeepSeek 的用户元信息扩展，紧挨在对应的 `user` 消息之前，不插入工具调用之间；`extra_body` 让 `thinking: {"type": "disabled"}` 这类厂商级参数不污染客户端核心逻辑。两者共同说明：协议是接口，厂商能力通过消息和请求体扩展，而不是通过 SDK 分支。

流式路径显式处理「提交点」。设 `yielded_first` 表示已经向调用方交付过非空 `content`：

$$
\text{retryable} \iff \neg \text{yielded\_first} \;\land\; \text{error is transient} \;\land\; \text{attempts left}
$$

role-only 首块（`content=""`）不打开提交点，因此在其后断流仍可重试；一旦交付过任何非空内容，断流只做错误归一化，绝不重放，避免下游看到重复 token。流在 `[DONE]` 前干净 EOF 被视为截断的流而非正常完成。

```python
client = ChatCompletionsClient(
    api_key=get_env("HARNESS_LLM_API_KEY"),
    base_url="http://localhost:8000/v1",   # 换成 vLLM / SGLang 也一样
)
```

搜索与抓取采用同一思路：一个抽象接口，供应商以插件身份接入。业务逻辑不需要知道背后是 Brave、DeepSeek Search 还是本地 Meilisearch。

### 3.2 图即编排：可序列化控制流与确定性路由

Agent 本质上是一段有条件控制流：何时搜索、何时抓取、何时回答。与其为每个 Agent 写一个专用循环，不如把循环本身做成对象：节点、条件边与优先级。

```python
graph = Graph()
graph.add_node("intent", IntentNode(client))
graph.add_node("search", SearchNode(search))
graph.add_node("reflect", ReflectNode(client))
graph.add_node("fetch", FetchNode(crawl))
graph.add_node("answer", AnswerNode(client))

graph.add_edge("intent", "search", when=Expr.cmp("need_search", "truthy"), priority=1)
graph.add_edge("intent", "answer")
graph.add_edge("search", "reflect")
graph.add_edge("fetch", "reflect")
graph.add_edge("reflect", "answer", when=Expr.cmp("search_failed_count", "ge", 2), priority=2)
graph.add_edge("reflect", "search", when=Expr.cmp("action", "eq", "search"), priority=1)
graph.add_edge("reflect", "fetch", when=Expr.cmp("action", "eq", "fetch"), priority=1)
graph.add_edge("reflect", "answer")
graph.set_entry("intent")
```

这里有一个刻意分工：**判断写在节点里，路由留在图上**。节点产出 `need_search`、`action` 这类业务字段，边只做纯函数判断。路由因此可以脱离 LLM 单测，产品流程的修改落在图上，而不是框架里。

边谓词不能是任意 lambda——否则图无法进入 trace，也无法复现。实现使用一个可序列化的表达式 AST：

```text
Expr :=
    cmp(field, op, value)       op ∈ {eq, ne, lt, le, gt, ge, in, not_in,
                                     contains, truthy, falsy}
  | and(Expr, ...)
  | or(Expr, ...)
  | not(Expr)
```

`field` 支持点路径取值；缺失字段按 `None` 参与比较，排序类比较遇到 `None` 返回 `False`，避免 lambda 时代的 `KeyError`/`TypeError`。图结构可以序列化为 `{entry, nodes, edges}`，非 `Expr` 谓词在序列化时显式报错；`graph_identity` 对规范化 JSON 求 SHA-256，取前 16 个十六进制字符作为 `graph_hash` 写入 trace meta。这样「两条轨迹是否来自同一张图」不再依赖人记。

两个细节是踩坑之后定下来的：

- **`max_iters` 是唯一兜底：** 截断的轨迹显式标记 `terminated=False, truncated=True`，方便 RL 过滤。
- **失败写入状态：** `search_error` / `search_empty` / `fetch_failed` 进入状态而不是抛异常；失败是 Agent 需要学会处理的状态，不应让整个 rollout 崩掉。

`Runner` 的实际循环因此可以写成下面这段伪代码；它同时说明了钩子、快照和计步的位置：

```text
run(payload):
  s = shallow_copy(payload)
  current = graph.entry or start_node
  while current != ⊥ and step_count < max_iters:
    write _meta(current, step_count, max_iters)
    call_start = len(llm_calls)
    with call_sink(llm_calls):
      s = await node(current).forward(s)
      if on_output: await on_output(current, s)   # 在路由前覆盖输出
    record StepRecord(current, snapshot(s), latency, [call_start, len(llm_calls)))
    next = route(current, s)
    if next != ⊥ and step_count + 1 >= max_iters:
      truncated = true
    current = next
```

节点返回值是同一个状态载荷的原地修改；`Runner` 在 `reset` 时浅拷贝输入，防止污染调用方字典；每一步的快照按顶层字段深拷贝，单个字段不可拷贝时用占位标记，不让观测逻辑拖垮执行。

### 3.3 轨迹即副产物：执行器自带归因

与一些现有设计不同，SearchHarness 没有「记录器」模块。轨迹由执行器写出：

- 每一步记录状态载荷快照与延迟；
- 每次 LLM 调用记录完整请求与响应；
- 并发 rollout 共享客户端时，调用通过上下文变量归因到所属轨迹，不会串轨。

序列化后，一次采样请求就是一行 JSON，即使不依赖框架也能解析：

```json
{"event": "trace", "schema_version": 1,
 "meta": {"trace_id": "9f2c…", "graph_hash": "1b7e…"},
 "steps": [
   {"node": "intent",  "payload": {"need_search": true, "rewritten_query": "…"}, "latency_ms": 812.4, "call_range": [0, 1]},
   {"node": "search",  "payload": {"results": [{"index": 0, "title": "…", "url": "https://…"}]}, "latency_ms": 233.1, "call_range": null},
   {"node": "reflect", "payload": {"action": "answer"}, "latency_ms": 655.0, "call_range": [1, 2]},
   {"node": "answer",  "payload": {"answer": "…"}, "latency_ms": 1902.7, "call_range": [2, 3]}
 ],
 "terminated": true, "truncated": false,
 "llm_calls": [[{"model": "…", "messages": ["…"]}, {"choices": ["…"]}]]
}
```

每条轨迹的字段分成三组：

| 字段 | 用途 | 关键约束 |
|---|---|---|
| `steps[i].payload` | 该步结束后的状态快照 | 重放的恢复点；不可深拷贝的字段用占位符 |
| `steps[i].latency_ms` | 节点延迟 | 不包含路由开销 |
| `steps[i].call_range` | 本步到 LLM 调用的归因区间 | 训练折叠的唯一 token 归因依据 |
| `llm_calls[j]` | 请求体与响应原始记录 | 流式调用记录 chunk 列表 |
| `terminated` / `truncated` | 自然结束 / `max_iters` 截断 | 两者互斥，供 RL 过滤 |
| `meta` | `trace_id`、`graph_hash`、分叉血缘 | 不进状态载荷，不污染业务状态 |

调用归因的机制是一个 `ContextVar`：Runner 在每一步把 `self._llm_calls` 设为当前协程的 sink，LLM 客户端在成功返回后把 `(body, data)`（流式为 `(body, chunks)`）追加进去，Runner 在 `finally` 中恢复旧值。这样并发 rollout 不需要加锁，也不会把另一个轨迹的调用算进当前 `call_range`。

快照是有成本的：每一步深拷贝状态载荷是 $O(\text{payload})$，在未采样请求上重复 $T$ 步会放大成 $O(T\cdot\text{payload})$。因此服务端只在请求入口命中采样时传 `capture_snapshots=true`，未采样请求直接返回活状态载荷，不为旁路观测付费；训练侧需要完整快照，因为轨迹是训练数据资产。

服务侧还有一层**发射上限**：默认单行 8MB，超限时按三级截断，原 trajectory 不被修改：

1. 删除 `llm_calls`，保留步骤与快照；
2. 把每步状态载荷替换为 `{"_truncated": true}`，清空 `initial_payload` / `final_payload`；
3. 清空 steps，只保留 `meta` 中的 `trace_id`、`graph_hash`、原始字节数与步序摘要。

截断行仍符合 schema，但 `meta["emit_truncated"]=true` 会让 `replay_fork` 显式拒绝——不完整快照不能用来做反事实实验。训练侧 trace 不做这层上限：梯度需要每一条完整轨迹，训练侧按进程独立写 JSONL（文件名带 pid，避免 Ray 工作进程跨进程交错），发射失败只告警，绝不影响 rollout。

序列化使用 dataclass 类型标签（`_type`）把 `SearchResult`、`PageContent`、`Message`、`ToolCall` 还原为对象；未注册类型保留为普通字典，不丢数据。schema v1 只做加字段，破坏性变更必须升 `schema_version`，旧读者遇到新版本显式报错，绝不静默解析一个语义不明的轨迹。

### 3.4 一把尺子：统一奖励与可缓存打分

打分是评判优劣的尺子。训练用的奖励与线上评估用的指标必须是同一个函数：

```python
r = reward_fn.outcome_reward(trajectory)       # 标量结果奖励
step_rewards = reward_fn.process_rewards(trajectory)  # 可选的逐 step 分解
```

`RewardFunction` 的最小接口只有两个方法：`outcome_reward(τ) → ℝ` 与 `process_rewards(τ) → ℝ^T`。默认实现把稀疏结果奖励放在最后一步，其他步为 0；需要过程奖励时覆盖 `process_rewards`。组合打分器 `RewardSum` 是加权和：

$$
R_{\text{sum}}(\tau)=\sum_k w_k R_k(\tau)
$$

并且每个打分器必须提供 `cache_identity()`；带配置的打分器必须把配置纳入身份，例如 `RewardSum` 会把各子打分器的身份与权重拼进自己的身份。否则缓存键相同、实际打分器不同，缓存会串值。

缓存不是轨迹字段。轨迹保持纯数据、可重放；昂贵打分器（PRM、LLM 裁判）使用独立缓存文件，键为：

$$
\text{key} = \left(\text{trajectory\_key}(\tau),\ \text{reward\_fn.cache\_identity}()\right)
$$

有 `trace_id` 时 `trajectory_key` 直接取它，否则取规范化序列化内容的 SHA-256 前 16 位。缓存写入先写临时文件再 rename，读取遇到坏行跳过而不中止整次加载——缓存是可弃资产，轨迹不是。

具体打分层同样只有一份实现。EM/F1 先做标点、冠词和空白归一化；Search-R1 风格评分把格式合法性、检索命中与最终答案组合成塑形奖励；SearchGym 风格评分在最后一个 `<answer>` 与所有参考答案之间取最大 token-level F1：

$$
P=\frac{|\text{pred}\cap\text{gold}|}{|\text{pred}|},\quad
R=\frac{|\text{pred}\cap\text{gold}|}{|\text{gold}|},\quad
F_1=\frac{2PR}{P+R}
$$

训练脚本和在线评估调用同一份打分器，避免「训练奖励」和「线上指标」各自演化。

### 3.5 可靠性内建：重试、熔断、SSRF 与优雅关闭

Agent 的故障是可预见的：供应商限流、页面挂起、畸形流、恶意 URL。这些不应等到部署前才补。核心自带的默认行为包括：

**重试。** `RetryPolicy` 的退避函数是：

$$
\text{delay}(k)=\min\left(b\cdot 2^{k-1},\ d_{\max}\right)+\mathrm{Uniform}(0,j), \qquad k=1,\ldots,R
$$

默认 LLM `R=2`、引擎 `R=1`，`b=0.2s`、`d_max=2.0s`、`j=1.0s`，全部可由环境变量覆盖；非法值（负数、NaN/inf）告警后回退。异常分类决定了哪些失败值得重试：

| 类别 | 例子 | 是否重试 | 是否计入熔断 |
|---|---|---|---|
| transient | 超时、传输错误、HTTP 408/429/5xx、流在 `[DONE]` 前结束 | 是 | 重试耗尽后计一次逻辑失败 |
| permanent | 其他 4xx、非法 JSON、响应结构异常 | 否 | 否（供应商活着，只是契约/配置错） |
| unknown | 未分类异常（业务缺陷） | 否 | 否，原样上抛 |

**熔断。** 每个供应商/模型（引擎按类名与 base URL）有独立熔断器，默认连续 5 次逻辑请求失败打开 30 秒，半开只放一个探测。状态机如下：

```text
CLOSED --(连续失败 >= F)--> OPEN
OPEN --(now - opened_at >= recovery)--> HALF_OPEN
HALF_OPEN --(探测成功)--> CLOSED
HALF_OPEN --(探测失败)--> OPEN
```

状态转移携带 `(generation, is_probe)` 令牌（代次与探测标记）：每次进入 OPEN 递增代次；已在途的旧请求完成后如果代次不匹配，它的成功或失败被忽略，不会重置冷却，也不会冒充半开探测。取消和未知异常通过 `release` 释放探测槽，避免半开状态被一个永不返回的请求永久占住。

**URL 校验。** 抓取入口把不可信 URL 的合法性定义为：

$$
\operatorname{Valid}(u) \iff
\begin{cases}
\text{scheme}\in\{\text{http},\text{https}\},\\
\text{无 userinfo / 控制字符 / 非法端口},\\
|u|\le 4096,\\
\forall a\in\operatorname{DNS}(\text{host}(u)),\ a\ \text{为公网地址}
\end{cases}
$$

公网判定拒绝 loopback、private、link-local、云元数据地址、multicast、unspecified、IPv4-mapped IPv6，以及 `::/96`、`64:ff9b::/96`、`2002::/16` 等过渡地址；DNS 解析失败按 fail-closed 拒绝。`allow_private` 是显式逃生阀，供内网部署或离线评测使用；无网络引擎声明 `requires_public_urls=False` 以跳过 DNS 校验。

**沙箱。** 进程级沙箱做的是资源隔离，不是安全边界：环境变量精确白名单（`PATH`/`LANG`/`TZ` 与 `LC_*`）、`-I -B -u -X utf8`、CPU/内存 rlimit、进程组终止、超时与输出上限。它明确挡不住同 UID 下通过 `/proc` 读取宿主信息；不可信代码需要容器或独立 UID/namespace。

**优雅关闭与可观测。** 关闭顺序是：新请求立即返回 503 → `InFlightTracker` 等待在途任务，超时后取消并二次回收 → 关闭客户端与引擎连接。指标包含供应商请求/重试/耗时、熔断状态与 trips、HTTP 请求数与耗时、SSE 流时长、在途任务与 trace 发射字节数；错误返回给客户端前统一脱敏为通用摘要加 `error_id`，完整异常只进服务端日志，且错误文本不带上游 URL（避免凭证泄露）。

鉴权、限流、TLS、WAF 不做，也不打算做——那是网关的职责。

## 4. 影子实验：轨迹级反事实归因

除了五个设计选择，还有一个与训练无关、但对研究很关键的能力：影子实验。

### 4.1 聚合 A/B 的混杂问题

聚合指标的 A/B 测试只能告诉你「变了」，不能告诉你「为什么变」。设 $Y(1)$ 为干预分支的指标，$Y(0)$ 为基线分支；如果两条分支看到的历史不同，观测差异包含历史分布差异：

$$
\Delta_{\text{obs}}
= \mathbb{E}[Y(1)-Y(0)]
= \underbrace{\Delta_{\text{intervention}}}_{\text{被测改动}}
+ \underbrace{\Delta_{\text{history}}}_{\text{检索/采样/环境差异}}
$$

真实搜索环境中，前一秒和后一秒的结果可能完全不同，根本无法保证两条分支看到的历史一致；因此聚合 A/B 无法单独分离出 $\Delta_{\text{intervention}}$。

### 4.2 分叉、重放与血缘树

影子实验在真实流量上采样轨迹，从任意一步做反事实重放，再按血缘把分支组织成树。

1. **线上采样：** 请求入口决定整条轨迹是否发射；一行 JSON 带 trace 身份、图身份、每步快照和每次模型调用。采样在入口只掷一次硬币，命中才开启状态载荷快照；成本随实验预算走，而不是随流量走。
2. **离线重放：** `replay_fork` 从任一步快照恢复执行，在修改后的图、prompt 或模型下重跑。默认预算等于原轨迹剩余步数，保证分支与源可比；被发射上限截断的轨迹直接拒绝，因为快照已不完整。
3. **注入变量：** 每个节点执行后的钩子可以覆盖该节点输出——今天用于冻结模型重采样，未来用于训练侧的 on-policy 注入。
4. **血缘树对比：** 分支按 `forked_from` 归组：孤儿提升为根、环被打断、不丢轨迹。一次 prompt、模型或拓扑变更，就是对同一祖先状态的一条分支。

形式化地，给定源轨迹 $\tau$、分叉点 $k$、新图 $G'$ 和新策略 $\pi'$，重放得到：

$$
\tau' = \operatorname{Fork}(\tau,k,G',\pi')
$$

其输入状态严格取自分叉前的快照：

$$
s'_{k-1}=\operatorname{deepcopy}\left(s^{\tau}_{k-1}\right),\qquad
\text{execution starts at } v_k
$$

当 $k=0$ 时使用 `initial_payload`；默认 `max_iters = T-k`，避免新分支比原轨迹多跑而失去可比性。源轨迹的 `_meta.step_count` 被继承为绝对计步基准，因此链式分叉也能保持与在线执行一致的步数语义。每条分叉有独立 `trace_id`，`meta` 记录 `forked_from`、`fork_at`、`fork_node`。

```python
branch = await replay_fork(graph, trajectory, fork_step=k, on_output=override)
tree = build_fork_tree([trajectory, branch])
```

真正重要的性质是**锚定**：两条分支共享同一上游状态 $s_{k-1}$，差异只能来自 $k$ 步之后的干预，而不是不同的采样历史。这是它区别于看板均值对比的地方，也是服务与实验必须共用一种轨迹格式的原因。

分支树的容错规则也值得写清楚：没有 `trace_id`、父节点未知或重复、血缘成环的轨迹都会被提升为根，只断环边而不连带丢弃子孙；遍历使用迭代实现，长链不会撞递归上限。树是分析侧视图，不进入 trace schema——存储保持扁平。

### 4.3 边界：环境噪声与方差分解

影子实验也有答不了的时候：环境本身随机，$\Delta$ 会混入环境方差；配对设计只能降低、不能消除。观测差异应写成：

$$
\Delta_{\text{obs}}=\Delta_{\text{intervention}}+\varepsilon_{\text{env}},
\qquad
\operatorname{Var}(\Delta_{\text{obs}})
=\operatorname{Var}(\Delta_{\text{intervention}})
+\operatorname{Var}(\varepsilon_{\text{env}})
$$

当前实现默认不冻结环境，而是在结果里标注环境是否可复现；要做因果结论时，需要固定搜索快照或把环境方差作为配对层变量记录。

## 5. 训练侧：slime 选型、TITO 与训练算法

服务侧与通用层讲完，训练侧如何接入？

### 5.1 四条硬要求与 slime 选型

选择训练器的依据是搜索 Agent 的四条硬要求：

| 硬要求 | 为什么 | slime 的对应机制 |
|---|---|---|
| Megatron 级训练 | 策略是数十亿参数的模型，小模型训练栈迁移不过来 | Megatron 训练栈 + 标准并行配置 |
| 同一作业内 SGLang rollout | rollout 与训练共享权重，不能另起推理集群 | colocate rollout + SGLang 引擎 |
| 可插入的多轮循环 | 搜索 Agent 要搜索、抓取、决策 | 自定义生成函数 |
| 可替换奖励 / 优势 / 损失 | 格式塑形与自蒸馏超出标准 GRPO | 自定义奖励 / 优势 / 损失钩子 |

前两条决定「能不能用」，后两条决定「要改训练器多少」。slime 是少数四条同时满足、并把生成 / 奖励 / 优势 / 损失都留成钩子的训练器；换一个只支持单轮的训练器，多轮循环就得改训练器本身。

需要说明：我们没有对 verl、OpenRLHF、TRL 做基准评测，因此这是选型论证，不是最优证明。

### 5.2 TITO 不变量与编排接缝

先澄清一个边界：TITO（Token-In-Token-Out）不是 slime 独有的问题。只要做 on-policy RL，训练用的 token 与 rollout 时生成的 token 就必须是同一串，否则 logprob、损失掩码和梯度都对不上。每个训练器都会有某种 token 级边界。

设一次多轮 rollout 的策略序列由模型回复与工具观测交替组成：

$$
\underbrace{p}_{\text{prompt}}
\underbrace{y_0}_{\text{policy}}
\underbrace{o_0}_{\text{observation}}
\underbrace{y_1}_{\text{policy}}
\cdots
$$

训练不变量要求：

$$
\operatorname{tokens}_{\text{train}}
= \operatorname{tokens}_{\text{rollout}},\qquad
\operatorname{loss\_mask}_t =
\begin{cases}
1 & t\in\text{policy tokens}\\
0 & t\in\text{prompt / observation tokens}
\end{cases}
$$

并且每个策略 token 的 logprob 必须与生成时的 token id 同源对齐。训练数据面提供两条保障：

1. **`TurnRecorder`：** 每个策略回合记录成一条标准轨迹——`llm_calls` 保存「完整请求文本 + 引擎响应」，`StepRecord.call_range` 指向该回合对应的调用；`finish` 把最终状态做成独立快照。
2. **`trajectory_segments`：** 按 `call_range` 把轨迹折叠为 `CallSegment` 列表。每个分段包含 `prompt_token_ids`、`response_text`、可选的 `response_token_ids` / `response_logprobs`，以及 `loss_mask = [0]^{|P|} || [1]^{|y|}`。`call_range` 越界或重叠直接报错；没有 logprobs 的调用进入 `untrainable_calls`，没有归因的旧调用进入 `unattributed_calls`，绝不静默伪装成可训练。

Logprob 提取器是可插拔的。OpenAI 兼容形状只提供 token 字符串与 logprob，不含 token id；SGLang 原生形状 `meta_info.output_token_logprobs` 提供 `[log_prob, token_id]` 对，token 与 logprob 同源对齐，是训练侧首选。畸形条目返回 `None`，不伪造 `0.0`。

在 slime 的自定义生成中，每个回合向 SGLang 发送 `prompt + response` 全文并开启 `return_logprob`：模型回复 token 以 `trainable=True` 追加，工具观测以 `trainable=False` 追加，最终 `sample.tokens = prompt_ids + response_ids`，`sample.loss_mask` 与响应 token 一一对应；stop tags 把生成停在动作边界，避免把标签后的杂文本当成策略 token 训练。这样 TITO 由 slime 的 rollout 数据结构承载，标准轨迹由 `TurnRecorder` 承载，两者共享同一 token 序列语义。

差别在于边界画在哪、有多大。有的训练器暴露 rollout 工作进程或 agent 循环接口，外部循环可以驱动它；有的只支持单轮生成，要多轮就得改训练器。slime 的扩展点是自定义生成函数：多轮循环写在里面，奖励 / 优势 / 损失通过另外的钩子替换。这让我们不必分叉 slime，但也意味着循环必须住在生成函数里，服务侧的 `Runner` 无法直接驱动训练。

因此我们接受这处接缝。原因不是它优雅，而是替代方案更差：要么分叉一个 Megatron + SGLang 训练栈，要么放弃多轮或自定义目标。接缝只有一层适配器，代价是有界的。

约束它的手段有三个：共享打分代码、轨迹回放对比、在同一批数据上比较两侧行为。改图时训练适配层必须同步改——这是当前设计里最不优雅的一处，但它被写在这里，而不是藏在代码里。如果某个训练器的 rollout 接口允许外部循环驱动，接缝可以更小；这是「单循环」要解决的问题，见第八节。

### 5.3 已接入的训练方法

**GRPO：** 最基础的结果奖励路线。每个 prompt 采一组轨迹，组内归一化优势：

$$
\hat A_i=\frac{r_i-\mu_{\text{group}}}{\sigma_{\text{group}}+\epsilon}
$$

再用带裁剪的重要性权重更新策略。它回答的是「结果奖励能否改进多轮搜索行为」。

**Search-R1 风格基线：** 文本特殊 token 动作空间（`<search>`、`<answer>`），EM/F1 加格式塑形。当前配置为最多 2 回合、每次取 top-3 条 Serper 摘要片段；接它，是为了有一个可复现的参考方法，同时检验格式状态机和打分代码在训练与服务两侧是否真的共用。

**SearchGym 管线与 Agent：** 数据侧是 clean-room 的 mini-wiki 合成：实体关系 → wiki 文档与本地索引 → 可验证性过滤 → 简单/复杂路径采样 → QA 语言化。Agent 侧使用 `<search>` / `<access>` 两种动作，观测是 `[Doc k](url):` 和 `>>>> Page n >>>>` 块；当前配置最多 16 回合、每次取 top-5，页面正文按 25k 字符切块、最多保留 10 块。接它，是因为它提供了可控、可验证、零 API 成本的多跳环境——训练与评测都在本地 Meilisearch 上跑。

**OPSD（On-Policy Self-Distillation）：** 唯一不需要 RL 任务奖励的路线。学生只看到问题，教师额外看到已验证的解答，梯度只流经学生 logits，每题一条 rollout。我们实现了两个版本。

v1 是采样 token 逆 KL（论文的 tinker 消融），教师是固定外部服务：

```text
d_t = log π_s(y_t | s_t) − log π_t(y_t | s_t)
Ã_t = Â_t − λ · clip(d_t, −c, +c)
```

对称裁剪是我们的扩展——论文的 tinker 变体不带裁剪，实践中不太稳；默认裁剪幅度为 0.05，可关闭。

v2 是全词表广义 JSD（论文主目标），同一条 rollout 展开成学生/教师两条 batch 条目，教师侧 detach：

```text
L = (1 / Σ m_t) Σ_t m_t · min( JSD_β(p_s(·|s_t) ‖ p_t(·|s_t)), c )

β = 0:      KL(p_t ‖ p_s)
β = 1:      KL(p_s ‖ p_t)
0 < β < 1:  m = (1−β)p_s + β p_t
            JSD_β = β·KL(p_t ‖ m) + (1−β)·KL(p_s ‖ m)
```

v2 的实现约束也必须写出来：学生/教师条目按位置交错配对，微批必须是固定偶数，且 CP=1、DP=1 才能保证配对不被切开；目前教师是运行中的权重（dynamic teacher），论文的固定教师形式需要参考模型的 logits，训练器还没有暴露这个接口——这一点在第七节说明。

**共享奖励与数据准备：** 奖励（EM/F1/格式）只有一份实现，训练与评测都调它。数据准备把 FlashRAG QA 和 SearchGym 的阶段 1/2 的 jsonl 转成 slime 的 parquet 格式，保证分词器侧的 prompt 模板与训练一致；训练 rollout 的每个回合另外发射一条完整 trace（100% 全量，不采样），供离线重放与失败分析。

## 6. 应用侧：交付形态、引擎与可观测性

训练侧讲完，回到应用侧：这些能力以什么形式交付？

### 6.1 四种交付形态

**CLI 入口：** 对第一次接触的人，最短路径是 `pip install -e .` 后执行 `search-harness --input "..."`。CLI 刻意只装配 `rewrite → search → answer` 轻量图：关闭 DeepSeek 思考模式、默认注入 `latest_reminder`，用最少的顺序调用换取秒级首包时延；需要 intent / reflect / fetch 循环时再切到 `build_agentic_search_graph` 或服务端。`--input` 支持纯文本、带 `query` 的 JSON 对象和多轮 `messages`；`--debug` 直接读取 Runner 的步骤延迟与首块时间，不是另做一套计时。它不是另一套实现——节点、引擎、分阶段耗时和轨迹都来自同一个执行核。

**SSE 服务：** 搜索 Agent 的答案一段一段生成，SSE 是最小、最通用的流式协议。一个 FastAPI 进程暴露 `POST /search`、`/health`、`/metrics`，没有额外消息队列，也没有第二个服务——部署边界越小，越不容易和训练侧漂移。

**Python 库：** 同一个核心可以直接嵌入 Python，做批量 rollout 或离线评测。服务模式是包装，不是另一套实现。

**MCP 与 Skill：** 应用侧真正的壁垒通常是私有工具——内部搜索、领域知识库、业务系统。接入方式统一成 Skill 声明：名字、描述、参数、实现、说明。声明常驻上下文，详细说明只在调用时注入；工具可以是本地函数、MCP 服务，或沙箱代码。`SkillPolicyNode` 把 Skill 转成工具的 JSON Schema 交给模型，模型调用后由 `SkillNode` 把 `[skill: name]`、按需说明和 JSON 结果写回对话；`MCPServer` 与 `python_sandbox_skill` 只是 Skill 的两种来源。

### 6.2 引擎抽象、默认装配与密钥边界

**统一引擎边界。** 搜索与抓取各自只有一个抽象接口：搜索子类实现 `_search`，抓取子类实现 `_extract`；基类的 `search`/`extract` 是最终入口，统一包上 `call_with_resilience`，因此重试与熔断不是每个供应商各写一份。抓取基类声明 `requires_public_urls`，联网引擎默认真，Meilisearch 等离线内存语料显式声明 `False`，跳过 DNS 校验。当前搜索侧内置 Brave、DeepSeek Search、Meilisearch 和 mock；抓取侧有 Jina、Firecrawl、DeepSeek Fetch、Meilisearch。默认装配走 DeepSeek Search，应用侧可按场景替换：线上需要覆盖面和实时性，训练需要离线、可复现、零成本。

DeepSeek 的 Search/Fetch 接口还可配合官方 chat-demo 的默认系统提示词（`DEEPSEEK_SYSTEM_PROMPT`）以及默认注入的 `latest_reminder` 用户元信息（`create_latest_reminder`，可传 `None` 关闭）直接使用。相对时间查询会在进入搜索前被改写成具体日期，避免把旧文当「今天」。

**配置与密钥。** 非敏感配置走 `get_config`（底层供应商可替换，支持异步读取和热更新）；密钥走 `get_env`。`.env` 永不入库，`.env.example` 是提交的清单。`get_env` 对 dotenv 做惰性导入：缺失 dotenv 的训练环境直接走 `os.environ`，不会因为一个可选依赖阻断整个 import 链。

### 6.3 请求生命周期、指标与优雅关闭

**请求边界。** `SearchRequest` 严格校验：`query` 长度 1–4096、基准集字段 `benchmark` 白名单、`max_iters` 1–50、未知字段拒绝。流式请求的每个执行任务通过独立 `finish` 协程完成 trace 发射，且终止事件 `done` 在 `finally` 中入队——即使 trace 序列化失败或变慢，也不会延迟或吞掉客户端终止事件。客户端断连由显式 `aclose` 传播为任务取消，避免无消费者的 LLM/搜索继续烧钱。

**轨迹与指标。** 服务侧 trace 以结构化日志输出纯 JSON 行，不落盘；命中请求级采样才开启快照，单行超过上限按三级截断并标记 `emit_truncated`。`/metrics` 暴露供应商延迟与重试、熔断状态、请求和流结果、在途任务、trace 体积。错误链路只把通用摘要和 `error_id` 回传客户端，完整异常只进服务端日志。

**优雅关闭。** 关闭时先拒绝新请求，再排空，再关上游连接；排空每一轮重新快照任务集合，纳入等待期间新注册的任务，超时取消后还有 1 秒二次回收窗口，避免吞掉 `CancelledError` 的任务拖住进程。

## 7. 边界与不足：已知限制与非目标

1. **没有大规模训练结果。** 目前只有小规模 smoke 和单测；不同方法在真实数据上的对比、方差、成本曲线都还没有。这是最大的空白。
2. **编排接缝还在。** TITO 决定了训练循环必须复制一份；改图要同步改适配层。我们知道它在哪里，也测它，但没有消除它。
3. **OPSD 的固定教师不可用。** v2 现在只能用运行中的权重当教师；论文的固定教师需要参考 logits，训练器没暴露；v2 还受位置配对约束（固定偶数微批、CP=DP=1）。
4. **只接了一种 trainer。** slime 之外的训练器是适配器工程，不是开箱支持。
5. **沙箱不是安全边界。** 同 UID、无 namespace/seccomp；不可信代码需要容器。
6. **轨迹经济学没解决。** schema v1 只做加法；delta 编码和 v2 要等日志体积真正成为问题再动。存储与保留是部署方的政策。
7. **多实例状态是进程内的。** 熔断、在途任务、指标不跨工作进程。
8. **容量与 SLO 因部署而异。** 实现提供指标和生命周期测试，不给压测画像或 SLO。
9. **MCP 2.x 没迁移。** 适配层还钉在 1.x，上游已经改了服务端 API。
10. **相关工作没有基准对比。** 我们没有系统评测 verl / OpenRLHF / TRL，也没有在统一协议下复现 Search-R1 和 SearchGym 的全部设置——现在的定位是设计论证，不是实验结论。

## 8. 下一步：开放问题与优先级

如果继续做，优先级如下：

- **单循环：** 让训练与服务真正共用一套编排。可能路径是让执行器直接产出 token 级输出，或在训练器里实现图语义；两种都不便宜，但这是最值得解的问题。
- **固定教师：** 把参考模型的 logits 接进 OPSD v2，补齐论文的主配置。
- **跨训练器适配层：** 抽象出最小的 rollout / 奖励 / 损失接口，让换训练器真的只是换适配器。
- **轨迹 v2：** 等日志体积成为瓶颈时，做 delta 编码和更紧的 schema。
- **规模评测：** 在公开基准集和多跳合成数据上补齐基线、消融和方差。
- **社区化：** 把基线收敛进同一个仓库是初始动机；现在只有两条路线，希望后面每多一篇论文，下一个人少搭一次环境。

## 9. 结论：把执行语义收回一个归属

SearchHarness 的设计起点是一个工程判断：搜索 Agent 的方法比较、训练一致性和生产可靠性，最终都取决于执行语义是否只有一个归属。我们把服务、采集、训练和部署放进同一个执行核，共享协议、图语义、引擎、打分与轨迹格式；训练器接入保留一层显式、有界、可测试的适配边界。这层接缝不是免费的，但它被放在台面上，可以用共享打分、回放对比和同数据比较来约束。

当前实现仍缺少大规模训练结果，单循环与固定教师也尚未完成。这份文档因此不是结果报告，而是一份可被反驳的设计说明：如果某处的取舍不成立，欢迎直接指出。
