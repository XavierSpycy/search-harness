"""训练数据面：单模型 tag 协议、回合记录、训练序列折叠。

训练侧采用单模型协议（一个模型扮演全部节点，<think>/<search>/
<answer> 定界），应用侧的多模型 Graph 不受影响。本模块与训练框架
解耦：tokenizer 按 Protocol 注入（HF fast tokenizer 的
``apply_chat_template`` 即满足），logprobs 提取器可插拔——默认解析
OpenAI 兼容形状（已对 DeepSeek 实测），训练引擎原生形状（sglang
的 ``output_token_logprobs`` ``[[log_prob, token_id], ...]``）由
``sglang_logprobs_extractor`` 提供。

训练循环本体（引擎调用、搜索执行）在 experiments/ 的 slime 适配层；
``TurnRecorder`` 把每个策略回合记录成 harness 标准轨迹（StepRecord +
call_range 归因），再经 ``trajectory_segments`` 折叠为训练分段——
训练 rollout 因此天然产出可 replay/shadow 分析的轨迹。

分段语义与 slime 对齐：策略 token（loss_mask=1）与 prompt/上下文
token（loss_mask=0）分开；一次调用 = 一个分段，prompt 侧包含该回合
的全部上下文（tool 结果也在里面，天然 mask=0）。

不可训练的部分绝不静默丢弃：无 logprobs 的调用（function-calling/
流式生成）与无归因的调用（旧轨迹）都显式报告。
"""
import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from search_harness.graph.trace import StepRecord, Trajectory


class Tokenizer(Protocol):
    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs) -> List[int]:
        """按对话模板渲染 token ids（HF fast tokenizer 语义）。"""

    def encode(self, text: str) -> List[int]:
        """纯文本编码（引擎原生接口的 prompt 侧）。"""


# 返回 (response_token_ids, response_logprobs)；两者都可为 None：
# OpenAI 兼容形状不含 token id；整体返回 None 表示该调用无 logprobs。
# 畸形条目（缺 logprob、非数值、pair 不完整）也返回 None——不伪造数据。
LogprobsExtractor = Callable[
    [Any], Optional[Tuple[Optional[List[int]], Optional[List[float]]]]
]


def openai_logprobs_extractor(data: Any) -> Optional[Tuple[None, Optional[List[float]]]]:
    """默认提取器：OpenAI 兼容形状 ``choices[0].logprobs.content``。

    该形状只有 token 字符串/logprob，不含 token id（token_ids=None）；
    无 logprobs（未请求、function-calling、流式记录、字段为 null）或
    条目畸形时返回 None。
    """
    if not isinstance(data, dict):
        # 流式调用记录的是 chunk 列表：必然无 logprobs
        return None
    choice = data.get("choices", [{}])[0] if data.get("choices") else {}
    entries = (choice.get("logprobs") or {}).get("content")
    if not entries:
        return None
    values = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        logprob = entry.get("logprob")
        if not isinstance(logprob, (int, float)):
            return None
        values.append(logprob)
    return (None, values)


def sglang_logprobs_extractor(
    data: Any,
) -> Optional[Tuple[Optional[List[int]], Optional[List[float]]]]:
    """sglang 引擎原生形状：``meta_info.output_token_logprobs``。

    每项 ``[log_prob, token_id]``——token 与 logprob 同源对齐，
    训练侧首选（免去 OpenAI 兼容形状无 id 的重建问题）。
    """
    if not isinstance(data, dict):
        return None
    pairs = (data.get("meta_info") or {}).get("output_token_logprobs")
    if not pairs:
        return None
    ids, logprobs = [], []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            return None
        logprob, token_id = pair[0], pair[1]
        if not isinstance(logprob, (int, float)) or not isinstance(token_id, int):
            return None
        ids.append(token_id)
        logprobs.append(logprob)
    return (ids, logprobs)


# 单模型 tag 协议：与 experiments/slime_generate.postprocess_predictions
# 保持一致（同一正则、取首个匹配），保证 format reward 机器语义不变
_TAG_PATTERN = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)


def parse_action(prediction: str) -> Tuple[Optional[str], str]:
    """解析单模型协议的回合动作：返回 (action, content)。

    action ∈ {"search", "answer"}；无有效标签返回 (None, "")。
    """
    match = _TAG_PATTERN.search(prediction)
    if not match:
        return None, ""
    return match.group(1), match.group(2).strip()


@dataclass
class TurnRecorder:
    """把单模型 tag 循环的每个策略回合记录成 harness 标准轨迹。

    每个回合 = 一步（node 名固定 "policy"），call_range 归因到
    trajectory.llm_calls 中本回合的引擎调用记录。调用方在每次引擎
    调用后调用 ``record_turn(payload, output)``，payload 为回合级
    状态快照（turn 序号、动作、观察文本等，由调用方组织），output
    为引擎响应原始 dict（sglang 形状，供折叠提取）。
    """

    node: str = "policy"

    def __init__(self, node: str = "policy"):
        self.node = node
        self.trajectory = Trajectory()
        self._call_count = 0

    def record_turn(
        self,
        payload: Dict[str, Any],
        output: Dict[str, Any],
        latency_ms: float = 0.0,
    ) -> None:
        """payload["prompt"] 必须是**完整请求文本**（含此前累积的响应与
        观察——引擎每次收到的就是 prompt+response 全文），折叠时的
        prompt 侧 token 才与推理端对齐。"""
        call_index = self._call_count
        prompt_text = payload.get("prompt", "")
        self.trajectory.llm_calls.append(({"text": prompt_text}, output))
        self._call_count += 1
        self.trajectory.steps.append(
            StepRecord(
                node=self.node,
                payload=self._snapshot(payload),
                latency_ms=latency_ms,
                call_range=(call_index, call_index + 1),
            )
        )

    def finish(
        self,
        final_payload: Dict[str, Any],
        terminated: bool = True,
        truncated: bool = False,
    ) -> Trajectory:
        """收尾并返回轨迹：final_payload 与调用方后续修改隔离。"""
        self.trajectory.final_payload = self._snapshot(final_payload)
        self.trajectory.terminated = terminated
        self.trajectory.truncated = truncated
        return self.trajectory

    @staticmethod
    def _snapshot(payload: Dict[str, Any]) -> Dict[str, Any]:
        # 与 Runner._snapshot 同语义：按顶层 key 深拷贝，失败打标记
        snapshot: Dict[str, Any] = {}
        for key, value in payload.items():
            try:
                snapshot[key] = copy.deepcopy(value)
            except Exception:
                snapshot[key] = f"<不可深拷贝: {type(value).__name__}>"
        return snapshot


@dataclass
class CallSegment:
    step_index: int
    call_index: int
    prompt_token_ids: List[int]
    response_text: str
    response_token_ids: Optional[List[int]] = None
    response_logprobs: Optional[List[float]] = None

    @property
    def trainable(self) -> bool:
        return self.response_logprobs is not None

    @property
    def response_token_count(self) -> int:
        return len(self.response_logprobs) if self.response_logprobs is not None else 0

    @property
    def loss_mask(self) -> List[int]:
        """prompt/上下文 token=0，策略 token=1。"""
        return [0] * len(self.prompt_token_ids) + [1] * self.response_token_count


@dataclass
class TrainingSequence:
    segments: List[CallSegment] = field(default_factory=list)
    # 有归因但响应无 logprobs 的调用（function-calling/流式）：不可训练
    untrainable_calls: List[int] = field(default_factory=list)
    # 无 call_range 归因的调用（旧版轨迹）：无法判断归属
    unattributed_calls: List[int] = field(default_factory=list)


def _response_text(data: Any) -> str:
    """提取响应文本：兼容 sglang 原生（data["text"]）、OpenAI 兼容
    （choices[0].message.content）与流式记录（chunk 列表拼接）。"""
    if isinstance(data, dict):
        text = data.get("text")
        if isinstance(text, str):
            return text
        choice = data.get("choices", [{}])[0] if data.get("choices") else {}
        return choice.get("message", {}).get("content") or ""
    if isinstance(data, list):
        parts = []
        for chunk in data:
            if isinstance(chunk, dict):
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if isinstance(delta, dict) and delta.get("content"):
                    parts.append(delta["content"])
        return "".join(parts)
    return ""


def _prompt_token_ids(body: Any, tokenizer: Tokenizer) -> List[int]:
    """prompt 侧渲染：chat 记录走 messages 模板（带生成头，与推理端
    对齐），引擎原生记录（body={"text": ...}）走纯文本编码。"""
    messages = body.get("messages") if isinstance(body, dict) else None
    if messages is not None:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    text = body.get("text", "") if isinstance(body, dict) else ""
    return tokenizer.encode(text)


def trajectory_segments(
    trajectory: Trajectory,
    tokenizer: Tokenizer,
    logprobs_extractor: LogprobsExtractor = openai_logprobs_extractor,
) -> TrainingSequence:
    """按 step 的 call_range 把每次 LLM 调用折叠为训练分段。"""
    sequence = TrainingSequence()
    seen: set = set()
    for step_index, step in enumerate(trajectory.steps):
        if not step.call_range:
            continue
        start, end = step.call_range
        if not (0 <= start <= end <= len(trajectory.llm_calls)):
            raise ValueError(
                f"step {step_index} 的 call_range {step.call_range} 非法："
                f"应满足 0 <= start <= end <= {len(trajectory.llm_calls)}"
            )
        for call_index in range(start, end):
            if call_index in seen:
                raise ValueError(
                    f"call_range 重叠：call {call_index} 被多个 step 归因（轨迹损坏？）"
                )
            seen.add(call_index)
            body, data = trajectory.llm_calls[call_index]
            extracted = logprobs_extractor(data)
            if extracted is None:
                sequence.untrainable_calls.append(call_index)
                response_ids, response_logprobs = None, None
            else:
                response_ids, response_logprobs = extracted
            sequence.segments.append(
                CallSegment(
                    step_index=step_index,
                    call_index=call_index,
                    prompt_token_ids=_prompt_token_ids(body, tokenizer),
                    response_text=_response_text(data),
                    response_token_ids=response_ids,
                    response_logprobs=response_logprobs,
                )
            )

    sequence.unattributed_calls = [
        index for index in range(len(trajectory.llm_calls)) if index not in seen
    ]
    return sequence
