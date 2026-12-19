"""slime_generate_searchgym 生成循环测试：EOS 停点分类、轮数耗尽、状态-trace 一致性。

CI 无 slime 依赖（见 pyproject：slime 由 infra 构建脚本安装）——
在 import 被测模块之前注入 fake slime 模块（GenerateState / post / Sample）。
被测的生成循环决策面全部可测：finish_reason 的 matched 类型（int=EOS、
str=标签停点）、动作解析、状态映射；Meili 引擎只在 search/access 动作时
才调用，scripted 响应不触发即不依赖。
"""

import asyncio
import enum
import json
import sys
import types
from types import SimpleNamespace

import pytest
from helpers import capture_trace_logger

# ---------------------------------------------------------------------------
# fake slime 模块注入（必须在 import 被测模块之前）
# ---------------------------------------------------------------------------

class FakeStatus(enum.Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    ABORTED = "aborted"
    FAILED = "failed"


class FakeSample:
    Status = FakeStatus

    def __init__(self, prompt="q"):
        self.prompt = prompt
        self.tokens = []
        self.loss_mask = []
        self.response = ""
        self.response_length = 0
        self.status = FakeStatus.PENDING
        self.label = None  # None → 跳过 teacher 路径；reward 测试显式设置
        self.teacher_tokens = None
        self.rollout_log_probs = None
        self.rollout_top_p_token_ids = None
        self.rollout_top_p_token_offsets = None
        self._appended = []

    def append_response_tokens(
        self, args, tokens=None, log_probs=None, trainable=True, meta_info=None
    ):
        self._appended.append({"tokens": tokens, "trainable": trainable})


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [7] * max(len(text), 1)}

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        return "".join(m["content"] for m in messages)


class FakeGenerateState:
    def __init__(self, args):
        self.tokenizer = FakeTokenizer()


class FakePost:
    """scripted 响应序列：每次调用按顺序返回 script 中的 output dict。"""

    def __init__(self):
        self.script = []
        self.calls = []

    async def __call__(self, url, payload):
        self.calls.append(payload)
        return self.script[len(self.calls) - 1]


fake_post = FakePost()

_slime = types.ModuleType("slime")
_rollout = types.ModuleType("slime.rollout")
_sgl = types.ModuleType("slime.rollout.sglang_rollout")
_utils = types.ModuleType("slime.utils")
_http = types.ModuleType("slime.utils.http_utils")
_types_mod = types.ModuleType("slime.utils.types")
_sgl.GenerateState = FakeGenerateState
_http.post = fake_post
_types_mod.Sample = FakeSample
for _name, _mod in [
    ("slime", _slime),
    ("slime.rollout", _rollout),
    ("slime.rollout.sglang_rollout", _sgl),
    ("slime.utils", _utils),
    ("slime.utils.http_utils", _http),
    ("slime.utils.types", _types_mod),
]:
    sys.modules[_name] = _mod

from experiments.slime_generate_searchgym import (  # noqa: E402
    generate,
    reward_func,
)

# ---------------------------------------------------------------------------
# 测试基建
# ---------------------------------------------------------------------------

def _out(text, *, finish_type="stop", matched="</think>"):
    """构造 scripted output：token id 从 10 起，logprob 固定 0.1。"""
    return {
        "text": text,
        "meta_info": {
            "finish_reason": {"type": finish_type, "matched": matched},
            "output_token_logprobs": [[0.1, 10 + i] for i in range(len(text))],
        },
    }


@pytest.fixture(autouse=True)
def _trace_logger_fallback(monkeypatch):
    """强制 trace 走 logger（可捕获），重置训练 writer 单例。"""
    import search_harness.graph.trace_io as trace_io_module

    monkeypatch.delenv("TRACE_OUTPUT_DIR", raising=False)
    monkeypatch.setattr(trace_io_module, "_training_writer_initialized", False)
    monkeypatch.setattr(trace_io_module, "_training_writer", None)


def _run(script, sample=None, sampling_params=None):
    fake_post.script = script
    fake_post.calls = []
    sample = sample or FakeSample()
    args = SimpleNamespace(
        partial_rollout=False, sglang_router_ip="127.0.0.1", sglang_router_port=1
    )
    return asyncio.run(generate(args, sample, sampling_params or {}))


# ---------------------------------------------------------------------------
# EOS 停点分类（bug 1：EOS 后继续生成）
# ---------------------------------------------------------------------------

def test_eos_without_answer_ends_generation():
    """EOS（matched 为 token id）且无 answer：立即结束，不再续写。"""
    with capture_trace_logger() as stream:
        sample = _run([_out("<think>thinking</think>", matched=151643)])

    assert len(fake_post.calls) == 1  # 旧逻辑会 continue 再次请求（EOS 后续写）
    assert sample.status is FakeStatus.FAILED

    data = json.loads(stream.getvalue().strip())
    assert data["terminated"] is False
    assert data["truncated"] is False


def test_eos_after_answer_is_completed():
    """EOS 但本回合文本含 <answer>：done，COMPLETED。"""
    with capture_trace_logger() as stream:
        sample = _run(
            [_out("<think>t</think>\n<answer> Paris </answer>", matched=151643)]
        )

    assert len(fake_post.calls) == 1
    assert sample.status is FakeStatus.COMPLETED

    data = json.loads(stream.getvalue().strip())
    assert data["terminated"] is True
    assert data["truncated"] is False


def test_tag_stop_continues_generation():
    """标签停点（</think>）无动作：继续生成，直到 answer。"""
    sample = _run(
        [
            _out("<think>thinking</think>", matched="</think>"),
            _out("<answer> Paris </answer>", matched="</answer>"),
        ]
    )

    assert len(fake_post.calls) == 2
    assert sample.status is FakeStatus.COMPLETED


def test_user_configured_stop_is_treated_as_tag_stop():
    """用户 stop 字符串命中（str matched）：与标签停点同路径（继续）。"""
    sample = _run(
        [
            _out("partial", matched="<|user_stop|>"),
            _out("<answer> Paris </answer>", matched="</answer>"),
        ],
        sampling_params={"stop": ["<|user_stop|>"]},
    )

    assert len(fake_post.calls) == 2
    assert sample.status is FakeStatus.COMPLETED


# ---------------------------------------------------------------------------
# length / abort / 轮数耗尽（bug 2：状态一致性）
# ---------------------------------------------------------------------------

def test_length_is_truncated():
    with capture_trace_logger() as stream:
        sample = _run([_out("cut off text", finish_type="length", matched=None)])

    assert sample.status is FakeStatus.TRUNCATED
    data = json.loads(stream.getvalue().strip())
    assert data["terminated"] is False
    assert data["truncated"] is True


def test_abort_returns_immediately():
    with capture_trace_logger() as stream:
        sample = _run([_out("x", finish_type="abort", matched=None)])

    assert sample.status is FakeStatus.ABORTED
    assert len(fake_post.calls) == 1
    data = json.loads(stream.getvalue().strip())
    assert data["terminated"] is False
    assert data["truncated"] is False  # abort 路径只传 terminated=False


def test_max_turns_exhaustion_is_truncated_not_completed():
    """轮数耗尽（无 answer）：TRUNCATED——旧逻辑按最后响应标 COMPLETED，
    与 trace terminated=False 矛盾（7B 实测 27/36 条）。"""
    with capture_trace_logger() as stream:
        sample = _run([_out("<think>t</think>", matched="</think>")] * 16)

    assert len(fake_post.calls) == 16
    assert sample.status is FakeStatus.TRUNCATED

    data = json.loads(stream.getvalue().strip())
    assert data["terminated"] is False
    assert data["truncated"] is True


# ---------------------------------------------------------------------------
# 动作循环与观察 loss_mask
# ---------------------------------------------------------------------------

def test_search_action_appends_observation_with_zero_loss_mask(monkeypatch):
    """search 动作：观察 token 不可训练（loss_mask=0），继续下一轮。"""
    # Meili 引擎离线不可用：mock 观察源，只测动作循环的 token/loss_mask 拼接
    async def fake_search_observation(query):
        return "<information>\n[Doc 1](url): s\n</information>"

    import experiments.slime_generate_searchgym as slm_module

    monkeypatch.setattr(slm_module, "_search_observation", fake_search_observation)

    sample = _run(
        [
            _out("<think>t</think>\n<search> Paris </search>", matched="</search>"),
            _out("<answer> Paris </answer>", matched="</answer>"),
        ]
    )

    assert sample.status is FakeStatus.COMPLETED
    # loss_mask 结构：首轮生成（全 1）→ 观察（全 0）→ 次轮生成（全 1）
    assert sample.loss_mask[0] == 1  # 生成 token 可训练
    assert any(m == 0 for m in sample.loss_mask)  # 观察 token 不可训练
    assert sample.loss_mask[-1] == 1  # 次轮生成可训练


# ---------------------------------------------------------------------------
# 状态 ↔ trace 一致性总表
# ---------------------------------------------------------------------------

def test_status_trace_consistency_matrix():
    """四个终态与 trace flags 一一对应，无矛盾组合。"""
    cases = [
        # (script, expected_status, terminated, truncated)
        (
            [_out("<answer> Paris </answer>", matched="</answer>")],
            FakeStatus.COMPLETED,
            True,
            False,
        ),
        (
            [_out("cut", finish_type="length", matched=None)],
            FakeStatus.TRUNCATED,
            False,
            True,
        ),
        (
            [_out("<think>t</think>")] * 16,
            FakeStatus.TRUNCATED,
            False,
            True,
        ),
        (
            [_out("<think>t</think>", matched=151643)],
            FakeStatus.FAILED,
            False,
            False,
        ),
    ]
    for script, expected_status, terminated, truncated in cases:
        with capture_trace_logger() as stream:
            sample = _run(script)
        assert sample.status is expected_status, script
        data = json.loads(stream.getvalue().strip())
        assert data["terminated"] is terminated, script
        assert data["truncated"] is truncated, script
        # 不变式：COMPLETED 必然 trace terminated；trace 未 terminated 时
        # status 必非 COMPLETED（旧 bug：27/36 条 COMPLETED + trace 未完成）
        if sample.status is FakeStatus.COMPLETED:
            assert data["terminated"] is True
        else:
            assert data["terminated"] is False


# ---------------------------------------------------------------------------
# reward_func
# ---------------------------------------------------------------------------

def test_reward_without_answer_is_zero():
    sample = FakeSample()
    sample.label = {"ground_truth": {"target": ["Paris"]}}
    sample.response = "<think>no answer</think>"
    assert asyncio.run(reward_func(None, sample)) == 0.0


def test_reward_with_answer_positive():
    sample = FakeSample()
    sample.label = {"ground_truth": {"target": ["Paris"]}}
    sample.response = "<answer> Paris </answer>"
    reward = asyncio.run(reward_func(None, sample))
    assert 0.0 < reward <= 1.0
