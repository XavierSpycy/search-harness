import asyncio
import json

from search_harness.graph import Runner, ShadowConfig, emit_trace
from search_harness.graph.trace import Trajectory

from helpers import capture_trace_logger, make_loop_graph


class StubRng:
    def __init__(self, value):
        self._value = value

    def random(self):
        return self._value


def test_rate_zero_never_samples():
    cfg = ShadowConfig(sampling_rate=0.0)
    assert cfg.enabled is False
    assert cfg.sample() is False


def test_rate_one_always_samples():
    assert ShadowConfig(sampling_rate=1.0).sample() is True


def test_partial_rate_uses_rng():
    cfg = ShadowConfig(sampling_rate=0.5)
    assert cfg.sample(StubRng(0.1)) is True
    assert cfg.sample(StubRng(0.9)) is False


def test_from_env(monkeypatch):
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "0.25")
    cfg = ShadowConfig.from_env()
    assert cfg.sampling_rate == 0.25
    assert cfg.enabled is True


def test_from_env_malformed_falls_back_to_off(monkeypatch):
    # 非法值不能拖垮 app import（server.py 在模块级 create_app）
    for raw in ["true", "5%", "0.5.1", ""]:
        monkeypatch.setenv("SHADOW_SAMPLING_RATE", raw)
        assert ShadowConfig.from_env().sampling_rate == 0.0
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "3.0")
    assert ShadowConfig.from_env().sampling_rate == 1.0


def test_from_env_nan_treated_as_off(monkeypatch):
    # NaN 会穿过 min/max clamp 变成 1.0：必须显式按关闭处理
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "nan")
    cfg = ShadowConfig.from_env()
    assert cfg.sampling_rate == 0.0
    assert cfg.sample() is False


def test_from_env_defaults(monkeypatch):
    # 用 setenv 而非 delenv：.env 里若配置了该变量，delenv 后惰性 load_dotenv
    # 会把它重新注入 os.environ，导致单跑本测试时断言失败
    monkeypatch.setenv("SHADOW_SAMPLING_RATE", "0")
    cfg = ShadowConfig.from_env()
    assert cfg.sampling_rate == 0.0
    assert cfg.enabled is False


def test_emit_trace_when_sampled():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    with capture_trace_logger() as stream:
        trace_id = emit_trace(trajectory, ShadowConfig(sampling_rate=1.0))

    assert trace_id == trajectory.meta["trace_id"]
    data = json.loads(stream.getvalue().strip())
    assert data["event"] == "trace"
    assert data["meta"]["trace_id"] == trace_id
    assert data["schema_version"] == 1


def test_emit_trace_skips_when_not_sampled():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    with capture_trace_logger() as stream:
        trace_id = emit_trace(trajectory, ShadowConfig(sampling_rate=0.0))

    assert trace_id is None
    assert "trace_id" not in trajectory.meta
    assert stream.getvalue() == ""
