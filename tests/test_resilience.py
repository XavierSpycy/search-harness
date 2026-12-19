"""resilience 核心：策略、异常分类、统一执行、熔断状态机。"""

import asyncio
import json

import httpx
import pytest

from search_harness.runtime import metrics
from search_harness.runtime.resilience import (
    BreakerRegistry,
    CircuitBreaker,
    CircuitOpenError,
    PermanentProviderError,
    RetryPolicy,
    TransientProviderError,
    call_with_resilience,
    classify_exception,
)


def http_error(status: int) -> httpx.HTTPStatusError:
    response = httpx.Response(status, request=httpx.Request("GET", "https://x"))
    return httpx.HTTPStatusError(f"HTTP {status}", request=response.request, response=response)


def run(coro):
    return asyncio.run(coro)


async def fail_then_succeed(plan):
    """按 plan 顺序返回/抛：True=成功结果，异常实例=抛出。"""
    calls = []

    async def coro_fn():
        calls.append(1)
        item = plan.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    return coro_fn, calls


# ---- RetryPolicy ----


def test_policy_defaults(monkeypatch):
    for key in (
        "HARNESS_RETRY_ENABLED", "HARNESS_LLM_MAX_RETRIES", "HARNESS_ENGINE_MAX_RETRIES",
        "HARNESS_RETRY_BASE_DELAY", "HARNESS_RETRY_MAX_DELAY", "HARNESS_RETRY_JITTER",
    ):
        monkeypatch.delenv(key, raising=False)
    assert RetryPolicy.from_env("llm").max_retries == 2
    assert RetryPolicy.from_env("engine").max_retries == 1


def test_policy_disabled_by_env(monkeypatch):
    monkeypatch.setenv("HARNESS_RETRY_ENABLED", "0")
    assert RetryPolicy.from_env("llm").max_retries == 0
    monkeypatch.setenv("HARNESS_RETRY_ENABLED", "false")
    assert RetryPolicy.from_env("engine").max_retries == 0


def test_policy_invalid_values_fall_back(monkeypatch):
    monkeypatch.setenv("HARNESS_LLM_MAX_RETRIES", "not-a-number")
    monkeypatch.setenv("HARNESS_RETRY_BASE_DELAY", "abc")
    monkeypatch.setenv("HARNESS_RETRY_JITTER", "nan")
    policy = RetryPolicy.from_env("llm")
    assert policy.max_retries == 2
    assert policy.base_delay == 0.2
    assert policy.jitter == 1.0


def test_policy_delay_capped_by_max_delay():
    policy = RetryPolicy(max_retries=5, base_delay=1.0, max_delay=2.0, jitter=0)
    assert policy.delay_for(1) == 1.0
    assert policy.delay_for(2) == 2.0
    assert policy.delay_for(3) == 2.0  # min(4, 2)


def test_policy_unknown_kind_rejected():
    with pytest.raises(ValueError):
        RetryPolicy.from_env("database")


# ---- classify_exception ----


def test_classify_transient_statuses():
    for status in (429, 500, 502, 503, 504, 599):
        error = classify_exception(http_error(status), "p")
        assert isinstance(error, TransientProviderError)
        assert error.status_code == status
        assert error.retryable is True


def test_classify_permanent_statuses():
    for status in (400, 401, 403, 404, 302):
        error = classify_exception(http_error(status), "p")
        assert isinstance(error, PermanentProviderError)
        assert error.retryable is False


def test_classify_timeout_and_transport():
    error = classify_exception(httpx.ReadTimeout("t"), "p")
    assert isinstance(error, TransientProviderError)
    error = classify_exception(httpx.ConnectError("c"), "p")
    assert isinstance(error, TransientProviderError)


def test_classify_parse_errors_permanent():
    assert isinstance(
        classify_exception(json.JSONDecodeError("x", "d", 0), "p"),
        PermanentProviderError,
    )
    assert isinstance(classify_exception(KeyError("choices"), "p"), PermanentProviderError)


def test_classify_unknown_passthrough():
    assert classify_exception(RuntimeError("business bug"), "p") is None
    # 已归一化异常透传
    original = TransientProviderError("p", "x")
    assert classify_exception(original, "p") is original


def test_classify_error_message_has_no_url():
    # 上游报错文本常含 URL（query 里可能嵌 api_key）：消息只用类型/状态码
    error = classify_exception(http_error(500), "p")
    assert "https://" not in str(error)
    error = classify_exception(httpx.ReadTimeout("boom https://x"), "p")
    assert "https://" not in str(error)


# ---- call_with_resilience ----


def test_success_single_attempt():
    coro_fn, calls = run(fail_then_succeed(["ok"]))
    result = run(call_with_resilience(coro_fn, "p", RetryPolicy(), None))
    assert result == "ok"
    assert len(calls) == 1


def test_retry_then_succeed_with_backoff():
    sleeps = []
    coro_fn, calls = run(fail_then_succeed([http_error(503), "ok"]))

    async def fake_sleep(delay):
        sleeps.append(delay)

    result = run(call_with_resilience(coro_fn, "p", RetryPolicy(), None, sleep=fake_sleep))
    assert result == "ok"
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_exhausted_retries_raise_transient():
    policy = RetryPolicy(max_retries=2)
    coro_fn, calls = run(fail_then_succeed([http_error(500), httpx.ReadTimeout("t"), http_error(503)]))
    with pytest.raises(TransientProviderError):
        run(call_with_resilience(coro_fn, "p", policy, None))
    assert len(calls) == 3


def test_permanent_error_no_retry():
    coro_fn, calls = run(fail_then_succeed([http_error(401)]))
    with pytest.raises(PermanentProviderError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(max_retries=2), None))
    assert len(calls) == 1


def test_unknown_exception_passthrough_no_retry():
    coro_fn, calls = run(fail_then_succeed([RuntimeError("business bug")]))
    with pytest.raises(RuntimeError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(max_retries=2), None))
    assert len(calls) == 1


def test_cancelled_error_released_not_recorded():
    cancelled = asyncio.CancelledError()

    async def coro_fn():
        raise cancelled

    with pytest.raises(asyncio.CancelledError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(), None))


# ---- CircuitBreaker 状态机 ----


def test_breaker_opens_after_threshold_and_rejects():
    breaker = CircuitBreaker("k", failure_threshold=3)
    assert breaker.allow() is True
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.record_failure() is True  # 第 3 次 trip
    assert breaker.state == CircuitBreaker.OPEN
    assert breaker.allow() is False


def test_breaker_recovery_half_open_then_closed():
    now = [0.0]
    breaker = CircuitBreaker("k", failure_threshold=1, recovery_seconds=10.0, clock=lambda: now[0])
    assert breaker.record_failure() is True  # open at t=0
    assert breaker.allow() is False
    now[0] = 9.0
    assert breaker.allow() is False  # 冷却未到
    now[0] = 10.0
    assert breaker.allow() is True  # half-open 探测放行
    assert breaker.state == CircuitBreaker.HALF_OPEN
    breaker.record_success()
    assert breaker.state == CircuitBreaker.CLOSED
    assert breaker.allow() is True


def test_breaker_half_open_failure_reopens():
    breaker = CircuitBreaker("k", failure_threshold=1, recovery_seconds=10.0)
    breaker.record_failure()
    # 手动推进到 half-open（借 allow 的到期转换）
    breaker._opened_at = -100.0
    assert breaker.allow() is True
    assert breaker.record_failure() is True  # half-open 失败 → open
    assert breaker.state == CircuitBreaker.OPEN
    assert breaker.allow() is False


def test_breaker_success_resets_failure_count():
    breaker = CircuitBreaker("k", failure_threshold=2)
    breaker.record_failure()
    breaker.record_success()
    assert breaker.record_failure() is False  # 1/2，未 trip
    assert breaker.state == CircuitBreaker.CLOSED


def test_breaker_half_open_slot_released_on_cancel():
    breaker = CircuitBreaker("k", failure_threshold=1, half_open_max_calls=1)
    breaker.record_failure()
    breaker._opened_at = -100.0
    assert breaker.allow() is True  # 占住唯一半开槽
    assert breaker.allow() is False
    breaker.release()
    assert breaker.allow() is True


def test_registry_key_isolation_and_reset():
    registry = BreakerRegistry(failure_threshold=1)
    b1 = registry.breaker("a")
    b2 = registry.breaker("b")
    assert b1 is not b2
    assert b1 is registry.breaker("a")
    b1.record_failure()
    assert b2.state == CircuitBreaker.CLOSED
    registry.reset()
    assert "a" not in registry


def test_registry_disabled_returns_none():
    registry = BreakerRegistry(enabled=False)
    assert registry.breaker("k") is None


# ---- call_with_resilience 与熔断联动 ----


def test_circuit_open_skips_call():
    breaker = CircuitBreaker("k", failure_threshold=1)
    breaker.record_failure()
    coro_fn, calls = run(fail_then_succeed(["ok"]))
    with pytest.raises(CircuitOpenError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(), breaker))
    assert len(calls) == 0


def test_exhausted_retries_trip_breaker():
    breaker = CircuitBreaker("k", failure_threshold=1)
    coro_fn, calls = run(fail_then_succeed([http_error(500), http_error(500)]))
    with pytest.raises(TransientProviderError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(max_retries=1), breaker))
    assert breaker.state == CircuitBreaker.OPEN


def test_permanent_error_does_not_trip_breaker():
    breaker = CircuitBreaker("k", failure_threshold=1)
    coro_fn, calls = run(fail_then_succeed([http_error(400)]))
    with pytest.raises(PermanentProviderError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(), breaker))
    assert breaker.state == CircuitBreaker.CLOSED


def test_success_resets_breaker():
    breaker = CircuitBreaker("k", failure_threshold=2)
    breaker.record_failure()
    coro_fn, calls = run(fail_then_succeed(["ok"]))
    run(call_with_resilience(coro_fn, "p", RetryPolicy(), breaker))
    assert breaker.state == CircuitBreaker.CLOSED
    assert breaker.record_failure() is False


# ---- metrics 记录 ----


def test_metrics_recorded_for_retry_and_success():
    coro_fn, _ = run(fail_then_succeed([http_error(503), "ok"]))
    run(call_with_resilience(coro_fn, "p", RetryPolicy(), None))
    rendered = metrics.registry().render()
    assert 'search_harness_provider_requests_total{outcome="success",provider="p"}' in rendered
    assert 'search_harness_provider_retries_total{provider="p"} 1' in rendered


def test_metrics_recorded_for_permanent_and_open():
    coro_fn, _ = run(fail_then_succeed([http_error(400)]))
    with pytest.raises(PermanentProviderError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(), None))
    breaker = CircuitBreaker("k", failure_threshold=1)
    breaker.record_failure()
    coro_fn2, _ = run(fail_then_succeed(["ok"]))
    with pytest.raises(CircuitOpenError):
        run(call_with_resilience(coro_fn2, "p2", RetryPolicy(), breaker))
    rendered = metrics.registry().render()
    assert 'outcome="error"' in rendered
    assert 'outcome="circuit_open"' in rendered
    assert 'circuit_breaker_state{provider="p2"} 2' in rendered


# ---- review 修复回归：令牌/代数、取消出口、env 校验 ----


def test_late_failure_does_not_reset_open_cooling():
    # 迟到失败（放行时 closed、失败时已 open）：不重置 _opened_at、不假 trip
    now = [0.0]
    breaker = CircuitBreaker("k", failure_threshold=1, recovery_seconds=10.0, clock=lambda: now[0])
    probe = breaker._allow()  # closed 放行（gen 0）
    breaker.record_failure()  # 其它请求使熔断器在 t=0 打开（gen 1）
    assert breaker.state == CircuitBreaker.OPEN
    now[0] = 5.0
    assert breaker.record_failure(probe) is False  # 迟到失败：忽略
    now[0] = 11.0
    assert breaker.allow() is True  # 冷却从 t=0 起算，未被迟到失败重置


def test_half_open_non_probe_failure_ignored():
    breaker = CircuitBreaker("k", failure_threshold=1)
    probe = breaker._allow()  # closed 放行的普通请求
    breaker.record_failure()  # 打开（gen 1）
    breaker._opened_at = -100.0
    probe_actual = breaker._allow()  # 半开探测占槽（gen 1, is_probe）
    assert probe_actual.is_probe is True
    # 普通请求（probe 是 gen 0 的令牌）失败：跨代忽略
    assert breaker.record_failure(probe) is False
    assert breaker.state == CircuitBreaker.HALF_OPEN
    # 探测成功关闭
    breaker.record_success(probe_actual)
    assert breaker.state == CircuitBreaker.CLOSED


def test_late_probe_success_cannot_close_new_generation():
    now = [0.0]
    breaker = CircuitBreaker("k", failure_threshold=1, recovery_seconds=1.0, clock=lambda: now[0])
    breaker.record_failure()  # open gen 1
    now[0] = 2.0
    probe = breaker._allow()  # half_open 探测 gen 1
    breaker.record_failure(probe)  # 探测失败 → open gen 2
    now[0] = 4.0
    # 一个迟到的"成功"（旧 gen 1 令牌）：不得关闭 gen 2 的 open
    breaker.record_success(probe)
    assert breaker.state == CircuitBreaker.OPEN


def test_cancel_during_backoff_releases_probe_slot():
    # 半开探测：第一次尝试失败进入退避，sleep 期间被取消 → 槽必须释放
    now = [0.0]
    breaker = CircuitBreaker("k", failure_threshold=1, recovery_seconds=1.0, clock=lambda: now[0])
    breaker.record_failure()
    now[0] = 2.0

    calls = []

    async def coro_fn():
        calls.append(1)
        raise http_error(503)

    async def interrupting_sleep(delay):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(max_retries=2), breaker, sleep=interrupting_sleep))
    # 槽已释放：下一个请求可以成为探测
    assert breaker._half_open_inflight == 0
    assert breaker.allow() is True


def test_unknown_exception_records_metrics_and_gauge():
    now = [0.0]
    breaker = CircuitBreaker("k", failure_threshold=1, recovery_seconds=1.0, clock=lambda: now[0])
    breaker.record_failure()
    now[0] = 2.0

    async def coro_fn():
        raise RuntimeError("business bug")

    with pytest.raises(RuntimeError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(), breaker))
    rendered = metrics.registry().render()
    assert 'outcome="unknown"' in rendered
    # 半开探测槽已释放，gauge 反映当前状态
    assert breaker._half_open_inflight == 0
    assert 'circuit_breaker_state{provider="p"} 1' in rendered


def test_cancelled_records_outcome():
    async def coro_fn():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        run(call_with_resilience(coro_fn, "p", RetryPolicy(), None))
    rendered = metrics.registry().render()
    assert 'outcome="cancelled"' in rendered


def test_408_is_transient():
    error = classify_exception(http_error(408), "p")
    assert isinstance(error, TransientProviderError)
    assert error.retryable is True


def test_circuit_open_error_message_has_no_key():
    error = CircuitOpenError("p", "llm:http://user:secret@host:model")
    assert "http://" not in str(error)
    assert "secret" not in str(error)
    assert error.key  # key 保留在对象上供排障字段使用


def test_policy_rejects_invalid_values():
    for kwargs in (
        {"max_retries": -1},
        {"base_delay": -1.0},
        {"max_delay": float("inf")},
        {"jitter": float("nan")},
    ):
        with pytest.raises(ValueError):
            RetryPolicy(**kwargs)


def test_env_negative_values_fall_back(monkeypatch):
    monkeypatch.setenv("HARNESS_LLM_MAX_RETRIES", "-1")
    monkeypatch.setenv("HARNESS_RETRY_JITTER", "-5")
    monkeypatch.setenv("HARNESS_BREAKER_FAILURE_THRESHOLD", "0")
    monkeypatch.setenv("HARNESS_BREAKER_HALF_OPEN_MAX_CALLS", "0")
    policy = RetryPolicy.from_env("llm")
    assert policy.max_retries == 2
    assert policy.jitter == 1.0
    registry = BreakerRegistry.from_env()
    breaker = registry.breaker("k")
    assert breaker._failure_threshold == 5
    assert breaker._half_open_max_calls == 1


def test_breaker_rejects_invalid_constructor_values():
    with pytest.raises(ValueError):
        CircuitBreaker("k", failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker("k", half_open_max_calls=0)


def test_engine_missing_super_degrades_gracefully():
    # 子类自定义 __init__ 忘记调 super().__init__()：模板方法 getattr 兜底，
    # 不炸 AttributeError（编程错误不被误报成上游故障）
    from search_harness.engines.schemas import SearchPayload
    from search_harness.engines.search.base import BaseSearchEngine

    class ForgotSuper(BaseSearchEngine):
        def __init__(self):
            pass

        async def _search(self, payload):
            return []

    results = run(ForgotSuper().search(SearchPayload(query="q")))
    assert results == []
