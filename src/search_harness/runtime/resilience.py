"""统一重试与熔断层：LLM 客户端与引擎 base 共用。

把 httpx/JSON/解析异常归一化为三类业务异常，按策略指数退避重试，
熔断器按 provider 隔离故障域：

- 只对 transient（408/429/5xx/超时/传输错误）重试；其余 4xx 与畸形
  响应是 permanent（重试无意义，且**不计入熔断**——配置错误不应熔断服务）；
- 熔断按"逻辑请求"计失败（一次请求多次尝试只算一次），成功清零；
- 放行令牌 + 代数机制：已放行请求的迟到完成不会污染当前状态
  （OPEN 冷却不被重置、半开探测不被非探测请求冒名）；
- 未知异常原样上抛：不吞业务 bug；
- 取消（CancelledError，含退避 sleep 期间）释放半开探测槽，
  防止状态卡死；
- 错误消息不含 URL/响应体/熔断 key（上游报错里常带凭证），provider
  标签不含 base_url（防高基数与泄漏）。

环境变量（非法值告警后回退默认，绝不阻断启动）：::

    HARNESS_RETRY_ENABLED          总开关（0/false 关闭全部重试）
    HARNESS_LLM_MAX_RETRIES        LLM 最大重试次数（默认 2，>=0）
    HARNESS_ENGINE_MAX_RETRIES     引擎最大重试次数（默认 1，>=0）
    HARNESS_RETRY_BASE_DELAY       退避基数秒（默认 0.2，>=0）
    HARNESS_RETRY_MAX_DELAY        单次退避上限秒（默认 2.0，>=0）
    HARNESS_RETRY_JITTER           均匀抖动上限秒（默认 1.0，>=0）
    HARNESS_BREAKER_ENABLED        熔断开关（默认 1）
    HARNESS_BREAKER_FAILURE_THRESHOLD  连续失败阈值（默认 5，>=1）
    HARNESS_BREAKER_RECOVERY_SECONDS   打开后冷却秒（默认 30，>=0）
    HARNESS_BREAKER_HALF_OPEN_MAX_CALLS 半开探测并发数（默认 1，>=1）
"""
import asyncio
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, Optional, TypeVar

import httpx

from search_harness.runtime import metrics

_logger = logging.getLogger(__name__)

T = TypeVar("T")


# ---- 异常分类 ----


class ProviderError(Exception):
    """业务侧统一异常：provider 身份 + HTTP 状态 + 是否可重试。"""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: bool,
    ):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class TransientProviderError(ProviderError):
    def __init__(
        self, provider: str, message: str, *, status_code: Optional[int] = None
    ):
        super().__init__(provider, message, status_code=status_code, retryable=True)


class PermanentProviderError(ProviderError):
    def __init__(
        self, provider: str, message: str, *, status_code: Optional[int] = None
    ):
        super().__init__(provider, message, status_code=status_code, retryable=False)


class CircuitOpenError(ProviderError):
    def __init__(self, provider: str, key: str):
        # 消息不含 key：key 含 base_url，可能携带凭证（承诺：错误消息不含 URL）
        super().__init__(provider, "熔断已打开（断路器拒绝请求）", retryable=False)
        self.key = key


def classify_exception(exc: BaseException, provider: str) -> Optional[ProviderError]:
    """把底层异常归一化为 ProviderError；未知异常返回 None（原样上抛）。

    消息只用异常类型与状态码，不带 URL/响应体——上游报错文本里
    常含请求 URL（api_key 可能嵌在 query 参数里）。
    """
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return TransientProviderError(provider, f"请求超时：{type(exc).__name__}")
    if isinstance(exc, httpx.TransportError):
        return TransientProviderError(provider, f"传输错误：{type(exc).__name__}")
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (408, 429) or 500 <= status <= 599:
            return TransientProviderError(
                provider, f"上游 HTTP {status}", status_code=status
            )
        return PermanentProviderError(provider, f"上游 HTTP {status}", status_code=status)
    if isinstance(exc, json.JSONDecodeError):
        return PermanentProviderError(provider, "响应不是合法 JSON")
    if isinstance(exc, (KeyError, IndexError, TypeError)):
        return PermanentProviderError(provider, f"响应结构异常：{type(exc).__name__}")
    return None


# ---- 重试策略 ----


@dataclass(frozen=True)
class RetryPolicy:
    """指数退避：delay = min(base * 2^(attempt-1), max_delay) + uniform(0, jitter)。"""

    max_retries: int = 2
    base_delay: float = 0.2
    max_delay: float = 2.0
    jitter: float = 1.0

    def __post_init__(self):
        if not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError(f"max_retries 必须是非负整数：{self.max_retries!r}")
        for name in ("base_delay", "max_delay", "jitter"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                # 负数延迟让退避失效；inf/NaN 让 asyncio.sleep 永久挂起
                raise ValueError(f"{name} 必须是非负有限数值：{value!r}")

    def delay_for(self, attempt: int) -> float:
        delay = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        return delay + random.uniform(0, self.jitter)

    @classmethod
    def from_env(cls, kind: str) -> "RetryPolicy":
        """kind 为 "llm" 或 "engine"：重试次数取自对应环境变量。"""
        if not _env_bool("HARNESS_RETRY_ENABLED", True):
            return cls(max_retries=0)
        if kind == "llm":
            max_retries = _env_int("HARNESS_LLM_MAX_RETRIES", 2)
        elif kind == "engine":
            max_retries = _env_int("HARNESS_ENGINE_MAX_RETRIES", 1)
        else:
            raise ValueError(f"未知 kind：{kind}")
        return cls(
            max_retries=max_retries,
            base_delay=_env_float("HARNESS_RETRY_BASE_DELAY", 0.2),
            max_delay=_env_float("HARNESS_RETRY_MAX_DELAY", 2.0),
            jitter=_env_float("HARNESS_RETRY_JITTER", 1.0),
        )


# ---- 熔断器 ----


@dataclass(frozen=True)
class _Probe:
    """放行令牌：generation 识别状态代数，is_probe 标记半开探测身份。

    已放行请求的迟到完成（状态已跨代）据此被忽略，不会重置 OPEN
    冷却或冒名顶替半开探测的结果。
    """

    generation: int
    is_probe: bool


class CircuitBreaker:
    """按 provider 隔离的熔断器。状态机：closed → open → half_open → closed。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(
        self,
        key: str,
        *,
        failure_threshold: int = 5,
        recovery_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold < 1:
            raise ValueError(f"failure_threshold 必须 >= 1：{failure_threshold!r}")
        if half_open_max_calls < 1:
            raise ValueError(f"half_open_max_calls 必须 >= 1：{half_open_max_calls!r}")
        self.key = key
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._state = self.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._half_open_inflight = 0
        self._generation = 0  # 每次转 OPEN 递增：迟到完成的令牌据此失效

    @property
    def state(self) -> str:
        return self._state

    def allow(self) -> bool:
        """请求放行？open 到期后第一个放行者进入 half_open 探测。

        无令牌的布尔入口（测试/简单场景）；带令牌的完整语义见
        :meth:`_allow`。
        """
        return self._allow() is not None

    def _allow(self) -> Optional[_Probe]:
        if self._state == self.CLOSED:
            return _Probe(self._generation, False)
        if self._state == self.OPEN:
            if self._clock() - self._opened_at >= self._recovery_seconds:
                self._state = self.HALF_OPEN
            else:
                return None
        if self._half_open_inflight < self._half_open_max_calls:
            self._half_open_inflight += 1
            return _Probe(self._generation, True)
        return None

    def _open(self) -> None:
        self._state = self.OPEN
        self._opened_at = self._clock()
        self._generation += 1

    def record_success(self, probe: Optional[_Probe] = None) -> None:
        if probe is not None:
            if probe.generation != self._generation:
                return  # 迟到完成：状态已跨代，忽略
            self._failures = 0
            if probe.is_probe:
                self._half_open_inflight = max(0, self._half_open_inflight - 1)
                self._state = self.CLOSED
            return
        # 无令牌直调（测试/简单场景）：旧语义
        self._failures = 0
        if self._state == self.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)
            self._state = self.CLOSED

    def record_failure(self, probe: Optional[_Probe] = None) -> bool:
        """记录一次逻辑请求失败。返回 True 表示本次触发了 open（trip）。"""
        if probe is not None:
            if probe.generation != self._generation:
                return False  # 迟到失败：不重置冷却、不假 trip
            if probe.is_probe:
                self._half_open_inflight = max(0, self._half_open_inflight - 1)
                self._open()
                return True
            if self._state == self.CLOSED:
                self._failures += 1
                if self._failures >= self._failure_threshold:
                    self._open()
                    return True
            return False  # 半开期间的非探测失败：探测结果是权威，忽略
        # 无令牌直调（测试/简单场景）：旧语义
        if self._state == self.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)
            self._open()
            return True
        if self._state == self.OPEN:
            return False
        self._failures += 1
        if self._failures >= self._failure_threshold:
            self._open()
            return True
        return False

    def release(self, probe: Optional[_Probe] = None) -> None:
        """取消/未知异常的退出路径：释放半开探测槽，不记成败。"""
        if probe is not None:
            if (
                probe.is_probe
                and probe.generation == self._generation
                and self._state == self.HALF_OPEN
            ):
                self._half_open_inflight = max(0, self._half_open_inflight - 1)
            return
        if self._state == self.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)

    def reset(self) -> None:
        self._state = self.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._half_open_inflight = 0
        self._generation += 1  # 在途令牌全部失效


class BreakerRegistry:
    """按 key 持有熔断器的注册表；可注入 fake clock 供测试。"""

    def __init__(
        self,
        *,
        enabled: bool = True,
        failure_threshold: int = 5,
        recovery_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Optional[Callable[[], float]] = None,
    ):
        self.enabled = enabled
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._half_open_max_calls = half_open_max_calls
        self._clock = clock or time.monotonic
        self._breakers: Dict[str, CircuitBreaker] = {}

    @classmethod
    def from_env(cls) -> "BreakerRegistry":
        return cls(
            enabled=_env_bool("HARNESS_BREAKER_ENABLED", True),
            failure_threshold=_env_int("HARNESS_BREAKER_FAILURE_THRESHOLD", 5, minimum=1),
            recovery_seconds=_env_float("HARNESS_BREAKER_RECOVERY_SECONDS", 30.0),
            half_open_max_calls=_env_int(
                "HARNESS_BREAKER_HALF_OPEN_MAX_CALLS", 1, minimum=1
            ),
        )

    def breaker(self, key: str) -> Optional[CircuitBreaker]:
        if not self.enabled:
            return None
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(
                key,
                failure_threshold=self._failure_threshold,
                recovery_seconds=self._recovery_seconds,
                half_open_max_calls=self._half_open_max_calls,
                clock=self._clock,
            )
            self._breakers[key] = breaker
        return breaker

    def reset(self) -> None:
        self._breakers.clear()

    def __contains__(self, key: str) -> bool:
        return key in self._breakers


_default_registry: Optional[BreakerRegistry] = None


def default_breaker_registry() -> BreakerRegistry:
    """进程级默认注册表（惰性创建：首次使用时读环境变量）。"""
    global _default_registry
    if _default_registry is None:
        _default_registry = BreakerRegistry.from_env()
    return _default_registry


def reset_default_breaker_registry() -> None:
    global _default_registry
    if _default_registry is not None:
        _default_registry.reset()


# ---- 统一执行 ----


def _breaker_state_code(breaker: CircuitBreaker) -> float:
    return {"closed": 0.0, "half_open": 1.0, "open": 2.0}[breaker.state]


def update_breaker_gauge(breaker: Optional[CircuitBreaker], provider: str) -> None:
    """把 breaker 当前状态写入 metrics gauge（供 LLM/引擎各出口调用）。"""
    if breaker is not None:
        metrics.circuit_breaker_state.set(_breaker_state_code(breaker), provider=provider)


async def call_with_resilience(
    coro_fn: Callable[[], Awaitable[T]],
    provider: str,
    policy: RetryPolicy,
    breaker: Optional[CircuitBreaker],
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """检查熔断 → 尝试 → 分类 → 退避重试 → 记录指标 → 抛出归一化异常。

    provider 只含类名/模型名（不含 base_url），用于 metrics label 与
    熔断 key；breaker 为 None 时跳过熔断只做重试。
    """
    start = time.perf_counter()
    probe: Optional[_Probe] = None
    if breaker is not None:
        probe = breaker._allow()
        if probe is None:
            metrics.provider_requests.inc(provider=provider, outcome="circuit_open")
            update_breaker_gauge(breaker, provider)
            raise CircuitOpenError(provider, breaker.key)

    settled = False  # 已记终态（success/error）时 finally 不再补记/释放
    try:
        for attempt in range(policy.max_retries + 1):
            if attempt > 0:
                # sleep 在 try 内：退避期间被取消也要走 finally 释放探测槽
                await sleep(policy.delay_for(attempt))
            try:
                result = await coro_fn()
            except asyncio.CancelledError:
                metrics.provider_requests.inc(provider=provider, outcome="cancelled")
                raise
            except Exception as exc:
                provider_error = classify_exception(exc, provider)
                if provider_error is None:
                    # 未知异常：不吞业务 bug，原样上抛；不记熔断
                    metrics.provider_requests.inc(provider=provider, outcome="unknown")
                    raise
                if not provider_error.retryable:
                    # permanent：provider 活着（配置/契约错误），不进熔断计数
                    if breaker is not None:
                        breaker.record_success(probe)
                        update_breaker_gauge(breaker, provider)
                    metrics.provider_requests.inc(provider=provider, outcome="error")
                    metrics.provider_retries.inc(attempt, provider=provider)
                    metrics.provider_duration.observe(
                        time.perf_counter() - start, provider=provider
                    )
                    settled = True
                    # from None：底层 httpx 异常文本常含 URL，不进因果链
                    raise provider_error from None
                if attempt >= policy.max_retries:
                    tripped = breaker.record_failure(probe) if breaker is not None else False
                    update_breaker_gauge(breaker, provider)
                    if tripped:
                        metrics.circuit_breaker_trips.inc(provider=provider)
                    metrics.provider_requests.inc(provider=provider, outcome="error")
                    metrics.provider_retries.inc(attempt, provider=provider)
                    metrics.provider_duration.observe(
                        time.perf_counter() - start, provider=provider
                    )
                    settled = True
                    # from None：底层 httpx 异常文本常含 URL，不进因果链
                    raise provider_error from None
                # 可重试且还有额度：进入下一轮
                continue
            else:
                # 成功：清零熔断，只记本次成功
                if breaker is not None:
                    breaker.record_success(probe)
                    update_breaker_gauge(breaker, provider)
                metrics.provider_requests.inc(provider=provider, outcome="success")
                metrics.provider_retries.inc(attempt, provider=provider)
                metrics.provider_duration.observe(
                    time.perf_counter() - start, provider=provider
                )
                settled = True
                return result
        raise AssertionError("unreachable")  # pragma: no cover
    finally:
        # 取消/未知异常出口：释放探测槽并刷新 gauge（状态可能已变）
        if not settled:
            if breaker is not None:
                breaker.release(probe)
                update_breaker_gauge(breaker, provider)


# ---- env 解析（非法值告警回退，与 ShadowConfig.from_env 风格一致）----


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    if raw.strip().lower() in ("0", "false", "no", "off"):
        return False
    if raw.strip().lower() in ("1", "true", "yes", "on"):
        return True
    _logger.warning("环境变量 %s=%r 不是合法布尔值，回退默认 %s", key, raw, default)
    return default


def _env_int(key: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        _logger.warning("环境变量 %s=%r 不是合法整数，回退默认 %s", key, raw, default)
        return default
    if value < minimum:
        _logger.warning(
            "环境变量 %s=%r 低于下限 %s，回退默认 %s", key, raw, minimum, default
        )
        return default
    return value


def _env_float(key: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        _logger.warning("环境变量 %s=%r 不是合法数值，回退默认 %s", key, raw, default)
        return default
    # NaN/inf 会让 asyncio.sleep 永久挂起；负数让退避失效
    if not math.isfinite(value) or value < minimum:
        _logger.warning(
            "环境变量 %s=%r 非法（须为有限数值且 >= %s），回退默认 %s",
            key, raw, minimum, default,
        )
        return default
    return value
