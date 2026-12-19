from typing import Optional

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.runtime.resilience import (
    BreakerRegistry,
    CircuitBreaker,
    RetryPolicy,
    call_with_resilience,
    default_breaker_registry,
)


class BaseSearchEngine:
    """搜索引擎统一入口：``search`` 为最终方法，子类实现 ``_search``。

    ``search`` 自动获得重试/熔断（按子类构造参数或环境变量配置）；
    外部子类若直接覆盖 ``search`` 会绕过保护层——保留该逃生阀，
    但默认契约是实现 ``_search``。
    """

    def __init__(
        self,
        *,
        retry_policy: Optional[RetryPolicy] = None,
        breaker_registry: Optional[BreakerRegistry] = None,
        breaker_key: Optional[str] = None,
    ):
        self._retry_policy = retry_policy or RetryPolicy.from_env("engine")
        registry = breaker_registry or default_breaker_registry()
        self._breaker: Optional[CircuitBreaker] = (
            registry.breaker(breaker_key) if breaker_key else None
        )

    async def search(self, payload: SearchPayload) -> list[SearchResult]:
        # getattr 兜底：子类自定义 __init__ 忘记调 super().__init__() 时
        # 不炸 AttributeError（编程错误不该被误报成上游故障）
        policy = getattr(self, "_retry_policy", None) or RetryPolicy.from_env("engine")
        breaker = getattr(self, "_breaker", None)

        async def _attempt():
            return await self._search(payload)

        return await call_with_resilience(
            _attempt, type(self).__name__, policy, breaker
        )

    async def _search(self, payload: SearchPayload) -> list[SearchResult]:
        raise NotImplementedError

    async def close(self) -> None:
        """释放底层连接。无资源的实现可保持默认空操作。"""
