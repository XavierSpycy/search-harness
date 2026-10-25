"""测试级隔离：退避归零（不 sleep）+ 熔断/metrics 状态清空。"""

import pytest

from search_harness import metrics
from search_harness.resilience import reset_default_breaker_registry


@pytest.fixture(autouse=True)
def _fast_isolated_resilience(monkeypatch):
    """每个测试：重试退避为 0（RetryPolicy.from_env 在构造时冻结 env，
    必须在测试函数体之前生效）；默认熔断注册表与指标清零。"""
    monkeypatch.setenv("HARNESS_RETRY_BASE_DELAY", "0")
    monkeypatch.setenv("HARNESS_RETRY_MAX_DELAY", "0")
    monkeypatch.setenv("HARNESS_RETRY_JITTER", "0")
    metrics.reset_metrics()
    reset_default_breaker_registry()
    yield
