"""测试级隔离：退避归零（不 sleep）+ 熔断/metrics 状态清空。"""

import pytest

from search_harness import metrics
from search_harness.resilience import reset_default_breaker_registry


@pytest.fixture(autouse=True)
def _fast_isolated_resilience(monkeypatch):
    """每个测试：重试退避为 0（RetryPolicy.from_env 在构造时冻结 env，
    必须在测试函数体之前生效）；默认熔断注册表与指标清零。

    测试环境确定性：注入 dummy API key——create_app 无注入引擎时 lifespan
    会构造默认引擎（_require 缺 key 即抛），测试结果不得依赖开发者本机
    .env 或 CI 环境里是否存在真实 key。测试体内 delenv/setenv 可覆盖本值
    （如 test_default_requires_env 验证缺失契约）。"""
    monkeypatch.setenv("HARNESS_RETRY_BASE_DELAY", "0")
    monkeypatch.setenv("HARNESS_RETRY_MAX_DELAY", "0")
    monkeypatch.setenv("HARNESS_RETRY_JITTER", "0")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-llm-key")
    monkeypatch.setenv("SEARCHAPI_IO_API_KEY", "test-search-key")
    metrics.reset_metrics()
    reset_default_breaker_registry()
    yield
