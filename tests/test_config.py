import asyncio
import os
import tempfile

from search_harness.config import (
    YamlProvider,
    get_config,
    get_env,
    set_config_provider,
    set_env_path,
)

YAML_CONTENT = """llm:
  base_url: https://api.deepseek.com
  model: deepseek-flash
search:
  max_results: 10
"""


def write_yaml(content):
    file = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    file.write(content)
    file.close()
    return file.name


def test_dotted_paths_and_defaults():
    path = write_yaml(YAML_CONTENT)
    provider = YamlProvider(path)
    assert asyncio.run(provider.get("llm.model")) == "deepseek-flash"
    assert asyncio.run(provider.get("search.max_results")) == 10
    assert asyncio.run(provider.get("llm.api_key", "missing")) == "missing"
    os.unlink(path)


def test_reload_hot_update():
    path = write_yaml(YAML_CONTENT)
    provider = YamlProvider(path)
    assert asyncio.run(provider.get("llm.model")) == "deepseek-flash"

    with open(path, "w", encoding="utf-8") as f:
        f.write("llm:\n  model: deepseek-reasoner\n")
    asyncio.run(provider.reload())
    assert asyncio.run(provider.get("llm.model")) == "deepseek-reasoner"
    assert asyncio.run(provider.get("search.max_results", None)) is None
    os.unlink(path)


def test_reload_failure_keeps_old_config():
    path = write_yaml(YAML_CONTENT)
    provider = YamlProvider(path)

    with open(path, "w", encoding="utf-8") as f:
        f.write("llm: [unclosed")
    try:
        asyncio.run(provider.reload())
        raise AssertionError("should have raised")
    except Exception:
        pass
    assert asyncio.run(provider.get("llm.model")) == "deepseek-flash", "旧配置应保留"
    os.unlink(path)


def test_get_config_manager():
    path = write_yaml(YAML_CONTENT)
    set_config_provider(YamlProvider(path))
    assert asyncio.run(get_config("llm.base_url")) == "https://api.deepseek.com"
    assert asyncio.run(get_config("missing.key", "fallback")) == "fallback"
    os.unlink(path)


def test_get_config_without_provider():
    import search_harness.config.manager as manager

    manager._provider = None
    assert asyncio.run(get_config("any.key", "d")) == "d"


def test_get_env_reads_environ(monkeypatch):
    monkeypatch.setenv("TEST_ENV_KEY", "value1")
    assert get_env("TEST_ENV_KEY") == "value1"
    assert get_env("MISSING_ENV_KEY", "d") == "d"


def test_get_env_missing_returns_none(monkeypatch):
    monkeypatch.delenv("DEFINITELY_NOT_SET_ANYWHERE", raising=False)
    assert get_env("DEFINITELY_NOT_SET_ANYWHERE") is None


def test_get_env_with_explicit_path(monkeypatch, tmp_path):
    import search_harness.config.env as env_module

    env_file = tmp_path / ".env"
    env_file.write_text("FROM_TEST_FILE=yes")
    monkeypatch.delenv("FROM_TEST_FILE", raising=False)
    env_module._loaded = False
    set_env_path(str(env_file))
    assert get_env("FROM_TEST_FILE") == "yes"
