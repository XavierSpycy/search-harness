from typing import Any, Optional

from search_harness.config.provider.base import BaseProvider

_provider: Optional[BaseProvider] = None


def set_config_provider(provider: BaseProvider) -> None:
    global _provider
    _provider = provider


async def get_config(key: str, default: Any = None) -> Any:
    if _provider is None:
        return default
    return await _provider.get(key, default)
