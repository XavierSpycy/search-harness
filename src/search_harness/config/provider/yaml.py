from typing import Any

import yaml

from search_harness.config.provider.base import BaseProvider


class YamlProvider(BaseProvider):
    def __init__(self, path: str):
        self._path = path
        self._config: dict = {}
        self._load()

    def _load(self) -> None:
        with open(self._path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        self._config = config

    async def get(self, key: str, default: Any = None) -> Any:
        node: Any = self._config
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    async def reload(self) -> None:
        self._load()
