from typing import Any


class BaseProvider:
    async def get(self, key: str, default: Any = None) -> Any:
        raise NotImplementedError

    async def reload(self) -> None:
        raise NotImplementedError
