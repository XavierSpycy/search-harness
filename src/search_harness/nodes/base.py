from typing import (
    Any,
    Dict,
)


class BaseNode:
    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError
