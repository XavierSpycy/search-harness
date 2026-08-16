from typing import (
    Dict,
    Any,
)

class BaseNode:
    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError
