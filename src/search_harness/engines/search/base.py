from search_harness.engines.schemas import SearchPayload, SearchResult


class BaseSearchEngine:
    async def search(self, payload: SearchPayload) -> list[SearchResult]:
        raise NotImplementedError

    async def close(self) -> None:
        """释放底层连接。无资源的实现可保持默认空操作。"""
