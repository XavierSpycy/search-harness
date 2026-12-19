from typing import Optional

import httpx

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine
from search_harness.runtime.resilience import BreakerRegistry, RetryPolicy

_DEFAULT_BASE_URL = "https://api.deepseek.com/v1/tools"


class DeepSeekSearchEngine(BaseSearchEngine):
    """DeepSeek 独立搜索 API（``POST /v1/tools/search``）。

    与 LLM 共用 DeepSeek 平台 API Key。``country_code`` / ``language_code`` /
    ``freshness`` 不发送——DeepSeek 通过 query 内的 ``lang:`` / ``after:`` /
    ``before:`` 等操作符表达。``SearchResult.snippet`` 取面向模型的长摘要
    ``summary``；``content`` 取网页正文（需 ``need_content=True``）。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
        *,
        need_content: bool = False,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        breaker_registry: Optional[BreakerRegistry] = None,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._need_content = need_content
        super().__init__(
            retry_policy=retry_policy,
            breaker_registry=breaker_registry,
            breaker_key=f"{type(self).__name__}:{self._base_url}",
        )
        # 长生命周期 client：复用连接池，可注入 MockTransport 供测试与重试/熔断
        self._client = httpx.AsyncClient(
            timeout=timeout, transport=transport, follow_redirects=False
        )

    async def _search(self, payload: SearchPayload) -> list[SearchResult]:
        body = {
            "query": payload.query,
            "count": min(max(payload.max_results, 1), 50),
            "need_content": self._need_content,
        }
        if payload.ori_question:
            body["ori_question"] = payload.ori_question

        response = await self._client.post(
            f"{self._base_url}/search",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=body,
        )
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("results", []):
            results.append(
                SearchResult(
                    index=len(results),
                    title=item.get("title", ""),
                    snippet=item.get("summary") or item.get("snippet", ""),
                    content=item.get("content", ""),
                    url=item.get("url", ""),
                    date=item.get("date") or "",
                    score=item.get("rerank_score"),
                )
            )
        return results

    async def close(self) -> None:
        await self._client.aclose()
