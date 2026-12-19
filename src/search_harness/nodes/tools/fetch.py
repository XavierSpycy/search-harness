import asyncio
from typing import Any, Dict, Optional

from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent
from search_harness.nodes.base import BaseNode
from search_harness.runtime.urls import URLValidationError, validate_public_url

# 单轮抓取上限：模型可输出任意数量索引，防付费抓取放大
_MAX_FETCH_PER_ROUND = 20


def _result_url(result: Any) -> Optional[str]:
    """归一化 results 元素：SearchResult 对象或 dict（trace 反序列化回退）。"""
    if isinstance(result, dict):
        return result.get("url") or None
    return getattr(result, "url", None)


class FetchNode(BaseNode):
    def __init__(
        self,
        engine: BaseCrawlEngine,
        max_concurrency: int = 5,
        allow_private_urls: Optional[bool] = None,
    ):
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency 必须 >= 1：{max_concurrency!r}")
        self._engine = engine
        self._max_concurrency = max_concurrency
        if allow_private_urls is None:
            # 默认继承引擎配置：引擎开了逃生阀（allow_private_urls=True）
            # 时节点侧保持一致，避免两边配置打架
            allow_private_urls = bool(
                getattr(engine, "_allow_private_urls", False)
            )
        self._allow_private_urls = allow_private_urls

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        results = payload.get("results", [])
        indices = payload.get("fetch_indices", [])
        fetched = payload.setdefault("fetched_indices", [])

        # 模型输出不可信：非 list 视为空；元素非 int/布尔/负数/越界/
        # 已抓取/空 URL 安全过滤；同轮保序去重 + 上限（防付费放大）
        if not isinstance(indices, list):
            indices = []
        seen: set = set()
        valid = []
        for raw in indices:
            if isinstance(raw, bool) or not isinstance(raw, int):
                continue
            if raw < 0 or raw >= len(results) or raw in fetched or raw in seen:
                continue
            url = _result_url(results[raw])
            if not url:
                continue
            seen.add(raw)
            valid.append(raw)
            if len(valid) >= _MAX_FETCH_PER_ROUND:
                break
        fetched.extend(valid)

        rejected_messages: list[str] = []

        async def guarded_fetch(index: int):
            url = _result_url(results[index])
            if type(self._engine).requires_public_urls:
                try:
                    # SSRF 防护：联网引擎的不可信 URL（搜索引擎结果 +
                    # 模型选择）先校验；无网络引擎（Meili 内存缓存）
                    # 的合成 URL 不做 DNS 校验
                    await validate_public_url(
                        url, allow_private=self._allow_private_urls
                    )
                except URLValidationError as error:
                    rejected_messages.append(str(error))
                    return error
            return await self._engine.extract(url)

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def fetch_with_sem(index: int):
            async with semaphore:
                return await guarded_fetch(index)

        pages = await asyncio.gather(
            *(fetch_with_sem(i) for i in valid), return_exceptions=True
        )
        success = [page for page in pages if isinstance(page, PageContent)]
        payload.setdefault("pages", []).extend(success)
        payload["fetch_failed"] = payload.get("fetch_failed", 0) + len(valid) - len(success)
        if rejected_messages:
            # 排障信息（不进 prompt 上下文）：记录最后一条 URL 拒绝原因
            payload["fetch_error"] = rejected_messages[-1]
        elif not valid and payload.get("fetch_error") is not None and success:
            # 本轮全部成功：清掉上一轮遗留的拒绝信息
            payload.pop("fetch_error", None)
        return payload
