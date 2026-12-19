from typing import Any, Dict

_MAX_PAGE_CHARS = 2000


def build_evidence_context(payload: Dict[str, Any], include_urls: bool = False) -> str:
    lines = []

    if payload.get("search_error"):
        failed = payload.get("search_failed_count", 0)
        lines.append(f"注意：上一轮搜索失败：{payload['search_error']}（已连续失败 {failed} 轮）")
    elif payload.get("search_empty"):
        failed = payload.get("search_failed_count", 0)
        lines.append(f"注意：上一轮搜索没有返回任何结果（已连续失败 {failed} 轮）")

    results = payload.get("results", [])
    lines.append("搜索结果：")
    for result in results:
        entry = f"[{result.index + 1}] {result.title}\n{result.snippet}"
        if include_urls:
            entry += f"\n{result.url}"
        lines.append(entry)

    pages = payload.get("pages", [])
    if pages:
        lines.append("")
        lines.append("已抓取的页面正文：")
        for page in pages:
            lines.append(f"--- {page.title or page.url} ---")
            lines.append(page.content[:_MAX_PAGE_CHARS])

    if payload.get("fetch_failed"):
        lines.append(f"注意：{payload['fetch_failed']} 个页面抓取失败")

    return "\n".join(lines)
