from dataclasses import dataclass
from typing import (
    Literal,
    Optional,
)


@dataclass
class SearchPayload:
    query: str
    country_code: str = "US"
    language_code: str = "en"
    max_results: int = 10
    freshness: Literal["minute", "hour", "day", "week", "month", "year", "all"] = "all"
    ori_question: str = ""

@dataclass
class SearchResult:
    index: int
    title: str = ""
    snippet: str = ""
    content: str = ""
    url: str = ""
    date: str = ""
    score: Optional[float] = None


@dataclass
class PageContent:
    url: str
    content: str
    title: str = ""