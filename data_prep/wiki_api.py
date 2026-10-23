"""한국어 위키백과 API — 항목과 관련된 설명 문서(법령의 배경·취지) 수집. 이용 조건: CC BY-SA 4.0."""
from __future__ import annotations

import html
import re

from data_prep.http import ThrottledSession

API_URL = "https://ko.wikipedia.org/w/api.php"
LICENSE = "CC BY-SA 4.0"


class WikiClient:
    def __init__(self, session: ThrottledSession | None = None):
        self._http = session or ThrottledSession()

    def search(self, query: str, limit: int = 4) -> list[dict]:
        data = self._http.get_json(API_URL, {
            "action": "query", "list": "search", "srsearch": query,
            "srlimit": limit, "format": "json", "formatversion": 2,
        })
        return [
            {
                "page_id": str(item["pageid"]),
                "title": item["title"],
                "snippet": html.unescape(re.sub(r"<[^>]+>", "", item.get("snippet", ""))),
            }
            for item in data.get("query", {}).get("search", [])
        ]

    def fetch_page(self, title: str) -> dict | None:
        data = self._http.get_json(API_URL, {
            "action": "query", "prop": "extracts|info", "titles": title,
            "explaintext": 1, "inprop": "url", "redirects": 1,
            "format": "json", "formatversion": 2,
        })
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            return None
        page = pages[0]
        return {
            "page_id": str(page["pageid"]),
            "title": page["title"],
            "url": page["fullurl"],
            "text": page.get("extract", "") or "",
        }
