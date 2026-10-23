"""테스트용 가짜 객체: 외부 호출 없이 수집·색인·검색·생성 전체 흐름을 검증한다."""
from __future__ import annotations

from types import SimpleNamespace

from data_prep.items import Item
from data_prep.law_api import Article, LawBody, Version


def make_item(name="전자금융거래법", law_id="010199", kind="law", mst="290247", effective="20261002") -> Item:
    return Item(item_id=f"{'law' if kind == 'law' else 'adm'}:{law_id}", kind=kind, name=name, type="법률",
                ministry="금융위원회", effective=effective, promulgated="20260929", revision="일부개정",
                abbr="", mst=mst, law_id=law_id, purpose=f"제1조(목적) 이 법은 {name}에 관한 사항을 정한다.",
                article_titles=["목적", "정의"])


def make_body(name="전자금융거래법", law_id="010199", mst="290247", effective="20261002",
              n_articles=6, kind="law", body_len=120) -> LawBody:
    arts = [Article(str(i), f"제목{i}", f"제{i}조(제목{i}) {name} {effective} 조문 내용 " + "가" * body_len)
            for i in range(1, n_articles + 1)]
    return LawBody(kind, law_id, mst, name, effective, arts, url="")


class FakeLLM:
    """프롬프트에 포함된 문구로 응답을 고르고, 호출 내역을 남긴다."""

    def __init__(self, queries='["전자금융거래법 시행령", "접근매체"]', picks="[1]",
                 answer="접근매체는 전자금융거래에서 쓰는 수단입니다. [근거 1]", ad_json=None, condition_json="[]", ad_queries="[]"):
        self.rules = {
            "검색어를 뽑는다": queries,
            "후보 문서 중": picks,
            "리서치 어시스턴트": answer,
            "광고 규제 리서처": ad_queries,
            "컴플라이언스 리뷰어": ad_json if ad_json is not None else "[]",
            "금융 법령 안내자": condition_json,
        }
        self.calls: list[str] = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        for marker, reply in self.rules.items():
            if marker in prompt:
                return SimpleNamespace(content=reply)
        return SimpleNamespace(content="")

    def count(self, marker: str) -> int:
        return sum(1 for c in self.calls if marker in c)


class FakeLaw:
    def __init__(self, bodies: dict | None = None, search_rows: dict | None = None, versions: list[Version] | None = None):
        self.bodies = bodies or {}           # (kind, mst) → LawBody
        self.search_rows = search_rows or {}  # (kind, query) → [row]
        self.versions = versions or []
        self.calls: list[tuple] = []

    def search(self, kind, query, limit=5):
        self.calls.append(("search", kind, query))
        return self.search_rows.get((kind, query), [])[:limit]

    def fetch_body(self, kind, mst, effective=None):
        self.calls.append(("fetch", kind, mst, effective))
        return self.bodies[(kind, mst)]

    def list_versions(self, kind, law_id, name):
        self.calls.append(("versions", kind, law_id))
        return self.versions


class FakeWiki:
    def __init__(self, pages: dict[str, dict] | None = None, search_rows: dict | None = None):
        self.pages = pages or {}
        self.search_rows = search_rows or {}
        self.calls: list[tuple] = []

    def search(self, query, limit=4):
        self.calls.append(("search", query))
        return self.search_rows.get(query, [])[:limit]

    def fetch_page(self, title):
        self.calls.append(("fetch", title))
        return self.pages.get(title)


def law_row(name, law_id, mst, effective="20260101"):
    return {"법령명한글": name, "법령구분명": "대통령령", "소관부처명": "금융위원회", "시행일자": effective,
            "법령ID": law_id, "법령일련번호": mst}


def wiki_page(title, page_id, text):
    return {"page_id": page_id, "title": title, "url": f"https://ko.wikipedia.org/wiki/{title}", "text": text}
