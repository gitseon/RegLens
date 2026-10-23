"""외부 문서 수집 (F2003~F2005, NF2002): 검색어 추출 → 후보 검색 → 후보 선별 → 본문 수집 → 청킹·색인.

흐름
  1. 선택한 항목 자신의 본문(법령 본문, 있으면 위키백과)은 선별과 무관하게 항상 색인한다.
  2. 프롬프트 1 로 검색어를 뽑고, 법제처(법령·행정규칙)와 위키백과에서 후보를 모은다.
  3. 프롬프트 2 가 제목·요약만 보고 색인할 후보를 고른다. 고른 것만 본문을 받는다.
  4. 같은 (항목, 질문) 과 같은 (항목, 검색어) 는 캐시에 남겨 다시 수집하지 않는다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable

from config import Settings, get_settings
from data_prep.http import ExternalApiError
from data_prep.items import Item, fmt_date
from data_prep.law_api import KIND_ADM, KIND_LAW, LawBody, LawClient, Version, resolve_version
from data_prep.wiki_api import WikiClient
from indexing import SOURCE_LAW, SOURCE_WIKI, ExternalDoc, index_document, public_url, save_raw
from llm import ask, parse_json_array
from prompts import extract_queries_prompt, select_candidates_prompt
from store import Stores, chunk_id, has_ids

ProgressFn = Callable[[str], None]
KIND_LABEL = {KIND_LAW: "법령", KIND_ADM: "행정규칙"}
SOURCE_LABEL = {"law": "법령", "admrul": "행정규칙", "wiki": "위키백과"}


@dataclass
class CollectResult:
    queries: list[str] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)      # 색인한 문서 제목
    discarded: list[str] = field(default_factory=list)     # 후보였지만 버린 문서 제목
    self_docs: list[str] = field(default_factory=list)     # 항목 자신의 문서(항상 색인)
    indexed_chunks: int = 0
    from_cache: bool = False
    as_of: str = ""                  # 질문의 기준 시점 YYYYMMDD
    as_of_version: str = ""          # 실제로 쓴 버전의 시행일 YYYYMMDD
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_cache(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("from_cache", "warnings")}


# ── 기준 시점 추출 ────────────────────────────────────────────
_DATE_PATTERNS = [
    re.compile(r"(\d{4})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})"),
    re.compile(r"(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일"),
    re.compile(r"(\d{4})\s*년\s*(\d{1,2})\s*월"),
    re.compile(r"(\d{4})\s*년"),
]


def extract_as_of(question: str) -> str:
    """질문 속 날짜를 YYYYMMDD 로. 월만 있으면 그달 말일, 연도만 있으면 그해 말일(그 시점에 시행 중이던 규정)로 본다."""
    for pat in _DATE_PATTERNS:
        m = pat.search(question)
        if not m:
            continue
        parts = [int(x) for x in m.groups()]
        year = parts[0]
        if not 1990 <= year <= 2100:
            continue
        month = parts[1] if len(parts) > 1 else 12
        if not 1 <= month <= 12:
            continue
        if len(parts) > 2:
            day = parts[2]
        else:
            nxt = date(year + (month == 12), month % 12 + 1, 1)
            day = (nxt - date(year, month, 1)).days
        try:
            return date(year, month, day).strftime("%Y%m%d")
        except ValueError:
            continue
    return ""


# ── 캐시 ──────────────────────────────────────────────────────
class CollectCache:
    def __init__(self, path: Path):
        self.path = path
        self.data = {"questions": {}, "queries": {}, "self_wiki": {}, "versions": {}}
        if path.exists():
            try:
                self.data.update(json.loads(path.read_text(encoding="utf-8")))
            except ValueError:
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def question_key(item_id: str, question: str, as_of: str) -> str:
        return f"{item_id}|{' '.join(question.split()).lower()}|{as_of}"


class Collector:
    def __init__(self, stores: Stores, llm, law: LawClient | None = None, wiki: WikiClient | None = None,
                 settings: Settings | None = None, cache: CollectCache | None = None,
                 progress: ProgressFn | None = None, fast_llm=None):
        self.stores = stores
        self.llm = llm
        self.fast_llm = fast_llm or llm  # 검색어 추출·후보 선별 같은 단순한 작업용(없으면 같은 모델)
        self.s = settings or get_settings()
        self.law = law or LawClient()
        self.wiki = wiki or WikiClient()
        self.cache = cache or CollectCache(self.s.collect_cache)
        self.say = progress or (lambda _msg: None)

    # ── 진입점 ────────────────────────────────────────────────
    def collect(self, item: Item, question: str) -> CollectResult:
        as_of = extract_as_of(question)
        key = CollectCache.question_key(item.item_id, question, as_of)
        cached = self.cache.data["questions"].get(key)
        if cached and self._still_indexed(item):
            self.say("이미 수집한 질문입니다 — 외부 문서를 다시 받지 않습니다.")
            data = {k: v for k, v in cached.items() if k != "at"}
            data["indexed_chunks"] = 0  # 이번에는 아무것도 새로 저장하지 않았다
            return CollectResult(**data, from_cache=True)

        result = CollectResult(as_of=as_of)
        self._collect_self(item, as_of, result)

        self.say("검색어를 뽑는 중…")
        result.queries = self._extract_queries(item, question)
        self.say(f"검색어: {', '.join(result.queries) or '(없음)'}")

        self._collect_related(item, question, result)

        self.cache.data["questions"][key] = {**result.to_cache(), "at": datetime.now().isoformat(timespec="seconds")}
        self.cache.save()
        return result

    def collect_self_only(self, item: Item) -> CollectResult:
        """LLM 호출 없이 항목 자신의 문서만 확보한다(광고 점검처럼 항목이 고정된 기능용)."""
        result = CollectResult()
        self._collect_self(item, "", result)
        self.cache.save()
        return result

    def _still_indexed(self, item: Item) -> bool:
        """캐시는 있는데 컬렉션이 비었으면(재색인·삭제) 캐시를 믿지 않는다."""
        return bool(self.stores.docs.get(where={"item_id": item.item_id}, limit=1, include=[])["ids"])

    # ── 1. 선택한 항목 자신의 문서 ─────────────────────────────
    @staticmethod
    def _self_doc_id(item: Item, effective: str) -> str:
        return f"l{item.law_id}@{effective}"

    def _collect_self(self, item: Item, as_of: str, result: CollectResult) -> None:
        version, historical = self._pick_version(item, as_of, result)
        effective = version.effective if version else item.effective
        mst = version.mst if version else item.mst
        doc_id = self._self_doc_id(item, effective)
        if has_ids(self.stores.docs, [chunk_id(item.item_id, doc_id, 0)]):
            result.self_docs.append(f"{item.name} ({fmt_date(effective)} 시행)")
        else:
            self.say(f"{item.name} 본문을 받는 중…")
            try:
                body = self.law.fetch_body(item.kind, mst, effective if item.kind == KIND_LAW else None)
            except (ExternalApiError, KeyError):
                result.warnings.append("법령 본문을 불러오지 못해 메타데이터만 사용합니다.")
                body = None
            if body and body.articles:
                doc = self._law_doc(item, body, query=item.name, is_self=True, historical=historical)
                result.indexed_chunks += self._index(doc)
                result.self_docs.append(doc.title)
                if not historical:
                    self._drop_stale_current(item, doc.doc_id)
        self._collect_self_wiki(item, result)

    def _pick_version(self, item: Item, as_of: str, result: CollectResult) -> tuple[Version | None, bool]:
        """기준 시점이 있으면 그 시점에 시행 중이던 버전을 고른다. 반환: (버전, 현행이 아닌 버전인지)."""
        if not as_of:
            return None, False
        result.as_of = as_of
        versions = self._versions(item, result)
        picked = resolve_version(versions, as_of)
        if not picked:
            result.notes.append(f"{fmt_date(as_of)} 이전에 시행된 버전을 찾지 못해 현행 본문을 사용합니다.")
            return None, False
        result.as_of_version = picked.effective
        historical = picked.status != "현행"
        if historical:
            result.notes.append(f"{fmt_date(as_of)} 기준 → {fmt_date(picked.effective)} 시행 버전({picked.status})을 사용했습니다.")
        return picked, historical

    def _versions(self, item: Item, result: CollectResult) -> list[Version]:
        cached = self.cache.data["versions"].get(item.item_id)
        if cached:
            return [Version(**v) for v in cached]
        self.say("개정 이력을 확인하는 중…")
        try:
            versions = self.law.list_versions(item.kind, item.law_id, item.name)
        except ExternalApiError:
            result.warnings.append("개정 이력을 불러오지 못해 현행 본문을 사용합니다.")
            return []
        self.cache.data["versions"][item.item_id] = [v.__dict__ for v in versions]
        return versions

    def _drop_stale_current(self, item: Item, keep_doc_id: str) -> None:
        """현행 본문이 새 버전으로 바뀌었으면 이전 현행 청크를 지운다(버전이 섞이지 않게)."""
        self.stores.docs.delete(where={"$and": [
            {"item_id": {"$eq": item.item_id}}, {"is_self_body": {"$eq": True}},
            {"historical": {"$eq": False}}, {"doc_id": {"$ne": keep_doc_id}},
        ]})

    def _collect_self_wiki(self, item: Item, result: CollectResult) -> None:
        """항목 이름과 같은 제목의 위키백과 문서가 있으면 항상 색인한다. 없다는 사실도 캐시한다."""
        known = self.cache.data["self_wiki"]
        if item.item_id in known:
            title = known[item.item_id]
            if title:
                result.self_docs.append(f"{title} (위키백과)")
            return
        self.say("위키백과에서 항목 문서를 찾는 중…")
        try:
            page = self.wiki.fetch_page(item.name)
        except ExternalApiError:
            result.warnings.append("위키백과를 불러오지 못했습니다.")
            return
        known[item.item_id] = page["title"] if page and page["text"].strip() else None
        if known[item.item_id]:
            doc = self._wiki_doc(item, page, query=item.name)
            result.indexed_chunks += self._index(doc)
            result.self_docs.append(f"{page['title']} (위키백과)")

    # ── 2~4. 검색어 → 후보 → 선별 → 수집 ───────────────────────
    def _extract_queries(self, item: Item, question: str) -> list[str]:
        raw = ask(self.fast_llm, extract_queries_prompt(item.name, KIND_LABEL[item.kind], question))
        queries, seen = [], {item.name}
        for q in parse_json_array(raw):
            q = str(q).strip()
            if 1 < len(q) <= 40 and q not in seen:
                seen.add(q)
                queries.append(q)
        if not queries:  # 파싱에 실패했거나 비었으면 질문 앞부분을 검색어로 쓴다.
            queries = [question.strip()[:30]]
        return queries[:4]

    def _collect_related(self, item: Item, question: str, result: CollectResult) -> None:
        new_queries = [q for q in result.queries if f"{item.item_id}|{q}" not in self.cache.data["queries"]]
        skipped = [q for q in result.queries if q not in new_queries]
        if skipped:
            self.say(f"이미 수집한 검색어는 건너뜁니다: {', '.join(skipped)}")
        candidates = self._search_candidates(item, new_queries, result)
        picks: list[dict] = []
        if candidates:
            self.say(f"후보 {len(candidates)}건 중 색인할 문서를 고르는 중…")
            raw = ask(self.fast_llm, select_candidates_prompt(item.name, question, candidates, self.s.max_selected_docs))
            chosen = {int(n) for n in parse_json_array(raw) if str(n).isdigit() and 1 <= int(n) <= len(candidates)}
            picks = [c for n, c in enumerate(candidates, start=1) if n in chosen][: self.s.max_selected_docs]
            result.discarded = [c["title"] for c in candidates if c not in picks]
        for cand in picks:
            self.say(f"문서를 받는 중… {cand['title']}")
            doc = self._fetch_candidate(item, cand, result)
            if doc:
                result.indexed_chunks += self._index(doc)
                result.selected.append(f"{doc.title} · {cand['source_label']}")
        if result.as_of and any(s.endswith("· 법령") or s.endswith("· 행정규칙") for s in result.selected):
            result.notes.append("함께 수집한 관련 법령은 현행 버전입니다. 근거 제목의 시행일을 확인하세요.")
        for q in new_queries:
            self.cache.data["queries"][f"{item.item_id}|{q}"] = {"at": date.today().isoformat()}

    def _search_candidates(self, item: Item, queries: list[str], result: CollectResult) -> list[dict]:
        n = self.s.candidates_per_query
        out: dict[tuple, dict] = {}
        for q in queries:
            self.say(f"'{q}' 검색 중…")
            for kind in (KIND_LAW, KIND_ADM):
                try:
                    rows = self.law.search(kind, q, n)
                except ExternalApiError:
                    result.warnings.append("법제처 검색이 일시적으로 실패했습니다.")
                    continue
                for r in rows:
                    cand = self._law_candidate(kind, r, q)
                    if cand["law_id"] == item.law_id and kind == item.kind:
                        continue  # 항목 자신은 이미 확보
                    out.setdefault((kind, cand["law_id"]), cand)
            try:
                for w in self.wiki.search(q, n):
                    out.setdefault(("wiki", w["page_id"]), {
                        "source": "wiki", "source_label": SOURCE_LABEL["wiki"], "title": w["title"],
                        "snippet": w["snippet"], "page_id": w["page_id"], "query": q})
            except ExternalApiError:
                result.warnings.append("위키백과 검색이 일시적으로 실패했습니다.")
        indexed = self._already_indexed_titles(item)
        return [c for c in out.values() if c["title"] not in indexed]

    @staticmethod
    def _law_candidate(kind: str, row: dict, query: str) -> dict:
        if kind == KIND_LAW:
            return {"source": kind, "source_label": SOURCE_LABEL[kind], "title": row["법령명한글"],
                    "snippet": f"{row.get('법령구분명', '')} · 소관 {row.get('소관부처명', '')} · 시행 {fmt_date(row.get('시행일자', ''))}",
                    "law_id": row["법령ID"], "mst": row["법령일련번호"], "effective": row.get("시행일자", ""), "query": query}
        return {"source": kind, "source_label": SOURCE_LABEL[kind], "title": row["행정규칙명"],
                "snippet": f"{row.get('행정규칙종류', '')} · 소관 {row.get('소관부처명', '')} · 시행 {fmt_date(row.get('시행일자', ''))}",
                "law_id": row["행정규칙ID"], "mst": row["행정규칙일련번호"], "effective": row.get("시행일자", ""), "query": query}

    def _already_indexed_titles(self, item: Item) -> set[str]:
        got = self.stores.docs.get(where={"item_id": item.item_id}, include=["metadatas"])
        return {t for m in got["metadatas"] for t in (m.get("law_name"), m.get("title")) if t}

    def _fetch_candidate(self, item: Item, cand: dict, result: CollectResult) -> ExternalDoc | None:
        try:
            if cand["source"] == "wiki":
                page = self.wiki.fetch_page(cand["title"])
                if not page or not page["text"].strip():
                    return None
                return self._wiki_doc(item, page, query=cand["query"])
            body = self.law.fetch_body(cand["source"], cand["mst"],
                                       cand["effective"] if cand["source"] == KIND_LAW else None)
            if not body.articles:
                return None
            return self._law_doc(item, body, query=cand["query"], is_self=False, historical=False)
        except (ExternalApiError, KeyError):
            result.warnings.append(f"'{cand['title']}' 문서를 받지 못했습니다.")
            return None

    # ── 문서 만들기·색인 ─────────────────────────────────────
    def _law_doc(self, item: Item, body: LawBody, query: str, is_self: bool, historical: bool) -> ExternalDoc:
        return ExternalDoc(
            item_id=item.item_id, related_item=item.name, source_type=SOURCE_LAW,
            doc_id=f"l{body.law_id}@{body.effective}",
            title=f"{body.name} ({fmt_date(body.effective)} 시행)", url=public_url(body.kind, body.name),
            query=query, articles=[a.__dict__ for a in body.articles], version_ef=body.effective,
            is_self_body=is_self, law_name=body.name, historical=historical)

    @staticmethod
    def _wiki_doc(item: Item, page: dict, query: str) -> ExternalDoc:
        return ExternalDoc(item_id=item.item_id, related_item=item.name, source_type=SOURCE_WIKI,
                           doc_id=f"w{page['page_id']}", title=page["title"], url=page["url"],
                           query=query, text=page["text"])

    def _index(self, doc: ExternalDoc) -> int:
        save_raw(doc, self.s)
        return index_document(self.stores, doc, self.s)
