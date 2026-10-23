"""근거 검색·병합 (F2006, F2014): 선택 항목의 메타데이터는 항상 포함하고, 외부 문서는 질문과 유사한 청크를 찾는다.

두 컬렉션의 결과를 한 목록으로 합치고 중복 청크를 제거한다. 검색 방식(유사도/MMR)과 Top-k 는 설정이다.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

from config import Settings, get_settings
from indexing import SOURCE_META
from store import Stores


@dataclass
class Evidence:
    number: int
    source_type: str   # 항목 메타데이터 | 법령 본문 | 위키백과
    title: str
    url: str
    text: str
    articles: str = ""
    chunk_id: str = ""
    version_ef: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def docs_filter(item_ids: list[str], as_of_version: str = "") -> dict:
    """외부 문서 검색 범위.

    - 항목을 좁히지 않으면 다른 항목의 문서가 근거에 섞인다.
    - 항목 자신의 법령 본문은 한 버전만 쓴다: 기준 시점이 있으면 그 시점 버전, 없으면 현행.
    """
    scope = {"item_id": {"$eq": item_ids[0]}} if len(item_ids) == 1 else {"item_id": {"$in": item_ids}}
    version = ({"version_ef": {"$eq": as_of_version}} if as_of_version else {"historical": {"$eq": False}})
    return {"$and": [scope, {"$or": [{"is_self_body": {"$eq": False}}, version]}]}


def retrieve_evidence(stores: Stores, item_id: str, question: str, settings: Settings | None = None,
                      as_of_version: str = "", include_meta: bool = True,
                      item_ids: list[str] | None = None, k: int | None = None) -> list[Evidence]:
    s = settings or get_settings()
    k = k or s.top_k
    found: list[Evidence] = []
    seen: set[str] = set()

    def add(ev: Evidence) -> None:
        digest = ev.chunk_id or hashlib.sha1(ev.text.encode("utf-8")).hexdigest()
        text_key = hashlib.sha1(" ".join(ev.text.split()).encode("utf-8")).hexdigest()
        if digest in seen or text_key in seen:
            return
        seen.update((digest, text_key))
        ev.number = len(found) + 1
        found.append(ev)

    if include_meta:  # 선택한 항목의 메타데이터 청크는 검색 없이 항상 넣는다.
        got = stores.meta.get(ids=[item_id], include=["documents", "metadatas"])
        for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            add(Evidence(0, SOURCE_META, meta.get("title", ""), meta.get("url", ""), text, chunk_id=cid))

    where = docs_filter(item_ids or [item_id], as_of_version)
    if s.search_type == "mmr":
        docs = stores.docs.max_marginal_relevance_search(
            question, k=k, fetch_k=max(s.mmr_fetch_k, k), lambda_mult=s.mmr_lambda, filter=where)
    else:
        docs = stores.docs.similarity_search(question, k=k, filter=where)
    for d in docs:
        m = d.metadata
        add(Evidence(0, m.get("source_type", ""), m.get("title", ""), m.get("url", ""), d.page_content,
                     articles=m.get("articles", ""), chunk_id=getattr(d, "id", None) or "",
                     version_ef=m.get("version_ef", "")))
    return found
