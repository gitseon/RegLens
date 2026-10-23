"""색인: 항목 메타데이터(RAG 1)와 외부 문서(RAG 2). 도메인을 모른다. (NF2005)

외부 문서는 출처 종류에 따라 청킹 방식이 다르다. (F2016)
  - 법령 본문: 조문이 의미 단위이므로 조문 경계를 지키며 chunk_size 까지 조문을 묶는다. 한 조문이 더 길면 쪼갠다.
  - 위키백과: 문단이 이어지는 줄글이므로 chunk_size / chunk_overlap 으로 일정하게 자른다.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from config import Settings, get_settings
from store import Stores, chunk_id, count, make_splitter, upsert

SOURCE_META = "항목 메타데이터"
SOURCE_LAW = "법령 본문"
SOURCE_WIKI = "위키백과"


@dataclass
class ExternalDoc:
    item_id: str                 # 이 문서를 수집하게 만든 항목
    related_item: str            # 그 항목의 이름
    source_type: str             # SOURCE_LAW | SOURCE_WIKI
    doc_id: str                  # 항목 안에서 문서를 구분하는 ID (위키 w{page_id}, 법령 l{법령ID}@{시행일})
    title: str
    url: str
    query: str                   # 이 문서를 찾은 검색어
    collected_at: str = field(default_factory=lambda: date.today().isoformat())
    text: str = ""               # 위키백과 본문
    articles: list[dict] = field(default_factory=list)  # 법령 본문: [{"number","title","text"}]
    version_ef: str = ""         # 법령 본문의 시행일(YYYYMMDD)
    is_self_body: bool = False   # 선택한 항목 자신의 본문인가
    law_name: str = ""
    historical: bool = False     # 현행이 아닌 버전(기준 시점 질문 때문에 받은 연혁·시행예정 본문)인가


# ── RAG 1: 항목 메타데이터 ─────────────────────────────────────
def index_meta(stores: Stores, items: list, text_fn) -> int:
    """항목 1건 = 청크 1개, 청크 ID = 항목 ID. 다시 실행해도 덮어쓰기만 일어난다. 반환: 컬렉션의 청크 수."""
    ids = [i.item_id for i in items]
    texts = [text_fn(i) for i in items]
    metas = [{"item_id": i.item_id, "name": i.name, "kind": i.kind, "law_type": i.type,
              "ministry": i.ministry, "effective": i.effective, "source_type": SOURCE_META,
              "title": i.name, "url": public_url(i.kind, i.name)} for i in items]
    upsert(stores.meta, ids, texts, metas)
    return count(stores.meta)


def public_url(kind: str, name: str) -> str:
    """사람이 열어 볼 수 있는 법제처 원문 페이지."""
    from urllib.parse import quote
    return f"https://www.law.go.kr/{'법령' if kind == 'law' else '행정규칙'}/{quote(name)}"


# ── RAG 2: 외부 문서 청킹·색인 ────────────────────────────────
def pack_articles(articles: list[dict], chunk_size: int, splitter) -> list[tuple[str, str]]:
    """조문 경계를 지키며 chunk_size 까지 묶는다. 반환: [(조문 범위 표기, 청크 텍스트)]."""
    chunks: list[tuple[str, str]] = []
    buf: list[dict] = []
    size = 0

    def flush():
        nonlocal buf, size
        if buf:
            chunks.append((_range_label(buf[0]["number"], buf[-1]["number"]), "\n".join(a["text"] for a in buf)))
        buf, size = [], 0

    for art in articles:
        length = len(art["text"])
        if length > chunk_size:
            flush()
            for part in splitter.split_text(art["text"]):
                chunks.append((_range_label(art["number"], art["number"]), part))
            continue
        if size + length > chunk_size:
            flush()
        buf.append(art)
        size += length + 1
    flush()
    return chunks


def article_label(number: str) -> str:
    """'14의2' → '제14조의2'"""
    base, _, sub = number.partition("의")
    return f"제{base}조" + (f"의{sub}" if sub else "")


def _range_label(first: str, last: str) -> str:
    if not first:  # 조 번호가 없는 지침류
        return ""
    return article_label(first) if first == last else f"{article_label(first)}~{article_label(last)}"


def chunk_document(doc: ExternalDoc, settings: Settings | None = None) -> list[tuple[str, str, dict]]:
    """문서 → [(청크 ID, 텍스트, 메타데이터)]."""
    s = settings or get_settings()
    splitter = make_splitter(s)
    if doc.source_type == SOURCE_LAW:
        header = f"[{doc.law_name} · {_fmt(doc.version_ef)} 시행] "
        pieces = [(label, header + text) for label, text in pack_articles(doc.articles, s.chunk_size, splitter)]
    else:
        pieces = [("", t) for t in splitter.split_text(doc.text) if t.strip()]
    out = []
    for seq, (label, text) in enumerate(pieces):
        meta = {"item_id": doc.item_id, "related_item": doc.related_item, "source_type": doc.source_type,
                "doc_id": doc.doc_id, "title": doc.title, "url": doc.url, "query": doc.query,
                "collected_at": doc.collected_at, "seq": seq, "version_ef": doc.version_ef,
                "is_self_body": doc.is_self_body, "law_name": doc.law_name, "articles": label,
                "historical": doc.historical}
        out.append((chunk_id(doc.item_id, doc.doc_id, seq), text, meta))
    return out


def index_document(stores: Stores, doc: ExternalDoc, settings: Settings | None = None) -> int:
    """문서 1건을 청킹해 외부 문서 컬렉션에 색인한다. 반환: 저장한 청크 수."""
    chunks = chunk_document(doc, settings)
    if not chunks:
        return 0
    upsert(stores.docs, [c[0] for c in chunks], [c[1] for c in chunks], [c[2] for c in chunks])
    return len(chunks)


def _fmt(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}" if len(yyyymmdd) == 8 else yyyymmdd


# ── 원문 보관(재색인용) ───────────────────────────────────────
def _safe(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣._@-]+", "_", text)


def raw_dir(settings: Settings | None = None) -> Path:
    d = (settings or get_settings()).data_dir / "raw_docs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_raw(doc: ExternalDoc, settings: Settings | None = None) -> Path:
    path = raw_dir(settings) / f"{_safe(doc.item_id)}__{_safe(doc.doc_id)}.json"
    path.write_text(json.dumps(asdict(doc), ensure_ascii=False), encoding="utf-8")
    return path


def load_raw_docs(settings: Settings | None = None) -> list[ExternalDoc]:
    return [ExternalDoc(**json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(raw_dir(settings).glob("*.json"))]


def reindex_all_docs(stores: Stores, settings: Settings | None = None) -> tuple[int, int]:
    """보관한 원문으로 외부 문서 컬렉션을 다시 만든다(청크 크기·중복 길이를 바꿨을 때). 반환: (문서 수, 청크 수)."""
    docs = load_raw_docs(settings)
    existing = stores.docs.get(include=[])["ids"]
    if existing:
        stores.docs.delete(ids=existing)
    for d in docs:
        index_document(stores, d, settings)
    return len(docs), count(stores.docs)
