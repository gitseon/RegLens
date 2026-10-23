"""Vector Store: 컬렉션 생성·조회와 청킹·임베딩 색인. 도메인을 모른다. (NF2005)

컬렉션 두 개
  reglens_meta  항목 메타데이터 — 항목 1건 = 청크 1개, 청크 ID = 항목 ID  (RAG 1)
  reglens_docs  외부 문서 — 청크 ID = "{항목ID}:{문서ID}:{순번}"          (RAG 2)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Settings, get_settings


@dataclass
class Stores:
    meta: Chroma
    docs: Chroma


def _open(name: str, embeddings, settings: Settings) -> Chroma:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def open_stores(embeddings, settings: Settings | None = None) -> Stores:
    settings = settings or get_settings()
    return Stores(meta=_open(settings.meta_collection, embeddings, settings),
                  docs=_open(settings.docs_collection, embeddings, settings))


def count(store: Chroma) -> int:
    return store._collection.count()  # noqa: SLF001 — langchain-chroma 에 공개 count API 가 없다.


def chunk_id(item_id: str, doc_id: str, seq: int) -> str:
    """여러 항목이 같은 문서를 수집해도 서로 덮어쓰지 않도록 항목 ID 를 앞에 둔다. (F2005)"""
    return f"{item_id}:{doc_id}:{seq}"


def make_splitter(settings: Settings | None = None) -> RecursiveCharacterTextSplitter:
    s = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap,
        separators=["\n\n", "\n", "다. ", ". ", " ", ""],
    )


def upsert(store: Chroma, ids: list[str], texts: list[str], metadatas: list[dict], batch: int = 64) -> int:
    """같은 ID 는 덮어쓴다 — 다시 색인해도 중복 저장되지 않는다. (F2002)"""
    for start in range(0, len(ids), batch):
        sl = slice(start, start + batch)
        store.add_texts(texts=texts[sl], metadatas=metadatas[sl], ids=ids[sl])
    return len(ids)


def drop_collection(name: str, settings: Settings | None = None) -> None:
    """컬렉션을 통째로 지운다. 인덱스가 손상되어 읽을 수 없을 때(여러 프로세스가 같은 DB 에 동시에 쓴 경우 등) 쓴다."""
    import chromadb
    s = settings or get_settings()
    try:
        chromadb.PersistentClient(path=str(s.chroma_dir)).delete_collection(name)
    except Exception:  # 이미 없으면 무시
        pass


def has_ids(store: Chroma, ids: Iterable[str]) -> set[str]:
    ids = list(ids)
    if not ids:
        return set()
    return set(store.get(ids=ids, include=[])["ids"])


def delete_where(store: Chroma, where: dict) -> None:
    store.delete(where=where)
