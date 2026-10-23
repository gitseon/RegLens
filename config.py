"""실행 설정과 환경변수 읽기. API 키는 환경변수(.env)에서만 읽고 소스에 두지 않는다. (NF2003)"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

ROOT = Path(__file__).resolve().parent

# 프로젝트 폴더의 .env 를 먼저, 없으면 상위 폴더의 .env 를 읽는다.
load_dotenv(ROOT / ".env")
load_dotenv(find_dotenv())


@dataclass(frozen=True)
class Settings:
    chat_model: str
    fast_model: str
    embedding_model: str
    base_url: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    search_type: str
    mmr_fetch_k: int
    mmr_lambda: float
    condition_candidates: int
    candidates_per_query: int
    max_selected_docs: int
    request_interval_sec: float
    max_retries: int
    timeout_sec: int
    data_dir: Path
    items_file: Path
    chroma_dir: Path
    collect_cache: Path
    source_log: Path
    meta_collection: str
    docs_collection: str

    def with_overrides(self, **changes) -> "Settings":
        return replace(self, **changes)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    path = Path(os.environ.get("REGLENS_CONFIG", ROOT / "config.toml"))
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    def p(key: str) -> Path:
        return ROOT / raw["paths"][key]

    return Settings(
        chat_model=raw["models"]["chat"],
        fast_model=raw["models"].get("fast", raw["models"]["chat"]),
        embedding_model=raw["models"]["embedding"],
        base_url=raw["models"]["base_url"],
        chunk_size=int(raw["chunking"]["chunk_size"]),
        chunk_overlap=int(raw["chunking"]["chunk_overlap"]),
        top_k=int(raw["retrieval"]["top_k"]),
        search_type=raw["retrieval"]["search_type"],
        mmr_fetch_k=int(raw["retrieval"]["mmr_fetch_k"]),
        mmr_lambda=float(raw["retrieval"]["mmr_lambda"]),
        condition_candidates=int(raw["retrieval"]["condition_candidates"]),
        candidates_per_query=int(raw["collection"]["candidates_per_query"]),
        max_selected_docs=int(raw["collection"]["max_selected_docs"]),
        request_interval_sec=float(raw["collection"]["request_interval_sec"]),
        max_retries=int(raw["collection"]["max_retries"]),
        timeout_sec=int(raw["collection"]["timeout_sec"]),
        data_dir=p("data_dir"),
        items_file=p("items_file"),
        chroma_dir=ascii_safe_chroma_dir(p("chroma_dir")),
        collect_cache=p("collect_cache"),
        source_log=p("source_log"),
        meta_collection=raw["collections"]["meta"],
        docs_collection=raw["collections"]["docs"],
    )


def ascii_safe_chroma_dir(preferred: Path) -> Path:
    """ChromaDB 의 HNSW 인덱스 저장소는 경로에 한글 등 비ASCII 문자가 있으면 파일을 쓰지 못한다
    (규모가 커지면 컬렉션을 다시 열 수 없게 된다 — chromadb 1.5.9, Windows 에서 확인).
    그래서 환경변수 REGLENS_CHROMA_DIR 가 있으면 그것을, 없고 경로가 ASCII 가 아니면 사용자 로컬 폴더의 영문 경로를 쓴다."""
    override = (os.environ.get("REGLENS_CHROMA_DIR") or "").strip()
    if override:
        return Path(override)
    if str(preferred).isascii():
        return preferred
    bases = [os.environ.get("LOCALAPPDATA", ""), str(Path.home()), os.environ.get("PUBLIC", "")]
    for base in bases:
        candidate = Path(base) / "reglens" / "chroma"
        if base and str(candidate).isascii():
            return candidate
    return preferred


def gms_key() -> str | None:
    return (os.environ.get("GMS_KEY") or "").strip() or None


def wiki_contact() -> str:
    return (os.environ.get("WIKI_CONTACT") or "").strip()


def law_oc() -> str:
    """법제처 Open API 인증값(OC). 신청한 본인 ID 를 LAW_OC 에 넣는다. 없으면 공개 예시값 test 를 쓴다."""
    return (os.environ.get("LAW_OC") or "test").strip()


def user_agent() -> str:
    """외부 API 에 보내는 식별 정보. 연락처가 있어야 위키백과 한도가 넉넉하다. (NF2006)"""
    contact = wiki_contact()
    base = "RegLens/0.1"
    ua = f"{base} ({contact}) python-requests" if contact else f"{base} python-requests"
    try:
        ua.encode("latin-1")
    except UnicodeEncodeError as exc:  # HTTP 헤더에는 영문만 쓸 수 있다.
        raise ValueError("WIKI_CONTACT에는 영문 이메일이나 URL만 쓸 수 있습니다.") from exc
    return ua
