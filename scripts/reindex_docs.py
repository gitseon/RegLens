"""보관한 외부 문서 원문(data/raw_docs)을 새 청크 설정으로 다시 색인한다. (F2005 검증용)

    python scripts/reindex_docs.py                      # config.toml 의 설정
    python scripts/reindex_docs.py --chunk-size 500 --chunk-overlap 100
    python scripts/reindex_docs.py --rebuild            # 컬렉션이 손상됐을 때(앱을 끄고 실행)

외부 호출 없이 청킹·임베딩만 다시 한다. 설정을 영구히 바꾸려면 config.toml 을 고친다.
"""
import _bootstrap  # noqa: F401

import argparse
import sys

from config import get_settings
from indexing import load_raw_docs, reindex_all_docs
from llm import MissingKeyError, get_embeddings
from store import count, drop_collection, open_stores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--chunk-overlap", type=int)
    ap.add_argument("--rebuild", action="store_true",
                    help="외부 문서 컬렉션을 지우고 처음부터 다시 만든다(인덱스가 손상됐을 때). 앱을 먼저 끌 것")
    args = ap.parse_args()

    s = get_settings()
    overrides = {}
    if args.chunk_size:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    s = s.with_overrides(**overrides)

    if not load_raw_docs(s):
        print("보관된 외부 문서가 없습니다. 앱에서 질문해 문서를 수집한 뒤 다시 실행하세요.")
        return 1
    if args.rebuild:
        drop_collection(s.docs_collection, s)
        print(f"'{s.docs_collection}' 컬렉션을 지웠습니다. 보관한 원문으로 다시 만듭니다.")
    try:
        stores = open_stores(get_embeddings(), s)
    except MissingKeyError:
        print("GMS_KEY가 없습니다. .env 를 확인하세요.")
        return 1

    before = 0 if args.rebuild else count(stores.docs)
    docs, after = reindex_all_docs(stores, s)
    print(f"청크 크기 {s.chunk_size} / 중복 {s.chunk_overlap}")
    print(f"문서 {docs}건 · 청크 수 {before} → {after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
