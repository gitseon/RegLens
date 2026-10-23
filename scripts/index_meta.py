"""항목 메타데이터 색인 (F2001~F2002, RAG 1): data/items.json → reglens_meta 컬렉션

    python scripts/index_meta.py

여러 번 실행해도 청크 수가 늘지 않는다(청크 ID = 항목 ID, 덮어쓰기).
"""
import _bootstrap  # noqa: F401

import sys

from config import get_settings
from data_prep.items import item_text, load_items
from indexing import index_meta
from llm import MissingKeyError, get_embeddings
from store import count, open_stores


def main() -> int:
    items = load_items()
    if not items:
        print(f"항목 파일이 없습니다: {get_settings().items_file}\n먼저 python scripts/build_items.py 를 실행하세요.")
        return 1
    try:
        stores = open_stores(get_embeddings())
    except MissingKeyError:
        print("GMS_KEY가 없습니다. .env 에 GMS_KEY=발급받은_키 를 넣고 다시 실행하세요.")
        return 1

    before = count(stores.meta)
    total = index_meta(stores, items, item_text)
    print(f"저장 위치 : {get_settings().chroma_dir}")
    print(f"로드한 항목 수 : {len(items)}")
    print(f"색인 전 청크 수 : {before}")
    print(f"색인 후 청크 수 : {total}")
    print("일치 ✔" if total == len(items) else f"불일치 ✘ (항목 {len(items)} ≠ 청크 {total})")
    print("\n── 항목 1건의 색인 텍스트 ──")
    print(item_text(items[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
