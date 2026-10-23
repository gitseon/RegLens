"""항목 메타데이터 수집 (F2001): 금융위원회 소관 법령·행정규칙 → data/items.json

    python scripts/build_items.py            # 전체 (수 분 소요)
    python scripts/build_items.py --limit 20 # 시험용
"""
import _bootstrap  # noqa: F401  (경로 설정)

import argparse
import json

from config import get_settings
from data_prep.items import build_items, item_text, save_items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="앞에서부터 N건만")
    ap.add_argument("--refresh", action="store_true", help="기존 items.json 을 재사용하지 않고 다시 받기")
    args = ap.parse_args()

    path = get_settings().items_file
    existing = {}
    if path.exists() and not args.refresh:
        existing = {d["item_id"]: d for d in json.loads(path.read_text(encoding="utf-8"))}

    items = build_items(limit=args.limit, existing=existing)
    out = save_items(items, path)
    kinds = {}
    for i in items:
        kinds[i.kind] = kinds.get(i.kind, 0) + 1
    print(f"\n저장: {out}")
    print(f"항목 {len(items)}건  {kinds}")
    print("\n── 항목 1건의 색인 텍스트 예시 ──")
    print(item_text(items[0]))


if __name__ == "__main__":
    main()
