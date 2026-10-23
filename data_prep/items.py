"""항목 메타데이터 준비 (F2001) — 항목 = 금융위원회 소관 법령·행정규칙 1건.

도메인에 묶인 부분은 이 파일과 law_api/wiki_api 에만 둔다. (NF2005)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from config import get_settings
from data_prep.law_api import FSC_ORG, KIND_ADM, KIND_LAW, LawClient
from data_prep.sources import record_source

ID_PREFIX = {KIND_LAW: "law", KIND_ADM: "adm"}
KIND_LABEL = {KIND_LAW: "법령", KIND_ADM: "행정규칙"}
# 개별 고시·공고 중 규범 본문이 없는 것은 제외한다.
EXCLUDED_TYPES = {"공고"}


@dataclass
class Item:
    item_id: str
    kind: str
    name: str
    type: str
    ministry: str
    effective: str
    promulgated: str
    revision: str
    abbr: str
    mst: str
    law_id: str
    purpose: str
    article_titles: list[str]

    @property
    def label(self) -> str:
        return f"{self.name} ({KIND_LABEL[self.kind]}·{self.type})"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def make_item_id(kind: str, law_id: str) -> str:
    return f"{ID_PREFIX[kind]}:{law_id}"


def fmt_date(yyyymmdd: str) -> str:
    d = (yyyymmdd or "").strip()
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d


def item_text(item: Item | dict) -> str:
    """항목 1건 → 검색용 하나의 텍스트. 사용자가 무엇으로 법령을 찾는지(이름·약칭·목적·주제)를 모두 담는다."""
    d = item.to_dict() if isinstance(item, Item) else item
    lines = [
        f"명칭: {d['name']}",
        f"약칭: {d['abbr']}" if d.get("abbr") else "",
        f"구분: {KIND_LABEL[d['kind']]} / {d['type']}",
        f"소관부처: {d['ministry']}",
        f"시행일: {fmt_date(d['effective'])} / 공포·발령일: {fmt_date(d['promulgated'])} / 제·개정: {d['revision']}",
        f"목적: {d['purpose']}" if d.get("purpose") else "",
        ("주요 조문: " + ", ".join(d["article_titles"])) if d.get("article_titles") else "",
    ]
    return "\n".join(line for line in lines if line)


def _row_to_item(kind: str, row: dict) -> Item:
    if kind == KIND_LAW:
        return Item(make_item_id(kind, row["법령ID"]), kind, row["법령명한글"], row.get("법령구분명", ""),
                    row.get("소관부처명", ""), row.get("시행일자", ""), row.get("공포일자", ""),
                    row.get("제개정구분명", ""), row.get("법령약칭명", "") or "", row["법령일련번호"],
                    row["법령ID"], "", [])
    return Item(make_item_id(kind, row["행정규칙ID"]), kind, row["행정규칙명"], row.get("행정규칙종류", ""),
                row.get("소관부처명", ""), row.get("시행일자", ""), row.get("발령일자", ""),
                row.get("제개정구분명", ""), "", row["행정규칙일련번호"], row["행정규칙ID"], "", [])


def build_items(client: LawClient | None = None, limit: int | None = None,
                existing: dict[str, dict] | None = None, progress=print) -> list[Item]:
    """금융위원회 소관 현행 법령·행정규칙 목록을 받아, 본문에서 목적·조문 제목을 뽑아 항목을 만든다."""
    client = client or LawClient()
    existing = existing or {}
    items: list[Item] = []
    for kind in (KIND_LAW, KIND_ADM):
        rows = client.list_items(kind, FSC_ORG)
        progress(f"[{KIND_LABEL[kind]}] 목록 {len(rows)}건")
        for row in rows:
            item = _row_to_item(kind, row)
            if item.type in EXCLUDED_TYPES:
                continue
            old = existing.get(item.item_id)
            if old and old.get("mst") == item.mst and old.get("purpose"):
                item.purpose, item.article_titles = old["purpose"], old["article_titles"]
            else:
                body = client.fetch_body(kind, item.mst)
                if not body.articles:
                    progress(f"  - 건너뜀(조문 없음): {item.name}")
                    continue
                item.purpose = _shorten(body.articles[0].text, 280)
                item.article_titles = [a.title for a in body.articles if a.title][:30]
            items.append(item)
            if limit and len(items) >= limit:
                return items
        progress(f"  → 누적 {len(items)}건")
    return items


def _shorten(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def save_items(items: list[Item], path: Path | None = None) -> Path:
    path = path or get_settings().items_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([i.to_dict() for i in items], ensure_ascii=False, indent=1), encoding="utf-8")
    record_source("법제처 국가법령정보 Open API (법령·행정규칙)", len(items),
                  note=f"금융위원회({FSC_ORG}) 소관 현행 법령·행정규칙 항목 메타데이터")
    return path


def load_items(path: Path | None = None) -> list[Item]:
    path = path or get_settings().items_file
    if not path.exists():
        return []
    return [Item(**d) for d in json.loads(path.read_text(encoding="utf-8"))]
