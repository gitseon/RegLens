"""서비스 기능: 조건 기반 항목 탐색 (F2011), 도메인 특화 기능 — 금융 광고 문구 점검 (F2010).

두 기능 모두 색인된 문서만 근거로 쓰고, 근거를 함께 돌려준다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from collector import Collector
from config import Settings, get_settings
from data_prep.items import Item
from llm import ask, parse_json_array
from prompts import ad_check_prompt, ad_queries_prompt, condition_select_prompt
from retrieval import Evidence, retrieve_evidence
from store import Stores

# 광고 점검의 기본 근거가 되는 법령. 이름이 같은 항목이 있으면 그 항목의 본문을 색인해 쓴다.
AD_ANCHOR_NAMES = (
    "금융소비자 보호에 관한 법률",
    "금융소비자 보호에 관한 법률 시행령",
    "금융소비자 보호에 관한 감독규정",
)
AD_SEED_QUERIES = (
    "금융상품 광고에 포함해야 하는 사항과 광고 시 금지되는 행위",
    "금융소비자가 오인할 우려가 있는 표시 또는 광고의 금지",
    "투자성 상품 광고에서 손실을 보전하거나 이익을 보장하는 것으로 오인하게 하는 행위의 금지",
)
MAX_AD_EVIDENCE = 18
VERDICTS = ("위반 소지 높음", "주의", "문제 없음", "확인 불가")


# ── 조건 기반 항목 탐색 ───────────────────────────────────────
def find_items(condition: str, stores: Stores, llm, items_by_id: dict[str, Item],
               settings: Settings | None = None, fast_llm=None) -> list[dict]:
    """자연어 조건 → 메타데이터 색인에서 후보를 찾고, LLM 이 조건에 맞는 항목만 고른다.

    반환: [{"item": Item, "reason": str}] — 조건과 맞지 않는 후보는 들어가지 않는다.
    """
    s = settings or get_settings()
    hits = stores.meta.similarity_search(condition, k=s.condition_candidates)
    candidates, seen = [], set()
    for doc in hits:
        item = items_by_id.get(doc.metadata.get("item_id", ""))
        if item and item.item_id not in seen:
            seen.add(item.item_id)
            candidates.append({
                "item_id": item.item_id, "name": item.name,
                "summary": f"{item.type} | 목적: {item.purpose[:130]} | 주요 조문: {', '.join(item.article_titles[:8])}",
            })
    if not candidates:
        return []
    picked = parse_json_array(ask(fast_llm or llm, condition_select_prompt(condition, candidates)))
    out, used = [], set()
    for row in picked:
        if not isinstance(row, dict):
            continue
        item = items_by_id.get(str(row.get("item_id", "")))
        if item and item.item_id in seen and item.item_id not in used:  # 후보에 없던 항목은 받지 않는다.
            used.add(item.item_id)
            out.append({"item": item, "reason": str(row.get("reason", "")).strip()})
    return out


# ── 광고 문구 점검 ────────────────────────────────────────────
def expand_ad_queries(ad_text: str, llm) -> list[str]:
    """광고 문구 → 규제 개념 검색어. 변환에 실패하면 빈 목록(원문 문구 검색으로 대체된다)."""
    raw = parse_json_array(ask(llm, ad_queries_prompt(ad_text)))
    out = []
    for q in raw:
        q = str(q).strip()
        if 5 <= len(q) <= 120 and q not in out:
            out.append(q)
    return out[:6]


@dataclass
class AdCheckResult:
    rows: list[dict] = field(default_factory=list)      # phrase, verdict, reason, evidence[번호]
    evidences: list[dict] = field(default_factory=list)
    raw: str = ""
    parse_failed: bool = False
    missing_anchors: list[str] = field(default_factory=list)


def split_phrases(text: str, limit: int = 6) -> list[str]:
    parts = re.split(r"[\n。]|(?<=[.!?])\s+", text)
    phrases = [p.strip(" -•·\t") for p in parts if len(p.strip()) >= 4]
    return phrases[:limit] or [text.strip()]


def check_advertisement(ad_text: str, stores: Stores, llm, items: list[Item], collector: Collector,
                        settings: Settings | None = None, fast_llm=None) -> AdCheckResult:
    s = settings or get_settings()
    by_name = {i.name: i for i in items}
    anchors = [by_name[n] for n in AD_ANCHOR_NAMES if n in by_name]
    result = AdCheckResult(missing_anchors=[n for n in AD_ANCHOR_NAMES if n not in by_name])
    if not anchors:
        return result

    for anchor in anchors:  # 기본 근거 법령의 본문이 색인되어 있게 한다(처음 한 번만 수집).
        collector.collect_self_only(anchor)

    ids = [a.item_id for a in anchors]
    merged: list[Evidence] = []
    seen: set[str] = set()
    # 검색어: ① 문구를 규제 개념으로 바꾼 것(빠른 모델) ② 광고 규제의 기본 쟁점. 변환에 실패했을 때만 원문 문구를 쓴다.
    # (광고 표현은 문어체 조문과 어휘가 달라 원문 문구만으로는 엉뚱한 조문이 올라온다 — 실측)
    queries = expand_ad_queries(ad_text, fast_llm or llm) + list(AD_SEED_QUERIES)
    if len(queries) == len(AD_SEED_QUERIES):
        queries += split_phrases(ad_text)[:3]
    # 법·시행령·감독규정에서 각각 따로 뽑아 섞는다. 한꺼번에 검색하면 조문 수가 많은 감독규정이 상위를 독차지해
    # 핵심 금지 조항(법 제22조 등)이 밀려난다(실측).
    for query in queries:
        for anchor in anchors:
            for ev in retrieve_evidence(stores, anchor.item_id, query, s, include_meta=False, k=3):
                if ev.chunk_id not in seen and len(merged) < MAX_AD_EVIDENCE:
                    seen.add(ev.chunk_id)
                    ev.number = len(merged) + 1
                    merged.append(ev)
    result.evidences = [e.to_dict() for e in merged]
    if not merged:
        return result

    raw = ask(llm, ad_check_prompt(ad_text, result.evidences))
    result.raw = raw
    valid = {e.number for e in merged}
    for row in parse_json_array(raw):
        if not isinstance(row, dict):
            continue
        evidence = [int(n) for n in row.get("evidence", []) if str(n).isdigit() and int(n) in valid]
        verdict = row.get("verdict") if row.get("verdict") in VERDICTS else "확인 불가"
        if not evidence and verdict != "확인 불가":
            verdict = "확인 불가"  # 근거 없는 판정은 받지 않는다.
        result.rows.append({"phrase": str(row.get("phrase", "")).strip(), "verdict": verdict,
                            "reason": str(row.get("reason", "")).strip(), "evidence": evidence})
    result.parse_failed = not result.rows
    return result
