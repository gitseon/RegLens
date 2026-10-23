"""수집한 데이터·문서의 출처와 이용 조건 기록. (NF2007)"""
from __future__ import annotations

import json
from datetime import date

from config import get_settings

SOURCE_TERMS = {
    "법제처 국가법령정보 Open API (법령·행정규칙)": {
        "url": "https://open.law.go.kr/",
        "terms": "법령·고시·훈령은 저작권법 제7조에 따라 보호받지 않는 저작물이다. "
                 "Open API 는 국가법령정보 공동활용 이용 안내에 따라 사용 신청(OC)이 필요하며, 출처를 표시한다.",
    },
    "한국어 위키백과 API": {
        "url": "https://ko.wikipedia.org/w/api.php",
        "terms": "CC BY-SA 4.0 — 출처(문서 제목·URL) 표시, 동일 조건 변경 허락. User-Agent 에 연락처를 포함한다.",
    },
}


def record_source(name: str, count: int, note: str = "") -> None:
    """data/source_log.json 에 출처별 수집 건수와 날짜를 남긴다."""
    path = get_settings().source_log
    path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    entry = {**SOURCE_TERMS.get(name, {}), "count": count, "collected_at": date.today().isoformat()}
    if note:
        entry["note"] = note
    log[name] = entry
    path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
