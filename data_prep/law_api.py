"""법제처 국가법령정보 Open API 클라이언트 — 도메인(금융 법령·감독규정)에 묶인 부분.

- 법령(law): 법률·시행령·시행규칙. 행정규칙(admrul): 금융위원회 고시·훈령(감독규정 등).
- 연혁 목록(시행일·일련번호)이 있어 "특정 시점 기준 조문"을 가져올 수 있다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config import get_settings, law_oc
from data_prep.http import ThrottledSession

BASE = "https://www.law.go.kr/DRF/"
PUBLIC_URL = "https://www.law.go.kr/"
FSC_ORG = "1160100"  # 금융위원회 소관부처코드

KIND_LAW = "law"
KIND_ADM = "admrul"


def as_list(value) -> list:
    """법제처 JSON 은 결과가 1건이면 리스트가 아니라 객체로 온다."""
    if value is None or value == "":
        return []
    return value if isinstance(value, list) else [value]


@dataclass(frozen=True)
class Version:
    kind: str
    law_id: str
    mst: str            # 법령일련번호 / 행정규칙일련번호
    name: str
    effective: str      # 시행일자 YYYYMMDD
    status: str         # 현행 | 연혁 | 시행예정
    revision: str = ""


@dataclass
class Article:
    number: str
    title: str
    text: str


@dataclass
class LawBody:
    kind: str
    law_id: str
    mst: str
    name: str
    effective: str
    articles: list[Article] = field(default_factory=list)
    url: str = ""


class LawClient:
    def __init__(self, session: ThrottledSession | None = None, oc: str | None = None):
        self._http = session or ThrottledSession()
        self._oc = oc or law_oc()

    def _get(self, endpoint: str, **params) -> dict:
        params = {"OC": self._oc, "type": "JSON", **params}
        return self._http.get_json(BASE + endpoint, params)

    # ── 목록 ─────────────────────────────────────────────────────
    def list_items(self, kind: str, org: str = FSC_ORG) -> list[dict]:
        """소관부처의 현행 법령/행정규칙 전체 목록(원본 행)."""
        root, rows_key = ("LawSearch", "law") if kind == KIND_LAW else ("AdmRulSearch", "admrul")
        rows: list[dict] = []
        page = 1
        while True:
            data = self._get("lawSearch.do", target=kind, org=org, display=100, page=page)[root]
            batch = as_list(data.get(rows_key))
            rows.extend(batch)
            if not batch or page * 100 >= int(data.get("totalCnt", 0) or 0):
                return rows
            page += 1

    def search(self, kind: str, query: str, limit: int = 5) -> list[dict]:
        """이름 검색 — 현행 문서만. 후보 문서를 모을 때 쓴다."""
        root, rows_key = ("LawSearch", "law") if kind == KIND_LAW else ("AdmRulSearch", "admrul")
        data = self._get("lawSearch.do", target=kind, query=query, display=limit)[root]
        return as_list(data.get(rows_key))[:limit]

    def list_versions(self, kind: str, law_id: str, name: str) -> list[Version]:
        """연혁·현행·시행예정 버전 목록(시행일 내림차순)."""
        versions: list[Version] = []
        if kind == KIND_LAW:
            data = self._get("lawSearch.do", target="eflaw", query=name, nw="1,2,3", display=100)["LawSearch"]
            for r in as_list(data.get("law")):
                if r.get("법령ID") == law_id:
                    versions.append(Version(KIND_LAW, law_id, r["법령일련번호"], r["법령명한글"],
                                            r["시행일자"], r.get("현행연혁코드", ""), r.get("제개정구분명", "")))
        else:
            for nw in ("1,3", "2"):  # 행정규칙은 현행과 연혁을 따로 조회해야 한다.
                data = self._get("lawSearch.do", target="admrul", query=name, nw=nw, display=100)["AdmRulSearch"]
                for r in as_list(data.get("admrul")):
                    if r.get("행정규칙ID") == law_id:
                        versions.append(Version(KIND_ADM, law_id, r["행정규칙일련번호"], r["행정규칙명"],
                                                r["시행일자"], r.get("현행연혁구분", ""), r.get("제개정구분명", "")))
        unique = {(v.mst, v.effective): v for v in versions}
        return sorted(unique.values(), key=lambda v: v.effective, reverse=True)

    # ── 본문 ─────────────────────────────────────────────────────
    def fetch_body(self, kind: str, mst: str, effective: str | None = None) -> LawBody:
        if kind == KIND_LAW:
            params = {"target": "eflaw", "MST": mst, "efYd": effective} if effective else {"target": "law", "MST": mst}
            raw = self._get("lawService.do", **params)["법령"]
            info = raw["기본정보"]
            body = LawBody(KIND_LAW, info["법령ID"], mst, info["법령명_한글"], info["시행일자"])
            body.articles = parse_law_articles(raw)
            body.url = f"{PUBLIC_URL}DRF/lawService.do?OC={self._oc}&target=law&MST={mst}&type=HTML"
        else:
            raw = self._get("lawService.do", target="admrul", ID=mst)["AdmRulService"]
            info = raw["행정규칙기본정보"]
            body = LawBody(KIND_ADM, info["행정규칙ID"], mst, info["행정규칙명"], info["시행일자"])
            body.articles = parse_admrul_articles(raw)
            body.url = f"{PUBLIC_URL}DRF/lawService.do?OC={self._oc}&target=admrul&ID={mst}&type=HTML"
        return body


# ── 파싱 (순수 함수 — 네트워크 없이 테스트한다) ───────────────────
def _flatten_clause(clause: dict) -> list[str]:
    lines: list[str] = []
    if clause.get("항내용"):
        lines.append(str(clause["항내용"]).strip())
    for item in as_list(clause.get("호")):
        if item.get("호내용"):
            lines.append(str(item["호내용"]).strip())
        for sub in as_list(item.get("목")):
            if sub.get("목내용"):
                lines.append(str(sub["목내용"]).strip())
    return lines


def parse_law_articles(raw: dict) -> list[Article]:
    """법령 JSON 의 조문단위 → Article 목록. 항·호·목을 한 조문 텍스트로 이어 붙인다."""
    articles: list[Article] = []
    for unit in as_list((raw.get("조문") or {}).get("조문단위")):
        if unit.get("조문여부") != "조문":
            continue  # '전문'(장·절 제목)은 제외
        parts = [str(unit.get("조문내용", "")).strip()]
        for clause in as_list(unit.get("항")):
            if isinstance(clause, dict):
                parts.extend(_flatten_clause(clause))
        text = "\n".join(p for p in parts if p)
        if text:
            number = str(unit.get("조문번호", ""))
            if unit.get("조문가지번호"):  # 제6조의2 는 조문번호 6 + 조문가지번호 2 로 나뉘어 온다
                number += f"의{unit['조문가지번호']}"
            articles.append(Article(number, str(unit.get("조문제목", "") or ""), text))
    return articles


# 조문 머리: 제1-1조, 제5조의2, 제3조(제목). 하이픈 번호는 금융투자업규정·보험업감독규정처럼 편-번호 체계를 쓰는 규정의 것이다.
_HEAD = r"제\s*(\d+(?:-\d+)*)\s*조(?:의(\d+))?\s*(?:\(([^)\n]{1,80})\))?"
_LINE_HEAD = re.compile("^" + _HEAD)
_STR_HEAD = re.compile(_HEAD.replace(r"\s*", ""))
# 한 덩어리 문자열에서는 조문이 구분자 없이 이어 붙는다. 조문 머리는 앞 조문이 끝난 바로 뒤에 붙고(…한다.제3조, …비중제1-3조),
# 다른 조문을 가리키는 말('법 제5조', '「…」 제3조', '(제2조')은 공백이나 여는 괄호, '법·영' 뒤에 온다.
_HEAD_PREV = set(".>]\n")
_REF_OPENERS = set("(「『[“\"'‘,ㆍ·~∼-")
_REF_SUFFIXES = ("법", "영", "령", "규칙", "세칙")


def _is_heading(text: str, start: int) -> bool:
    if start == 0 or text[start - 1] in _HEAD_PREV:
        return True
    prev = text[start - 1]
    if prev.isspace() or prev in _REF_OPENERS:
        return False
    return not text[max(0, start - 3):start].endswith(_REF_SUFFIXES)


def parse_admrul_articles(raw: dict) -> list[Article]:
    """행정규칙의 조문내용 → Article 목록.

    조문형식여부=Y 이면 줄(리스트) 단위로, N 이면 전체가 한 덩어리 문자열로 온다(금융투자업규정 등).
    """
    content = raw.get("조문내용")
    if isinstance(content, str):
        return _split_article_string(content)
    articles: list[Article] = []
    for line in as_list(content):
        text = str(line).strip()
        m = _LINE_HEAD.match(text)
        if m:
            articles.append(Article(_article_number(m), m.group(3) or "", text))
        elif articles and text and not text.startswith(("제", "부칙")):
            articles[-1].text += "\n" + text
    return articles


def _split_article_string(text: str) -> list[Article]:
    text = text.strip()
    heads = [m for m in _STR_HEAD.finditer(text) if _is_heading(text, m.start())]
    if not heads:  # 지침처럼 '제N조' 가 없는 문서: 문장 경계에서 일정 길이로 잘라 번호 없는 조각으로 둔다.
        return [Article("", "", piece) for piece in _cut_plain(text) if piece.strip()]
    articles = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        articles.append(Article(_article_number(m), m.group(3) or "", text[m.start():end].strip()))
    return articles


def _article_number(m: re.Match) -> str:
    return m.group(1) + (f"의{m.group(2)}" if m.group(2) else "")


def _cut_plain(text: str, size: int = 700) -> list[str]:
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("다.", start, end)
            end = cut + 2 if cut > start else end
        pieces.append(text[start:end])
        start = end
    return pieces


def resolve_version(versions: list[Version], as_of: str) -> Version | None:
    """as_of(YYYYMMDD) 시점에 시행 중이던 버전. 그 날짜 이전 시행분이 없으면 None."""
    candidates = [v for v in versions if v.effective <= as_of]
    return max(candidates, key=lambda v: v.effective) if candidates else None
