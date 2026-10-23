"""답변 속 [근거 N] 표기 파싱 (F2008). 답변이 실제로 인용한 근거만 화면에 보여 주기 위한 순수 함수."""
from __future__ import annotations

import re

CITE_PATTERN = re.compile(r"\[근거\s*([\d,\s]+)\]")


_QUOTED_BOLD = re.compile(r"\*\*([“\"‘'「『][^*\n]*?[”\"’'」』])\*\*")


def tidy_markdown(text: str) -> str:
    """화면 표시용. `**“은행업”**을`처럼 따옴표로 감싼 굵은 글씨는 뒤에 한글이 바로 붙으면 마크다운이
    굵게 처리하지 못하고 별표가 그대로 보인다. 그런 경우에만 별표를 지운다. (원문 answer 는 바꾸지 않는다)"""
    return _QUOTED_BOLD.sub(r"\1", text or "")


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for group in CITE_PATTERN.findall(answer or "")
            for n in group.split(",") if n.strip().isdigit()}


def cited_sources(answer: str, sources: list[dict]) -> list[dict]:
    """답변이 인용한 근거만 번호 순으로. 인용이 없으면 빈 목록."""
    numbers = cited_numbers(answer)
    return [s for s in sources if s["number"] in numbers]


def dangling_numbers(answer: str, sources: list[dict]) -> set[int]:
    """답변이 인용했지만 근거 목록에는 없는 번호(환각 의심)."""
    return cited_numbers(answer) - {s["number"] for s in sources}
