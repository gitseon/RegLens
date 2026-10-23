"""순수 함수 테스트: 법령 JSON 파싱, 조문 분리, 기준 시점, LLM 출력 파싱, 인용 표기."""
from citations import cited_numbers, cited_sources, dangling_numbers
from collector import extract_as_of
from data_prep.items import fmt_date, item_text
from data_prep.law_api import (Version, as_list, parse_admrul_articles, parse_law_articles, resolve_version)
from llm import parse_json_array, parse_json_object
from tests.fakes import make_item


# ── 법령 JSON ────────────────────────────────────────────────
def test_as_list_wraps_single_object_and_handles_empty():
    assert as_list({"a": 1}) == [{"a": 1}]
    assert as_list([1, 2]) == [1, 2]
    assert as_list(None) == [] and as_list("") == []


def test_parse_law_articles_flattens_clauses_items_and_sub_items():
    raw = {"조문": {"조문단위": [
        {"조문여부": "전문", "조문내용": "제1장 총칙"},
        {"조문여부": "조문", "조문번호": "1", "조문제목": "목적", "조문내용": "제1조(목적) 이 법은 목적을 정한다."},
        {"조문여부": "조문", "조문번호": "2", "조문제목": "정의", "조문내용": "제2조(정의) 정의는 다음과 같다.",
         "항": {"호": [{"호내용": "1. 갑", "목": [{"목내용": "가. 가목"}]}, {"호내용": "2. 을"}]}},
    ]}}
    articles = parse_law_articles(raw)
    assert [a.number for a in articles] == ["1", "2"]  # 장 제목(전문)은 제외
    assert articles[1].text.splitlines() == ["제2조(정의) 정의는 다음과 같다.", "1. 갑", "가. 가목", "2. 을"]


def test_parse_law_articles_keeps_branch_number_so_article_2_of_6_is_not_article_6():
    raw = {"조문": {"조문단위": [
        {"조문여부": "조문", "조문번호": "6", "조문제목": "접근매체", "조문내용": "제6조(접근매체) 가"},
        {"조문여부": "조문", "조문번호": "6", "조문가지번호": "2", "조문제목": "불법 광고", "조문내용": "제6조의2(불법 광고) 나"},
    ]}}
    from indexing import article_label
    numbers = [a.number for a in parse_law_articles(raw)]
    assert numbers == ["6", "6의2"]
    assert [article_label(n) for n in numbers] == ["제6조", "제6조의2"]


def test_parse_law_articles_when_single_article_is_object_not_list():
    raw = {"조문": {"조문단위": {"조문여부": "조문", "조문번호": "1", "조문제목": "목적", "조문내용": "제1조(목적) 본문"}}}
    assert len(parse_law_articles(raw)) == 1


# ── 행정규칙 ─────────────────────────────────────────────────
def test_admrul_list_form_keeps_article_suffix():
    raw = {"조문내용": ["제6조(정의) 가", "제6조의2(특례) 나", "② 계속", "제7조(기타) 다"]}
    arts = parse_admrul_articles(raw)
    assert [a.number for a in arts] == ["6", "6의2", "7"]
    assert "② 계속" in arts[1].text


def test_admrul_string_form_splits_headings_but_not_references():
    text = ("제1편 총칙제1-1조(목적) 이 규정은 「법」 제5조에 따라 정한다.<개정 2013. 9. 17.>"
            "제1-2조(정의) 법 제2조제5호 및 영 제3조에 따른다.[전문개정 2011. 1. 24]"
            "제1-2조의2(특례) 특례를 둔다.제2장 인가제2-1조(인가요건) 요건은 다음과 같다.")
    arts = parse_admrul_articles({"조문내용": text})
    assert [a.number for a in arts] == ["1-1", "1-2", "1-2의2", "2-1"]
    assert "「법」 제5조에 따라" in arts[0].text      # 본문 속 참조는 조문 머리가 아니다
    assert "영 제3조에 따른다" in arts[1].text
    assert arts[3].title == "인가요건"                # 장 제목 바로 뒤의 첫 조문도 잡는다


def test_admrul_string_without_article_numbers_falls_back_to_plain_pieces():
    arts = parse_admrul_articles({"조문내용": "1. 목적이 지침은 인허가를 정한다. " * 80})
    assert arts and all(a.number == "" for a in arts)
    assert all(len(a.text) <= 710 for a in arts)


# ── 개정 이력 ────────────────────────────────────────────────
def test_resolve_version_picks_latest_effective_not_after_date():
    versions = [Version("law", "1", "m3", "법", "20261217", "시행예정"), Version("law", "1", "m2", "법", "20261002", "현행"),
                Version("law", "1", "m1", "법", "20200820", "연혁")]
    assert resolve_version(versions, "20240101").mst == "m1"
    assert resolve_version(versions, "20261002").mst == "m2"   # 시행일 당일 포함
    assert resolve_version(versions, "20270101").mst == "m3"   # 시행예정 버전
    assert resolve_version(versions, "20100101") is None       # 그 이전에 시행된 버전 없음


def test_extract_as_of_variants():
    assert extract_as_of("2020년 8월 20일 기준 정의는?") == "20200820"
    assert extract_as_of("2024-03-15 시행분") == "20240315"
    assert extract_as_of("2023.9.14 개정 전") == "20230914"
    assert extract_as_of("2020년 8월 기준") == "20200831"      # 월만 있으면 그달 말일
    assert extract_as_of("2021년에는 어땠나") == "20211231"    # 연도만 있으면 그해 말일
    assert extract_as_of("지금 규정은?") == ""
    assert extract_as_of("1234년 5월") == ""                   # 말이 안 되는 연도는 무시


# ── LLM 출력 파싱 ────────────────────────────────────────────
def test_parse_json_array_tolerates_fences_and_noise():
    assert parse_json_array('["a", "b"]') == ["a", "b"]
    assert parse_json_array('```json\n["a"]\n```') == ["a"]
    assert parse_json_array('검색어는 다음과 같습니다: ["a", "b"] 입니다.') == ["a", "b"]
    assert parse_json_array("배열이 아닙니다") == []
    assert parse_json_array("") == []
    assert parse_json_array('{"a": 1}') == []


def test_parse_json_object():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object("x") == {}


# ── 항목 텍스트 ──────────────────────────────────────────────
def test_item_text_contains_every_searchable_attribute():
    item = make_item()
    item.abbr = "전금법"
    text = item_text(item)
    for needle in ("전자금융거래법", "전금법", "법령 / 법률", "금융위원회", "2026-10-02", "일부개정", "목적", "주요 조문: 목적, 정의"):
        assert needle in text
    assert fmt_date("20261002") == "2026-10-02"


# ── 인용 ─────────────────────────────────────────────────────
def test_citations_only_cited_sources_and_dangling_numbers():
    sources = [{"number": n} for n in (1, 2, 3)]
    answer = "가 [근거 1] 나 [근거 3, 2] 다 [근거1][근거 9]"
    assert cited_numbers(answer) == {1, 2, 3, 9}
    assert [s["number"] for s in cited_sources(answer, sources)] == [1, 2, 3]
    assert dangling_numbers(answer, sources) == {9}
    assert cited_sources("인용 없음", sources) == []


def test_tidy_markdown_removes_stars_only_around_quoted_bold():
    from citations import tidy_markdown
    raw = '은행법 제2조는 **“은행업”**을 “예금을 받는 것”으로, **“예금을 받거나 하는 것”**으로 정의합니다. **제2조제1호**는 그대로.'
    out = tidy_markdown(raw)
    assert "**“" not in out and "”**" not in out
    assert "“은행업”을" in out and "“예금을 받거나 하는 것”으로" in out
    assert "**제2조제1호**" in out                       # 따옴표가 없는 굵은 글씨는 그대로 둔다
    assert tidy_markdown("") == "" and tidy_markdown(None) == ""
