"""화면 테스트(Streamlit AppTest): 안내 문구, 대화 흐름, 항목별 대화 분리, 근거 표시, 내부 정보 비노출."""
import pytest
import streamlit as st
from langchain_core.embeddings import DeterministicFakeEmbedding
from streamlit.testing.v1 import AppTest

import data_prep.law_api as law_api
import data_prep.wiki_api as wiki_api
import llm as llm_module
from data_prep.items import item_text, save_items
from indexing import index_meta
from tests.fakes import FakeLaw, FakeLLM, FakeWiki, law_row, make_body, make_item, wiki_page
from tests.conftest import ROOT


@pytest.fixture(autouse=True)
def _fresh_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def _run(monkeypatch, llm=None, key="test-key"):
    if key:
        monkeypatch.setenv("GMS_KEY", key)
    else:
        monkeypatch.delenv("GMS_KEY", raising=False)
    llm = llm or FakeLLM()
    monkeypatch.setattr(llm_module, "get_embeddings", lambda: DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(llm_module, "get_chat_model", lambda fast=False: llm)
    a = make_item()
    law = FakeLaw(bodies={("law", a.mst): make_body()},
                  search_rows={("law", "전자금융거래법 시행령"): [law_row("전자금융거래법 시행령", "010200", "111")]})
    law.bodies[("law", "111")] = make_body("전자금융거래법 시행령", "010200", "111", "20260101", 3)
    law.bodies[("law", "277247")] = make_body("금융소비자 보호에 관한 법률", "013704", "277247", "20260102", 4)
    monkeypatch.setattr(law_api, "LawClient", lambda *a_, **k: law)
    monkeypatch.setattr(wiki_api, "WikiClient", lambda *a_, **k: FakeWiki())
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    return at, llm, law


def _seed(settings, stores, with_index=True):
    items = [make_item(), make_item("금융소비자 보호에 관한 법률", "013704", mst="277247")]
    save_items(items, settings.items_file)
    if with_index:
        index_meta(stores, items, item_text)
    return items


def _texts(at):
    out = [e.value for e in at.markdown] + [e.value for e in at.caption] + [e.value for e in at.error] + \
          [e.value for e in at.warning] + [e.value for e in at.info]
    return "\n".join(out)


def test_missing_items_file_shows_build_instruction(settings, monkeypatch):
    at, *_ = _run(monkeypatch)
    at.run()
    assert not at.exception
    assert any("build_items.py" in e.value for e in at.error)


def test_missing_key_shows_guidance_without_traceback(settings, stores, monkeypatch):
    _seed(settings, stores)
    at, *_ = _run(monkeypatch, key=None)
    at.run()
    assert not at.exception
    assert any("GMS_KEY" in e.value for e in at.error)
    assert "Traceback" not in _texts(at)


def test_empty_index_shows_index_script_instruction(settings, stores, monkeypatch):
    _seed(settings, stores, with_index=False)
    at, *_ = _run(monkeypatch)
    at.run()
    assert not at.exception
    assert any("index_meta.py" in w.value for w in at.warning)


def test_disclaimer_and_index_counts_are_always_visible(settings, stores, monkeypatch):
    _seed(settings, stores)
    at, *_ = _run(monkeypatch)
    at.run()
    assert any("법률 자문" in w.value for w in at.warning)                      # 면책 안내
    assert [m.value for m in at.sidebar.metric] == ["2건", "0건"]               # 현재 색인 건수


def test_chat_shows_answer_with_only_cited_evidence_and_collection_summary(settings, stores, monkeypatch):
    items = _seed(settings, stores)
    at, llm, law = _run(monkeypatch)
    at.run()
    at.sidebar.selectbox[0].select(items[0].item_id).run()
    at.chat_input[0].set_value("접근매체란?").run()
    assert not at.exception
    assistant = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant and any("[근거 1]" in md.value for md in assistant[0].markdown)   # 진행 상태 줄 뒤에 답변이 있다
    labels = [e.label for e in assistant[0].expander]
    assert "답변에 사용한 근거 1건" in labels                                       # 인용한 [근거 1] 만 표시
    assert "문서 수집 내역" in labels
    assert any(l.startswith("검색 결과 전체") for l in labels)                      # 검증용: Top-k·검색 방식 비교
    assert "Traceback" not in _texts(at) and "검색어를 뽑는다" not in _texts(at)    # 프롬프트 전문 비노출


def test_answer_without_citation_shows_notice(settings, stores, monkeypatch):
    items = _seed(settings, stores)
    at, *_ = _run(monkeypatch, FakeLLM(answer="근거 표기를 빠뜨린 답변입니다."))
    at.run()
    at.sidebar.selectbox[0].select(items[0].item_id).run()
    at.chat_input[0].set_value("질문").run()
    assert any("인용된 근거가 없습니다" in c.value for c in at.caption)           # F2008


def test_conversations_are_kept_separately_per_item(settings, stores, monkeypatch):
    items = _seed(settings, stores)
    at, *_ = _run(monkeypatch)
    at.run()
    at.sidebar.selectbox[0].select(items[0].item_id).run()
    at.chat_input[0].set_value("첫 항목 질문").run()
    at.sidebar.selectbox[0].select(items[1].item_id).run()
    assert not [m for m in at.chat_message]                                     # 다른 항목에는 이전 대화가 없다
    at.chat_input[0].set_value("둘째 항목 질문").run()
    at.sidebar.selectbox[0].select(items[0].item_id).run()
    contents = [m.markdown[0].value for m in at.chat_message if m.name == "user"]
    assert contents == ["첫 항목 질문"]


def test_llm_failure_shows_generic_error_not_internal_details(settings, stores, monkeypatch):
    items = _seed(settings, stores)

    class Exploding(FakeLLM):
        def invoke(self, prompt):
            raise RuntimeError("내부 오류 SECRET-DETAIL sk-123")

    at, *_ = _run(monkeypatch, Exploding())
    at.run()
    at.sidebar.selectbox[0].select(items[0].item_id).run()
    at.chat_input[0].set_value("질문").run()
    assert not at.exception
    shown = _texts(at)
    assert any("문제가 생겼습니다" in e.value for e in at.error)
    assert "SECRET-DETAIL" not in shown and "sk-123" not in shown and "Traceback" not in shown
    # 실패했는데 "찾고 있습니다…" 진행 상태가 남아 있으면 안 된다(작업 중인 것처럼 보임).
    statuses = [s for m in at.chat_message for s in m.status]
    assert statuses and all(s.state == "error" and "찾고 있습니다" not in s.label for s in statuses)


def test_condition_search_shows_matching_cards_and_card_click_opens_that_items_chat(settings, stores, monkeypatch):
    import json
    items = _seed(settings, stores)
    chosen = json.dumps([{"item_id": items[1].item_id, "reason": "소비자 보호 관련"}])
    at, *_ = _run(monkeypatch, FakeLLM(condition_json=chosen))
    at.run()
    at.radio(key="page").set_value("조건으로 찾기").run()
    at.text_input[0].set_value("금융소비자 보호").run()
    at.button[0].click().run()                                                   # 찾기
    assert not at.exception
    assert any(items[1].name in m.value for m in at.markdown)
    assert not any(items[0].name in m.value for m in at.markdown if "·" in m.value and "시행" in m.value)  # 조건 밖 항목은 없다
    at.button(key=f"go_{items[1].item_id}").click().run()                          # 카드 클릭
    assert at.radio(key="page").value == "질의응답"
    assert at.sidebar.selectbox[0].value == items[1].item_id                       # 그 항목의 대화로 이어진다


def test_condition_search_with_no_match_says_so(settings, stores, monkeypatch):
    _seed(settings, stores)
    at, *_ = _run(monkeypatch, FakeLLM(condition_json="[]"))
    at.run()
    at.radio(key="page").set_value("조건으로 찾기").run()
    at.text_input[0].set_value("존재하지 않는 주제").run()
    at.button[0].click().run()
    assert any("찾지 못했습니다" in i.value for i in at.info)


def test_ad_check_page_shows_verdict_with_evidence_and_never_unsupported_verdicts(settings, stores, monkeypatch):
    import json
    _seed(settings, stores)
    ad = json.dumps([{"phrase": "원금 보장", "verdict": "위반 소지 높음", "reason": "손실 보전 금지 조문", "evidence": [1]},
                     {"phrase": "무조건 수익", "verdict": "위반 소지 높음", "reason": "근거 없음", "evidence": []}])
    at, *_ = _run(monkeypatch, FakeLLM(ad_json=ad))
    at.run()
    at.radio(key="page").set_value("광고 문구 점검").run()
    at.text_area[0].set_value("원금 보장!\n무조건 수익").run()
    at.button[0].click().run()
    assert not at.exception
    text = _texts(at)
    assert "🔴 **위반 소지 높음** — 원금 보장" in text
    assert "⚪ **확인 불가** — 무조건 수익" in text                                  # 근거 없는 판정은 확인 불가로 바뀐다
    assert any("판정에 사용한 근거" in e.label for e in at.expander)
