"""서비스 기능(F2010·F2011), 외부 호출 예절(NF2006), 키·내부 정보 관리(NF2003)."""
import json
import re
from pathlib import Path

import pytest
import requests

import config
from collector import CollectCache, Collector
from data_prep.http import ExternalApiError, ThrottledSession
from data_prep.items import item_text
from features import VERDICTS, check_advertisement, find_items, split_phrases
from indexing import index_meta
from tests.fakes import FakeLaw, FakeLLM, FakeWiki, make_body, make_item

ROOT = Path(__file__).resolve().parents[1]


def _items():
    return [make_item(),
            make_item("금융소비자 보호에 관한 법률", "013704", mst="277247"),
            make_item("금융소비자 보호에 관한 법률 시행령", "014044", mst="285715")]


# ── F2011 조건 기반 항목 탐색 ────────────────────────────────
def test_find_items_returns_only_items_the_llm_chose_from_candidates(stores, settings):
    items = _items()
    index_meta(stores, items, item_text)
    by_id = {i.item_id: i for i in items}
    chosen = json.dumps([
        {"item_id": items[1].item_id, "reason": "소비자 보호 법률"},
        {"item_id": "law:없는항목", "reason": "후보에 없는 ID — 버려야 한다"},
        {"item_id": items[1].item_id, "reason": "중복"},
        "문자열 원소",
    ])
    found = find_items("금융소비자 보호", stores, FakeLLM(condition_json=chosen), by_id, settings)
    assert [f["item"].item_id for f in found] == [items[1].item_id]
    assert found[0]["reason"] == "소비자 보호 법률"


def test_find_items_empty_when_nothing_matches_or_llm_output_is_garbage(stores, settings):
    items = _items()
    index_meta(stores, items, item_text)
    by_id = {i.item_id: i for i in items}
    assert find_items("조건", stores, FakeLLM(condition_json="[]"), by_id, settings) == []
    assert find_items("조건", stores, FakeLLM(condition_json="형식 무시"), by_id, settings) == []


# ── F2010 광고 문구 점검 ─────────────────────────────────────
def _ad_env(settings, stores, ad_json):
    items = _items()
    index_meta(stores, items, item_text)
    bodies = {("law", it.mst): make_body(it.name, it.law_id, it.mst, "20260101", 4) for it in items}
    llm = FakeLLM(ad_json=ad_json)
    col = Collector(stores, llm, FakeLaw(bodies=bodies), FakeWiki(), settings, CollectCache(settings.collect_cache))
    return items, llm, col


def test_ad_check_forces_unconfirmed_when_judgement_has_no_evidence(stores, settings):
    ad = json.dumps([
        {"phrase": "원금 보장", "verdict": "위반 소지 높음", "reason": "근거 있음", "evidence": [1]},
        {"phrase": "무조건 수익", "verdict": "위반 소지 높음", "reason": "근거를 대지 못함", "evidence": []},
        {"phrase": "이상한 판정", "verdict": "아무말", "reason": "x", "evidence": [999]},
    ])
    items, llm, col = _ad_env(settings, stores, ad)
    res = check_advertisement("원금 보장 상품입니다.\n무조건 수익을 드립니다.", stores, llm, items, col, settings)
    verdicts = {r["phrase"]: r["verdict"] for r in res.rows}
    assert verdicts["원금 보장"] == "위반 소지 높음" and res.rows[0]["evidence"] == [1]
    assert verdicts["무조건 수익"] == "확인 불가"          # 근거 없는 판정은 받지 않는다
    assert verdicts["이상한 판정"] == "확인 불가"
    assert set(verdicts.values()) <= set(VERDICTS)
    assert res.evidences and all(e["number"] >= 1 for e in res.evidences)


def test_ad_check_reports_missing_anchor_laws_instead_of_guessing(stores, settings):
    items = [make_item()]                                   # 광고 규제 근거 법령이 항목에 없다
    index_meta(stores, items, item_text)
    col = Collector(stores, FakeLLM(), FakeLaw(), FakeWiki(), settings, CollectCache(settings.collect_cache))
    res = check_advertisement("광고", stores, FakeLLM(), items, col, settings)
    assert res.rows == [] and res.missing_anchors


def test_ad_check_keeps_raw_output_flag_when_json_is_unparseable(stores, settings):
    items, llm, col = _ad_env(settings, stores, "판정 불가한 자유 형식 응답")
    res = check_advertisement("원금 보장", stores, llm, items, col, settings)
    assert res.parse_failed and res.raw


def test_split_phrases_limits_and_filters_short_fragments():
    text = "원금을 보장합니다. 안전! 연 10% 확정 수익. " + "가나다라마. " * 20
    phrases = split_phrases(text)
    assert 1 <= len(phrases) <= 6 and all(len(p) >= 4 for p in phrases)


# ── NF2006 외부 API 예절 ─────────────────────────────────────
class _Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(headers)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_throttled_session_retries_429_honoring_retry_after_then_succeeds(settings):
    sleeps = []
    sess = ThrottledSession(_Session([_Resp(429, headers={"Retry-After": "7"}), _Resp(503), _Resp(200, {"ok": 1})]),
                            sleep=sleeps.append, clock=lambda: 0.0)
    assert sess.get_json("http://x", {}) == {"ok": 1}
    assert 7.0 in sleeps                                    # 서버가 알려 준 대기 시간을 따른다
    assert len(sess._session.calls) == 3


def test_throttled_session_gives_up_with_generic_error(settings):
    sess = ThrottledSession(_Session([_Resp(500)] * 10), sleep=lambda s: None, clock=lambda: 0.0)
    with pytest.raises(ExternalApiError) as exc:
        sess.get_json("http://x", {})
    assert "500" not in str(exc.value)                      # 화면에 내부 정보를 싣지 않는 일반 메시지
    assert len(sess._session.calls) == settings.max_retries


def test_throttled_session_recovers_from_network_errors(settings):
    sess = ThrottledSession(_Session([requests.ConnectionError("x"), _Resp(200, {"a": 1})]), sleep=lambda s: None, clock=lambda: 0.0)
    assert sess.get_json("http://x", {}) == {"a": 1}


def test_throttled_session_enforces_minimum_interval(settings, monkeypatch):
    s = settings.with_overrides(request_interval_sec=1.0)
    monkeypatch.setattr("data_prep.http.get_settings", lambda: s)
    now, sleeps = [0.0], []
    sess = ThrottledSession(_Session([_Resp(200, {}), _Resp(200, {})]), sleep=sleeps.append, clock=lambda: now[0])
    sess.get_json("http://x", {})
    now[0] = 0.4                                            # 0.4초 뒤 두 번째 호출 → 0.6초 더 기다려야 한다
    sess.get_json("http://x", {})
    assert pytest.approx(sleeps[-1], abs=1e-6) == 0.6


def test_user_agent_includes_contact_and_rejects_non_ascii(monkeypatch):
    monkeypatch.setenv("WIKI_CONTACT", "me@example.com")
    assert "me@example.com" in config.user_agent()
    monkeypatch.setenv("WIKI_CONTACT", "한글연락처")
    with pytest.raises(ValueError):
        config.user_agent()
    monkeypatch.delenv("WIKI_CONTACT")
    assert "(" not in config.user_agent()


# ── NF2003·NF2004 키·내부 정보 ───────────────────────────────
def test_no_api_key_or_secret_literals_in_source_files():
    pattern = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|GMS_KEY\s*=\s*['\"][^'\"\s]{8,}|api_key\s*=\s*['\"][^'\"\s]{8,})")
    offenders = []
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("*/*.py")):
        if "tests" in path.parts:
            continue
        if pattern.search(path.read_text(encoding="utf-8")):
            offenders.append(path.name)
    assert offenders == []


def test_env_file_is_gitignored_and_example_has_no_value():
    """개발 PC 에는 .env 가 있는 게 정상이다. 저장소에 올라가지 않게 막혀 있고, 예시 파일에는 값이 없어야 한다."""
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in [line.strip() for line in ignore]
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^GMS_KEY=\s*$", example, re.M)


def test_missing_key_raises_dedicated_error(monkeypatch):
    from llm import MissingKeyError, get_chat_model, get_embeddings
    monkeypatch.delenv("GMS_KEY", raising=False)
    with pytest.raises(MissingKeyError):
        get_chat_model()
    with pytest.raises(MissingKeyError):
        get_embeddings()


# ── Chroma 저장 경로: 한글이 있으면 영문 경로로 ─────────────────
def test_chroma_dir_falls_back_to_ascii_path_when_project_path_has_korean(monkeypatch, tmp_path):
    monkeypatch.delenv("REGLENS_CHROMA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    korean = Path("C:/SSAFY/AI코어PJT/1636552/data/chroma")
    chosen = config.ascii_safe_chroma_dir(korean)
    assert str(chosen).isascii() and chosen != korean
    ascii_dir = tmp_path / "ok" / "chroma"
    assert config.ascii_safe_chroma_dir(ascii_dir) == ascii_dir                    # 이미 영문이면 그대로


def test_chroma_dir_env_override_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("REGLENS_CHROMA_DIR", str(tmp_path / "custom"))
    assert config.ascii_safe_chroma_dir(Path("C:/한글/chroma")) == tmp_path / "custom"


def test_ad_check_searches_with_rewritten_legal_concept_queries(stores, settings):
    """광고 표현을 규제 개념으로 바꾼 검색어를 쓰고, 변환용 호출은 빠른 모델로 간다."""
    import json as _json
    main, fast = FakeLLM(ad_json="[]"), FakeLLM(ad_queries=_json.dumps(["손실을 보전하거나 이익을 보장하는 것으로 오인하게 하는 광고 금지"]))
    items, _, col = _ad_env(settings, stores, "[]")
    res = check_advertisement("원금 보장", stores, main, items, col, settings, fast_llm=fast)
    assert fast.count("광고 규제 리서처") == 1 and main.count("광고 규제 리서처") == 0
    assert main.count("컴플라이언스 리뷰어") == 1 and fast.count("컴플라이언스 리뷰어") == 0
    assert 0 < len(res.evidences) <= 18


def test_ad_check_survives_query_rewrite_failure(stores, settings):
    items, llm, col = _ad_env(settings, stores, "[]")
    res = check_advertisement("원금 보장", stores, FakeLLM(ad_queries="변환 실패 문장"), items, col, settings)
    assert res.evidences                                   # 원문 문구와 기본 쟁점 검색으로 대체된다


def test_ad_check_draws_evidence_from_each_anchor_law_not_only_the_largest(stores, settings):
    """조문이 가장 많은 규정이 근거를 독차지하지 않도록 법·시행령·감독규정에서 각각 뽑는다."""
    items, llm, col = _ad_env(settings, stores, "[]")
    res = check_advertisement("원금 보장", stores, FakeLLM(ad_json="[]"), items, col, settings)
    titles = {e["title"].split(" (")[0] for e in res.evidences}
    assert {"금융소비자 보호에 관한 법률", "금융소비자 보호에 관한 법률 시행령"} <= titles
