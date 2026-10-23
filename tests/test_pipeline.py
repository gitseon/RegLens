"""색인·검색·수집·그래프 흐름 테스트 (가짜 LLM·법제처·위키·임베딩)."""
import pytest

from collector import CollectCache, Collector
from data_prep.items import item_text
from data_prep.law_api import Version
from graph import build_graph
from indexing import (SOURCE_LAW, SOURCE_META, SOURCE_WIKI, ExternalDoc, chunk_document, index_document, index_meta,
                      load_raw_docs, pack_articles, reindex_all_docs)
from retrieval import docs_filter, retrieve_evidence
from store import chunk_id, count, make_splitter
from tests.fakes import FakeLaw, FakeLLM, FakeWiki, law_row, make_body, make_item, wiki_page


# ── F2001~F2002 메타데이터 색인 ──────────────────────────────
def test_meta_index_one_chunk_per_item_and_idempotent(stores):
    items = [make_item(), make_item("금융소비자 보호에 관한 법률", "013704", mst="277247")]
    assert index_meta(stores, items, item_text) == 2
    assert index_meta(stores, items, item_text) == 2      # 두 번 실행해도 늘지 않는다
    got = stores.meta.get(ids=[items[0].item_id], include=["documents"])
    assert got["documents"][0] == item_text(items[0])     # 청크 ID = 항목 ID, 텍스트 = 항목 텍스트


# ── F2005 청킹·청크 ID ───────────────────────────────────────
def _doc(item_id="law:A", doc_id="w1", **kw):
    base = dict(item_id=item_id, related_item="A", source_type=SOURCE_WIKI, doc_id=doc_id, title="문서",
                url="https://x", query="q", text="가나다라마바사. " * 300)
    base.update(kw)
    return ExternalDoc(**base)


def test_chunk_ids_do_not_collide_when_two_items_collect_same_document(stores, settings):
    index_document(stores, _doc("law:A"), settings)
    index_document(stores, _doc("law:B"), settings)
    ids = stores.docs.get(include=[])["ids"]
    assert len(ids) == len(set(ids))
    a = [i for i in ids if i.startswith("law:A:")]
    b = [i for i in ids if i.startswith("law:B:")]
    assert a and len(a) == len(b)                          # 뒤에 색인한 항목이 앞 항목을 덮어쓰지 않는다
    assert chunk_id("law:A", "w1", 0) in ids


def test_chunk_size_and_overlap_come_from_settings(settings):
    doc = _doc()
    big = len(chunk_document(doc, settings.with_overrides(chunk_size=1000, chunk_overlap=200)))
    small = len(chunk_document(doc, settings.with_overrides(chunk_size=300, chunk_overlap=50)))
    assert small > big > 1
    chunks = [c[1] for c in chunk_document(doc, settings.with_overrides(chunk_size=300, chunk_overlap=100))]
    assert all(len(c) <= 300 for c in chunks)
    overlap = any(a[-30:] in b for a, b in zip(chunks, chunks[1:]))
    assert overlap                                         # 중복 길이가 실제로 적용된다


def test_chunk_metadata_has_title_url_related_item_and_dates(settings):
    _, _, meta = chunk_document(_doc(), settings)[0]
    for key in ("title", "url", "related_item", "item_id", "doc_id", "query", "collected_at", "source_type"):
        assert meta[key]


def test_law_articles_are_packed_on_article_boundaries(settings):
    arts = [{"number": str(i), "title": "", "text": f"제{i}조 " + "가" * 200} for i in range(1, 8)]
    packed = pack_articles(arts, 500, make_splitter(settings))
    assert packed[0][0] == "제1조~제2조"                   # 500자 안에 두 조문씩
    assert all("제" in t for _, t in packed)
    long = [{"number": "9의2", "title": "", "text": "나" * 1500}]
    pieces = pack_articles(long, 500, make_splitter(settings))
    assert len(pieces) > 1 and {label for label, _ in pieces} == {"제9조의2"}


def test_reindex_from_raw_documents_changes_chunk_count(stores, settings):
    from indexing import save_raw
    doc = _doc()
    save_raw(doc, settings)
    index_document(stores, doc, settings)
    before = count(stores.docs)
    docs, after = reindex_all_docs(stores, settings.with_overrides(chunk_size=300, chunk_overlap=50))
    assert docs == 1 and after > before


# ── F2006 검색·병합 ──────────────────────────────────────────
def _seed(stores, settings):
    a, b = make_item(), make_item("금융소비자 보호에 관한 법률", "013704", mst="277247")
    index_meta(stores, [a, b], item_text)
    # 문장마다 다르게 만든다(같은 문장이 반복되면 중복 제거로 청크가 합쳐져 개수 검증이 흐려진다).
    index_document(stores, _doc(a.item_id, "w1", text=" ".join(f"A 위키 {i}번 문장입니다." for i in range(300))), settings)
    index_document(stores, _doc(b.item_id, "w9", text=" ".join(f"B 위키 {i}번 문장입니다." for i in range(300))), settings)
    return a, b


def test_retrieval_always_includes_selected_item_meta_first(stores, settings):
    a, _ = _seed(stores, settings)
    ev = retrieve_evidence(stores, a.item_id, "아무 질문", settings)
    assert ev[0].source_type == SOURCE_META and ev[0].title == a.name and ev[0].number == 1
    assert [e.number for e in ev] == list(range(1, len(ev) + 1))


def test_retrieval_never_mixes_other_items_documents(stores, settings):
    a, b = _seed(stores, settings)
    ev = retrieve_evidence(stores, a.item_id, "B 위키 내용", settings.with_overrides(top_k=20))
    assert ev and all(e.chunk_id.startswith(a.item_id) for e in ev if e.source_type != SOURCE_META)


def test_top_k_is_a_setting(stores, settings):
    a, _ = _seed(stores, settings)
    few = retrieve_evidence(stores, a.item_id, "질문", settings.with_overrides(top_k=2))
    many = retrieve_evidence(stores, a.item_id, "질문", settings.with_overrides(top_k=5))
    assert len(few) == 1 + 2 and len(many) == 1 + 5        # 메타데이터 1건 + 외부 문서 Top-k


def test_mmr_search_returns_k_results_and_is_selectable(stores, settings):
    a, _ = _seed(stores, settings)
    ev = retrieve_evidence(stores, a.item_id, "질문", settings.with_overrides(search_type="mmr", top_k=3, mmr_fetch_k=10))
    assert len([e for e in ev if e.source_type != SOURCE_META]) == 3


def test_duplicate_chunks_are_removed(stores, settings):
    a = make_item()
    index_meta(stores, [a], item_text)
    same = "동일한 문장입니다. " * 20
    from indexing import SOURCE_WIKI as W
    for doc_id in ("w1", "w2"):                            # 서로 다른 문서에서 온 같은 내용의 청크
        index_document(stores, _doc(a.item_id, doc_id, text=same, source_type=W), settings)
    ev = retrieve_evidence(stores, a.item_id, "질문", settings.with_overrides(top_k=10))
    texts = [" ".join(e.text.split()) for e in ev]
    assert len(texts) == len(set(texts))


def test_self_body_version_filter_current_vs_as_of(stores, settings):
    a = make_item()
    index_meta(stores, [a], item_text)
    cur = make_body(effective="20261002", n_articles=3)
    old = make_body(effective="20200820", mst="218057", n_articles=3)
    for body, hist in ((cur, False), (old, True)):
        doc = ExternalDoc(a.item_id, a.name, SOURCE_LAW, f"l010199@{body.effective}", "t", "u", "q",
                          articles=[x.__dict__ for x in body.articles], version_ef=body.effective,
                          is_self_body=True, law_name=a.name, historical=hist)
        index_document(stores, doc, settings)
    s = settings.with_overrides(top_k=20)
    default = {e.version_ef for e in retrieve_evidence(stores, a.item_id, "q", s) if e.source_type == SOURCE_LAW}
    as_of = {e.version_ef for e in retrieve_evidence(stores, a.item_id, "q", s, as_of_version="20200820") if e.source_type == SOURCE_LAW}
    assert default == {"20261002"}                          # 기본: 현행 버전만
    assert as_of == {"20200820"}                            # 기준 시점: 그 시점 버전만
    assert docs_filter(["x"])["$and"][0] == {"item_id": {"$eq": "x"}}


# ── F2003~F2005 수집 ─────────────────────────────────────────
def _env(settings, stores, llm=None, **law_kw):
    item = make_item()
    index_meta(stores, [item], item_text)
    sd_body = make_body("전자금융거래법 시행령", "010200", "111", "20260101", 5)
    law = FakeLaw(
        bodies={("law", "290247"): make_body(), ("law", "111"): sd_body},
        search_rows={("law", "전자금융거래법 시행령"): [law_row("전자금융거래법 시행령", "010200", "111"),
                                                  law_row("전자금융거래법", "010199", "290247")]},  # 항목 자신은 후보에서 빠진다
        **law_kw)
    wiki = FakeWiki(pages={"전자금융거래법": wiki_page("전자금융거래법", "5", "위키 본문. " * 100)},
                    search_rows={"접근매체": [{"page_id": "77", "title": "접근 매체", "snippet": "무관한 문서"}]})
    llm = llm or FakeLLM()
    cache = CollectCache(settings.collect_cache)
    logs: list[str] = []
    col = Collector(stores, llm, law, wiki, settings, cache, progress=logs.append)
    return item, col, law, wiki, llm, logs


def test_collect_always_indexes_the_selected_item_even_if_selector_picks_nothing(stores, settings):
    item, col, law, wiki, llm, _ = _env(settings, stores, FakeLLM(picks="[]"))
    result = col.collect(item, "접근매체란?")
    assert result.selected == []
    assert any("전자금융거래법" in t for t in result.self_docs)
    assert stores.docs.get(where={"item_id": item.item_id}, include=[])["ids"]     # 본문 + 위키
    titles = {m["source_type"] for m in stores.docs.get(include=["metadatas"])["metadatas"]}
    assert titles == {SOURCE_LAW, SOURCE_WIKI}


def test_collect_extracts_queries_selects_and_reports_discarded(stores, settings):
    item, col, *_ = _env(settings, stores, FakeLLM(picks="[1]"))
    result = col.collect(item, "접근매체란?")
    assert result.queries == ["전자금융거래법 시행령", "접근매체"]
    assert result.selected == ["전자금융거래법 시행령 (2026-01-01 시행) · 법령"]
    assert result.discarded == ["접근 매체"]                  # 후보였지만 버려진 문서
    assert result.indexed_chunks > 0


def test_collect_never_selects_more_than_the_limit(stores, settings):
    item, col, *_ = _env(settings, stores, FakeLLM(picks="[1, 2, 3, 4, 5, 6]"))
    assert len(col.collect(item, "접근매체란?").selected) <= settings.max_selected_docs


def test_same_question_is_not_collected_again(stores, settings):          # NF2002
    item, col, law, wiki, llm, _ = _env(settings, stores)
    col.collect(item, "접근매체란?")
    external, llm_calls = len(law.calls) + len(wiki.calls), len(llm.calls)
    again = col.collect(item, "  접근매체란?  ")                           # 공백만 다른 같은 질문
    assert again.from_cache is True
    assert again.indexed_chunks == 0                                        # 재질문에서 '새로 저장한 청크'가 남아 있으면 안 된다
    assert len(law.calls) + len(wiki.calls) == external and len(llm.calls) == llm_calls


def test_already_collected_query_is_skipped_for_a_new_question(stores, settings):
    item, col, law, wiki, llm, _ = _env(settings, stores)
    col.collect(item, "첫 질문")
    searches_before = [c for c in law.calls if c[0] == "search"]
    col.collect(item, "다른 질문")                                          # 같은 검색어가 다시 나오는 새 질문
    assert [c for c in law.calls if c[0] == "search"] == searches_before    # 검색어 단위로 다시 수집하지 않는다


def test_cache_is_not_trusted_when_collection_was_emptied(stores, settings):
    item, col, *_ = _env(settings, stores)
    col.collect(item, "접근매체란?")
    stores.docs.delete(where={"item_id": item.item_id})
    assert col.collect(item, "접근매체란?").from_cache is False


def test_query_extraction_falls_back_when_llm_output_is_unparseable(stores, settings):
    item, col, *_ = _env(settings, stores, FakeLLM(queries="모르겠습니다"))
    assert col.collect(item, "접근매체란 무엇인가요?").queries == ["접근매체란 무엇인가요?"]


def test_external_failure_degrades_with_warning_instead_of_crashing(stores, settings):
    from data_prep.http import ExternalApiError
    item, col, law, wiki, *_ = _env(settings, stores)

    def boom(*a, **k):
        raise ExternalApiError("x")
    law.fetch_body = boom
    result = col.collect(item, "접근매체란?")
    assert result.warnings                                                # 화면에 안내할 경고가 남는다


def test_as_of_question_uses_the_version_in_force_then(stores, settings):
    versions = [Version("law", "010199", "290247", "전자금융거래법", "20261002", "현행"),
                Version("law", "010199", "218057", "전자금융거래법", "20200820", "연혁")]
    item, col, law, *_ = _env(settings, stores, versions=versions)
    law.bodies[("law", "218057")] = make_body(effective="20200820", mst="218057")
    result = col.collect(item, "2020년 9월 1일 기준 정의는?")
    assert result.as_of == "20200901" and result.as_of_version == "20200820"
    assert any("20200820" in str(c) or "218057" in str(c) for c in law.calls if c[0] == "fetch")
    ev = retrieve_evidence(stores, item.item_id, "정의", settings.with_overrides(top_k=30), as_of_version=result.as_of_version)
    own = {e.version_ef for e in ev if e.source_type == SOURCE_LAW and e.chunk_id.startswith("law:010199:l010199@")}
    assert own == {"20200820"}                                            # 항목 자신은 그 시점 버전만
    related = {e.version_ef for e in ev if e.source_type == SOURCE_LAW and not e.chunk_id.startswith("law:010199:l010199@")}
    assert related <= {"20260101"}                                        # 관련 법령은 현행 버전 — 안내 문구가 붙는다
    assert any("현행 버전" in n for n in result.notes)


def test_new_current_version_replaces_the_stale_current_chunks(stores, settings):
    item, col, law, *_ = _env(settings, stores)
    col.collect(item, "접근매체란?")
    law.bodies[("law", "999")] = make_body(effective="20270101", mst="999")
    item.mst, item.effective = "999", "20270101"                          # 개정되어 현행 버전이 바뀜
    col.cache.data["questions"].clear()
    col.collect(item, "개정 후 질문")
    versions = {m["version_ef"] for m in stores.docs.get(where={"$and": [{"item_id": item.item_id}, {"is_self_body": True}]}, include=["metadatas"])["metadatas"]}
    assert versions == {"20270101"}


# ── F2007 그래프 ─────────────────────────────────────────────
def test_graph_has_exactly_retrieve_and_generate_nodes(stores):
    drawable = build_graph(stores, FakeLLM()).get_graph()
    assert [n for n in drawable.nodes if not n.startswith("__")] == ["retrieve", "generate"]


def test_graph_runs_retrieve_then_generate_with_numbered_evidence(stores, settings):
    item, col, *_ = _env(settings, stores)
    col.collect(item, "접근매체란?")
    llm = FakeLLM()
    out = build_graph(stores, llm, settings).invoke(
        {"item_id": item.item_id, "item_name": item.name, "question": "접근매체란?", "history": []})
    assert out["answer"].endswith("[근거 1]")
    assert out["evidences"][0]["source_type"] == SOURCE_META
    prompt = llm.calls[-1]
    assert "[근거 1] (항목 메타데이터)" in prompt and "문서에서 확인되지" not in out["answer"]
    assert "문서에 없는 내용은 추측하지 않고" in prompt                      # 근거 없으면 확인 불가로 답하게 하는 제약


# ── 모델 분담: 단순한 작업은 빠른 모델, 답변은 답변용 모델 ─────────────
def test_simple_steps_use_fast_model_and_answer_uses_main_model(stores, settings):
    main, fast = FakeLLM(), FakeLLM()
    item = make_item()
    index_meta(stores, [item], item_text)
    law = FakeLaw(bodies={("law", "290247"): make_body(), ("law", "111"): make_body("전자금융거래법 시행령", "010200", "111", "20260101", 3)},
                  search_rows={("law", "전자금융거래법 시행령"): [law_row("전자금융거래법 시행령", "010200", "111")]})
    col = Collector(stores, main, law, FakeWiki(), settings, CollectCache(settings.collect_cache), fast_llm=fast)
    col.collect(item, "접근매체란?")
    assert fast.count("검색어를 뽑는다") == 1 and fast.count("후보 문서 중") == 1   # 프롬프트 1·2 → 빠른 모델
    assert main.calls == []                                                          # 답변용 모델은 수집 단계에서 쓰지 않는다
    build_graph(stores, main, settings).invoke({"item_id": item.item_id, "item_name": item.name, "question": "q", "history": []})
    assert main.count("리서치 어시스턴트") == 1 and fast.count("리서치 어시스턴트") == 0   # 프롬프트 3 → 답변용 모델


def test_fast_model_defaults_to_main_when_not_configured(stores, settings):
    only = FakeLLM()
    col = Collector(stores, only, FakeLaw(), FakeWiki(), settings, CollectCache(settings.collect_cache))
    assert col.fast_llm is only


def test_drop_collection_lets_docs_be_rebuilt_from_raw_documents(stores, settings):
    from indexing import save_raw
    from store import drop_collection, open_stores
    from langchain_core.embeddings import DeterministicFakeEmbedding
    doc = _doc()
    save_raw(doc, settings)
    index_document(stores, doc, settings)
    assert count(stores.docs) > 0
    drop_collection(settings.docs_collection, settings)
    fresh = open_stores(DeterministicFakeEmbedding(size=32), settings)
    assert count(fresh.docs) == 0 and count(fresh.meta) == count(stores.meta)   # 외부 문서만 비워진다
    docs, chunks = reindex_all_docs(fresh, settings)
    assert docs == 1 and chunks > 0
