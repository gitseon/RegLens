"""RegLens — 시점을 아는 금융 규제 근거 검색 + 광고 문구 점검 (Streamlit UI)

    streamlit run app.py

UI 는 화면만 맡는다. 수집·색인·검색·생성은 각 모듈(collector, store, retrieval, graph, features)이 한다. (NF2005)
화면에는 API 키, 프롬프트 전문, 오류 추적 정보를 보이지 않는다. (NF2004)
"""
from __future__ import annotations

import logging

import streamlit as st

from citations import cited_sources, dangling_numbers, tidy_markdown
from collector import CollectCache, Collector
from config import get_settings, gms_key
from data_prep.http import ExternalApiError
from data_prep.items import KIND_LABEL, fmt_date, load_items
from data_prep.law_api import LawClient
from data_prep.wiki_api import WikiClient
from features import check_advertisement, find_items
from graph import build_graph
from indexing import SOURCE_META, public_url
from llm import MissingKeyError, get_chat_model, get_embeddings
from prompts import DISCLAIMER
from store import count, open_stores

log = logging.getLogger("reglens")

PAGES = ("질의응답", "조건으로 찾기", "광고 문구 점검")
VERDICT_ICON = {"위반 소지 높음": "🔴", "주의": "🟠", "문제 없음": "🟢", "확인 불가": "⚪"}

st.set_page_config(page_title="RegLens", page_icon="⚖️", layout="wide")


# ── 준비 ──────────────────────────────────────────────────────
@st.cache_resource
def get_services():
    s = get_settings()
    return {
        "llm": get_chat_model(),
        "fast_llm": get_chat_model(fast=True),
        "stores": open_stores(get_embeddings(), s),
        "law": LawClient(),
        "wiki": WikiClient(),
        "cache": CollectCache(s.collect_cache),
    }


def new_collector(services, progress=None) -> Collector:
    return Collector(services["stores"], services["llm"], services["law"], services["wiki"],
                     get_settings(), services["cache"], progress=progress, fast_llm=services["fast_llm"])


def friendly_error(exc: Exception) -> str:
    """화면에는 일반 안내만. 자세한 내용은 서버 로그에만 남긴다."""
    log.exception("요청 처리 실패: %s", type(exc).__name__)
    if isinstance(exc, MissingKeyError):
        return "GMS_KEY가 설정되지 않았습니다. .env 파일을 확인하세요."
    if isinstance(exc, ExternalApiError):
        return "외부 문서 출처에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요."
    return "처리 중 문제가 생겼습니다. 키 설정과 네트워크를 확인한 뒤 다시 시도해 주세요."


# ── 근거 표시 ─────────────────────────────────────────────────
def evidence_line(e: dict) -> str:
    where = f" {e['articles']}" if e.get("articles") else ""
    link = f" · [원문]({e['url']})" if e.get("url") else ""
    return f"**[근거 {e['number']}]** `{e['source_type']}` {e['title']}{where}{link}"


def render_sources(answer: str, sources: list[dict]) -> None:
    """답변이 실제로 인용한 근거만 보여 준다. 인용이 하나도 없으면 그 사실을 안내한다. (F2008)"""
    used = cited_sources(answer, sources)
    if not used:
        st.caption("ⓘ 답변에 인용된 근거가 없습니다. 아래 내용은 문서로 확인되지 않았을 수 있습니다.")
    else:
        with st.expander(f"답변에 사용한 근거 {len(used)}건"):
            for e in used:
                st.markdown(evidence_line(e))
                snippet = e["text"].replace("\n", " ")
                st.caption(snippet[:280] + ("…" if len(snippet) > 280 else ""))
    stray = dangling_numbers(answer, sources)
    if stray:
        st.caption(f"⚠️ 근거 목록에 없는 번호가 인용되었습니다: {', '.join(map(str, sorted(stray)))}")


def render_retrieved_all(sources: list[dict]) -> None:
    """검증용: 이번 질문에서 검색된 근거 전체. Top-k·검색 방식을 바꿨을 때 목록이 달라지는지 볼 수 있다.
    답변에 쓰인 근거만 보여 주는 기본 표시(F2008)와 별개로, 접어 두고 제목·조 범위만 적는다."""
    if not sources:
        return
    with st.expander(f"검색 결과 전체 {len(sources)}건 (검증용)"):
        for e in sources:
            where = f" {e['articles']}" if e.get("articles") else ""
            st.caption(f"[근거 {e['number']}] {e['source_type']} · {e['title']}{where}")


def render_collect_summary(info: dict) -> None:
    if not info:
        return
    with st.expander("문서 수집 내역"):
        if info.get("from_cache"):
            st.caption("이미 수집한 질문이라 외부 문서를 다시 받지 않았습니다.")
        for label, key in (("검색어", "queries"), ("항목 자신의 문서(항상 색인)", "self_docs"),
                           ("색인한 문서", "selected"), ("버린 후보", "discarded")):
            if info.get(key):
                st.markdown(f"**{label}**: " + " · ".join(info[key]))
        for note in info.get("notes", []):
            st.caption(f"ⓘ {note}")
        saved = info.get("indexed_chunks", 0)
        st.caption(f"이번에 새로 저장한 청크 {saved}건" + (" (항목 자신의 문서 포함)" if saved else ""))


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(tidy_markdown(msg["content"]))
        if msg["role"] == "assistant":
            render_sources(msg["content"], msg.get("sources", []))  # 대화를 다시 그릴 때 근거도 함께 그린다.
            render_retrieved_all(msg.get("sources", []))
            render_collect_summary(msg.get("collect", {}))


# ── 화면 ──────────────────────────────────────────────────────
st.title("⚖️ RegLens")
st.caption("금융 법령·감독규정을 시행일 기준으로 조회하고, 금융 광고 문구를 조항 근거와 함께 점검합니다.")
st.warning(DISCLAIMER, icon="⚠️")

items = load_items()
if not items:
    st.error("항목 데이터가 없습니다. 터미널에서 `python scripts/build_items.py` 를 먼저 실행하세요.")
    st.stop()
by_id = {i.item_id: i for i in items}

if not gms_key():
    st.error("GMS_KEY가 설정되지 않았습니다. `.env` 파일에 `GMS_KEY=발급받은_키` 를 넣고 앱을 다시 실행하세요.")
    st.stop()

try:
    services = get_services()
except Exception as exc:  # noqa: BLE001 — 시작 실패도 추적 정보 없이 안내
    st.error(friendly_error(exc))
    st.stop()
stores = services["stores"]

meta_count, docs_count = count(stores.meta), count(stores.docs)

base = get_settings()
with st.sidebar:
    st.header("색인 현황")
    c1, c2 = st.columns(2)
    c1.metric("항목 메타데이터", f"{meta_count:,}건")
    c2.metric("외부 문서 청크", f"{docs_count:,}건")

    st.header("법령·규정 선택")
    st.selectbox("질문할 항목", [i.item_id for i in items], index=None, key="selected_item",
                 format_func=lambda iid: by_id[iid].label, placeholder="이름으로 검색하세요")
    if st.button("이 항목 대화 지우기", width="stretch"):
        st.session_state.get("chats", {}).pop(st.session_state.get("selected_item"), None)

    with st.expander("검색 설정"):
        top_k = st.slider("외부 문서 근거 수 (Top-k)", 1, 15, base.top_k)
        search_type = st.radio("검색 방식", ["similarity", "mmr"], index=0 if base.search_type == "similarity" else 1,
                               format_func=lambda v: "유사도" if v == "similarity" else "MMR (다양성)", horizontal=True)
        st.caption("청크 크기·중복 길이는 config.toml 에서 바꾸고 `scripts/reindex_docs.py` 로 다시 색인합니다.")
settings = base.with_overrides(top_k=top_k, search_type=search_type)

if meta_count == 0:
    st.warning("색인이 없습니다. 터미널에서 `python scripts/index_meta.py` 를 실행해 항목 메타데이터를 색인하세요.")
    st.stop()

page = st.radio("기능", PAGES, horizontal=True, key="page", label_visibility="collapsed")


def go_to_item(item_id: str) -> None:
    """조건 탐색 결과 카드에서 항목을 고르면 그 항목의 대화로 이어진다. (콜백 — 위젯 key 는 콜백에서 바꾼다)"""
    st.session_state.selected_item = item_id
    st.session_state.page = PAGES[0]


# ── 1. 질의응답 ───────────────────────────────────────────────
if page == PAGES[0]:
    item_id = st.session_state.get("selected_item")
    if not item_id:
        st.info("왼쪽에서 질문할 법령·규정을 먼저 고르거나, ‘조건으로 찾기’에서 찾아보세요.")
        st.stop()
    item = by_id[item_id]
    st.subheader(item.name)
    st.caption(f"{KIND_LABEL[item.kind]} · {item.type} · {item.ministry} · {fmt_date(item.effective)} 시행 · "
               f"[원문 보기]({public_url(item.kind, item.name)})")
    st.caption("예: “2020년 8월 20일 기준 정의는?”처럼 날짜를 넣으면 그 시점에 시행 중이던 규정으로 답합니다.")

    chats = st.session_state.setdefault("chats", {})
    history = chats.setdefault(item_id, [])  # 항목별로 대화 기록을 따로 둔다. (F2009)
    for m in history:
        render_message(m)

    question = st.chat_input("이 규정에 대해 궁금한 점을 물어보세요")
    if question:
        user_msg = {"role": "user", "content": question}
        render_message(user_msg)
        with st.chat_message("assistant"):
            answer, sources, info = "", [], {}
            try:
                with st.status("관련 문서를 찾고 있습니다…", expanded=True) as status:
                    try:
                        result = new_collector(services, progress=lambda text: st.write(text)).collect(item, question)
                    except Exception:
                        # 실패했는데 "찾고 있습니다…"가 남아 있으면 아직 작업 중인 것처럼 보인다. 실패 상태로 바꾼 뒤 위로 넘긴다.
                        status.update(label="문서 수집에 실패했습니다", state="error", expanded=False)
                        raise
                    status.update(label=f"문서 확인 완료 (항목 자신의 문서 {len(result.self_docs)}건, 선별해 추가한 문서 {len(result.selected)}건)",
                                  state="complete", expanded=False)
                info = {**result.to_cache(), "from_cache": result.from_cache}
                for w in sorted(set(result.warnings)):
                    st.warning(w)
                with st.spinner("답변을 만드는 중…"):
                    out = build_graph(stores, services["llm"], settings).invoke({
                        "item_id": item.item_id, "item_name": item.name, "question": question,
                        "history": [{"role": m["role"], "content": m["content"]} for m in history],
                        "as_of_version": result.as_of_version, "as_of_label": fmt_date(result.as_of)})
                answer, sources = out["answer"], out["evidences"]
            except Exception as exc:  # noqa: BLE001
                st.error(friendly_error(exc))
            if answer:
                st.markdown(tidy_markdown(answer))
                if not any(s["source_type"] != SOURCE_META for s in sources):
                    st.caption("ⓘ 검색된 외부 문서가 없어 항목 정보만으로 답했습니다.")
                render_sources(answer, sources)
                render_retrieved_all(sources)
                render_collect_summary(info)
        if answer:
            history.append(user_msg)
            history.append({"role": "assistant", "content": answer, "sources": sources, "collect": info})

# ── 2. 조건으로 찾기 ──────────────────────────────────────────
elif page == PAGES[1]:
    st.subheader("조건으로 법령·규정 찾기")
    condition = st.text_input("찾고 싶은 규정의 조건을 자연어로 적으세요",
                              placeholder="예: 가상자산 이용자 자산 보호와 관련된 법")
    if st.button("찾기", type="primary") and condition.strip():
        try:
            with st.spinner("후보를 찾고 조건에 맞는 항목을 고르는 중…"):
                st.session_state.find_results = {
                    "condition": condition,
                    "rows": find_items(condition, stores, services["llm"], by_id, settings, services["fast_llm"])}
        except Exception as exc:  # noqa: BLE001
            st.session_state.find_results = None
            st.error(friendly_error(exc))
    found = st.session_state.get("find_results")
    if found:
        st.caption(f"조건: {found['condition']}")
        if not found["rows"]:
            st.info("조건에 맞는 항목을 찾지 못했습니다. 표현을 바꾸어 다시 검색해 보세요.")
        for row in found["rows"]:
            it = row["item"]
            with st.container(border=True):
                st.markdown(f"**{it.name}**  ·  {KIND_LABEL[it.kind]} · {it.type} · {fmt_date(it.effective)} 시행")
                st.caption(row["reason"] or it.purpose[:140])
                st.button("이 항목으로 질문하기", key=f"go_{it.item_id}", on_click=go_to_item, args=(it.item_id,))

# ── 3. 광고 문구 점검 (도메인 특화 기능) ──────────────────────
else:
    st.subheader("금융 광고·상품설명 문구 점검")
    st.caption("금융소비자 보호에 관한 법률과 시행령·감독규정의 조문을 근거로 위반 소지를 살펴봅니다. "
               "최종 판단이 아니라 검토를 돕는 참고 자료입니다.")
    ad_text = st.text_area("점검할 문구", height=150, placeholder="예: 원금 100% 보장! 연 12% 확정 수익, 누구나 가입 가능")
    if st.button("점검하기", type="primary") and ad_text.strip():
        try:
            with st.status("근거 법령을 확인하는 중…", expanded=True) as status:
                try:
                    res = check_advertisement(ad_text, stores, services["llm"], items,
                                              new_collector(services, progress=lambda t: st.write(t)), settings,
                                              services["fast_llm"])
                except Exception:
                    status.update(label="점검에 실패했습니다", state="error", expanded=False)
                    raise
                status.update(label="점검 완료", state="complete", expanded=False)
            st.session_state.ad_result = res
        except Exception as exc:  # noqa: BLE001
            st.session_state.ad_result = None
            st.error(friendly_error(exc))
    res = st.session_state.get("ad_result")
    if res:
        if res.missing_anchors:
            st.warning("광고 규제 근거 법령 항목이 없습니다: " + ", ".join(res.missing_anchors))
        if not res.evidences:
            st.info("점검에 쓸 근거 문서를 찾지 못했습니다.")
        elif res.parse_failed:
            st.info("결과 형식을 해석하지 못했습니다. 다시 점검해 주세요.")
        for row in res.rows:
            cites = "".join(f"[근거 {n}]" for n in row["evidence"])
            with st.container(border=True):
                st.markdown(f"{VERDICT_ICON.get(row['verdict'], '⚪')} **{row['verdict']}** — {row['phrase']}")
                st.write(f"{row['reason']} {cites}")
        used = sorted({n for r in res.rows for n in r["evidence"]})
        used_ev = [e for e in res.evidences if e["number"] in used]
        if used_ev:
            with st.expander(f"판정에 사용한 근거 {len(used_ev)}건"):
                for e in used_ev:
                    st.markdown(evidence_line(e))
                    st.caption(e["text"].replace("\n", " ")[:280])
        elif res.rows:
            st.caption("ⓘ 근거로 인용된 조문이 없어 모든 문구가 ‘확인 불가’입니다.")
