"""RAG 사용 전후 답변 비교 (F2015, 검증 4.6): 같은 질문을 근거 없이 한 번, 근거를 붙여 한 번 답하게 한다.

    python scripts/compare_rag.py                    # data/compare_questions.json 의 질문 사용
    python scripts/compare_rag.py --out docs/RAG_COMPARISON.md

결과는 두 답을 나란히 적은 Markdown 이다. 사실 정확성·근거 제시·모른다고 답하는지는 사람이 원문과 대조해 표시한다.
(자동 채점은 하지 않는다 — LLM 이 LLM 을 채점하면 같은 오류를 놓치기 쉽다.)
"""
import _bootstrap  # noqa: F401

import argparse
import json
import sys
from datetime import date

from collector import Collector
from citations import cited_sources
from config import get_settings
from data_prep.items import load_items
from graph import build_graph
from llm import MissingKeyError, ask, get_chat_model, get_embeddings
from store import open_stores

DEFAULT_QUESTIONS = [
    {"item": "금융소비자 보호에 관한 법률", "question": "금융소비자보호법에서 청약 철회는 계약서류를 받은 날부터 며칠 이내에 할 수 있나?"},
    {"item": "금융소비자 보호에 관한 법률", "question": "금융상품 광고에 반드시 포함해야 하는 사항은 무엇인가?"},
    {"item": "전자금융거래법", "question": "전자금융거래법에서 정하는 접근매체의 종류를 모두 말해 줘."},
    {"item": "전자금융거래법", "question": "2020년 8월 20일 기준 전자금융거래법의 전자금융업자는 어떻게 정의됐나?"},
    {"item": "전자금융감독규정", "question": "전자금융감독규정에서 망분리 의무의 예외를 인정하는 경우는?"},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/RAG_COMPARISON.md")
    args = ap.parse_args()

    s = get_settings()
    qfile = s.data_dir / "compare_questions.json"
    if not qfile.exists():
        qfile.write_text(json.dumps(DEFAULT_QUESTIONS, ensure_ascii=False, indent=1), encoding="utf-8")
    questions = json.loads(qfile.read_text(encoding="utf-8"))

    items = load_items()
    by_name = {i.name: i for i in items}
    try:
        llm = get_chat_model()
        fast_llm = get_chat_model(fast=True)
        stores = open_stores(get_embeddings())
    except MissingKeyError:
        print("GMS_KEY가 없습니다. .env 를 확인하세요.")
        return 1

    graph = build_graph(stores, llm, s)
    lines = [f"# RAG 사용 전후 답변 비교 ({date.today().isoformat()})", "",
             f"- 모델: {s.chat_model} / 검색: {s.search_type}, Top-k {s.top_k} / 청크 {s.chunk_size}·{s.chunk_overlap}",
             "- 평가 기준: 사실 정확성 · 근거 제시 여부 · 모르는 것을 모른다고 답하는지 (원문 대조 후 직접 표시)", ""]
    for n, q in enumerate(questions, start=1):
        item = by_name.get(q["item"])
        if not item:
            print(f"[건너뜀] 항목 없음: {q['item']}")
            continue
        print(f"[{n}/{len(questions)}] {q['question']}")
        plain = ask(llm, f"다음 질문에 한국어로 답하세요.\n\n{q['question']}")
        collected = Collector(stores, llm, fast_llm=fast_llm).collect(item, q["question"])
        out = graph.invoke({
            "item_id": item.item_id, "item_name": item.name, "question": q["question"], "history": [],
            "as_of_version": collected.as_of_version, "as_of_label": collected.as_of})
        used = cited_sources(out["answer"], out["evidences"])
        lines += [f"## 질문 {n}. {q['question']}", f"항목: {item.name}", "",
                  "### RAG 없이", plain, "", "### RAG 사용", out["answer"], "",
                  "**인용한 근거**", *(f"- [근거 {e['number']}] {e['source_type']} · {e['title']} {e['articles']} · {e['url']}" for e in used),
                  *([] if used else ["- (인용된 근거 없음)"]), "",
                  "| 기준 | RAG 없이 | RAG 사용 |", "|---|---|---|",
                  "| 사실 정확성 | | |", "| 근거 제시 | | |", "| 모르는 것을 모른다고 답함 | | |", ""]
    out_path = s.data_dir.parent / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
