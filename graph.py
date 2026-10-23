"""RAG 파이프라인 (F2007): LangGraph 로 검색(retrieve)과 생성(generate)을 두 노드로 분리한다.

    START → retrieve → generate → END
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from config import Settings, get_settings
from llm import ask
from prompts import answer_prompt
from retrieval import retrieve_evidence
from store import Stores


class RagState(TypedDict, total=False):
    item_id: str
    item_name: str
    question: str
    history: list[dict]
    as_of_version: str      # 기준 시점에 쓸 법령 버전의 시행일(YYYYMMDD), 없으면 ""
    as_of_label: str
    evidences: list[dict]
    answer: str


def build_graph(stores: Stores, llm, settings: Settings | None = None):
    s = settings or get_settings()

    def retrieve(state: RagState) -> dict:
        found = retrieve_evidence(stores, state["item_id"], state["question"], s,
                                  as_of_version=state.get("as_of_version", ""))
        return {"evidences": [e.to_dict() for e in found]}

    def generate(state: RagState) -> dict:
        prompt = answer_prompt(state["item_name"], state["question"], state["evidences"],
                               history=state.get("history"), as_of_label=state.get("as_of_label", ""))
        return {"answer": ask(llm, prompt)}

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
