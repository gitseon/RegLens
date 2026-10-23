"""LangGraph 구조 출력 (검증 4.3): retrieve 와 generate 두 노드로 구성되어 있는지 확인한다.

    python scripts/show_graph.py
"""
import _bootstrap  # noqa: F401

from graph import build_graph


def main() -> None:
    drawable = build_graph(stores=None, llm=None).get_graph()  # 구조만 볼 것이므로 저장소·LLM 은 필요 없다
    nodes = [n for n in drawable.nodes if not n.startswith("__")]
    print("노드:", nodes)
    print("간선:")
    for edge in drawable.edges:
        print(f"  {edge.source} → {edge.target}")
    print("\n── Mermaid ──")
    print(drawable.draw_mermaid())
    assert nodes == ["retrieve", "generate"], nodes
    print("\n✔ retrieve / generate 두 노드로 구성됨")


if __name__ == "__main__":
    main()
