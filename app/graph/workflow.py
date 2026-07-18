"""
Wires the nodes and conditional edges into a compiled LangGraph StateGraph.

    query_analysis -> retrieve -> grade_documents
                                        |
                      -----------------------------------
                      |                |                |
                  generate        increment_retry    no_answer
                      |                |                |
                     END        query_analysis         END
                              (loops back)
"""

from functools import lru_cache

from langgraph.graph import END, StateGraph

from app.graph.edges import increment_retry, route_after_grading
from app.graph.nodes import generate, grade_documents, no_answer, query_analysis, retrieve
from app.graph.state import RAGState


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("query_analysis", query_analysis)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("generate", generate)
    graph.add_node("increment_retry", increment_retry)
    graph.add_node("no_answer", no_answer)

    graph.set_entry_point("query_analysis")
    graph.add_edge("query_analysis", "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "retry": "increment_retry",
            "no_answer": "no_answer",
        },
    )

    graph.add_edge("increment_retry", "query_analysis")
    graph.add_edge("generate", END)
    graph.add_edge("no_answer", END)

    return graph.compile()


def run_query(question: str, max_retries: int | None = None) -> dict:
    from app.config import settings

    app = build_graph()
    initial_state: RAGState = {
        "question": question,
        "rewritten_query": "",
        "query_type": "",
        "documents": [],
        "graded_documents": [],
        "generation": "",
        "sources": [],
        "retry_count": 0,
        "max_retries": max_retries if max_retries is not None else settings.max_retries,
        "route": None,
    }
    return app.invoke(initial_state)
