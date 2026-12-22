"""The query pipeline as a LangGraph graph (the board's "Query pipeline architecture").

    START → understand → search (2 + 2b fusion) → rerank → build_context ─┬─ generate → check → END
                                                                          └─ no_results ─────→ END
    (no_results: no context, or the best rerank score is below the threshold)

Steps 0 (load chat) and 8 (save) are done by the Postgres checkpointer, keyed by thread_id.
"""

from __future__ import annotations

from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph

from . import config as cfg
from .nodes import build_context, check, generate, has_evidence, no_results, rerank, search, understand
from .state import RAGState


def build_graph() -> StateGraph:
    g = StateGraph(RAGState)
    g.add_node("understand", understand)
    g.add_node("search", search)
    g.add_node("rerank", rerank)
    g.add_node("build_context", build_context)
    g.add_node("generate", generate)
    g.add_node("check", check)
    g.add_node("no_results", no_results)
    g.add_edge(START, "understand")
    g.add_edge("understand", "search")
    g.add_edge("search", "rerank")
    g.add_edge("rerank", "build_context")
    g.add_conditional_edges("build_context", has_evidence, {"generate": "generate", "no_results": "no_results"})
    g.add_edge("generate", "check")
    g.add_edge("check", END)
    g.add_edge("no_results", END)
    return g


@contextmanager
def open_app(database_url: str = cfg.DATABASE_URL):
    """Compiled graph with a Postgres checkpointer (creates its tables on first use)."""
    with PostgresSaver.from_conn_string(database_url) as saver:
        saver.setup()
        yield build_graph().compile(checkpointer=saver)
