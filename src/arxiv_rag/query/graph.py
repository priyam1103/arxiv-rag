"""The query pipeline as a LangGraph graph (the board's "Query pipeline architecture").

    START → understand → cache_t1 ─┬─ search (2 + 2b fusion) → rerank → build_context ─┬─ cache_t2 ─┬─ generate → check → END
                                   │                                                    │            └─ cached_reply → END
                                   │                                                    └─ no_results ──────────→ END
                                   └─ cached_reply → END
    (no_results: no context, or the best rerank score is below the threshold;
     cache_t1 / cache_t2: the two answer-cache tiers in Redis, see arxiv_rag.cache)

Steps 0 (load chat) and 8 (save) are done by the Postgres checkpointer, keyed by thread_id.
"""

from __future__ import annotations

from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph

from . import config as cfg
from .nodes import (after_cache_t1, after_cache_t2, build_context, cache_t1, cache_t2, cached_reply, check, generate,
                    has_evidence, no_results, rerank, search, understand)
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
    g.add_node("cache_t1", cache_t1)
    g.add_node("cache_t2", cache_t2)
    g.add_node("cached_reply", cached_reply)
    g.add_edge(START, "understand")
    g.add_edge("understand", "cache_t1")
    g.add_conditional_edges("cache_t1", after_cache_t1, {"search": "search", "cached_reply": "cached_reply"})
    g.add_edge("search", "rerank")
    g.add_edge("rerank", "build_context")
    g.add_conditional_edges("build_context", has_evidence, {"generate": "cache_t2", "no_results": "no_results"})
    g.add_conditional_edges("cache_t2", after_cache_t2, {"generate": "generate", "cached_reply": "cached_reply"})
    g.add_edge("generate", "check")
    g.add_edge("check", END)
    g.add_edge("no_results", END)
    g.add_edge("cached_reply", END)
    return g


@contextmanager
def open_app(database_url: str = cfg.DATABASE_URL):
    """Compiled graph with a Postgres checkpointer (creates its tables on first use)."""
    with PostgresSaver.from_conn_string(database_url) as saver:
        saver.setup()
        yield build_graph().compile(checkpointer=saver)
