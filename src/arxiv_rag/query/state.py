"""The state passed between pipeline steps and saved by the Postgres checkpointer.

Rule: no chunk TEXT in the state. LangGraph checkpoints the state after every step,
so anything here ends up in Postgres. Candidates and context carry IDs and metadata
only; the generate step fetches the text from Qdrant when it needs it.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import MessagesState


class RAGState(MessagesState):
    question: str  # the user's words, this turn
    standalone_query: str  # condensed version for follow-ups ("" if not needed)
    hints: dict[str, Any]  # step 1 findings: named papers, arXiv IDs, figure question...
    candidates: list[dict]  # step 2/2b: point_id, score, ranks, metadata (no text)
    context: list[dict]  # step 4: the numbered sources [1]..[n] (no text)
    draft: str  # step 5: raw model answer, before checking
    status: str  # "answered" | "not_in_papers" | "no_results"
    sources: list[dict]  # step 6: sources actually cited, for the reply
    active_paper_ids: list[str]  # papers this chat is about, so "it" resolves next turn
    timings: dict[str, float]  # seconds per step, this turn
    trace_id: str  # row in query_traces holding the full trace of this turn
    settings: dict[str, Any]  # system settings in effect for this turn (from the Settings tab)
    cache: dict[str, Any]  # answer cache this turn: keys, hit tier, lock (see arxiv_rag.cache)
