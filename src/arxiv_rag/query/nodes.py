"""The steps of the query pipeline (one function per LangGraph node)."""

from __future__ import annotations

import re
import time
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from arxiv_rag.index import ALIAS
from arxiv_rag.index.search import build_legs, fuse_rrf, run_legs

from . import config as cfg
from .papers import explicit_arxiv_ids, named_papers
from .prompts import ANSWER_SYSTEM, ANSWER_USER, CONDENSE_SYSTEM
from .state import RAGState

FIGURE_WORDS = re.compile(r"\b(fig(ure)?s?\.?|tables?|charts?|plots?|diagrams?)\b", re.IGNORECASE)
FOLLOW_UP_WORDS = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|the (paper|method|model|approach|authors?))\b", re.IGNORECASE
)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@lru_cache(maxsize=1)
def qdrant() -> QdrantClient:
    return QdrantClient(url=cfg.QDRANT_URL)


@lru_cache(maxsize=1)
def llm() -> ChatOllama:
    return ChatOllama(
        model=cfg.LLM_MODEL,
        temperature=cfg.LLM_TEMPERATURE,
        num_ctx=cfg.LLM_NUM_CTX,
        keep_alive=cfg.LLM_KEEP_ALIVE,
        reasoning=False,  # gemma4's thinking mode adds latency; not needed for grounded answers
    )


def _timed(state: RAGState, step: str, start: float) -> dict[str, float]:
    return {**state.get("timings", {}), step: round(time.perf_counter() - start, 2)}


# --- 1 · Understand -------------------------------------------------------------


def understand(state: RAGState) -> dict:
    start = time.perf_counter()
    question = state["messages"][-1].content
    history = state["messages"][:-1]

    standalone = ""
    is_follow_up = bool(history) and bool(FOLLOW_UP_WORDS.search(question) or len(question.split()) < 6)
    if is_follow_up:
        recent = history[-cfg.CONDENSE_HISTORY_MESSAGES :]
        transcript = "\n".join(f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}" for m in recent)
        reply = llm().invoke(
            [SystemMessage(CONDENSE_SYSTEM), HumanMessage(f"Conversation:\n{transcript}\n\nLatest message: {question}")]
        )
        candidate = reply.content.strip().strip('"')
        if candidate and candidate != question:
            standalone = candidate

    text = f"{question} {standalone}"
    hints = {
        "arxiv_ids": explicit_arxiv_ids(text),  # explicit -> hard filter
        "named_papers": named_papers(text),  # named -> soft "paper" leg
        "figures": bool(FIGURE_WORDS.search(question)),  # -> soft "figures" leg
        "follow_up": is_follow_up,
    }
    if is_follow_up and not hints["named_papers"]:
        hints["named_papers"] = list(state.get("active_paper_ids", []))  # "it" = the papers we were discussing
    return {
        "question": question,
        "standalone_query": standalone,
        "hints": hints,
        "timings": _timed({"timings": {}}, "understand", start),  # new turn: reset timings
    }


# --- 2 + 2b · Hybrid search, fused in Python --------------------------------------


def search(state: RAGState) -> dict:
    start = time.perf_counter()
    hints = state["hints"]
    hard = None
    if hints["arxiv_ids"]:
        hard = qm.Filter(must=[qm.FieldCondition(key="paper_id", match=qm.MatchAny(any=hints["arxiv_ids"]))])
    legs = build_legs(
        state["question"],
        hard_filter=hard,
        paper_ids=hints["named_papers"] or None,
        figures=hints["figures"],
        extra_queries=[state["standalone_query"]] if state.get("standalone_query") else None,
    )
    fused = fuse_rrf(run_legs(qdrant(), legs))
    candidates = [
        {
            "point_id": c.point_id,
            "score": round(c.score, 5),
            "ranks": c.ranks,
            # metadata only: no chunk text in the state (see state.py)
            **{k: c.payload.get(k) for k in (
                "chunk_id", "paper_id", "title", "chunk_type", "section_path", "position",
                "token_count", "page", "image_path")},
        }
        for c in fused
    ]
    return {"candidates": candidates, "timings": _timed(state, "search", start)}


# --- 4 · Build context ------------------------------------------------------------


def build_context(state: RAGState) -> dict:
    start = time.perf_counter()
    chosen: list[dict] = []
    per_paper: dict[str, int] = {}
    tokens = 0
    # The per-paper cap keeps broad questions from being filled by one paper. When the
    # question names a paper (or continues a chat about one), more of that paper is
    # exactly what we want, so the cap is off.
    cap = None if state["hints"].get("named_papers") or state["hints"].get("arxiv_ids") else cfg.MAX_CHUNKS_PER_PAPER
    for c in state["candidates"]:  # best fused score first
        if len(chosen) >= cfg.MAX_CONTEXT_CHUNKS:
            break
        if cap is not None and per_paper.get(c["paper_id"], 0) >= cap:
            continue
        if tokens + (c["token_count"] or 0) > cfg.MAX_CONTEXT_TOKENS:
            continue
        chosen.append(c)
        per_paper[c["paper_id"]] = per_paper.get(c["paper_id"], 0) + 1
        tokens += c["token_count"] or 0

    # Group by paper (papers ordered by their best chunk), then document order within a paper.
    paper_order = {pid: i for i, pid in enumerate(dict.fromkeys(c["paper_id"] for c in chosen))}
    chosen.sort(key=lambda c: (paper_order[c["paper_id"]], c["position"]))
    context = [{**c, "n": i} for i, c in enumerate(chosen, start=1)]
    return {"context": context, "timings": _timed(state, "build_context", start)}


def has_evidence(state: RAGState) -> str:
    """The 'enough evidence?' gate. Baseline: any context at all. With a reranker this
    becomes a score threshold."""
    return "generate" if state["context"] else "no_results"


# --- 5 · Generate -------------------------------------------------------------------


def _source_block(c: dict, text: str) -> str:
    where = " > ".join(c["section_path"]) or c["chunk_type"]
    page = f", page {c['page']}" if c.get("page") else ""
    return f"[{c['n']}] {c['title']} ({c['paper_id']}) | {where}{page}\n{text.strip()}"


def generate(state: RAGState) -> dict:
    start = time.perf_counter()
    context = state["context"]
    # Fetch the chunk text now, straight from Qdrant (it never goes into the saved state).
    points = qdrant().retrieve(ALIAS, ids=[c["point_id"] for c in context], with_payload=["text"])
    text_by_id = {str(p.id): p.payload["text"] for p in points}
    sources = "\n\n".join(_source_block(c, text_by_id.get(c["point_id"], "")) for c in context)
    question = state.get("standalone_query") or state["question"]
    reply = llm().invoke([SystemMessage(ANSWER_SYSTEM), HumanMessage(ANSWER_USER.format(sources=sources, question=question))])
    return {"draft": reply.content, "timings": _timed(state, "generate", start)}


# --- 6 · Check ------------------------------------------------------------------------


def check(state: RAGState) -> dict:
    start = time.perf_counter()
    draft = state["draft"].strip()
    by_n = {c["n"]: c for c in state["context"]}

    if cfg.NOT_IN_PAPERS in draft and len(draft) < len(cfg.NOT_IN_PAPERS) + 40:
        return _finish(state, cfg.NOT_IN_PAPERS_REPLY, "not_in_papers", [], start)

    cited: list[int] = []

    def keep_valid(m: re.Match) -> str:
        nums = [int(x) for x in m.group(1).split(",")]
        valid = [n for n in nums if n in by_n]
        cited.extend(n for n in valid if n not in cited)
        return "".join(f"[{n}]" for n in valid)  # invalid numbers are dropped

    answer = CITATION.sub(keep_valid, draft).replace(cfg.NOT_IN_PAPERS, "").strip()
    sources = [by_n[n] for n in sorted(cited)]
    return _finish(state, answer, "answered", sources, start)


def no_results(state: RAGState) -> dict:
    return _finish(state, cfg.NOT_IN_PAPERS_REPLY, "no_results", [], time.perf_counter())


def _finish(state: RAGState, answer: str, status: str, sources: list[dict], start: float) -> dict:
    """Save only what the next turn needs: the answer, cited sources (metadata), active papers.
    Candidates/context are cleared so the stored checkpoint stays small."""
    active = list(dict.fromkeys(s["paper_id"] for s in sources)) or state.get("active_paper_ids", [])
    return {
        "messages": [AIMessage(answer)],
        "status": status,
        "sources": [
            {k: s.get(k) for k in ("n", "paper_id", "title", "section_path", "page", "chunk_type", "image_path", "chunk_id")}
            for s in sources
        ],
        "active_paper_ids": active,
        "candidates": [],
        "draft": "",
        "timings": _timed(state, "check", start),
    }
