"""The steps of the query pipeline (one function per LangGraph node).

Every step also writes its part of the per-question trace (see tracing.py): what the
question was understood as, what each search leg returned, how fusion scored it, what
went into the context, the exact prompt, and the answer.
"""

from __future__ import annotations

import re
import time
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from arxiv_rag import cache
from arxiv_rag.index import ALIAS
from arxiv_rag.index.embed import EMBED_MODEL
from arxiv_rag.index.search import _weight, build_legs, fuse, run_legs

from . import config as cfg
from . import settings as rag_settings
from . import tracing
from .papers import explicit_arxiv_ids, named_papers
from .prompts import ANSWER_USER
from .state import RAGState

FIGURE_WORDS = re.compile(r"\b(fig(ure)?s?\.?|tables?|charts?|plots?|diagrams?)\b", re.IGNORECASE)
FOLLOW_UP_WORDS = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|the (paper|method|model|approach|authors?))\b", re.IGNORECASE
)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@lru_cache(maxsize=1)
def qdrant() -> QdrantClient:
    return QdrantClient(url=cfg.QDRANT_URL)


@lru_cache(maxsize=8)
def _llm(model: str, temperature: float, num_ctx: int, reasoning: bool) -> ChatOllama:
    return ChatOllama(
        model=model,
        temperature=temperature,
        num_ctx=num_ctx,
        keep_alive=cfg.LLM_KEEP_ALIVE,
        reasoning=reasoning,  # gemma4's thinking mode adds latency; off by default
    )


def llm(s: dict) -> ChatOllama:
    """The chat model as configured in the saved settings."""
    return _llm(s["llm_model"], s["llm_temperature"], s["llm_num_ctx"], s["llm_reasoning"])


def _timed(state: RAGState, step: str, start: float) -> dict[str, float]:
    return {**state.get("timings", {}), step: round(time.perf_counter() - start, 2)}


def _weights(s: dict) -> dict[str, float]:
    return {"dense": s["weight_dense"], "bm25": s["weight_bm25"], "paper": s["weight_paper"], "figures": s["weight_figures"]}


def _limits(s: dict) -> dict[str, int]:
    return {"dense": s["limit_dense"], "bm25": s["limit_bm25"], "paper": s["limit_paper"], "figures": s["limit_figures"]}


def settings_snapshot(s: dict) -> dict:
    """The settings in effect for this question (saved version + fixed parts), stored with the trace."""
    from arxiv_rag.rerank import MODEL_NAME

    return {**s, "embed_model": EMBED_MODEL, "reranker": MODEL_NAME if s.get("reranker_enabled") else None}


def _hit(p, rank: int) -> dict:
    """Compact description of one Qdrant result, for the trace."""
    pl = p.payload or {}
    return {
        "rank": rank,
        "score": round(p.score, 5),
        "point_id": str(p.id),
        "chunk_id": pl.get("chunk_id"),
        "paper_id": pl.get("paper_id"),
        "chunk_type": pl.get("chunk_type"),
        "section": " > ".join(pl.get("section_path") or []),
    }


# --- 1 · Understand -------------------------------------------------------------


def understand(state: RAGState, config: RunnableConfig) -> dict:
    start = time.perf_counter()
    question = state["messages"][-1].content
    history = state["messages"][:-1]
    s = rag_settings.load_active()  # the system settings saved in the Settings tab
    # Optional per-run overrides passed in the graph config (used by the eval to compare,
    # e.g. reranker on vs off, through this same graph). Recorded in the trace.
    overrides = (config.get("configurable") or {}).get("settings_overrides") or {}
    if overrides:
        version = s.pop("_version")
        s = {**rag_settings.validate({**s, **overrides}), "_version": version, "_overrides": overrides}
    trace_id = tracing.start(config["configurable"]["thread_id"], question, settings_snapshot(s))

    standalone = ""
    is_follow_up = bool(history) and bool(FOLLOW_UP_WORDS.search(question) or len(question.split()) < 6)
    if is_follow_up and s["condense_follow_ups"]:
        recent = history[-s["condense_history_messages"] :]
        transcript = "\n".join(f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}" for m in recent)
        reply = llm(s).invoke(
            [SystemMessage(s["condense_system_prompt"]),
             HumanMessage(f"Conversation:\n{transcript}\n\nLatest message: {question}")]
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
    timings = _timed({"timings": {}}, "understand", start)  # new turn: reset timings
    tracing.update(trace_id, standalone_query=standalone or None, hints=hints)
    return {
        "question": question,
        "standalone_query": standalone,
        "hints": hints,
        "trace_id": trace_id,
        "settings": s,
        "timings": timings,
    }


# --- 2 + 2b · Hybrid search, fused in Python --------------------------------------


def search(state: RAGState) -> dict:
    start = time.perf_counter()
    s = state["settings"]
    hints = state["hints"]
    hard = None
    if hints["arxiv_ids"]:
        hard = qm.Filter(must=[qm.FieldCondition(key="paper_id", match=qm.MatchAny(any=hints["arxiv_ids"]))])
    legs = build_legs(
        state["question"],
        hard_filter=hard,
        paper_ids=(hints["named_papers"] or None) if s["use_paper_leg"] else None,
        figures=hints["figures"] and s["use_figures_leg"],
        extra_queries=[state["standalone_query"]] if state.get("standalone_query") else None,
        limits=_limits(s),
        hnsw_ef=s["hnsw_ef"],
        instruction=s["query_instruction"],
    )
    results = run_legs(qdrant(), legs)
    fused = fuse(results, k=s["rrf_k"], weights=_weights(s), method=s["fusion_method"], limit=s["fused_candidates"])
    candidates = [
        {
            "point_id": c.point_id,
            "score": round(c.score, 5),
            "ranks": c.ranks,
            "contributions": {leg: round(v, 5) for leg, v in c.contributions.items()},
            # metadata only: no chunk text in the state (see state.py)
            **{k: c.payload.get(k) for k in (
                "chunk_id", "paper_id", "title", "chunk_type", "section_path", "position",
                "token_count", "page", "image_path")},
        }
        for c in fused
    ]
    tracing.update(
        state.get("trace_id"),
        legs={leg: [_hit(p, r) for r, p in enumerate(points, start=1)] for leg, points in results.items()},
        fused=[
            {
                "rank": i,
                "point_id": c["point_id"],
                "rrf_score": c["score"],
                "ranks": c["ranks"],
                "contributions": c["contributions"],
                "chunk_id": c["chunk_id"],
                "paper_id": c["paper_id"],
                "chunk_type": c["chunk_type"],
                "section": " > ".join(c["section_path"] or []),
                "token_count": c["token_count"],
            }
            for i, c in enumerate(candidates, start=1)
        ],
    )
    return {"candidates": candidates, "timings": _timed(state, "search", start)}


# --- 3 · Rerank -------------------------------------------------------------------


def rerank(state: RAGState) -> dict:
    """Re-score the top N fused candidates with Qwen3-Reranker; they move to the front in
    rerank order, the rest keep their fused order behind them."""
    start = time.perf_counter()
    s = state["settings"]
    cands = [{**c, "fused_rank": i} for i, c in enumerate(state["candidates"], start=1)]
    if not s["reranker_enabled"] or not cands:
        return {"candidates": cands, "timings": _timed(state, "rerank", start)}

    from arxiv_rag.rerank import doc_text, get_reranker

    head, tail = cands[: s["rerank_top_n"]], cands[s["rerank_top_n"] :]
    # Chunk text comes straight from Qdrant (never stored in the state).
    points = qdrant().retrieve(ALIAS, ids=[c["point_id"] for c in head], with_payload=["text"])
    text_by_id = {str(p.id): p.payload.get("text", "") for p in points}
    docs = [doc_text({**c, "text": text_by_id.get(c["point_id"], "")}) for c in head]
    reranker = get_reranker(s["reranker_device"])
    scores = reranker.score(state.get("standalone_query") or state["question"], docs)
    for c, sc in zip(head, scores):
        c["rerank_score"] = round(sc, 4)
    head.sort(key=lambda c: -c["rerank_score"])
    for i, c in enumerate(head, start=1):
        c["rerank_rank"] = i
    tracing.update(
        state.get("trace_id"),
        rerank=[
            {
                "rerank_rank": c["rerank_rank"],
                "fused_rank": c["fused_rank"],
                "moved": c["fused_rank"] - c["rerank_rank"],
                "rerank_score": c["rerank_score"],
                "chunk_id": c["chunk_id"],
                "paper_id": c["paper_id"],
                "chunk_type": c["chunk_type"],
                "section": " > ".join(c["section_path"] or []),
                "device": reranker.device,
            }
            for c in head
        ],
    )
    return {"candidates": head + tail, "timings": _timed(state, "rerank", start)}


# --- 4 · Build context ------------------------------------------------------------


def build_context(state: RAGState) -> dict:
    start = time.perf_counter()
    s = state["settings"]
    chosen: list[dict] = []
    skipped: list[dict] = []
    per_paper: dict[str, int] = {}
    tokens = 0
    # The per-paper cap keeps broad questions from being filled by one paper. When the
    # question names a paper (or continues a chat about one), more of that paper is
    # usually what we want, so by default the cap is off then.
    names_paper = bool(state["hints"].get("named_papers") or state["hints"].get("arxiv_ids"))
    cap = None if (names_paper and s["cap_only_broad_questions"]) else s["max_chunks_per_paper"]
    for order, c in enumerate(state["candidates"], start=1):  # reranked (or fused) order, best first
        fused_rank = c.get("fused_rank", order)
        reason = None
        if len(chosen) >= s["max_context_chunks"]:
            reason = f"context full ({s['max_context_chunks']} chunks)"
        elif cap is not None and per_paper.get(c["paper_id"], 0) >= cap:
            reason = f"per-paper cap ({cap})"
        elif tokens + (c["token_count"] or 0) > s["max_context_tokens"]:
            reason = f"token budget ({s['max_context_tokens']})"
        if reason:
            skipped.append({"fused_rank": fused_rank, "chunk_id": c["chunk_id"], "paper_id": c["paper_id"], "reason": reason})
            continue
        chosen.append({**c, "fused_rank": fused_rank})
        per_paper[c["paper_id"]] = per_paper.get(c["paper_id"], 0) + 1
        tokens += c["token_count"] or 0

    # Group by paper (papers ordered by their best chunk), then document order within a paper.
    paper_order = {pid: i for i, pid in enumerate(dict.fromkeys(c["paper_id"] for c in chosen))}
    chosen.sort(key=lambda c: (paper_order[c["paper_id"]], c["position"]))
    context = [{**c, "n": i} for i, c in enumerate(chosen, start=1)]
    tracing.update(
        state.get("trace_id"),
        context=[
            {k: c.get(k) for k in ("n", "fused_rank", "rerank_rank", "rerank_score", "point_id", "chunk_id",
                                   "paper_id", "chunk_type", "section_path", "page", "token_count", "score",
                                   "ranks")}
            for c in context
        ],
        skipped=skipped[:50],
    )
    return {"context": context, "timings": _timed(state, "build_context", start)}


def has_evidence(state: RAGState) -> str:
    """The 'enough evidence?' gate: no context at all, or (with the reranker on) even the
    best chunk scores below rerank_min_score -> reply "not in the papers" without the LLM."""
    if not state["context"]:
        return "no_results"
    s = state["settings"]
    best = max((c.get("rerank_score") for c in state["context"] if c.get("rerank_score") is not None), default=None)
    if s["reranker_enabled"] and best is not None and best < s["rerank_min_score"]:
        return "no_results"
    return "generate"


# --- Answer cache (Redis, see arxiv_rag.cache) ---------------------------------------------


def _reranker_name(s: dict) -> str | None:
    from arxiv_rag.rerank import MODEL_NAME

    return MODEL_NAME if s.get("reranker_enabled") else None


def _public(info: dict) -> dict:
    """Cache info for traces / the UI: no answer body, short keys."""
    return {k: (v[:20] + "…" if k.endswith("_key") and v else v) for k, v in info.items() if k != "entry"}


def cache_t1(state: RAGState) -> dict:
    """Tier 1, before search: the same question with the same settings and the same papers
    (index version) -> reuse the answer. Follow-ups skip it: their words depend on the chat."""
    start = time.perf_counter()
    s = state["settings"]
    info: dict = {"tier1": "skip", "tier2": "skip"}
    if s["answer_cache_enabled"] and not state["hints"].get("follow_up"):
        key = cache.tier1_key(state["question"], s, EMBED_MODEL, _reranker_name(s))
        hit = cache.get(key)
        info.update(t1_key=key, tier1="hit" if hit else ("miss" if key else "unavailable"))
        if hit:
            info["entry"] = hit
    tracing.update(state.get("trace_id"), cache=_public(info))
    return {"cache": info, "timings": _timed(state, "cache_t1", start)}


def after_cache_t1(state: RAGState) -> str:
    return "cached_reply" if state["cache"].get("entry") else "search"


def cache_t2(state: RAGState) -> dict:
    """Tier 2, after rerank: key = question sent to the LLM + generation settings + a hash of
    each numbered source exactly as it would appear in the prompt. New, deleted or re-parsed
    papers change the sources, so they can never hit an old answer."""
    start = time.perf_counter()
    s = state["settings"]
    info = {k: v for k, v in (state.get("cache") or {}).items() if k != "entry"}
    if not s["answer_cache_enabled"]:
        return {"cache": {**info, "tier2": "skip"}}
    context = state["context"]
    points = qdrant().retrieve(ALIAS, ids=[c["point_id"] for c in context], with_payload=["text"])
    text_by_id = {str(p.id): p.payload.get("text", "") for p in points}
    sources = [cache.text_hash(_source_block(c, text_by_id.get(c["point_id"], ""))) for c in context]
    key = cache.tier2_key(state.get("standalone_query") or state["question"], s, ANSWER_USER, sources)
    hit = cache.get(key)
    if not hit:
        if cache.acquire(key):
            info["lock"] = True  # we generate; released when the answer is stored
        else:  # an identical question is being answered right now: wait for its answer
            hit = cache.wait_for(key)
            info["waited"] = True
    info.update(t2_key=key, tier2="hit" if hit else "miss")
    if hit:
        info["entry"] = hit
    tracing.update(state.get("trace_id"), cache=_public(info))
    return {"cache": info, "timings": _timed(state, "cache_t2", start)}


def after_cache_t2(state: RAGState) -> str:
    return "cached_reply" if state["cache"].get("entry") else "generate"


def cached_reply(state: RAGState) -> dict:
    """Serve a cached answer (sources and citations as they were when it was generated)."""
    start = time.perf_counter()
    entry = state["cache"]["entry"]
    info = {**_public(state["cache"]), "from_trace": entry.get("trace_id")}
    return _finish(state, entry["answer"], entry["status"], entry.get("sources", []), start,
                   entry.get("citations"), cache_info=info)


def _store_in_cache(state: RAGState, answer: str, status: str, source_meta: list[dict],
                    citations: dict | None, trace_id: str | None) -> None:
    s = state.get("settings") or {}
    info = state.get("cache") or {}
    try:
        if s.get("answer_cache_enabled") and (info.get("t1_key") or info.get("t2_key")):
            ttl = 3600 * (s["cache_ttl_hours"] if status == "answered" else s["cache_refusal_ttl_hours"])
            papers = [c["paper_id"] for c in state.get("context") or []]
            cache.put([info.get("t1_key"), info.get("t2_key")],
                      {"question": state.get("question"), "answer": answer, "status": status, "sources": source_meta, "citations": citations,
                       "trace_id": trace_id}, ttl, papers)
    finally:
        if info.get("lock"):
            cache.release(info.get("t2_key"))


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
    user_prompt = ANSWER_USER.format(sources=sources, question=question)
    s = state["settings"]
    reply = llm(s).invoke([SystemMessage(s["answer_system_prompt"]), HumanMessage(user_prompt)])
    tracing.update(
        state.get("trace_id"),
        prompt=f"--- SYSTEM ---\n{s['answer_system_prompt']}\n\n--- USER ---\n{user_prompt}",
        draft=reply.content,
    )
    return {"draft": reply.content, "timings": _timed(state, "generate", start)}


# --- 6 · Check ------------------------------------------------------------------------


def check(state: RAGState) -> dict:
    start = time.perf_counter()
    draft = state["draft"].strip()
    by_n = {c["n"]: c for c in state["context"]}

    if cfg.NOT_IN_PAPERS in draft and len(draft) < len(cfg.NOT_IN_PAPERS) + 40:
        return _finish(state, cfg.NOT_IN_PAPERS_REPLY, "not_in_papers", [], start, {"valid": [], "invalid": []})

    cited: list[int] = []
    invalid: list[int] = []

    def keep_valid(m: re.Match) -> str:
        nums = [int(x) for x in m.group(1).split(",")]
        valid = [n for n in nums if n in by_n]
        invalid.extend(n for n in nums if n not in by_n)
        cited.extend(n for n in valid if n not in cited)
        return "".join(f"[{n}]" for n in valid)  # invalid numbers are dropped

    answer = CITATION.sub(keep_valid, draft).replace(cfg.NOT_IN_PAPERS, "").strip()
    sources = [by_n[n] for n in sorted(cited)]
    return _finish(state, answer, "answered", sources, start, {"valid": sorted(cited), "invalid": invalid})


def no_results(state: RAGState) -> dict:
    """Reached when there is no context or the best rerank score is below the threshold."""
    status = "below_threshold" if state.get("context") else "no_results"
    return _finish(state, cfg.NOT_IN_PAPERS_REPLY, status, [], time.perf_counter(), None)


def _finish(state: RAGState, answer: str, status: str, sources: list[dict], start: float,
            citations: dict | None, cache_info: dict | None = None) -> dict:
    """Save only what the next turn needs: the answer, cited sources (metadata), active papers.
    Candidates/context are cleared so the stored checkpoint stays small."""
    active = list(dict.fromkeys(s["paper_id"] for s in sources)) or state.get("active_paper_ids", [])
    source_meta = [
        {k: s.get(k) for k in ("n", "paper_id", "title", "section_path", "page", "chunk_type", "image_path", "chunk_id")}
        for s in sources
    ]
    timings = _timed(state, "cached_reply" if cache_info else "check", start)
    trace_id = state.get("trace_id")
    if cache_info is None:  # a fresh answer: store it for next time
        _store_in_cache(state, answer, status, source_meta, citations, trace_id)
        cache_info = _public(state.get("cache") or {})
    tracing.update(
        trace_id,
        answer=answer,
        status=status,
        citations=citations,
        timings=timings,
        total_seconds=round(sum(timings.values()), 2),
        cache=cache_info,
    )
    # Each answer carries its own sources and debug info (metadata only, never chunk text),
    # so a UI can show them under every answer in the history, not just the latest one.
    debug = {
        "status": status,
        "trace_id": trace_id,
        "standalone_query": state.get("standalone_query", ""),
        "hints": state.get("hints", {}),
        "timings": timings,
        "cache": cache_info,
        "context": [
            {k: c.get(k) for k in ("n", "paper_id", "chunk_type", "section_path", "page", "score", "ranks",
                                   "rerank_score", "fused_rank")}
            for c in state.get("context", [])
        ],
    }
    return {
        "messages": [AIMessage(answer, additional_kwargs={"sources": source_meta, "debug": debug})],
        "status": status,
        "sources": source_meta,
        "active_paper_ids": active,
        "candidates": [],
        "draft": "",
        "timings": timings,
        "cache": {},
    }
