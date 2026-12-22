"""Evaluate the agent: run each test question through the SAME compiled LangGraph app the chat
uses, then score what it did from the trace it stored.

Nothing here re-implements search, fusion, reranking, context building or the gate: every
question goes through understand -> search -> rerank -> build_context -> (gate) -> generate ->
check exactly as in the chat. The eval only reads the outcome.

Modes:
  retrieval  the graph is paused just before `generate` (LangGraph interrupt_before), so every
             step except writing the answer runs. Fast (~1-2 s per question).
  full       the whole agent runs, including the answer, so answer-level checks are possible.

Per-run setting overrides (e.g. reranker off) are passed in the graph config, go through the
same `understand` node, and are recorded in each trace.
"""

from __future__ import annotations

import statistics
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver

from arxiv_rag.query import tracing
from arxiv_rag.query.config import DATABASE_URL
from arxiv_rag.query.graph import build_graph

from .testset import gold_ids

REFUSED = {"below_threshold", "no_results", "not_in_papers"}


@contextmanager
def open_eval_app(mode: str = "retrieval"):
    """The chat's graph, compiled with the Postgres checkpointer; paused before `generate`
    in retrieval mode."""
    with PostgresSaver.from_conn_string(DATABASE_URL) as saver:
        saver.setup()
        interrupt = ["generate"] if mode == "retrieval" else None
        yield build_graph().compile(checkpointer=saver, interrupt_before=interrupt), saver


@dataclass
class Result:
    qid: str
    question: str
    answerable: bool
    chunk_type: str | None
    status: str  # answered | would_answer (retrieval mode) | below_threshold | no_results | not_in_papers
    fused_rank: int | None  # gold chunk's rank after fusion
    final_rank: int | None  # gold chunk's rank after reranking (= fused rank if the reranker is off)
    in_context: bool  # did a gold chunk reach the model's context?
    gold_ranks: list[int]  # ranks of ALL gold chunks in the final order (for recall/precision@k)
    n_gold: int
    best_rerank: float | None
    cited_gold: bool | None = None  # full mode: did the answer cite a gold chunk?
    invalid_citations: int | None = None
    seconds: float = 0.0
    thread_id: str = ""
    trace_id: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def refused(self) -> bool:
        return self.status in REFUSED


def _first_rank(ids: list[str], gold: set[str]) -> int | None:
    return next((i for i, cid in enumerate(ids, start=1) if cid in gold), None)


def run_question(app, q: dict, run_id: str, overrides: dict | None = None) -> Result:
    thread_id = f"eval-{run_id}-{q['id']}"
    # The answer cache is always off in evals: they must measure the pipeline, not the cache.
    config = {"configurable": {"thread_id": thread_id,
                               "settings_overrides": {**(overrides or {}), "answer_cache_enabled": False}}}
    start = time.perf_counter()
    app.invoke({"messages": [HumanMessage(q["question"])]}, config)
    seconds = time.perf_counter() - start
    snapshot = app.get_state(config)
    values = snapshot.values
    paused = "generate" in (snapshot.next or ())
    trace = tracing.get(values["trace_id"]) or {}

    gold = gold_ids(q)
    fused_ids = [f["chunk_id"] for f in trace.get("fused") or []]
    rerank_rows = trace.get("rerank") or []
    rerank_ids = [r["chunk_id"] for r in rerank_rows]
    final_ids = rerank_ids + [c for c in fused_ids if c not in set(rerank_ids)]
    context = trace.get("context") or []

    res = Result(
        qid=q["id"],
        question=q["question"],
        answerable=q["answerable"],
        chunk_type=q.get("chunk_type"),
        status="would_answer" if paused else values.get("status", "?"),
        fused_rank=_first_rank(fused_ids, gold),
        final_rank=_first_rank(final_ids, gold),
        in_context=any(c.get("chunk_id") in gold for c in context),
        gold_ranks=[i for i, cid in enumerate(final_ids, start=1) if cid in gold],
        n_gold=len(gold),
        best_rerank=max((r["rerank_score"] for r in rerank_rows), default=None),
        seconds=round(seconds, 2),
        thread_id=thread_id,
        trace_id=str(values.get("trace_id", "")),
    )
    if not paused and res.status == "answered":
        cits = trace.get("citations") or {}
        by_n = {c["n"]: c.get("chunk_id") for c in context}
        res.cited_gold = any(by_n.get(n) in gold for n in cits.get("valid", []))
        res.invalid_citations = len(cits.get("invalid", []))
    return res


def evaluate(questions: list[dict], mode: str = "retrieval", overrides: dict | None = None,
             keep: bool = False, progress=None) -> tuple[list[Result], str]:
    run_id = uuid.uuid4().hex[:6]
    results: list[Result] = []
    with open_eval_app(mode) as (app, saver):
        try:
            for i, q in enumerate(questions, start=1):
                r = run_question(app, q, run_id, overrides)
                results.append(r)
                if progress:
                    progress(i, len(questions), r)
        finally:
            if not keep:  # remove eval chats and traces (keep them to inspect on the Traces page)
                threads = [r.thread_id for r in results]
                for t in threads:
                    saver.delete_thread(t)
                with tracing.pool().connection() as conn:
                    conn.execute("delete from query_traces where thread_id = any(%s)", (threads,))
    return results, run_id


def summarize(results: list[Result], mode: str) -> dict:
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]

    def rate(rows, pred) -> float | None:
        return round(sum(1 for r in rows if pred(r)) / len(rows), 3) if rows else None

    out = {
        "answerable": len(ans),
        "recall@pool": rate(ans, lambda r: r.fused_rank is not None),
        "hit@1": rate(ans, lambda r: r.final_rank == 1),
        "hit@5": rate(ans, lambda r: r.final_rank is not None and r.final_rank <= 5),
        "mrr@10": round(statistics.mean([1 / r.final_rank if r.final_rank and r.final_rank <= 10 else 0
                                         for r in ans]), 3) if ans else None,
        "gold_in_context": rate(ans, lambda r: r.in_context),
        "wrongly_refused": rate(ans, lambda r: r.refused),
        "unanswerable": len(una),
        "correctly_refused": rate(una, lambda r: r.refused),
        "seconds_per_q": round(statistics.mean(r.seconds for r in results), 2) if results else None,
    }
    if mode == "full":
        answered = [r for r in ans if r.status == "answered"]
        out["answered"] = rate(ans, lambda r: r.status == "answered")
        out["cited_gold"] = rate(answered, lambda r: bool(r.cited_gold))
        out["invalid_citations_total"] = sum(r.invalid_citations or 0 for r in answered)
    return out


def by_type(results: list[Result], mode: str) -> dict[str, dict]:
    groups: dict[str, list[Result]] = {}
    for r in results:
        if r.answerable:
            groups.setdefault(r.chunk_type or "?", []).append(r)
    return {t: summarize(rs, mode) for t, rs in sorted(groups.items())}


# --- Configuration comparison -------------------------------------------------------------
# Each configuration is a set of setting overrides run through the same graph (retrieval mode).
CONFIGS: dict[str, dict] = {
    "Dense only": {"fusion_method": "dense_only", "reranker_enabled": False},
    "BM25 only": {"fusion_method": "bm25_only", "reranker_enabled": False},
    "Dense + BM25 (score)": {"fusion_method": "score", "reranker_enabled": False},
    "Dense + BM25 (RRF)": {"fusion_method": "rrf", "reranker_enabled": False},
    "RRF + rerank": {"fusion_method": "rrf", "reranker_enabled": True},
}


def ranking_metrics(rows: list[dict], k: int) -> dict:
    """recall/precision/hit@k and MRR@k over answerable rows with gold_ranks (list[int]) and n_gold."""
    rows = [r for r in rows if r["n_gold"]]
    if not rows:
        return {}
    n = len(rows)

    def found(r):
        return [x for x in r["gold_ranks"] if x <= k]

    return {
        f"Recall@{k}": sum(len(found(r)) / r["n_gold"] for r in rows) / n,
        f"Precision@{k}": sum(len(found(r)) / k for r in rows) / n,
        f"Hit@{k}": sum(1 for r in rows if found(r)) / n,
        f"MRR@{k}": sum(1 / min(found(r)) if found(r) else 0 for r in rows) / n,
    }
