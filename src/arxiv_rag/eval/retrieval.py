"""Retrieval evaluation on the test set: does search (and the reranker) put the gold chunk on top?

Metrics per answerable question, averaged:
  recall@pool  gold chunk anywhere in the fused candidates (the reranker can't fix a miss here)
  hit@1/5/8    gold chunk in the top 1 / 5 / 8 (8 = what the model sees by default)
  mrr@10       1 / rank of the first gold chunk, 0 if not in the top 10
For unanswerable questions we record the top score, to calibrate the "not in the papers" threshold.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from arxiv_rag.index.search import Candidate, build_legs, fuse, run_legs
from arxiv_rag.query import settings as rag_settings
from arxiv_rag.query.config import QDRANT_URL
from arxiv_rag.query.nodes import FIGURE_WORDS
from arxiv_rag.query.papers import explicit_arxiv_ids, named_papers

from .testset import gold_ids

# reranker: (question, candidates) -> scores (same order), higher = more relevant
Reranker = Callable[[str, list[Candidate]], list[float]]


@dataclass
class QuestionResult:
    qid: str
    question: str
    answerable: bool
    chunk_type: str | None
    gold_rank: int | None  # 1-based rank of the first gold chunk in the final order, None if absent
    pool_size: int
    top_score: float | None  # best final score (rerank score if reranked, else fused)
    seconds: float
    extra: dict = field(default_factory=dict)


def search_candidates(client: QdrantClient, question: str, s: dict) -> list[Candidate]:
    """The same search the pipeline runs for a fresh (non-follow-up) question."""
    ids = explicit_arxiv_ids(question)
    hard = qm.Filter(must=[qm.FieldCondition(key="paper_id", match=qm.MatchAny(any=ids))]) if ids else None
    legs = build_legs(
        question,
        hard_filter=hard,
        paper_ids=(named_papers(question) or None) if s["use_paper_leg"] else None,
        figures=bool(FIGURE_WORDS.search(question)) and s["use_figures_leg"],
        limits={k: s[f"limit_{k}"] for k in ("dense", "bm25", "paper", "figures")},
        hnsw_ef=s["hnsw_ef"],
        instruction=s["query_instruction"],
    )
    weights = {k: s[f"weight_{k}"] for k in ("dense", "bm25", "paper", "figures")}
    return fuse(run_legs(client, legs), k=s["rrf_k"], weights=weights, method=s["fusion_method"],
                limit=s["fused_candidates"])


def evaluate(
    questions: list[dict],
    reranker: Reranker | None = None,
    rerank_top_n: int = 50,
    settings: dict | None = None,
    progress: Callable[[int, int, QuestionResult], None] | None = None,
) -> list[QuestionResult]:
    s = settings or rag_settings.load_active()
    client = QdrantClient(url=QDRANT_URL)
    results = []
    for i, q in enumerate(questions, start=1):
        start = time.perf_counter()
        cands = search_candidates(client, q["question"], s)
        extra: dict = {}
        top_score = cands[0].score if cands else None
        if reranker and cands:
            head, tail = cands[:rerank_top_n], cands[rerank_top_n:]
            t0 = time.perf_counter()
            scores = reranker(q["question"], head)
            extra["rerank_seconds"] = round(time.perf_counter() - t0, 3)
            order = sorted(range(len(head)), key=lambda j: -scores[j])
            cands = [head[j] for j in order] + tail
            top_score = scores[order[0]]
        gold = gold_ids(q)
        rank = next((r for r, c in enumerate(cands, start=1) if c.payload.get("chunk_id") in gold), None)
        res = QuestionResult(q["id"], q["question"], q["answerable"], q.get("chunk_type"), rank, len(cands),
                             top_score, round(time.perf_counter() - start, 3), extra)
        results.append(res)
        if progress:
            progress(i, len(questions), res)
    return results


def summarize(results: list[QuestionResult]) -> dict:
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]

    def rate(pred) -> float:
        return round(sum(1 for r in ans if pred(r)) / len(ans), 3) if ans else 0.0

    out = {
        "answerable": len(ans),
        "recall@pool": rate(lambda r: r.gold_rank is not None),
        "hit@1": rate(lambda r: r.gold_rank == 1),
        "hit@5": rate(lambda r: r.gold_rank is not None and r.gold_rank <= 5),
        "hit@8": rate(lambda r: r.gold_rank is not None and r.gold_rank <= 8),
        "mrr@10": round(statistics.mean([1 / r.gold_rank if r.gold_rank and r.gold_rank <= 10 else 0 for r in ans]), 3)
        if ans else 0.0,
        "seconds_per_q": round(statistics.mean(r.seconds for r in results), 3) if results else 0.0,
        "unanswerable": len(una),
    }
    if ans and una and all(r.top_score is not None for r in ans + una):
        out["top_score_answerable_median"] = round(statistics.median(r.top_score for r in ans), 4)
        out["top_score_unanswerable_median"] = round(statistics.median(r.top_score for r in una), 4)
    return out


def by_type(results: list[QuestionResult]) -> dict[str, dict]:
    groups: dict[str, list[QuestionResult]] = {}
    for r in results:
        if r.answerable:
            groups.setdefault(r.chunk_type or "?", []).append(r)
    return {t: summarize(rs) for t, rs in sorted(groups.items())}
