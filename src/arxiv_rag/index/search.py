"""Hybrid search: run each search leg in Qdrant, fuse the ranked lists in Python.

Legs (step 2 on the board):
  A dense      qwen3-embedding query vector (with the Qwen query instruction)
  B bm25       FastEmbed BM25 query vector
  C paper      dense, restricted to papers the question names     (optional)
  D figures    dense, restricted to figure/table chunks           (optional)

Fusion (step 2b) is done here, not in Qdrant, so every candidate keeps its rank in
every leg and the method/k/weights are plain settings:

    RRF(d) = sum over legs of  weight_leg / (k + rank_leg(d))     (absent from a leg -> 0)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .embed import embed_queries, embed_sparse_query
from .schema import ALIAS, DENSE, SPARSE

RRF_K = 60
LEG_WEIGHTS = {"dense": 1.0, "bm25": 1.0, "paper": 0.5, "figures": 0.5}
LEG_LIMITS = {"dense": 50, "bm25": 50, "paper": 20, "figures": 20}
HNSW_EF = 128


@dataclass
class Candidate:
    point_id: str
    payload: dict
    score: float = 0.0  # fused score
    ranks: dict[str, int] = field(default_factory=dict)  # leg -> rank (1 = top)


@dataclass
class Leg:
    name: str
    request: qm.QueryRequest


def build_legs(
    question: str,
    *,
    hard_filter: qm.Filter | None = None,
    paper_ids: list[str] | None = None,
    figures: bool = False,
    extra_queries: list[str] | None = None,
) -> list[Leg]:
    """The searches to run for one question. `extra_queries` (e.g. a condensed
    follow-up) get their own dense and BM25 legs."""
    params = qm.SearchParams(hnsw_ef=HNSW_EF)
    queries = [question, *(extra_queries or [])]
    dense_vecs = embed_queries(queries)

    def with_filter(*conds: qm.FieldCondition) -> qm.Filter | None:
        must = list(hard_filter.must or []) if hard_filter else []
        must += list(conds)
        return qm.Filter(must=must) if must else None

    legs: list[Leg] = []
    for i, (q, vec) in enumerate(zip(queries, dense_vecs)):
        suffix = "" if i == 0 else f"_{i}"
        idx, val = embed_sparse_query(q)
        legs.append(Leg(f"dense{suffix}", qm.QueryRequest(
            query=vec.tolist(), using=DENSE, limit=LEG_LIMITS["dense"], filter=with_filter(),
            params=params, with_payload=True)))
        legs.append(Leg(f"bm25{suffix}", qm.QueryRequest(
            query=qm.SparseVector(indices=idx, values=val), using=SPARSE, limit=LEG_LIMITS["bm25"],
            filter=with_filter(), with_payload=True)))
    if paper_ids:
        legs.append(Leg("paper", qm.QueryRequest(
            query=dense_vecs[-1].tolist(), using=DENSE, limit=LEG_LIMITS["paper"],
            filter=with_filter(qm.FieldCondition(key="paper_id", match=qm.MatchAny(any=paper_ids))),
            params=params, with_payload=True)))
    if figures:
        legs.append(Leg("figures", qm.QueryRequest(
            query=dense_vecs[-1].tolist(), using=DENSE, limit=LEG_LIMITS["figures"],
            filter=with_filter(qm.FieldCondition(key="chunk_type", match=qm.MatchAny(any=["figure", "table"]))),
            params=params, with_payload=True)))
    return legs


def run_legs(client: QdrantClient, legs: list[Leg], collection: str = ALIAS) -> dict[str, list[qm.ScoredPoint]]:
    """All legs in ONE batched request to Qdrant."""
    responses = client.query_batch_points(collection_name=collection, requests=[leg.request for leg in legs])
    return {leg.name: r.points for leg, r in zip(legs, responses)}


def _weight(leg: str) -> float:
    return LEG_WEIGHTS.get(leg.split("_")[0], 1.0)


def fuse_rrf(results: dict[str, list[qm.ScoredPoint]], k: int = RRF_K, limit: int = 50) -> list[Candidate]:
    """Reciprocal Rank Fusion in Python, keeping every candidate's per-leg rank."""
    fused: dict[str, Candidate] = {}
    for leg, points in results.items():
        for rank, p in enumerate(points, start=1):
            c = fused.setdefault(str(p.id), Candidate(point_id=str(p.id), payload=p.payload or {}))
            c.ranks[leg] = rank
            c.score += _weight(leg) / (k + rank)
    return sorted(fused.values(), key=lambda c: -c.score)[:limit]


def hybrid_search(
    client: QdrantClient,
    question: str,
    limit: int = 50,
    collection: str = ALIAS,
    **leg_options,
) -> list[Candidate]:
    """Build legs, run them in one batch, fuse with RRF."""
    legs = build_legs(question, **leg_options)
    return fuse_rrf(run_legs(client, legs, collection), limit=limit)
