"""Hybrid search: dense (meaning) + BM25 (keywords), fused with Reciprocal Rank Fusion."""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .embed import embed_dense, embed_sparse_query, format_query
from .schema import ALIAS, DENSE, SPARSE


def hybrid_search(
    client: QdrantClient,
    question: str,
    limit: int = 10,
    prefetch: int = 50,
    query_filter: qm.Filter | None = None,
    collection: str = ALIAS,
) -> list[qm.ScoredPoint]:
    """Top `prefetch` by each vector, merged by rank (RRF), best `limit` returned with payload."""
    dense = embed_dense([format_query(question)])[0].tolist()
    idx, val = embed_sparse_query(question)
    return client.query_points(
        collection_name=collection,
        prefetch=[
            qm.Prefetch(query=dense, using=DENSE, limit=prefetch, filter=query_filter),
            qm.Prefetch(query=qm.SparseVector(indices=idx, values=val), using=SPARSE, limit=prefetch, filter=query_filter),
        ],
        query=qm.FusionQuery(fusion=qm.Fusion.RRF),
        limit=limit,
        with_payload=True,
    ).points
