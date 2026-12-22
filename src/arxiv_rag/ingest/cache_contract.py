"""Ingest's side of the contract with the Redis answer cache (src/arxiv_rag/cache/).

    index:version          INCR after any paper is added, deleted or renamed; cached answers
                           made under an older version are no longer served.
    paper:<paper_id>:keys  cache keys whose answers used this paper; on delete every listed
                           key is DELeted, then the set itself.

The Redis work is done by arxiv_rag.cache (bump_index_version, purge_paper). Here the calls
are best effort: a Redis outage must not fail an ingest or a delete that has already
changed Qdrant, so errors are logged and reported as None instead of raised.
"""

from __future__ import annotations

import logging

from arxiv_rag import cache

log = logging.getLogger(__name__)


def bump_index_version() -> int | None:
    try:
        return cache.bump_index_version()
    except Exception as exc:
        log.warning("could not INCR index:version: %s", exc)
        return None


def drop_paper_keys(paper_id: str) -> int | None:
    try:
        return cache.purge_paper(paper_id)
    except Exception as exc:
        log.warning("could not drop cache keys for %s: %s", paper_id, exc)
        return None


def paper_changed(paper_id: str, *, removed: bool) -> dict:
    """Apply the contract after a paper was added (removed=False) or deleted/edited (removed=True)."""
    out = {"dropped_keys": drop_paper_keys(paper_id) if removed else 0}
    out["index_version"] = bump_index_version()
    return out
