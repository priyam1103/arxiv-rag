"""Per-question traces: everything that happened inside the pipeline, stored in PostgreSQL.

One row per question in `query_traces`. Each pipeline step writes its own columns as it
finishes, so a trace is useful even if a later step fails. The chat state only carries
the small trace_id; the bulky data (per-leg results, the full prompt) lives here.

Tracing must never break answering: every write is wrapped and only logs on failure.
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import config as cfg

log = logging.getLogger(__name__)

SCHEMA = """
create table if not exists query_traces (
    trace_id         uuid primary key,
    thread_id        text not null,
    created_at       timestamptz not null default now(),
    question         text not null,
    standalone_query text,
    hints            jsonb,   -- step 1 findings
    legs             jsonb,   -- {leg: [{rank, score, point_id, chunk_id, paper_id, chunk_type, section}]}
    fused            jsonb,   -- [{rank, point_id, rrf_score, ranks: {leg: r}, contributions: {leg: w/(k+r)}, ...}]
    rerank           jsonb,   -- filled once a reranker exists
    context          jsonb,   -- chunks given to the model, numbered [n]
    skipped          jsonb,   -- candidates not used, with the reason
    prompt           text,    -- exact messages sent to the LLM
    draft            text,    -- raw model output
    answer           text,    -- checked answer shown to the user
    citations        jsonb,   -- {valid: [...], invalid: [...]}
    status           text,
    settings         jsonb,   -- k, weights, limits, models...
    timings          jsonb,
    total_seconds    double precision,
    error            text
);
alter table query_traces add column if not exists cache jsonb;  -- {tier1, tier2: hit|miss|skip, from_trace}
create index if not exists query_traces_thread_idx on query_traces (thread_id, created_at desc);
create index if not exists query_traces_created_idx on query_traces (created_at desc);
"""

_JSON_COLUMNS = {"hints", "legs", "fused", "rerank", "context", "skipped", "citations", "settings", "timings", "cache"}


@lru_cache(maxsize=1)
def pool() -> ConnectionPool:
    p = ConnectionPool(cfg.DATABASE_URL, max_size=4, kwargs={"autocommit": True, "row_factory": dict_row}, open=True)
    with p.connection() as conn:
        conn.execute(SCHEMA)
    return p


def _value(column: str, value: Any) -> Any:
    return Jsonb(value) if column in _JSON_COLUMNS and value is not None else value


def start(thread_id: str, question: str, settings: dict) -> str:
    trace_id = str(uuid.uuid4())
    try:
        with pool().connection() as conn:
            conn.execute(
                "insert into query_traces (trace_id, thread_id, question, settings) values (%s, %s, %s, %s)",
                (trace_id, thread_id, question, Jsonb(settings)),
            )
    except Exception as exc:  # pragma: no cover - tracing must not break answering
        log.warning("trace start failed: %s", exc)
    return trace_id


def update(trace_id: str | None, **fields: Any) -> None:
    if not trace_id or not fields:
        return
    cols = list(fields)
    sql = "update query_traces set " + ", ".join(f"{c} = %s" for c in cols) + " where trace_id = %s"
    try:
        with pool().connection() as conn:
            conn.execute(sql, [*(_value(c, fields[c]) for c in cols), trace_id])
    except Exception as exc:  # pragma: no cover
        log.warning("trace update failed (%s): %s", ", ".join(cols), exc)


def recent(limit: int = 100, thread_id: str | None = None) -> list[dict]:
    with pool().connection() as conn:
        if thread_id:
            return conn.execute(
                "select trace_id, thread_id, created_at, question, status, total_seconds from query_traces "
                "where thread_id = %s order by created_at desc limit %s", (thread_id, limit)).fetchall()
        return conn.execute(
            "select trace_id, thread_id, created_at, question, status, total_seconds from query_traces "
            "order by created_at desc limit %s", (limit,)).fetchall()


def get(trace_id: str) -> dict | None:
    with pool().connection() as conn:
        return conn.execute("select * from query_traces where trace_id = %s", (trace_id,)).fetchone()
