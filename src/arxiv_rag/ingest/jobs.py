"""Upload jobs, one row per uploaded PDF in PostgreSQL (`ingest_jobs`).

The row is created when the file is accepted (status "queued") and updated by the worker
as it moves through the steps:

    queued -> parsing -> chunking -> embedding -> ready
                     \\-----------\\------------> failed (error says why)

Deleting an upload deletes its row. Same style as query/tracing.py.
"""

from __future__ import annotations

import uuid
from functools import lru_cache
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from arxiv_rag.query import config as cfg

STATUSES = ("queued", "parsing", "chunking", "embedding", "ready", "failed")
RUNNING = ("parsing", "chunking", "embedding")

SCHEMA = """
create table if not exists ingest_jobs (
    job_id          uuid primary key,
    paper_id        text not null unique,   -- 'upload-' + sha256[:12]
    sha256          text not null unique,   -- same file is never indexed twice
    filename        text not null,
    bytes           bigint,
    pages           integer,
    chunks          integer,
    title           text,
    authors         jsonb,                  -- ["First Last", ...]
    metadata_source text,                   -- pdf_metadata | first_heading | first_page | llm | filename | edited
    status          text not null,          -- queued | parsing | chunking | embedding | ready | failed
    step            text,                   -- what is running now, in words
    rq_job_id       text,
    created_at      timestamptz not null default now(),
    started_at      timestamptz,
    finished_at     timestamptz,
    updated_at      timestamptz not null default now(),
    timings         jsonb,                  -- {"parse": s, "metadata": s, "chunk": s, "embed_index": s, "total": s}
    error           text
);
create index if not exists ingest_jobs_created_idx on ingest_jobs (created_at desc);
"""

_JSON_COLUMNS = {"authors", "timings"}


@lru_cache(maxsize=1)
def pool() -> ConnectionPool:
    p = ConnectionPool(cfg.DATABASE_URL, max_size=4, kwargs={"autocommit": True, "row_factory": dict_row}, open=True)
    with p.connection() as conn:
        conn.execute(SCHEMA)
    return p


def _value(column: str, value: Any) -> Any:
    return Jsonb(value) if column in _JSON_COLUMNS and value is not None else value


def create(paper_id: str, sha256: str, filename: str, size: int, pages: int) -> dict | None:
    """Insert a queued job. Returns None if this file (sha256) or paper_id already has a row."""
    with pool().connection() as conn:
        return conn.execute(
            """insert into ingest_jobs (job_id, paper_id, sha256, filename, bytes, pages, status, step)
               values (%s, %s, %s, %s, %s, %s, 'queued', 'waiting for the worker')
               on conflict do nothing returning *""",
            (str(uuid.uuid4()), paper_id, sha256, filename, size, pages),
        ).fetchone()


def update(paper_id: str, **fields: Any) -> None:
    if not fields:
        return
    cols = list(fields)
    sql = (
        "update ingest_jobs set " + ", ".join(f"{c} = %s" for c in cols)
        + ", updated_at = now() where paper_id = %s"
    )
    with pool().connection() as conn:
        conn.execute(sql, [*(_value(c, fields[c]) for c in cols), paper_id])


def set_status(paper_id: str, status: str, step: str | None = None, **fields: Any) -> None:
    assert status in STATUSES, status
    extra = ""
    if status == "parsing":
        extra = ", started_at = now(), finished_at = null, error = null"
    elif status in ("ready", "failed"):
        extra = ", finished_at = now()"
    cols = ["status", "step", *fields]
    values = [status, step, *(_value(c, v) for c, v in fields.items())]
    sql = "update ingest_jobs set " + ", ".join(f"{c} = %s" for c in cols) + extra + ", updated_at = now() where paper_id = %s"
    with pool().connection() as conn:
        conn.execute(sql, [*values, paper_id])


def get(paper_id: str) -> dict | None:
    with pool().connection() as conn:
        return conn.execute("select * from ingest_jobs where paper_id = %s", (paper_id,)).fetchone()


def by_sha(sha256: str) -> dict | None:
    with pool().connection() as conn:
        return conn.execute("select * from ingest_jobs where sha256 = %s", (sha256,)).fetchone()


def list_all() -> list[dict]:
    with pool().connection() as conn:
        return conn.execute("select * from ingest_jobs order by created_at desc").fetchall()


def delete(paper_id: str) -> None:
    with pool().connection() as conn:
        conn.execute("delete from ingest_jobs where paper_id = %s", (paper_id,))


def fail_interrupted() -> int:
    """Mark jobs left mid-step by a worker that stopped (called when the worker starts)."""
    with pool().connection() as conn:
        cur = conn.execute(
            """update ingest_jobs set status = 'failed', step = null, finished_at = now(), updated_at = now(),
                      error = 'the worker stopped during this job; press Retry'
               where status = any(%s)""",
            (list(RUNNING),),
        )
        return cur.rowcount
