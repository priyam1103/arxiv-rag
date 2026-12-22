"""System-wide RAG settings, editable from the Settings tab and stored in PostgreSQL.

Every save creates a new version and makes it active, so nothing is ever lost and you can
go back to any earlier version. The pipeline reads the active version at the start of each
question, so a saved change applies to the very next question (no restart).

DEFAULTS below are the values the system ships with; a saved version only needs to store
what differs, but we store the full set for clarity.
"""

from __future__ import annotations

import logging
from typing import Any

from psycopg.types.json import Jsonb

from arxiv_rag.index.embed import QUERY_INSTRUCTION
from arxiv_rag.index.search import FUSION_METHODS, HNSW_EF, LEG_LIMITS, LEG_WEIGHTS, RRF_K

from . import config as cfg
from .prompts import ANSWER_SYSTEM, CONDENSE_SYSTEM
from .tracing import pool

log = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    # Search (steps 2 + 2b)
    "fusion_method": "rrf",
    "rrf_k": RRF_K,
    "weight_dense": LEG_WEIGHTS["dense"],
    "weight_bm25": LEG_WEIGHTS["bm25"],
    "weight_paper": LEG_WEIGHTS["paper"],
    "weight_figures": LEG_WEIGHTS["figures"],
    "limit_dense": LEG_LIMITS["dense"],
    "limit_bm25": LEG_LIMITS["bm25"],
    "limit_paper": LEG_LIMITS["paper"],
    "limit_figures": LEG_LIMITS["figures"],
    "fused_candidates": 50,
    "hnsw_ef": HNSW_EF,
    "use_paper_leg": True,
    "use_figures_leg": True,
    "query_instruction": QUERY_INSTRUCTION,
    # Rerank (step 3): Qwen3-Reranker-0.6B. Test set: top 20 = top 50 quality, 2x faster.
    "reranker_enabled": True,
    "rerank_top_n": 20,
    "rerank_min_score": 0.5,  # best rerank score below this -> "not in the papers" without calling the LLM
    "reranker_device": "auto",  # auto = GPU if there is room, else CPU (slow)
    # Understanding the question (step 1)
    "condense_follow_ups": True,
    "condense_history_messages": cfg.CONDENSE_HISTORY_MESSAGES,
    "condense_system_prompt": CONDENSE_SYSTEM,
    # Context (step 4)
    "max_context_chunks": cfg.MAX_CONTEXT_CHUNKS,
    "max_context_tokens": cfg.MAX_CONTEXT_TOKENS,
    "max_chunks_per_paper": cfg.MAX_CHUNKS_PER_PAPER,
    "cap_only_broad_questions": True,
    # Answering (step 5)
    "llm_model": cfg.LLM_MODEL,
    "llm_temperature": cfg.LLM_TEMPERATURE,
    "llm_num_ctx": cfg.LLM_NUM_CTX,
    "llm_reasoning": False,
    "answer_system_prompt": ANSWER_SYSTEM,
    # Answer cache (Redis, see arxiv_rag.cache): these three never invalidate cached answers
    "answer_cache_enabled": True,
    "cache_ttl_hours": 168,  # answers kept 7 days
    "cache_refusal_ttl_hours": 24,  # "not in the papers" kept 1 day: a new paper may answer it
}

SCHEMA = """
create table if not exists rag_settings (
    version     serial primary key,
    created_at  timestamptz not null default now(),
    note        text,
    settings    jsonb not null,
    active      boolean not null default false
);
create unique index if not exists rag_settings_one_active on rag_settings (active) where active;
"""

_ready = False


def _conn():
    global _ready
    p = pool()
    if not _ready:
        with p.connection() as conn:
            conn.execute(SCHEMA)
        _ready = True
    return p.connection()


def validate(values: dict[str, Any]) -> dict[str, Any]:
    """Full settings dict: defaults filled in, unknown keys dropped, types and ranges checked."""
    out = dict(DEFAULTS)
    for key, value in values.items():
        if key not in DEFAULTS:
            continue
        default = DEFAULTS[key]
        if isinstance(default, bool):
            out[key] = bool(value)
        elif isinstance(default, int):
            out[key] = max(1, int(value))
        elif isinstance(default, float):
            out[key] = max(0.0, float(value))
        else:
            out[key] = str(value)
    if out["fusion_method"] not in FUSION_METHODS:
        raise ValueError(f"fusion_method must be one of {FUSION_METHODS}")
    if out["reranker_device"] not in ("auto", "cuda", "cpu"):
        raise ValueError("reranker_device must be auto, cuda or cpu")
    out["rerank_min_score"] = min(1.0, out["rerank_min_score"])
    if "{" in out["answer_system_prompt"] or "}" in out["answer_system_prompt"]:
        pass  # prompts are used as plain text, braces are fine
    return out


def load_active() -> dict[str, Any]:
    """The settings in effect now. Falls back to DEFAULTS if nothing is saved or the DB is down."""
    try:
        with _conn() as conn:
            row = conn.execute("select version, settings from rag_settings where active").fetchone()
        if row:
            return {**validate(row["settings"]), "_version": row["version"]}
    except Exception as exc:  # pragma: no cover
        log.warning("could not load settings, using defaults: %s", exc)
    return {**DEFAULTS, "_version": 0}


def save(values: dict[str, Any], note: str = "") -> int:
    """Store a new version and make it the active one. Returns the version number."""
    clean = validate(values)
    with _conn() as conn, conn.transaction():
        conn.execute("update rag_settings set active = false where active")
        row = conn.execute(
            "insert into rag_settings (note, settings, active) values (%s, %s, true) returning version",
            (note or None, Jsonb(clean)),
        ).fetchone()
    return row["version"]


def activate(version: int) -> None:
    """Make an earlier version the active one again."""
    with _conn() as conn, conn.transaction():
        conn.execute("update rag_settings set active = false where active")
        conn.execute("update rag_settings set active = true where version = %s", (version,))


def history(limit: int = 50) -> list[dict]:
    with _conn() as conn:
        return conn.execute(
            "select version, created_at, note, active, settings from rag_settings order by version desc limit %s",
            (limit,),
        ).fetchall()


def diff_from_defaults(values: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """{key: (default, value)} for settings that differ from the defaults."""
    return {k: (DEFAULTS[k], values[k]) for k in DEFAULTS if k in values and values[k] != DEFAULTS[k]}
