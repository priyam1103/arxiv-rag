"""Answer cache in Redis (two tiers) and the shared index-version / purge helpers.

    Tier 1  key = normalised question + all settings + index version        (before search, ~ms)
    Tier 2  key = question sent to the LLM + generation settings + context  (after rerank, ~1.3 s)
            where context = the numbered sources' metadata and a hash of each chunk's text

Why this is safe when papers change:
- Tier 2 puts the exact sources in the key: a deleted paper can't be retrieved, a new paper that
  ranks in changes the sources, a re-parsed chunk changes its text hash. Any of these -> miss.
- Tier 1 can't see the sources, so its key includes `index:version`, which goes up whenever
  papers are added or deleted (`bump_index_version`), making every old tier-1 key unreachable.
- `purge_paper` also deletes cached answers built from a paper right away (stored text derived
  from a deleted paper should not linger), via the reverse index `paper:<id>:keys`.

Redis keys:
    ans:t1:<sha256>      JSON answer, expires (refusals sooner)
    ans:t2:<sha256>      JSON answer, expires
    index:version        integer, never expires
    paper:<id>:keys      set of ans:* keys built from that paper
    lock:<ans key>       SET NX: one generation per identical question at a time

The cache must never break answering: every Redis call is wrapped, failures are logged and
treated as a miss.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from functools import lru_cache
from typing import Any

import redis

from arxiv_rag.query import config as cfg

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1  # bump to drop every cached answer after a change in what is stored
INDEX_VERSION_KEY = "index:version"
LOCK_SECONDS = 90  # a generation holding the lock longer than this is assumed dead
WAIT_FOR_OTHER_SECONDS = 30  # how long a duplicate question waits for the first one's answer

# Settings that only steer the cache itself: changing them must not invalidate it.
_CACHE_SETTINGS = {"answer_cache_enabled", "cache_ttl_hours", "cache_refusal_ttl_hours"}
# Settings that change the generated answer for the same sources (tier 2).
_GENERATION_SETTINGS = ("llm_model", "llm_temperature", "llm_num_ctx", "llm_reasoning", "answer_system_prompt")


@lru_cache(maxsize=1)
def client() -> redis.Redis:
    return redis.Redis.from_url(cfg.REDIS_URL, decode_responses=True, socket_timeout=1, socket_connect_timeout=1)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def normalize(question: str) -> str:
    """Case, spacing and trailing punctuation don't change the question."""
    return re.sub(r"\s+", " ", question).strip().lower().rstrip("?!. ")


# --- Index version and purge (also used by ingest/delete) ------------------------------------


def index_version() -> int:
    try:
        return int(client().get(INDEX_VERSION_KEY) or 0)
    except redis.RedisError as exc:
        log.warning("cache: index version unavailable: %s", exc)
        return -1


def bump_index_version() -> int:
    """Call after papers are added, deleted or re-indexed: invalidates every tier-1 entry."""
    return int(client().incr(INDEX_VERSION_KEY))


def purge_paper(paper_id: str) -> int:
    """Delete cached answers built from this paper (tier 1 and 2). Returns how many."""
    r = client()
    set_key = f"paper:{paper_id}:keys"
    keys = list(r.smembers(set_key))
    if keys:
        r.delete(*keys)
    r.delete(set_key)
    return len(keys)


# --- Keys --------------------------------------------------------------------------------------


def tier1_key(question: str, settings: dict, embed_model: str, reranker: str | None) -> str | None:
    version = index_version()
    if version < 0:
        return None
    relevant = {k: v for k, v in settings.items() if not k.startswith("_") and k not in _CACHE_SETTINGS}
    return "ans:t1:" + _sha({"v": SCHEMA_VERSION, "q": normalize(question), "settings": relevant,
                             "embed": embed_model, "reranker": reranker, "index": version})


def tier2_key(llm_question: str, settings: dict, prompt_template: str, sources: list[dict]) -> str:
    """sources: per numbered source, the metadata shown in the prompt + text hash."""
    return "ans:t2:" + _sha({"v": SCHEMA_VERSION, "q": llm_question.strip(), "template": prompt_template,
                             "gen": {k: settings[k] for k in _GENERATION_SETTINGS}, "sources": sources})


# --- Get / put / lock --------------------------------------------------------------------------


def get(key: str | None) -> dict | None:
    if not key:
        return None
    try:
        raw = client().get(key)
        return json.loads(raw) if raw else None
    except (redis.RedisError, ValueError) as exc:
        log.warning("cache get failed: %s", exc)
        return None


def put(keys: list[str], entry: dict, ttl_seconds: int, paper_ids: list[str]) -> None:
    keys = [k for k in keys if k]
    if not keys:
        return
    try:
        pipe = client().pipeline()
        body = json.dumps({**entry, "cached_at": time.time()}, ensure_ascii=False, default=str)
        for k in keys:
            pipe.set(k, body, ex=ttl_seconds)
        for pid in set(paper_ids):
            pipe.sadd(f"paper:{pid}:keys", *keys)
            pipe.expire(f"paper:{pid}:keys", ttl_seconds, gt=True)  # outlive its longest entry
            pipe.expire(f"paper:{pid}:keys", ttl_seconds, nx=True)
        pipe.execute()
    except redis.RedisError as exc:
        log.warning("cache put failed: %s", exc)


def acquire(key: str) -> bool:
    """True if this caller should generate; False if another identical question already is."""
    try:
        return bool(client().set(f"lock:{key}", "1", nx=True, ex=LOCK_SECONDS))
    except redis.RedisError:
        return True  # no Redis: just generate


def release(key: str | None) -> None:
    if key:
        try:
            client().delete(f"lock:{key}")
        except redis.RedisError:
            pass


def wait_for(key: str, seconds: float = WAIT_FOR_OTHER_SECONDS) -> dict | None:
    """Another worker is generating this answer: wait for it (or for its lock to go away)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        hit = get(key)
        if hit:
            return hit
        try:
            if not client().exists(f"lock:{key}"):
                return None
        except redis.RedisError:
            return None
        time.sleep(0.25)
    return None


def stats() -> dict:
    try:
        r = client()
        info = r.info("memory")
        return {"index_version": index_version(), "tier1": sum(1 for _ in r.scan_iter("ans:t1:*", count=1000)),
                "tier2": sum(1 for _ in r.scan_iter("ans:t2:*", count=1000)),
                "memory": info.get("used_memory_human")}
    except redis.RedisError as exc:
        return {"error": str(exc)}
