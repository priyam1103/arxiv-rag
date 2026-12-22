"""End-to-end checks of the Redis answer cache, through the real LangGraph app.

    uv run scripts/check_cache.py

Asks real questions (gemma4:12b, reranker on the GPU), so it takes about a minute. Cleans up its
chats, traces and cache entries afterwards. Stop the Streamlit app first if it holds the reranker.
"""

from __future__ import annotations

import sys
import threading
import time
import uuid

from langchain_core.messages import HumanMessage

from arxiv_rag import cache
from arxiv_rag.query import config as cfg
from arxiv_rag.query import tracing
from arxiv_rag.query.graph import open_app

RUN = uuid.uuid4().hex[:6]
QUESTION = "How does ENCORE keep the query private?"
results: list[tuple[bool, str]] = []
threads: list[str] = []
keys: set[str] = set()


def check(ok: bool, label: str, detail: str = "") -> None:
    results.append((ok, label))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))


def ask(app, question: str, thread: str | None = None, overrides: dict | None = None) -> dict:
    thread = thread or f"cachetest-{RUN}-{len(threads)}"
    if thread not in threads:
        threads.append(thread)
    config = {"configurable": {"thread_id": thread, "settings_overrides": overrides or {}}}
    start = time.perf_counter()
    app.invoke({"messages": [HumanMessage(question)]}, config)
    seconds = time.perf_counter() - start
    values = app.get_state(config).values
    trace = tracing.get(values["trace_id"]) or {}
    info = trace.get("cache") or {}
    return {"seconds": seconds, "answer": values["messages"][-1].content, "status": values.get("status"),
            "t1": info.get("tier1"), "t2": info.get("tier2"), "info": info, "trace": trace, "thread": thread}


def main() -> None:
    try:
        cache.client().ping()
    except Exception as exc:
        sys.exit(f"Redis not reachable at {cfg.REDIS_URL}: {exc}. Run `docker compose up -d redis`.")
    q = f"{QUESTION} (cache test {RUN})"  # unique, so the first ask is a guaranteed miss

    with open_app() as app:
        print("Fresh question")
        a = ask(app, q)
        check(a["t1"] == "miss" and a["t2"] == "miss" and a["status"] == "answered",
              "first ask misses both tiers and answers", f"{a['seconds']:.1f} s")

        print("Same question again")
        b = ask(app, q)
        check(b["t1"] == "hit" and b["answer"] == a["answer"], "tier 1 hit, same answer", f"{b['seconds']:.2f} s")
        check(b["seconds"] < 0.5 * a["seconds"], "tier 1 is much faster", f"{b['seconds']:.2f} s vs {a['seconds']:.1f} s")
        c = ask(app, "  " + q.upper().rstrip("?") + "  ")
        check(c["t1"] == "hit", "case, spaces and '?' don't matter")

        print("Index version goes up (a paper was added somewhere)")
        cache.bump_index_version()
        d = ask(app, q)
        check(d["t1"] == "miss" and d["t2"] == "hit" and d["answer"] == a["answer"],
              "tier 1 invalidated, tier 2 still hits (same sources)", f"{d['seconds']:.1f} s")

        print("Sources change (stand-in for a new or deleted paper changing the top chunks)")
        e = ask(app, q, overrides={"max_context_chunks": 6})
        check(e["t2"] == "miss" and e["status"] in ("answered", "not_in_papers"), "different sources -> tier 2 miss")

        print("Generation setting changes")
        f = ask(app, q, overrides={"llm_temperature": 0.3})
        check(f["t1"] == "miss" and f["t2"] == "miss", "temperature change -> both tiers miss")

        print("Follow-up in a chat")
        g = ask(app, "What does it cost?", thread=a["thread"])
        check(g["t1"] == "skip", "follow-ups skip tier 1 (their words depend on the chat)", f"tier 2 {g['t2']}")

        print("Purge a paper")
        papers = {c["paper_id"] for c in a["trace"].get("context") or []}
        removed = sum(cache.purge_paper(p) for p in papers)
        h = ask(app, q)
        check(removed > 0 and h["t1"] == "miss" and h["t2"] == "miss",
              "purge_paper removes its cached answers", f"{removed} keys removed")

        print("Cache off")
        i = ask(app, q, overrides={"answer_cache_enabled": False})
        check(i["t1"] == "skip" and i["t2"] == "skip", "answer_cache_enabled=false bypasses both tiers")

    print("Two identical new questions at once")
    q2 = f"What datasets does ENCORE evaluate on? (cache test {RUN})"
    out: dict[str, dict] = {}

    def worker(name: str) -> None:
        with open_app() as app2:
            out[name] = ask(app2, q2, thread=f"cachetest-{RUN}-par-{name}")

    ts = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    for t in ts:
        t.start()
        time.sleep(0.05)
    for t in ts:
        t.join()
    generated = [r for r in out.values() if r["t2"] == "miss"]
    served = [r for r in out.values() if r["t2"] == "hit" or r["t1"] == "hit"]
    check(len(generated) == 1 and len(served) == 1 and out["a"]["answer"] == out["b"]["answer"],
          "only one generates, the other waits for its answer",
          f"{[(n, r['t1'], r['t2'], r['info'].get('waited', False)) for n, r in out.items()]}")

    print("Redis down")
    real_url = cfg.REDIS_URL
    cfg.REDIS_URL = "redis://localhost:6390/0"  # nothing listens here
    cache.client.cache_clear()
    try:
        with open_app() as app3:
            j = ask(app3, q)
        check(j["status"] == "answered" and j["t1"] == "unavailable", "answers normally without Redis")
    finally:
        cfg.REDIS_URL = real_url
        cache.client.cache_clear()

    # Clean up: chats, traces and every cache key these questions created.
    with open_app() as app:
        saver = app.checkpointer
        for t in threads:
            saver.delete_thread(t)
    with tracing.pool().connection() as conn:
        conn.execute("delete from query_traces where thread_id = any(%s)", (threads,))
    r = cache.client()
    for key in r.scan_iter("ans:*"):
        body = r.get(key) or ""
        if RUN in body:
            r.delete(key)

    passed = sum(ok for ok, _ in results)
    print(f"\n{passed}/{len(results)} cache checks passed")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
