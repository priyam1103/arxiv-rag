"""Check that everything the RAG system needs is in place and working.

Usage:
    uv run scripts/check_system.py            # all checks, including test questions (~1 min)
    uv run scripts/check_system.py --quick    # services, data and search only (no LLM, ~10 s)

Sections:
  1. Services     Ollama, Qdrant, PostgreSQL reachable
  2. Models       gemma4:12b and qwen3-embedding:4b installed
  3. Data         parsed papers, chunks, embedding cache, figures on disk
  4. Qdrant       alias -> collection, point count matches chunks, vectors + payload indexes
  5. Embedding    query vector has 2,560 dims and is normalised
  6. Search       hybrid search finds the right paper for known questions
  7. Answers      test questions end to end (answer, citations, follow-up, figure, refusal)
  8. GPU          both models loaded on the GPU together (no swapping)
  9. Uploads      Redis + ingest worker, every ready upload has its row, files and Qdrant points,
                  no upload points without a ready job (orphans)

Exits with code 1 if any check fails. Test chats are deleted afterwards.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid

import numpy as np
import requests

from arxiv_rag import FIGURES_DIR, PARSED_DIR, PDF_DIR
from arxiv_rag.index import ALIAS, DENSE, DENSE_DIM, SPARSE, collection_name
from arxiv_rag.index.embed import EMBED_CACHE_DIR, OLLAMA_URL, embed_queries
from arxiv_rag.index.schema import PAYLOAD_INDEXES
from arxiv_rag.query import config as cfg

STRATEGY = "s3_structure_512"
CHUNKS_DIR = PARSED_DIR.parent / "chunks" / STRATEGY

# Known questions -> the paper that must be found (search) / appear in sources (answers)
SEARCH_CASES = [
    ("How does ENCORE keep the user's query private from the retrieval server?", "2612.03596v1"),
    ("Evaluating sparse, dense and hybrid retrieval for Sinhala question answering", "2612.01982v1"),
    ("exact-source recall of PharmkGPT compared with HippoRAG2 and LightRAG", "2612.05509v1"),
]

results: list[tuple[str, str, bool, str]] = []  # (section, name, ok, detail)


def check(section: str, name: str, ok: bool, detail: str = "") -> bool:
    results.append((section, name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def header(title: str) -> None:
    print(f"\n{title}")


# --- 1 · Services ---------------------------------------------------------------


def check_services() -> dict[str, bool]:
    header("1. Services")
    up = {}
    try:
        v = requests.get(f"{OLLAMA_URL}/api/version", timeout=5).json()["version"]
        up["ollama"] = check("services", "Ollama reachable", True, f"version {v}")
    except Exception as exc:
        up["ollama"] = check("services", "Ollama reachable", False, f"{exc}; start Ollama")
    try:
        v = requests.get(f"{cfg.QDRANT_URL}/", timeout=5).json()["version"]
        up["qdrant"] = check("services", "Qdrant reachable", True, f"version {v}")
    except Exception as exc:
        up["qdrant"] = check("services", "Qdrant reachable", False, f"{exc}; run: docker compose up -d qdrant")
    try:
        import psycopg

        with psycopg.connect(cfg.DATABASE_URL, connect_timeout=5) as conn:
            v = conn.execute("show server_version").fetchone()[0]
        up["postgres"] = check("services", "PostgreSQL reachable", True, f"version {v}")
    except Exception as exc:
        up["postgres"] = check("services", "PostgreSQL reachable", False, f"{exc}; run: docker compose up -d postgres")
    return up


# --- 2 · Models -----------------------------------------------------------------


def check_models() -> None:
    header("2. Models")
    names = {m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()["models"]}
    for model in (cfg.LLM_MODEL, "qwen3-embedding:4b"):
        check("models", f"{model} installed", model in names, "" if model in names else f"run: ollama pull {model}")


# --- 3 · Data on disk -------------------------------------------------------------


def check_data() -> int:
    header("3. Data on disk")
    pdfs = len(list(PDF_DIR.glob("*.pdf")))
    parsed = len(list((PARSED_DIR / "docling_rich").glob("*.json")))
    chunk_files = sorted(CHUNKS_DIR.glob("*.jsonl"))
    n_chunks = sum(len(f.read_text().splitlines()) for f in chunk_files)
    cache = len(list((EMBED_CACHE_DIR / STRATEGY).glob("*.npz")))
    figures = len(list(FIGURES_DIR.rglob("*.png")))
    check("data", "PDFs downloaded", pdfs > 0, f"{pdfs} PDFs")
    check("data", "every PDF parsed (Docling rich)", parsed == pdfs and pdfs > 0, f"{parsed}/{pdfs}")
    check("data", "every parsed paper chunked (S3)", len(chunk_files) == parsed and parsed > 0, f"{len(chunk_files)} papers, {n_chunks} chunks")
    check("data", "embedding cache per paper", cache == len(chunk_files), f"{cache}/{len(chunk_files)}")
    check("data", "figure crops saved", figures > 0, f"{figures} PNGs")
    # Ready uploads live in data/uploads/<id>/ and are in the same Qdrant collection.
    from arxiv_rag.ingest.uploads import paths_for, ready_uploads

    upload_chunks = sum(
        len(paths_for(u["paper_id"]).chunks.read_text().splitlines())
        for u in ready_uploads() if paths_for(u["paper_id"]).chunks.exists()
    )
    return n_chunks + upload_chunks


# --- 4 · Qdrant ---------------------------------------------------------------------


def check_qdrant(n_chunks: int) -> None:
    header("4. Qdrant collection")
    from qdrant_client import QdrantClient

    client = QdrantClient(url=cfg.QDRANT_URL)
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    target = aliases.get(ALIAS)
    expected = collection_name(STRATEGY)
    check("qdrant", f"alias '{ALIAS}' points at the working collection", target == expected, f"-> {target}")
    if not target:
        return
    info = client.get_collection(ALIAS)
    check("qdrant", "collection status green", info.status.value == "green", info.status.value)
    check("qdrant", "point count matches chunks on disk (arXiv + ready uploads)", info.points_count == n_chunks,
          f"{info.points_count} points vs {n_chunks} chunks")
    dense = info.config.params.vectors.get(DENSE)
    check("qdrant", f"'{DENSE}' vector: {DENSE_DIM} dims, cosine",
          bool(dense) and dense.size == DENSE_DIM and dense.distance.value == "Cosine",
          f"{dense.size} dims, {dense.distance.value}" if dense else "missing")
    sparse = (info.config.params.sparse_vectors or {}).get(SPARSE)
    check("qdrant", f"'{SPARSE}' sparse vector with IDF", bool(sparse) and sparse.modifier.value == "idf",
          sparse.modifier.value if sparse else "missing")
    missing = sorted(set(PAYLOAD_INDEXES) - set(info.payload_schema))
    check("qdrant", "all payload indexes present", not missing, f"missing: {missing}" if missing else f"{len(PAYLOAD_INDEXES)} indexes")


# --- 5 · Embedding --------------------------------------------------------------------


def check_embedding() -> None:
    header("5. Query embedding")
    start = time.perf_counter()
    vec = embed_queries(["test question about retrieval"])[0]
    secs = time.perf_counter() - start
    check("embedding", f"vector has {DENSE_DIM} dims", vec.shape == (DENSE_DIM,), str(vec.shape))
    norm = float(np.linalg.norm(vec))
    check("embedding", "vector is normalised", abs(norm - 1.0) < 1e-3, f"norm {norm:.4f}")
    check("embedding", "query embedding is fast (model resident)", secs < 3.0, f"{secs:.2f} s")


# --- 6 · Search -------------------------------------------------------------------------


def check_search() -> None:
    header("6. Hybrid search")
    from qdrant_client import QdrantClient

    from arxiv_rag.index.search import hybrid_search

    client = QdrantClient(url=cfg.QDRANT_URL)
    for question, paper in SEARCH_CASES:
        start = time.perf_counter()
        cands = hybrid_search(client, question)
        secs = time.perf_counter() - start
        top5 = [c.payload["paper_id"] for c in cands[:5]]
        check("search", f"finds {paper} in top 5: '{question[:50]}...'", paper in top5,
              f"{len(cands)} candidates, {secs:.2f} s, top ranks {cands[0].ranks if cands else '-'}")


# --- 9 · Uploads -------------------------------------------------------------------------


def check_uploads() -> None:
    header("9. Uploads")
    import redis
    from qdrant_client import QdrantClient
    from qdrant_client import models as qm

    from arxiv_rag.ingest import jobs
    from arxiv_rag.ingest.uploads import QUEUE_NAME, paths_for, ready_uploads

    try:
        conn = redis.Redis.from_url(cfg.REDIS_URL, socket_timeout=5)
        conn.ping()
        check("uploads", "Redis reachable", True, cfg.REDIS_URL)
    except Exception as exc:
        check("uploads", "Redis reachable", False, f"{exc}; run: docker compose up -d redis")
        return
    from rq import Worker

    workers = [w for w in Worker.all(connection=conn) if QUEUE_NAME in w.queue_names()]
    # informational: a missing worker only delays uploads, it doesn't break chat
    print(f"  [INFO] ingest workers running: {len(workers)}" + ("" if workers else "  (start: uv run scripts/ingest_worker.py)"))
    rows = {r["paper_id"]: r for r in jobs.list_all()}
    ready = {u["paper_id"] for u in ready_uploads()}
    client = QdrantClient(url=cfg.QDRANT_URL)
    up_filter = qm.Filter(must=[qm.FieldCondition(key="source", match=qm.MatchValue(value="upload"))])
    in_qdrant: set[str] = set()
    offset = None
    while True:
        pts, offset = client.scroll(ALIAS, scroll_filter=up_filter, limit=1000, offset=offset,
                                    with_payload=["paper_id"], with_vectors=False)
        in_qdrant.update(p.payload["paper_id"] for p in pts)
        if offset is None:
            break
    bad_rows = sorted(p for p in ready if rows.get(p, {}).get("status") != "ready")
    check("uploads", "every ready upload has a 'ready' job row", not bad_rows, f"{len(ready)} ready" + (f", bad: {bad_rows}" if bad_rows else ""))
    missing_files = sorted(p for p in ready if not (paths_for(p).chunks.exists() and paths_for(p).parsed.exists()))
    check("uploads", "every ready upload has its parsed + chunk files", not missing_files, f"missing: {missing_files}" if missing_files else "")
    missing_pts = sorted(ready - in_qdrant)
    check("uploads", "every ready upload is in Qdrant", not missing_pts, f"missing: {missing_pts}" if missing_pts else "")
    orphans = sorted(in_qdrant - ready)
    check("uploads", "no upload points without a ready upload (deletes are complete)", not orphans,
          f"orphans: {orphans}" if orphans else "")


# --- 7 · Answers end to end -----------------------------------------------------------------


def check_answers() -> None:
    header("7. Answers end to end (gemma4:12b)")
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.postgres import PostgresSaver

    from arxiv_rag.query.graph import build_graph

    with PostgresSaver.from_conn_string(cfg.DATABASE_URL) as saver:
        saver.setup()
        app = build_graph().compile(checkpointer=saver)
        threads: list[str] = []

        def run(question: str, thread: str | None = None) -> tuple[dict, float]:
            thread = thread or f"check-{uuid.uuid4().hex[:8]}"
            threads.append(thread)
            start = time.perf_counter()
            # Answer cache off: these checks test the pipeline itself (the cache has scripts/check_cache.py).
            app.invoke({"messages": [HumanMessage(question)]},
                       {"configurable": {"thread_id": thread, "settings_overrides": {"answer_cache_enabled": False}}})
            return app.get_state({"configurable": {"thread_id": thread}}).values, time.perf_counter() - start

        try:
            # a) answer with valid citations from the right paper
            s, secs = run("How does ENCORE keep the user's query private?")
            ns = {c["n"] for c in s.get("context", [])}
            cited_ok = all(src["n"] in ns for src in s.get("sources", []))
            check("answers", "answers a paper question", s.get("status") == "answered", f"{secs:.1f} s")
            check("answers", "cites the right paper", "2612.03596v1" in {x["paper_id"] for x in s.get("sources", [])},
                  f"{len(s.get('sources', []))} sources cited")
            check("answers", "every citation points to a real source", cited_ok and bool(s.get("sources")))

            # b) follow-up in the same chat
            thread = threads[-1]
            s2, secs = run("Does it work for images too?", thread)
            check("answers", "follow-up is rewritten as a standalone question", "ENCORE" in (s2.get("standalone_query") or ""),
                  f"understood as: {s2.get('standalone_query')!r}, {secs:.1f} s")
            check("answers", "chat history saved (4 messages)", len(s2.get("messages", [])) == 4, f"{len(s2.get('messages', []))} messages")

            # c) figure question retrieves the figure chunk
            s3, secs = run("What does Figure 4 of PharmkGPT show about exact-source recall?")
            figs = [c for c in s3.get("context", []) if c.get("chunk_type") == "figure" and c.get("image_path")]
            check("answers", "figure question puts a figure chunk in context", bool(figs),
                  f"{figs[0]['image_path'] if figs else 'none'}, {secs:.1f} s")

            # d) out-of-scope question is refused
            s4, secs = run("What is the population of Canada?")
            check("answers", "out-of-scope question is refused", s4.get("status") in ("not_in_papers", "no_results", "below_threshold"),
                  f"status {s4.get('status')}, {secs:.1f} s")

            # e) no chunk text saved in the chat state
            leaked = any("text" in c for c in s.get("context", []) + s.get("candidates", []))
            check("answers", "no chunk text stored in Postgres state", not leaked)
            # f) a full trace was stored for the question
            from arxiv_rag.query import tracing

            tr = tracing.get(s["trace_id"]) if s.get("trace_id") else None
            complete = bool(tr) and all(tr.get(k) for k in ("hints", "legs", "fused", "context", "prompt", "answer", "timings"))
            check("answers", "full trace stored (legs, fusion, context, prompt, answer)", complete,
                  f"legs: {list(tr['legs']) if tr else '-'}")

            # g) the question ran with the active saved settings
            from arxiv_rag.query import settings as rag_settings

            active = rag_settings.load_active()["_version"]
            used = (tr or {}).get("settings", {}).get("_version")
            check("answers", "question used the active saved settings", used == active, f"version {used} (active {active})")

            # h) the reranker ran (when enabled) and on the GPU
            if (tr or {}).get("settings", {}).get("reranker_enabled"):
                rr = tr.get("rerank") or []
                device = rr[0].get("device") if rr else None
                check("answers", "reranker scored the top candidates", bool(rr) and all("rerank_score" in r for r in rr),
                      f"{len(rr)} candidates, best {rr[0]['rerank_score'] if rr else '-'}")
                check("answers", "reranker runs on the GPU", device == "cuda",
                      f"device {device}" + ("" if device == "cuda" else "; GPU full? (another app instance loaded it)"))
        finally:
            for t in threads:
                saver.delete_thread(t)
            try:
                from arxiv_rag.query import tracing

                with tracing.pool().connection() as conn:
                    conn.execute("delete from query_traces where thread_id = any(%s)", (threads,))
            except Exception:
                pass


# --- 8 · GPU ---------------------------------------------------------------------------------


def check_gpu() -> None:
    header("8. GPU residency")
    loaded = {m["name"]: m for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=10).json()["models"]}
    m = loaded.get(cfg.LLM_MODEL)
    detail = f"context {m.get('context_length')}" if m else "not loaded"
    check("gpu", f"{cfg.LLM_MODEL} loaded on GPU", bool(m) and m.get("size_vram", 0) > 0, detail)
    e = loaded.get("qwen3-embedding:4b")
    check("gpu", "qwen3-embedding:4b loaded on CPU for queries (leaves GPU room for the reranker)",
          bool(e) and e.get("size_vram", 0) == 0, "on CPU" if e and e.get("size_vram", 0) == 0 else "on GPU" if e else "not loaded")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the LLM answer checks and GPU check")
    args = ap.parse_args()

    start = time.perf_counter()
    up = check_services()
    if up.get("ollama"):
        check_models()
    n_chunks = check_data()
    if up.get("qdrant"):
        check_qdrant(n_chunks)
    if up.get("ollama"):
        check_embedding()
    if up.get("ollama") and up.get("qdrant"):
        check_search()
    if up.get("qdrant") and up.get("postgres"):
        check_uploads()
    if not args.quick and all(up.values()):
        check_answers()
        check_gpu()

    failed = [r for r in results if not r[2]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed in {time.perf_counter() - start:.0f} s")
    if failed:
        print("Failed:")
        for section, name, _, detail in failed:
            print(f"  - [{section}] {name}" + (f": {detail}" if detail else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
