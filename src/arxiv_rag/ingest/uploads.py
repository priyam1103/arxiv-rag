"""User-uploaded PDFs: accept, queue, ingest (in the RQ worker), edit, delete.

Files of one upload live together under data/uploads/<paper_id>/:
    source.pdf     the uploaded file
    parsed.json    ParsedDoc (Docling rich)
    chunks.jsonl   S3 chunks at 512 tokens
    embeddings.npz dense-vector cache (same format as data/embeddings/)
    meta.json      title/authors, written when the upload is ready (read by query/papers.py)
Figure crops go to data/figures/<paper_id>/ like the arXiv papers'.
Kept apart from data/parsed and data/chunks so the batch scripts never see uploads.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from functools import lru_cache
from pathlib import Path

import redis

from arxiv_rag import DATA_DIR, FIGURES_DIR
from arxiv_rag.chunking import PaperMeta, read_jsonl, write_jsonl
from arxiv_rag.parsing import ParsedDoc
from arxiv_rag.query.config import QDRANT_URL, REDIS_URL

from . import cache_contract, jobs
from .checks import UploadRejected, corpus_hashes, sha256, upload_paper_id, validate_pdf
from .metadata import guess_metadata
from .pipeline import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_STRATEGY,
    IngestPaths,
    index_one,
    ingest_one,
)

log = logging.getLogger(__name__)

UPLOADS_DIR = DATA_DIR / "uploads"
QUEUE_NAME = "ingest"
PARSE_TIMEOUT = float(os.environ.get("UPLOAD_PARSE_TIMEOUT", "900"))  # seconds, whole PDF
PARSE_DEVICE = os.environ.get("UPLOAD_PARSE_DEVICE", "auto")  # auto | gpu | cpu
USE_LLM_METADATA = os.environ.get("UPLOAD_LLM_METADATA", "1") != "0"
# Embed upload chunks on the CPU with the same Ollama settings as query embeddings, so the
# already-loaded CPU copy of qwen3-embedding:4b is reused: no GPU memory, no model reload.
# S3 chunks are at most 512 tokens, which fits the 512-token context.
EMBED_OPTIONS = {"num_ctx": 512, "num_gpu": 0, "keep_alive": "30m", "batch_size": 8}


def paper_dir(paper_id: str) -> Path:
    return UPLOADS_DIR / paper_id


def paths_for(paper_id: str) -> IngestPaths:
    d = paper_dir(paper_id)
    return IngestPaths(parsed=d / "parsed.json", chunks=d / "chunks.jsonl", embeddings=d / "embeddings.npz")


def collection() -> str:
    from arxiv_rag.index import ALIAS

    return ALIAS  # upserts and deletes through the alias land in the active collection


@lru_cache(maxsize=1)
def qdrant():
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL)


def queue():
    from rq import Queue

    return Queue(QUEUE_NAME, connection=redis.Redis.from_url(REDIS_URL))


# --- Submit ---------------------------------------------------------------------------


def submit(data: bytes, filename: str) -> dict:
    """Check the file, store it and queue the ingest job. Returns the job row.
    Raises UploadRejected (message is for the user)."""
    pages = validate_pdf(data)
    digest = sha256(data)
    if digest in corpus_hashes():
        raise UploadRejected(f"this file is already in the corpus as arXiv paper {corpus_hashes()[digest]}")
    existing = jobs.by_sha(digest)
    if existing:
        if existing["status"] == "failed":
            return retry(existing["paper_id"])
        raise UploadRejected(f"this file was already uploaded as “{existing['title'] or existing['filename']}” ({existing['status']})")

    paper_id = upload_paper_id(digest)
    d = paper_dir(paper_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "source.pdf").write_bytes(data)
    row = jobs.create(paper_id, digest, Path(filename).name, len(data), pages)
    if row is None:  # lost a race with an identical upload
        raise UploadRejected("this file was already uploaded")
    return _enqueue(paper_id)


def _enqueue(paper_id: str) -> dict:
    job = queue().enqueue(
        "arxiv_rag.ingest.uploads.run_job", paper_id,
        job_timeout=int(PARSE_TIMEOUT + 1800), result_ttl=3600, failure_ttl=86400,
        description=f"ingest {paper_id}",
    )
    jobs.update(paper_id, rq_job_id=job.id)
    return jobs.get(paper_id)


def retry(paper_id: str) -> dict:
    row = jobs.get(paper_id)
    if row is None or row["status"] != "failed":
        raise UploadRejected("only failed uploads can be retried")
    jobs.set_status(paper_id, "queued", "waiting for the worker", error=None)
    return _enqueue(paper_id)


# --- The job (runs in scripts/ingest_worker.py) --------------------------------------------


def run_job(paper_id: str) -> dict:
    row = jobs.get(paper_id)
    if row is None:
        return {"paper_id": paper_id, "skipped": "deleted before it ran"}
    start = time.perf_counter()
    pdf = paper_dir(paper_id) / "source.pdf"
    try:
        jobs.set_status(paper_id, "parsing", "checking the file")
        validate_pdf(pdf.read_bytes())
        _ensure_source_index()

        def on_step(step: str) -> None:
            label = {
                "parsing": "Docling: layout, tables, equations, figures (OCR where needed)",
                "chunking": "reading title/authors, then S3 chunking at 512 tokens",
                "embedding": "qwen3-embedding:4b (CPU) + BM25, upserting to Qdrant",
            }[step]
            jobs.set_status(paper_id, step, label)

        def build_meta(doc: ParsedDoc) -> PaperMeta:
            m = guess_metadata(pdf, doc, filename=row["filename"], use_llm=USE_LLM_METADATA)
            jobs.update(paper_id, title=m["title"], authors=m["authors"], metadata_source=m["source"], pages=doc.pages)
            return PaperMeta(paper_id, m["title"], m["authors"], [], None)

        result = ingest_one(
            pdf, build_meta,
            paths=paths_for(paper_id), client=qdrant(), collection=collection(),
            strategy=DEFAULT_STRATEGY, max_tokens=DEFAULT_MAX_TOKENS,
            parse_timeout=PARSE_TIMEOUT, parse_device=PARSE_DEVICE,
            embed_options=EMBED_OPTIONS,
            extra_payload=upload_payload(row["filename"]),
            on_step=on_step,
        )
        if jobs.get(paper_id) is None:  # deleted while running: undo
            _remove_everywhere(paper_id)
            return {"paper_id": paper_id, "skipped": "deleted while running"}
        write_meta(paper_id, result.meta.title, result.meta.authors)
        timings = {k: round(v, 2) for k, v in result.timings.items()}
        timings["total"] = round(time.perf_counter() - start, 2)
        if result.parsed.page_sources:
            timings["ocr_pages"] = len(result.parsed.page_sources)
        jobs.set_status(paper_id, "ready", None, chunks=len(result.chunks), pages=result.parsed.pages, timings=timings)
        cache_contract.paper_changed(paper_id, removed=False)
        return {"paper_id": paper_id, "chunks": len(result.chunks), "timings": timings}
    except Exception as exc:
        log.exception("ingest of %s failed", paper_id)
        _delete_points(paper_id)  # never leave half a paper searchable
        jobs.set_status(paper_id, "failed", None, error=f"{type(exc).__name__}: {exc}"[:2000],
                        timings={"total": round(time.perf_counter() - start, 2)})
        raise


def upload_payload(filename: str) -> dict:
    return {"source": "upload", "arxiv_id": "", "filename": filename}


def _ensure_source_index() -> None:
    from qdrant_client import models as qm

    info = qdrant().get_collection(collection())
    if "source" not in info.payload_schema:
        qdrant().create_payload_index(collection(), field_name="source", field_schema=qm.PayloadSchemaType.KEYWORD)


# --- Metadata file (read by query/papers.py) -------------------------------------------------


def write_meta(paper_id: str, title: str, authors: list[str]) -> None:
    path = paper_dir(paper_id) / "meta.json"
    path.write_text(json.dumps({"paper_id": paper_id, "title": title, "authors": authors}, ensure_ascii=False, indent=1))


def ready_uploads() -> list[dict]:
    """[{paper_id, title, authors}] for every upload that finished ingesting."""
    out = []
    for f in sorted(UPLOADS_DIR.glob("upload-*/meta.json")):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return out


# --- Edit ---------------------------------------------------------------------------------------


def edit_metadata(paper_id: str, title: str, authors: list[str]) -> None:
    """Change title/authors everywhere: job row, Qdrant payloads, chunks file, meta.json.
    (The embedded text keeps the old title prefix until the paper is re-ingested.)"""
    row = jobs.get(paper_id)
    if row is None or row["status"] != "ready":
        raise UploadRejected("only ready uploads can be edited")
    title = " ".join(title.split())
    authors = [" ".join(a.split()) for a in authors if a.strip()]
    if not title:
        raise UploadRejected("the title can't be empty")
    from qdrant_client import models as qm

    qdrant().set_payload(
        collection(), payload={"title": title, "authors": authors},
        points=qm.Filter(must=[qm.FieldCondition(key="paper_id", match=qm.MatchValue(value=paper_id))]),
        wait=True,
    )
    p = paths_for(paper_id).chunks
    if p.exists():
        chunks = read_jsonl(p)
        for c in chunks:
            c.title, c.authors = title, authors
        write_jsonl(chunks, p)
    write_meta(paper_id, title, authors)
    jobs.update(paper_id, title=title, authors=authors, metadata_source="edited")
    cache_contract.paper_changed(paper_id, removed=True)  # cached answers show the old title


# --- Delete -------------------------------------------------------------------------------------


def delete(paper_id: str) -> dict:
    """Remove an upload everywhere: Qdrant points, files under data/, job row, cached answers."""
    row = jobs.get(paper_id)
    if row and row["status"] in jobs.RUNNING:
        raise UploadRejected("this upload is being processed right now; delete it when it has finished")
    if row and row["status"] == "queued" and row.get("rq_job_id"):
        try:
            from rq.job import Job

            Job.fetch(row["rq_job_id"], connection=queue().connection).cancel()
        except Exception:
            pass  # already gone; run_job skips uploads whose row is missing anyway
    out = _remove_everywhere(paper_id)
    jobs.delete(paper_id)
    out.update(cache_contract.paper_changed(paper_id, removed=True))
    return out


def _delete_points(paper_id: str) -> None:
    from qdrant_client import models as qm

    try:
        qdrant().delete(
            collection(),
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="paper_id", match=qm.MatchValue(value=paper_id))])
            ),
            wait=True,
        )
    except Exception as exc:
        log.warning("could not delete Qdrant points of %s: %s", paper_id, exc)


def _remove_everywhere(paper_id: str) -> dict:
    if not paper_id.startswith("upload-"):
        raise ValueError(f"{paper_id} is not an upload")  # never touch arXiv papers
    _delete_points(paper_id)
    removed = []
    for d in (paper_dir(paper_id), FIGURES_DIR / paper_id):
        if d.exists():
            shutil.rmtree(d)
            removed.append(str(d))
    return {"paper_id": paper_id, "removed_dirs": removed}


# --- Re-index after a collection rebuild ----------------------------------------------------------


def reindex_ready(client=None, name: str | None = None) -> int:
    """Upsert every ready upload again from its saved chunks and cached vectors (no re-embedding).
    Needed after `index_chunks.py --recreate`, which only knows the arXiv papers."""
    n = 0
    for m in ready_uploads():
        pid = m["paper_id"]
        p = paths_for(pid)
        row = jobs.get(pid)
        if not (p.chunks.exists() and p.parsed.exists()):
            continue
        index_one(
            client or qdrant(), name or collection(), read_jsonl(p.chunks), ParsedDoc.load(p.parsed),
            cache_file=p.embeddings, primary_category=None, embed_options=EMBED_OPTIONS,
            extra_payload=upload_payload(row["filename"] if row else ""),
        )
        n += 1
    if n:
        cache_contract.bump_index_version()
    return n


def job_summary(row: dict) -> dict:
    """A JSON-friendly copy of a job row."""
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}


__all__ = [
    "UPLOADS_DIR", "UploadRejected", "delete", "edit_metadata", "ready_uploads", "reindex_ready",
    "retry", "run_job", "submit",
]
