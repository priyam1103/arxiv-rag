"""The one background worker that ingests uploaded PDFs (Redis + RQ, queue "ingest").

Usage:
    docker compose up -d redis qdrant postgres
    uv run scripts/ingest_worker.py              # keep running beside the Streamlit app
    uv run scripts/ingest_worker.py --burst      # process what is queued, then exit
    uv run scripts/ingest_worker.py --reindex    # re-upsert ready uploads (after index_chunks.py --recreate)

Each job parses in a child process (killed after UPLOAD_PARSE_TIMEOUT seconds, default 900),
so Docling's models leave memory as soon as a PDF is done. Jobs left half-done by a stopped
worker are marked failed on start (press Retry on the Upload page).
"""

from __future__ import annotations

import argparse
import logging

import redis
from rq import Worker

from arxiv_rag.ingest import jobs, uploads
from arxiv_rag.query.config import REDIS_URL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--burst", action="store_true", help="exit when the queue is empty")
    ap.add_argument("--reindex", action="store_true", help="re-upsert every ready upload, then exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.reindex:
        print(f"re-indexed {uploads.reindex_ready()} uploads")
        return
    conn = redis.Redis.from_url(REDIS_URL)
    running = [w.name for w in Worker.all(connection=conn) if uploads.QUEUE_NAME in w.queue_names()]
    if running:
        raise SystemExit(f"an ingest worker is already running ({running[0]}); only one may run (GPU)")
    stale = jobs.fail_interrupted()
    if stale:
        print(f"marked {stale} interrupted job(s) as failed")
    Worker([uploads.QUEUE_NAME], connection=conn, name=None).work(burst=args.burst, with_scheduler=False)


if __name__ == "__main__":
    main()
