"""One ingest pipeline for every PDF: the arXiv corpus (batch scripts) and user uploads.

pipeline.py   parse_one / chunk_one / index_one / ingest_one (the shared per-paper core)
checks.py     upload limits: %PDF header, 50 MB, 100 pages, SHA-256 identity
metadata.py   title + authors for uploads (PDF metadata, first page, optional gemma4:12b)
jobs.py       ingest_jobs table in PostgreSQL (status, step, timings, error)
uploads.py    submit / run_job (RQ) / edit / delete for uploaded PDFs
cache_contract.py  Redis keys shared with the answer cache (index:version, paper:<id>:keys)
"""

from .pipeline import (
    IngestPaths,
    IngestResult,
    chunk_one,
    index_one,
    ingest_one,
    parse_one,
)

__all__ = ["IngestPaths", "IngestResult", "chunk_one", "index_one", "ingest_one", "parse_one"]
