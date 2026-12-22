"""The per-paper ingest core, shared by the batch scripts and PDF uploads.

    parse_one   PDF -> ParsedDoc (Docling rich: layout, tables, LaTeX, figure crops, OCR fallback)
    chunk_one   ParsedDoc + PaperMeta -> Chunks (S3 structure-aware at 512 tokens by default)
    index_one   Chunks -> dense (qwen3-embedding:4b, disk-cached) + BM25 vectors -> Qdrant upsert
    ingest_one  all three in a row for one PDF

scripts/run_parsers.py, run_chunking.py and index_chunks.py call the step functions in
their loops; uploads call ingest_one. Both therefore produce identical chunks and points.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from arxiv_rag.chunking import STRATEGIES, Chunk, PaperMeta, write_jsonl
from arxiv_rag.parsing import ParsedDoc, Parser, get_parser

DEFAULT_PARSER = "docling_rich"
DEFAULT_STRATEGY = "s3_structure"
DEFAULT_MAX_TOKENS = 512


class ParseTimeout(RuntimeError):
    pass


# --- 1 · Parse ------------------------------------------------------------------------


def parse_one(pdf_path: Path, paper_id: str, *, parser: Parser | str = DEFAULT_PARSER, out: Path | None = None) -> ParsedDoc:
    """Parse in this process (models stay loaded between calls when `parser` is reused)."""
    if isinstance(parser, str):
        parser = get_parser(parser)
    doc = parser.parse(pdf_path, paper_id)
    if out is not None:
        doc.save(out)
    return doc


def parse_in_subprocess(
    pdf_path: Path,
    paper_id: str,
    out: Path,
    *,
    parser: str = DEFAULT_PARSER,
    timeout: float = 900,
    device: str = "auto",
) -> ParsedDoc:
    """parse_one in a child process with a hard timeout (the whole process group is killed).

    device: "gpu", "cpu" or "auto" (GPU only if at least MIN_FREE_GPU_MB are free, because
    gemma4:12b and the reranker usually fill the 12 GB card). Models are freed when the
    child exits, so nothing stays resident on the GPU after an upload.
    """
    env = dict(os.environ)
    if device == "cpu" or (device == "auto" and free_gpu_mb() < MIN_FREE_GPU_MB):
        env["CUDA_VISIBLE_DEVICES"] = ""
    out.unlink(missing_ok=True)  # never mistake an earlier attempt's output for this one
    cmd = [sys.executable, "-m", "arxiv_rag.ingest.parse_cli", str(pdf_path), paper_id, str(out), "--parser", parser]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise ParseTimeout(f"parsing took longer than {timeout:.0f} s and was stopped") from None
    if proc.returncode != 0 or not out.exists():
        tail = "\n".join(output.strip().splitlines()[-5:])
        raise RuntimeError(f"parser process failed (exit {proc.returncode}): {tail}")
    return ParsedDoc.load(out)


MIN_FREE_GPU_MB = 3000


def free_gpu_mb() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return int(out.split()[0])
    except Exception:
        return 0


# --- 2 · Chunk ------------------------------------------------------------------------


def chunk_one(
    doc: ParsedDoc,
    meta: PaperMeta,
    *,
    strategy: str = DEFAULT_STRATEGY,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    out: Path | None = None,
) -> list[Chunk]:
    chunks = STRATEGIES[strategy](doc, meta, max_tokens=max_tokens)
    if out is not None:
        write_jsonl(chunks, out)
    return chunks


# --- 3 · Embed + index ----------------------------------------------------------------------


@dataclass
class IndexStats:
    chunks: int = 0
    embedded: int = 0
    reused: int = 0
    seconds: dict[str, float] = field(default_factory=lambda: {"dense": 0.0, "bm25": 0.0, "upsert": 0.0})


def index_one(
    client,
    collection: str,
    chunks: list[Chunk],
    parsed: ParsedDoc,
    *,
    cache_file: Path,
    primary_category: str | None,
    parser: str = DEFAULT_PARSER,
    batch: int = 64,
    embed_options: dict | None = None,
    extra_payload: dict | None = None,
) -> IndexStats:
    """Embed one paper's chunks and make Qdrant mirror them exactly.

    Dense vectors are reused from `cache_file` when the text is unchanged. Points of this
    paper that are not in `chunks` (an earlier chunking) are deleted.
    embed_options: passed to embed_dense (e.g. num_gpu=0 to embed on the CPU).
    extra_payload: merged into every point's payload (uploads: source, arxiv_id).
    """
    from qdrant_client import models as qm

    from arxiv_rag.index import DENSE, SPARSE, build_payload, point_id
    from arxiv_rag.index.embed import (
        embed_dense,
        embed_sparse,
        load_cache,
        save_cache,
        text_hash,
    )

    stats = IndexStats(chunks=len(chunks))
    pid = parsed.paper_id
    texts = [c.embed_text for c in chunks]
    hashes = [text_hash(t) for t in texts]

    # dense: reuse cached vectors whose text is unchanged, embed the rest
    t0 = time.perf_counter()
    cache = load_cache(cache_file)
    missing = [i for i, h in enumerate(hashes) if h not in cache]
    if missing:
        new = embed_dense([texts[i] for i in missing], **(embed_options or {}))
        cache.update({hashes[i]: v for i, v in zip(missing, new)})
    dense = np.stack([cache[h] for h in hashes]) if hashes else np.zeros((0, 0), dtype=np.float32)
    if hashes:
        save_cache(cache_file, hashes, dense)
    stats.embedded = len(missing)
    stats.reused = len(chunks) - len(missing)
    stats.seconds["dense"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse = embed_sparse(texts)
    stats.seconds["bm25"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    points = []
    for c, d, (si, sv) in zip(chunks, dense, sparse):
        payload = build_payload(c, primary_category=primary_category, parser=parser, page_sources=parsed.page_sources)
        if extra_payload:
            payload.update(extra_payload)
        points.append(
            qm.PointStruct(
                id=point_id(c.chunk_id),
                vector={DENSE: d.tolist(), SPARSE: qm.SparseVector(indices=si, values=sv)},
                payload=payload,
            )
        )
    for i in range(0, len(points), batch):
        client.upsert(collection_name=collection, points=points[i : i + batch], wait=True)
    # remove points left over from an earlier chunking of this paper
    client.delete(
        collection_name=collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must=[qm.FieldCondition(key="paper_id", match=qm.MatchValue(value=pid))],
                must_not=[qm.FieldCondition(key="chunk_id", match=qm.MatchAny(any=[c.chunk_id for c in chunks]))],
            )
        ),
        wait=True,
    )
    stats.seconds["upsert"] = time.perf_counter() - t0
    return stats


# --- All three -------------------------------------------------------------------------------


@dataclass
class IngestPaths:
    """Where one paper's intermediate files go."""

    parsed: Path
    chunks: Path
    embeddings: Path


@dataclass
class IngestResult:
    parsed: ParsedDoc
    meta: PaperMeta
    chunks: list[Chunk]
    index: IndexStats
    timings: dict[str, float]


def ingest_one(
    pdf_path: Path,
    meta: PaperMeta | Callable[[ParsedDoc], PaperMeta],
    *,
    paths: IngestPaths,
    client,
    collection: str,
    parser: str = DEFAULT_PARSER,
    strategy: str = DEFAULT_STRATEGY,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    primary_category: str | None = None,
    parse_timeout: float | None = None,
    parse_device: str = "auto",
    embed_options: dict | None = None,
    extra_payload: dict | None = None,
    on_step: Callable[[str], None] | None = None,
) -> IngestResult:
    """Parse, chunk, embed and index one PDF with the same code as the arXiv corpus.

    meta: the paper's metadata, or a function that builds it from the parsed document
          (uploads read the title from the first page after parsing).
    parse_timeout: if set, parsing runs in a child process that is killed after this many
          seconds; if None, it runs in this process.
    on_step: called with "parsing", "chunking", "embedding" as each step starts.
    """
    step = on_step or (lambda _s: None)
    timings: dict[str, float] = {}
    paper_id = meta.paper_id if isinstance(meta, PaperMeta) else paths.parsed.stem

    step("parsing")
    t0 = time.perf_counter()
    if parse_timeout:
        doc = parse_in_subprocess(pdf_path, paper_id, paths.parsed, parser=parser, timeout=parse_timeout, device=parse_device)
    else:
        doc = parse_one(pdf_path, paper_id, parser=parser, out=paths.parsed)
    if doc.errors and not doc.markdown:
        raise RuntimeError(f"parsing failed: {doc.errors[0]}")
    timings["parse"] = time.perf_counter() - t0

    step("chunking")
    t0 = time.perf_counter()
    paper_meta = meta if isinstance(meta, PaperMeta) else meta(doc)
    timings["metadata"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    chunks = chunk_one(doc, paper_meta, strategy=strategy, max_tokens=max_tokens, out=paths.chunks)
    if not chunks:
        raise RuntimeError("no text could be extracted from this PDF")
    timings["chunk"] = time.perf_counter() - t0

    step("embedding")
    t0 = time.perf_counter()
    stats = index_one(
        client, collection, chunks, doc,
        cache_file=paths.embeddings, primary_category=primary_category, parser=parser,
        embed_options=embed_options, extra_payload=extra_payload,
    )
    timings["embed_index"] = time.perf_counter() - t0
    return IngestResult(parsed=doc, meta=paper_meta, chunks=chunks, index=stats, timings=timings)
