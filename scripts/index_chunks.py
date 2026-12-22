"""Embed chunks and load them into Qdrant.

Usage:
    uv run scripts/index_chunks.py                         # S3 chunks -> working collection
    uv run scripts/index_chunks.py --strategy s2_recursive_512
    uv run scripts/index_chunks.py --recreate              # drop and rebuild the collection

Per paper: dense vectors (qwen3-embedding:4b via Ollama, cached on disk by text hash),
BM25 sparse vectors (FastEmbed), payload, then upsert. Points for chunks that no longer
exist for that paper are deleted, so the collection always mirrors data/chunks/.
The alias `arxiv_chunks` is pointed at the collection unless --no-alias is given.
"""

from __future__ import annotations

import argparse
import json
import time

from qdrant_client import QdrantClient
from run_chunking import CHUNKS_DIR

from arxiv_rag import METADATA_PATH, PARSED_DIR
from arxiv_rag.chunking import read_jsonl
from arxiv_rag.index import collection_name, create_collection, point_alias_to
from arxiv_rag.index.embed import cache_path
from arxiv_rag.ingest import index_one
from arxiv_rag.ingest.cache_contract import bump_index_version
from arxiv_rag.parsing import ParsedDoc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default="s3_structure_512", help="folder name under data/chunks/")
    ap.add_argument("--parser", default="docling_rich")
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--no-alias", action="store_true")
    ap.add_argument("--batch", type=int, default=64, help="points per upsert")
    args = ap.parse_args()

    client = QdrantClient(url=args.url)
    name = collection_name(args.strategy)
    create_collection(client, name, recreate=args.recreate)
    meta = {r["id"]: r for r in map(json.loads, METADATA_PATH.read_text().splitlines())}

    files = sorted((CHUNKS_DIR / args.strategy).glob("*.jsonl"))
    t_dense = t_sparse = t_upsert = 0.0
    embedded = reused = total = 0
    start = time.perf_counter()
    for n, f in enumerate(files, start=1):
        chunks = read_jsonl(f)
        pid = f.stem
        parsed = ParsedDoc.load(PARSED_DIR / args.parser / f"{pid}.json")
        stats = index_one(
            client, name, chunks, parsed,
            cache_file=cache_path(args.strategy, pid),
            primary_category=meta[pid].get("primary_category"),
            parser=args.parser,
            batch=args.batch,
        )
        t_dense += stats.seconds["dense"]
        t_sparse += stats.seconds["bm25"]
        t_upsert += stats.seconds["upsert"]
        embedded += stats.embedded
        reused += stats.reused
        total += len(chunks)
        print(f"[{n:>3}/{len(files)}] {pid}  {len(chunks):>4} chunks  ({stats.embedded} embedded)")

    if not args.no_alias:
        point_alias_to(client, name)
        bump_index_version()  # cached answers were made from the old index (no-op if Redis is down)
    elapsed = time.perf_counter() - start
    info = client.get_collection(name)
    print(
        f"\n{name}: {info.points_count} points, status {info.status.value}\n"
        f"chunks {total} (embedded {embedded}, reused from cache {reused})\n"
        f"time: dense {t_dense:.0f} s, bm25 {t_sparse:.0f} s, upsert {t_upsert:.0f} s, total {elapsed:.0f} s"
        + (f"  ({embedded / t_dense:.1f} chunks/s embedding)" if embedded and t_dense else "")
    )


if __name__ == "__main__":
    main()
