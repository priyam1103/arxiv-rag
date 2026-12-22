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

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from arxiv_rag import METADATA_PATH, PARSED_DIR
from arxiv_rag.chunking import read_jsonl
from arxiv_rag.index import DENSE, SPARSE, build_payload, collection_name, create_collection, point_alias_to, point_id
from arxiv_rag.index.embed import cache_path, embed_dense, embed_sparse, load_cache, save_cache, text_hash
from arxiv_rag.parsing import ParsedDoc

from run_chunking import CHUNKS_DIR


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
        texts = [c.embed_text for c in chunks]
        hashes = [text_hash(t) for t in texts]

        # dense: reuse cached vectors whose text is unchanged, embed the rest
        t0 = time.perf_counter()
        cache = load_cache(cache_path(args.strategy, pid))
        missing = [i for i, h in enumerate(hashes) if h not in cache]
        if missing:
            new = embed_dense([texts[i] for i in missing])
            cache.update({hashes[i]: v for i, v in zip(missing, new)})
        dense = np.stack([cache[h] for h in hashes])
        save_cache(cache_path(args.strategy, pid), hashes, dense)
        embedded += len(missing)
        reused += len(chunks) - len(missing)
        t_dense += time.perf_counter() - t0

        t0 = time.perf_counter()
        sparse = embed_sparse(texts)
        t_sparse += time.perf_counter() - t0

        t0 = time.perf_counter()
        points = [
            qm.PointStruct(
                id=point_id(c.chunk_id),
                vector={DENSE: d.tolist(), SPARSE: qm.SparseVector(indices=si, values=sv)},
                payload=build_payload(
                    c,
                    primary_category=meta[pid].get("primary_category"),
                    parser=args.parser,
                    page_sources=parsed.page_sources,
                ),
            )
            for c, d, (si, sv) in zip(chunks, dense, sparse)
        ]
        for i in range(0, len(points), args.batch):
            client.upsert(collection_name=name, points=points[i : i + args.batch], wait=True)
        # remove points left over from an earlier chunking of this paper
        client.delete(
            collection_name=name,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="paper_id", match=qm.MatchValue(value=pid))],
                    must_not=[qm.FieldCondition(key="chunk_id", match=qm.MatchAny(any=[c.chunk_id for c in chunks]))],
                )
            ),
            wait=True,
        )
        t_upsert += time.perf_counter() - t0
        total += len(chunks)
        print(f"[{n:>3}/{len(files)}] {pid}  {len(chunks):>4} chunks  ({len(missing)} embedded)")

    if not args.no_alias:
        point_alias_to(client, name)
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
