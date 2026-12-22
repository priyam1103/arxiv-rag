"""Chunk every parsed paper with one or more strategies.

Usage:
    uv run scripts/run_chunking.py                       # S1, S2, S3 at 512 tokens
    uv run scripts/run_chunking.py --strategy s3_structure --max-tokens 256

Reads data/parsed/<parser>/<id>.json and writes
data/chunks/<strategy>_<max_tokens>/<id>.jsonl (one Chunk per line).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from arxiv_rag import DATA_DIR, METADATA_PATH, PARSED_DIR
from arxiv_rag.chunking import STRATEGIES, PaperMeta
from arxiv_rag.ingest import chunk_one
from arxiv_rag.parsing import ParsedDoc

CHUNKS_DIR = DATA_DIR / "chunks"


def load_meta() -> dict[str, PaperMeta]:
    metas = {}
    for line in METADATA_PATH.read_text().splitlines():
        r = json.loads(line)
        metas[r["id"]] = PaperMeta(r["id"], r["title"], r["authors"], r["categories"], r["published"])
    return metas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--parser", default="docling_rich")
    args = ap.parse_args()

    metas = load_meta()
    docs = [ParsedDoc.load(p) for p in sorted((PARSED_DIR / args.parser).glob("*.json"))]
    names = list(STRATEGIES) if args.strategy == "all" else [args.strategy]

    for name in names:
        out_dir = CHUNKS_DIR / f"{name}_{args.max_tokens}"
        start = time.perf_counter()
        counts, tokens = [], []
        for doc in docs:
            chunks = chunk_one(doc, metas[doc.paper_id], strategy=name, max_tokens=args.max_tokens,
                               out=out_dir / f"{doc.paper_id}.jsonl")
            counts.append(len(chunks))
            tokens.extend(c.token_count for c in chunks)
        print(
            f"{out_dir.name:<22} {len(docs)} papers  {sum(counts):>5} chunks  "
            f"{statistics.median(counts):>4.0f}/paper  median {statistics.median(tokens):>4.0f} tokens  "
            f"max {max(tokens):>4}  ({time.perf_counter() - start:.0f} s)"
        )


if __name__ == "__main__":
    main()
