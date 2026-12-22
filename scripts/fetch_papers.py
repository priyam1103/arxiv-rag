"""Fetch a sample of arXiv papers (metadata + PDFs) for parsing experiments.

Usage:
    uv run scripts/fetch_papers.py --max 50

Writes:
    data/raw/metadata.jsonl   one JSON object per paper
    data/raw/pdfs/<id>.pdf    the paper's PDF

Re-running is safe: papers whose PDF already exists are skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import arxiv
import requests

# On-topic for a RAG project: papers about retrieval-augmented generation in cs.CL / cs.IR.
DEFAULT_QUERY = '(cat:cs.CL OR cat:cs.IR) AND abs:"retrieval augmented generation"'

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PDF_DIR = DATA_DIR / "pdfs"
METADATA_PATH = DATA_DIR / "metadata.jsonl"

# arXiv asks for no more than one request every 3 seconds.
DELAY_SECONDS = 3.0
HEADERS = {"User-Agent": "arxiv-rag-learning-project/0.1"}


def to_record(result: arxiv.Result) -> dict:
    return {
        "id": result.get_short_id(),  # e.g. "2501.01234v2"
        "title": " ".join(result.title.split()),
        "authors": [a.name for a in result.authors],
        "abstract": " ".join(result.summary.split()),
        "primary_category": result.primary_category,
        "categories": result.categories,
        "published": result.published.isoformat(),
        "updated": result.updated.isoformat(),
        "pdf_url": result.pdf_url,
        "doi": result.doi,
        "journal_ref": result.journal_ref,
        "comment": result.comment,
    }


def download_pdf(url: str, dest: Path) -> int:
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError(f"not a PDF (content-type {resp.headers.get('content-type')})")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.rename(dest)
    return len(resp.content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max", type=int, default=50, help="number of papers to fetch")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="arXiv API search query")
    args = parser.parse_args()

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    client = arxiv.Client(page_size=min(args.max, 100), delay_seconds=DELAY_SECONDS)
    search = arxiv.Search(
        query=args.query,
        max_results=args.max,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    records: list[dict] = []
    for i, result in enumerate(client.results(search), start=1):
        rec = to_record(result)
        dest = PDF_DIR / f"{rec['id']}.pdf"
        if dest.exists():
            print(f"[{i:>3}] skip  {rec['id']}  (already downloaded)")
        else:
            try:
                size = download_pdf(rec["pdf_url"], dest)
                print(f"[{i:>3}] saved {rec['id']}  {size / 1e6:5.1f} MB  {rec['title'][:70]}")
            except Exception as exc:  # keep going; report at the end
                rec["download_error"] = str(exc)
                print(f"[{i:>3}] FAIL  {rec['id']}  {exc}")
            time.sleep(DELAY_SECONDS)
        rec["pdf_path"] = str(dest.relative_to(DATA_DIR.parent.parent)) if dest.exists() else None
        records.append(rec)

    with METADATA_PATH.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ok = sum(1 for r in records if r["pdf_path"])
    print(f"\n{ok}/{len(records)} PDFs in {PDF_DIR}; metadata in {METADATA_PATH}")


if __name__ == "__main__":
    main()
