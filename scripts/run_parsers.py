"""Run one or more parsers over the downloaded PDFs.

Usage:
    uv run scripts/run_parsers.py --parser pymupdf --limit 5
    uv run scripts/run_parsers.py --parser all
    uv run scripts/run_parsers.py --parser docling --ids 2612.30020v1 2612.28510v1 --force

Writes data/parsed/<parser>/<paper_id>.json (a ParsedDoc). Papers already parsed
are skipped unless --force is given.
"""

from __future__ import annotations

import argparse
import statistics
import sys

from arxiv_rag import PARSED_DIR, PDF_DIR
from arxiv_rag.ingest import parse_one
from arxiv_rag.parsing import PARSER_NAMES, get_parser


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parser", choices=[*PARSER_NAMES, "all"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers")
    ap.add_argument("--ids", nargs="*", default=None, help="only these paper ids")
    ap.add_argument("--force", action="store_true", help="re-parse papers that already have output")
    args = ap.parse_args()

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if args.ids:
        wanted = set(args.ids)
        pdfs = [p for p in pdfs if p.stem in wanted]
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        sys.exit(f"No PDFs found in {PDF_DIR}. Run scripts/fetch_papers.py first.")

    names = PARSER_NAMES if args.parser == "all" else (args.parser,)
    for name in names:
        parser = get_parser(name)
        if name == "grobid" and not parser.is_alive():
            print("GROBID is not reachable at", parser.url, "- start it with: docker compose up -d grobid")
            continue

        out_dir = PARSED_DIR / name
        print(f"\n=== {name}: {len(pdfs)} papers -> {out_dir}")
        per_page: list[float] = []
        failures = 0
        for i, pdf in enumerate(pdfs, start=1):
            out = out_dir / f"{pdf.stem}.json"
            if out.exists() and not args.force:
                continue
            doc = parse_one(pdf, pdf.stem, parser=parser, out=out)
            if doc.errors:
                failures += 1
                print(f"[{i:>3}] {pdf.stem}  ERROR {doc.errors[0][:100]}")
                continue
            spp = doc.seconds / doc.pages if doc.pages else float("nan")
            per_page.append(spp)
            gpu = f"  gpu {doc.peak_gpu_mb:,.0f} MB" if doc.peak_gpu_mb else ""
            print(
                f"[{i:>3}] {pdf.stem}  {doc.pages or '?':>3} pages  {doc.seconds:6.1f} s  "
                f"({spp:.2f} s/page)  {len(doc.sections):>3} sections  {len(doc.tables):>2} tables  "
                f"{len(doc.references):>3} refs  {len(doc.figures):>2} figures{gpu}"
            )
        if per_page:
            print(
                f"--- {name}: median {statistics.median(per_page):.2f} s/page over {len(per_page)} papers, "
                f"{failures} failures"
            )


if __name__ == "__main__":
    main()
