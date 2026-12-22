"""Child-process entry for parse_in_subprocess: parse one PDF and save the ParsedDoc.

    python -m arxiv_rag.ingest.parse_cli <pdf> <paper_id> <out.json> [--parser docling_rich]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import DEFAULT_PARSER, parse_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("paper_id")
    ap.add_argument("out", type=Path)
    ap.add_argument("--parser", default=DEFAULT_PARSER)
    args = ap.parse_args()
    doc = parse_one(args.pdf, args.paper_id, parser=args.parser, out=args.out)
    print(f"parsed {doc.pages} pages in {doc.seconds:.1f} s; errors: {doc.errors or 'none'}")
    sys.exit(1 if doc.errors and not doc.markdown else 0)


if __name__ == "__main__":
    main()
