"""Download arXiv's HTML version of each paper and turn it into the answer key.

Usage:
    uv run scripts/fetch_reference_html.py [--limit N]

Writes:
    data/reference/html/<id>.html   raw HTML, kept so extraction can be re-run offline
    data/reference/<id>.json        extracted Reference (text, headings, table count)

Papers without an HTML version are listed at the end; they only get manual review.
Re-running skips HTML already on disk and re-extracts every JSON.
"""

from __future__ import annotations

import argparse
import json
import time

import requests

from arxiv_rag import METADATA_PATH, REFERENCE_DIR
from arxiv_rag.eval.reference import extract_reference

HTML_DIR = REFERENCE_DIR / "html"
DELAY_SECONDS = 3.0
HEADERS = {"User-Agent": "arxiv-rag-learning-project/0.1"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    ids = [json.loads(line)["id"] for line in METADATA_PATH.read_text().splitlines() if line.strip()]
    ids = ids[: args.limit] if args.limit else ids
    HTML_DIR.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []
    for i, paper_id in enumerate(ids, start=1):
        html_path = HTML_DIR / f"{paper_id}.html"
        if not html_path.exists():
            try:
                resp = requests.get(f"https://arxiv.org/html/{paper_id}", headers=HEADERS, timeout=60)
                if resp.ok:
                    html_path.write_bytes(resp.content)
            except requests.RequestException as exc:
                print(f"[{i:>3}] {paper_id}  request failed: {exc}")
            time.sleep(DELAY_SECONDS)

        ref = extract_reference(paper_id, html_path.read_bytes()) if html_path.exists() else None
        if ref is None or not ref.text:
            missing.append(paper_id)
            print(f"[{i:>3}] {paper_id}  no HTML version")
            continue
        ref.save(REFERENCE_DIR / f"{paper_id}.json")
        print(
            f"[{i:>3}] {paper_id}  {len(ref.text.split()):>6} words  "
            f"{len(ref.headings):>3} headings  {ref.n_tables:>2} tables  {ref.n_references:>3} refs"
        )

    print(f"\nAnswer key for {len(ids) - len(missing)}/{len(ids)} papers in {REFERENCE_DIR}")
    if missing:
        print("No HTML (manual review only):", ", ".join(missing))


if __name__ == "__main__":
    main()
