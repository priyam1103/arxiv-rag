"""Build a self-contained HTML page for browsing chunks paper by paper.

Usage:
    uv run scripts/build_chunk_viewer.py                      # 8 papers incl. ENCORE
    uv run scripts/build_chunk_viewer.py --papers 2612.03596v1 2612.17483v1

Writes results/chunk_viewer.html. Open it in any browser: pick a paper and a strategy,
see every chunk with its type, token count, section path and boundary warnings, and
click a chunk to see the exact record stored in data/chunks/.
"""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

from arxiv_rag import PROJECT_ROOT, RESULTS_DIR
from arxiv_rag.chunking import read_jsonl

from chunk_stats import ends_mid_sentence, starts_mid_sentence, _HEADING_INSIDE
from run_chunking import CHUNKS_DIR

DEFAULT_PAPERS = [
    "2612.03596v1", "2612.17483v1", "2612.30020v1", "2612.14861v1",
    "2612.01982v1", "2612.24877v1", "2612.09422v1", "2612.02668v1",
]

TEMPLATE = Path(__file__).with_name("chunk_viewer_template.html")


def image_data_uri(rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    p = PROJECT_ROOT / rel_path
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", nargs="*", default=DEFAULT_PAPERS)
    args = ap.parse_args()

    strategies = sorted(p.name for p in CHUNKS_DIR.iterdir() if p.is_dir())
    data: dict = {"strategies": strategies, "papers": []}
    for pid in args.papers:
        paper = {"id": pid, "title": "", "chunks": {}}
        for s in strategies:
            path = CHUNKS_DIR / s / f"{pid}.jsonl"
            if not path.exists():
                continue
            rows = []
            for c in read_jsonl(path):
                paper["title"] = c.title
                rec = asdict(c)
                flags = []
                if c.chunk_type in ("text", "abstract"):
                    if starts_mid_sentence(c.text):
                        flags.append("starts mid-sentence")
                    if ends_mid_sentence(c.text):
                        flags.append("ends mid-sentence")
                    if _HEADING_INSIDE.search(c.text):
                        flags.append("spans sections")
                rows.append({"record": rec, "flags": flags, "image": image_data_uri(c.image_path)})
            paper["chunks"][s] = rows
        data["papers"].append(paper)

    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "chunk_viewer.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(data['papers'])} papers, {len(strategies)} strategies)")


if __name__ == "__main__":
    main()
