"""Structural checks on chunks: no models needed.

Usage:
    uv run scripts/chunk_stats.py

For every folder in data/chunks/ prints:
  chunks, tokens (p5 / median / p95 / max), % over the token limit,
  % starting mid-sentence, % ending mid-sentence, % spanning two sections,
  % splitting a table, % splitting an equation, and how much text is repeated by overlap.
Also writes results/chunk_stats.csv.
"""

from __future__ import annotations

import csv
import re
import statistics

from arxiv_rag import PARSED_DIR, RESULTS_DIR
from arxiv_rag.chunking import count_tokens, read_jsonl
from arxiv_rag.parsing import ParsedDoc

from run_chunking import CHUNKS_DIR

_HEADING_INSIDE = re.compile(r"\n#{1,6} \S")
_ENDS_SENTENCE = re.compile(r"""[.!?:;)\]"'$|]\s*$""")


def pct(xs: list[bool]) -> float:
    return 100 * sum(xs) / len(xs) if xs else 0.0


def starts_mid_sentence(text: str) -> bool:
    t = text.lstrip()
    return bool(t) and t[0].islower()


def ends_mid_sentence(text: str) -> bool:
    return not _ENDS_SENTENCE.search(text.rstrip())


def splits_table(prev: str | None, text: str) -> bool:
    """A table row at the start of this chunk continuing a table at the end of the last."""
    if prev is None:
        return False
    return prev.rstrip().splitlines()[-1].lstrip().startswith("|") and text.lstrip().startswith("|")


def splits_equation(text: str) -> bool:
    return text.count("$$") % 2 == 1


def main() -> None:
    folders = sorted(p for p in CHUNKS_DIR.iterdir() if p.is_dir())
    limit_of = lambda name: int(name.rsplit("_", 1)[-1])
    rows = []
    source_tokens: dict[str, int] = {}
    for folder in folders:
        chunks = [c for f in sorted(folder.glob("*.jsonl")) for c in read_jsonl(f)]
        text_chunks = [c for c in chunks if c.chunk_type in ("text", "abstract")]
        tokens = sorted(c.token_count for c in chunks)
        q = lambda p: tokens[min(len(tokens) - 1, int(p * len(tokens)))]

        by_paper: dict[str, list] = {}
        for c in chunks:
            by_paper.setdefault(c.paper_id, []).append(c)
        table_splits, eq_splits, repeated = [], [], 0
        for pid, cs in by_paper.items():
            cs.sort(key=lambda c: c.position)
            for prev, cur in zip([None, *cs[:-1]], cs):
                table_splits.append(splits_table(prev.text if prev else None, cur.text))
                eq_splits.append(splits_equation(cur.text))
            if pid not in source_tokens:
                source_tokens[pid] = count_tokens(ParsedDoc.load(PARSED_DIR / "docling_rich" / f"{pid}.json").markdown)
            repeated += sum(count_tokens(c.text) for c in cs)
        total_source = sum(source_tokens[p] for p in by_paper)

        rows.append({
            "strategy": folder.name,
            "chunks": len(chunks),
            "text/table/figure": "/".join(
                str(sum(c.chunk_type == k for c in chunks)) for k in (("text", "abstract"), "table", "figure")
            ) if False else f"{len(text_chunks)}/{sum(c.chunk_type == 'table' for c in chunks)}/"
            f"{sum(c.chunk_type == 'figure' for c in chunks)}",
            "tok_p5": q(0.05), "tok_median": int(statistics.median(tokens)), "tok_p95": q(0.95), "tok_max": tokens[-1],
            "over_limit_%": pct([t > limit_of(folder.name) for t in tokens]),
            "start_mid_sentence_%": pct([starts_mid_sentence(c.text) for c in text_chunks]),
            "end_mid_sentence_%": pct([ends_mid_sentence(c.text) for c in text_chunks]),
            "spans_sections_%": pct([bool(_HEADING_INSIDE.search(c.text)) for c in text_chunks]),
            "splits_table_%": pct(table_splits),
            "splits_equation_%": pct(eq_splits),
            "text_vs_source": sum(count_tokens(c.text) for c in chunks) / total_source,
        })

    cols = list(rows[0])
    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "chunk_stats.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    for r in rows:
        print(f"\n{r['strategy']}")
        for k in cols[1:]:
            v = r[k]
            print(f"  {k:<22} {v:.2f}" if isinstance(v, float) else f"  {k:<22} {v}")


if __name__ == "__main__":
    main()
