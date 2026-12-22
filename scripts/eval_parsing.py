"""Score every parser's output against the arXiv-HTML answer key.

Usage:
    uv run scripts/eval_parsing.py

Reads data/reference/<id>.json and data/parsed/<parser>/<id>.json, and writes
results/parse_eval.csv with one row per (paper, parser). Prints a summary per parser.
Papers without an answer key are skipped here (they go to manual review).
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict

from arxiv_rag import PARSED_DIR, REFERENCE_DIR, RESULTS_DIR
from arxiv_rag.eval import parsing_metrics as m
from arxiv_rag.eval.reference import Reference
from arxiv_rag.parsing import PARSER_NAMES, ParsedDoc

FIELDS = [
    "paper_id", "parser", "pages", "seconds", "s_per_page", "completeness", "reading_order",
    "section_precision", "section_recall", "section_f1", "tables_ref", "tables_found", "tables_score",
    "noise_per_1k", "noise_score", "refs_separated", "speed_score", "total", "error",
]


def score(ref: Reference, doc: ParsedDoc) -> dict:
    row = {"paper_id": doc.paper_id, "parser": doc.parser, "pages": doc.pages, "seconds": doc.seconds}
    if doc.errors:
        return {**row, "error": doc.errors[0], "total": 0.0}
    spp = (doc.seconds or 0) / doc.pages if doc.pages else None
    comp = m.completeness(ref.text, doc.markdown)
    order = m.reading_order(ref.text, doc.markdown)
    sec = m.section_f1([h for _, h in ref.headings], [s.heading for s in doc.sections])
    tab = m.tables_score(ref.n_tables, len(doc.tables))
    noise = m.noise(doc.markdown)
    speed = m.speed_score(spp) if spp is not None else 0.0
    return {
        **row,
        "s_per_page": spp,
        "completeness": comp,
        "reading_order": order,
        "section_precision": sec["precision"],
        "section_recall": sec["recall"],
        "section_f1": sec["f1"],
        "tables_ref": ref.n_tables,
        "tables_found": len(doc.tables),
        "tables_score": tab,
        "noise_per_1k": noise["per_1k_words"],
        "noise_score": noise["score"],
        "refs_separated": int(len(doc.references) > 0),
        "speed_score": speed,
        "total": m.weighted_total((comp + order) / 2, sec["f1"], tab, noise["score"], speed),
        "error": "",
    }


def fmt(x) -> str:
    return f"{x:.3f}" if isinstance(x, float) else ("" if x is None else str(x))


def main() -> None:
    refs = {p.stem: Reference.load(p) for p in REFERENCE_DIR.glob("*.json")}
    if not refs:
        raise SystemExit("No answer key yet. Run scripts/fetch_reference_html.py first.")

    rows: list[dict] = []
    for parser in PARSER_NAMES:
        for path in sorted((PARSED_DIR / parser).glob("*.json")):
            if path.stem in refs:
                rows.append(score(refs[path.stem], ParsedDoc.load(path)))
    if not rows:
        raise SystemExit("No parser output yet. Run scripts/run_parsers.py first.")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "parse_eval.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in FIELDS})

    by_parser: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_parser[r["parser"]].append(r)

    cols = ["completeness", "reading_order", "section_f1", "tables_score", "noise_score", "s_per_page", "total"]
    print(f"{'parser':<9} {'papers':>6} {'errors':>6} " + " ".join(f"{c[:13]:>13}" for c in cols))
    for parser, rs in by_parser.items():
        ok = [r for r in rs if not r.get("error")]
        means = [statistics.mean(r[c] for r in ok) if ok else float("nan") for c in cols]
        print(f"{parser:<9} {len(rs):>6} {len(rs) - len(ok):>6} " + " ".join(f"{v:>13.3f}" for v in means))
    print(f"\nWeights: {m.WEIGHTS}\nPer-paper scores: {out}")


if __name__ == "__main__":
    main()
