"""PyMuPDF4LLM: reads the PDF's embedded text layer and emits Markdown.

Fast and CPU-only. Headings are guessed from font sizes; tables and equations
are best-effort. This is our baseline.
"""

from __future__ import annotations

import time
from pathlib import Path

from .base import ParsedDoc, markdown_sections, markdown_tables, split_references


class PyMuPDFParser:
    name = "pymupdf"

    def parse(self, pdf_path: Path, paper_id: str) -> ParsedDoc:
        import pymupdf
        import pymupdf4llm

        doc = ParsedDoc(paper_id=paper_id, parser=self.name)
        start = time.perf_counter()
        try:
            with pymupdf.open(pdf_path) as pdf:
                doc.pages = pdf.page_count
            markdown = pymupdf4llm.to_markdown(str(pdf_path), show_progress=False)
            body, refs = split_references(markdown)
            doc.markdown = body
            doc.references = refs
            doc.sections = markdown_sections(body)
            doc.tables = markdown_tables(body)
            doc.title = doc.sections[0].heading if doc.sections else None
        except Exception as exc:  # record and move on; one bad PDF shouldn't stop the run
            doc.errors.append(f"{type(exc).__name__}: {exc}")
        doc.seconds = time.perf_counter() - start
        return doc
