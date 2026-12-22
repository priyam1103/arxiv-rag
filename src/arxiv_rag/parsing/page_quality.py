"""Find pages whose embedded text layer can't be trusted, so only those get OCR.

Two signals, checked straight from the PDF (pypdfium2, already a Docling dependency):
  no_text_layer  fewer than 200 characters on a page that contains an image
                 (a scanned page, or a page that is one big picture)
  garbled_text   broken glyphs make up 5%+ of the page: Unicode replacement
                 characters or '(cid:NN)' codes from fonts without a usable mapping

Pages that are simply number-heavy (results tables) are deliberately NOT flagged:
their text layer is fine, it just isn't prose.
"""

from __future__ import annotations

import re
from pathlib import Path

MIN_CHARS = 200
GARBLED_RATIO = 0.05
GARBLED_MIN = 20
_CID = re.compile(r"\(cid:\d+\)")


def flag_pages(pdf_path: Path) -> dict[int, str]:
    """Return {1-based page number: reason} for pages that need OCR."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    flagged: dict[int, str] = {}
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            text = page.get_textpage().get_text_range()
            n = len(text.strip())
            has_image = any(True for _ in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
            bad = text.count("�") + len(_CID.findall(text))
            if n < MIN_CHARS and has_image:
                flagged[i + 1] = "no_text_layer"
            elif bad >= GARBLED_MIN and bad / max(n, 1) >= GARBLED_RATIO:
                flagged[i + 1] = "garbled_text"
    finally:
        pdf.close()
    return flagged


def render_page_png(pdf_path: Path, page_no: int, scale: float = 2.0) -> bytes:
    """Render one page (1-based) to PNG bytes, e.g. for a vision model."""
    import io

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        image = pdf[page_no - 1].render(scale=scale).to_pil()
    finally:
        pdf.close()
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
