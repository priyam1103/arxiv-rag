"""Checks every uploaded file must pass before it is queued (and again in the worker)."""

from __future__ import annotations

import hashlib
from functools import lru_cache

from arxiv_rag import PDF_DIR

MAX_BYTES = 50 * 1024 * 1024
MAX_PAGES = 100


class UploadRejected(ValueError):
    """The file can't be ingested; the message is shown to the user as is."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def upload_paper_id(digest: str) -> str:
    return "upload-" + digest[:12]


def count_pages(data: bytes) -> int:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:  # corrupt, encrypted, not really a PDF
        raise UploadRejected(f"the PDF can't be opened ({exc})") from None
    try:
        return len(pdf)
    finally:
        pdf.close()


def validate_pdf(data: bytes) -> int:
    """Raise UploadRejected unless this is a readable PDF within the limits; return its page count."""
    if not data.startswith(b"%PDF"):
        raise UploadRejected("not a PDF (the file does not start with %PDF)")
    if len(data) > MAX_BYTES:
        raise UploadRejected(f"file is {len(data) / 1e6:.1f} MB; the limit is {MAX_BYTES // (1024 * 1024)} MB")
    pages = count_pages(data)
    if pages == 0:
        raise UploadRejected("the PDF has no pages")
    if pages > MAX_PAGES:
        raise UploadRejected(f"the PDF has {pages} pages; the limit is {MAX_PAGES}")
    return pages


@lru_cache(maxsize=1)
def corpus_hashes() -> dict[str, str]:
    """sha256 -> arXiv paper id for the PDFs already in the corpus (so they aren't uploaded twice)."""
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p.stem for p in sorted(PDF_DIR.glob("*.pdf"))}
