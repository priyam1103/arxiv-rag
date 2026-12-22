"""Title and authors for an uploaded PDF (arXiv papers get theirs from the arXiv API).

Sources, in order:
  1. the PDF's own metadata (Title, Author), when it looks like a real title
  2. the first heading Docling found (usually the title on page 1) / the first lines of page 1
  3. optional: gemma4:12b reads the first page's text and returns {title, authors}, used only
     when 1-2 left the title doubtful or the authors empty ("messy" PDFs)
The result is editable on the Upload page.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import requests

from arxiv_rag.parsing import ParsedDoc

log = logging.getLogger(__name__)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
METADATA_MODEL = os.environ.get("UPLOAD_METADATA_MODEL", "gemma4:12b")
FIRST_PAGE_CHARS = 3000

_BAD_TITLE = re.compile(r"^(microsoft (word|powerpoint)|untitled|document\d*$|slide|title$)|\.(docx?|pdf|tex|dvi)$", re.IGNORECASE)
_SPLIT_AUTHORS = re.compile(r"\s*(?:;|,|\band\b|&)\s*")


def pdf_info(pdf_path: Path) -> tuple[dict, str]:
    """(PDF metadata dict, text of the first page)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        info = pdf.get_metadata_dict(skip_empty=True)
        text = pdf[0].get_textpage().get_text_range() if len(pdf) else ""
    finally:
        pdf.close()
    return info, text[:FIRST_PAGE_CHARS]


def good_title(title: str | None) -> bool:
    if not title:
        return False
    t = title.strip()
    return 8 <= len(t) <= 300 and " " in t and not _BAD_TITLE.search(t)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`#]", "", text)).strip()


def split_authors(raw: str | None) -> list[str]:
    if not raw:
        return []
    names = [clean(a) for a in _SPLIT_AUTHORS.split(raw)]
    return [n for n in names if 2 <= len(n) <= 80][:30]


def first_lines_title(text: str) -> str | None:
    for line in text.splitlines():
        line = clean(line)
        if good_title(line) and not re.match(r"^(arxiv|preprint|proceedings|journal|vol\.|doi)", line, re.IGNORECASE):
            return line
    return None


def llm_metadata(first_page: str) -> dict | None:
    """Ask the local LLM for {title, authors}. None if Ollama is unavailable or the reply is unusable."""
    prompt = (
        "Below is the text of the first page of a document. Return its title and its authors "
        "as JSON: {\"title\": string, \"authors\": [string, ...]}. Copy them exactly as written; "
        "authors are people's names only (no affiliations, emails or footnote marks). "
        "Use an empty list if no authors are named.\n\n---\n" + first_page
    )
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}, "authors": {"type": "array", "items": {"type": "string"}}},
        "required": ["title", "authors"],
    }
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": METADATA_MODEL, "prompt": prompt, "format": schema, "stream": False,
                  "think": False, "options": {"temperature": 0}},
            timeout=180,
        )
        resp.raise_for_status()
        data = json.loads(resp.json().get("response") or "{}")
    except (requests.RequestException, ValueError) as exc:
        log.warning("metadata LLM pass failed: %s", exc)
        return None
    title = clean(str(data.get("title") or ""))
    authors = [clean(str(a)) for a in data.get("authors") or [] if clean(str(a))][:30]
    return {"title": title, "authors": authors} if good_title(title) else None


def guess_metadata(pdf_path: Path, parsed: ParsedDoc | None, *, filename: str, use_llm: bool = True) -> dict:
    """{"title", "authors", "source"} where source says where the title came from."""
    try:
        info, first_page = pdf_info(pdf_path)
    except Exception:
        info, first_page = {}, ""
    title, source = None, None
    if good_title(info.get("Title")):
        title, source = clean(info["Title"]), "pdf_metadata"
    elif parsed is not None and good_title(parsed.title):
        title, source = clean(parsed.title), "first_heading"
    elif (t := first_lines_title(first_page)) is not None:
        title, source = t, "first_page"
    authors = split_authors(info.get("Author"))

    if use_llm and (title is None or not authors) and first_page.strip():
        llm = llm_metadata(first_page)
        if llm:
            if title is None or source != "pdf_metadata":
                title, source = llm["title"], "llm"
            authors = authors or llm["authors"]
            source = source if source == "llm" else f"{source}+llm_authors"

    if title is None:
        title, source = Path(filename).stem.replace("_", " ").strip() or "Untitled upload", "filename"
    return {"title": title, "authors": authors, "source": source}
