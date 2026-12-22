"""The shared output format every parser produces.

Chunking only ever sees a ParsedDoc, so parsers can be swapped without touching
anything downstream.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class Section:
    heading: str
    level: int  # 1 = top-level section, 2 = subsection, ...
    text: str


@dataclass
class Table:
    caption: str
    content: str  # Markdown (or plain text) rendering of the table


@dataclass
class Figure:
    caption: str
    image_path: str | None  # PNG crop, relative to the project root
    page: int | None = None
    # Words read from the figure's pixels (OCR or vision LLM). Only set for figures
    # that fill a page with no text layer; used to make the figure findable, never
    # added to body text.
    page_text: str | None = None


@dataclass
class ParsedDoc:
    paper_id: str
    parser: str
    markdown: str = ""  # body text in reading order, references removed
    sections: list[Section] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    # Pages whose text did NOT come from the PDF's own text layer:
    # {"49": "ocr", "50": "vision_llm", ...}. Empty for normal born-digital PDFs.
    page_sources: dict[str, str] = field(default_factory=dict)
    title: str | None = None
    abstract: str | None = None
    pages: int | None = None
    seconds: float | None = None
    peak_gpu_mb: float | None = None
    errors: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: Path) -> ParsedDoc:
        d = json.loads(path.read_text())
        d["sections"] = [Section(**s) for s in d.get("sections", [])]
        d["tables"] = [Table(**t) for t in d.get("tables", [])]
        d["figures"] = [Figure(**f) for f in d.get("figures", [])]
        return cls(**d)


class Parser(Protocol):
    name: str

    def parse(self, pdf_path: Path, paper_id: str) -> ParsedDoc: ...


# ---------------------------------------------------------------------------
# Markdown helpers shared by the Markdown-producing parsers (PyMuPDF4LLM, Docling)
# ---------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_REFERENCE_HEADINGS = {"references", "reference", "bibliography", "works cited", "literature cited"}
_TABLE_CAPTION = re.compile(r"^\W*(table)\s*[ivx\d]+", re.IGNORECASE)


def clean_heading(text: str) -> str:
    """Strip Markdown emphasis and leading numbering: '**3.1 Method**' -> 'Method'."""
    text = re.sub(r"[*_`]", "", text).strip()
    text = re.sub(r"^appendix\s+", "", text, flags=re.IGNORECASE)  # 'Appendix A Proof' == 'A Proof'
    text = re.sub(r"^(\d+(\.\d+)*|[IVX]+|[A-Z](\.\d+)*)[.)]?\s+", "", text)
    return text.strip()


def is_reference_heading(text: str) -> bool:
    return clean_heading(text).lower().rstrip(":") in _REFERENCE_HEADINGS


def markdown_sections(markdown: str) -> list[Section]:
    """Split Markdown into sections by '#' headings. Text before the first heading is dropped."""
    sections: list[Section] = []
    current: Section | None = None
    lines: list[str] = []
    for line in markdown.splitlines():
        m = _HEADING.match(line)
        if m:
            if current:
                current.text = "\n".join(lines).strip()
                sections.append(current)
            current = Section(heading=m.group(2).strip(), level=len(m.group(1)), text="")
            lines = []
        else:
            lines.append(line)
    if current:
        current.text = "\n".join(lines).strip()
        sections.append(current)
    return sections


def split_references(markdown: str) -> tuple[str, list[str]]:
    """Cut the references section out of the body.

    Returns (body_without_references, reference_entries). Appendices after the
    references (a later heading of the same or higher level) stay in the body.
    """
    lines = markdown.splitlines()
    start = level = None
    for i, line in enumerate(lines):
        m = _HEADING.match(line)
        if m and is_reference_heading(m.group(2)):
            start, level = i, len(m.group(1))
            break
    if start is None:
        return markdown, []
    end = len(lines)
    for j in range(start + 1, len(lines)):
        m = _HEADING.match(lines[j])
        if m and len(m.group(1)) <= level:
            end = j
            break
    ref_lines = lines[start + 1 : end]
    body = "\n".join(lines[:start] + lines[end:])
    return body, _split_reference_entries(ref_lines)


def _split_reference_entries(lines: list[str]) -> list[str]:
    entries: list[str] = []
    buf: list[str] = []
    starts_entry = re.compile(r"^\s*(\[\d+\]|-\s|\*\s|\d+\.\s)")
    for line in lines:
        if not line.strip():
            if buf:
                entries.append(" ".join(buf))
                buf = []
        elif starts_entry.match(line) and buf:
            entries.append(" ".join(buf))
            buf = [line.strip()]
        else:
            buf.append(line.strip())
    if buf:
        entries.append(" ".join(buf))
    return [e for e in (x.strip() for x in entries) if len(e) > 10]


def markdown_tables(markdown: str) -> list[Table]:
    """Find pipe tables ('| a | b |' rows) and the nearest 'Table N' caption line."""
    lines = markdown.splitlines()
    tables: list[Table] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            if j - i >= 2:  # header + separator at least
                tables.append(Table(caption=_nearest_caption(lines, i, j), content="\n".join(lines[i:j])))
            i = j
        else:
            i += 1
    return tables


def _nearest_caption(lines: list[str], start: int, end: int, window: int = 3) -> str:
    candidates = list(range(start - 1, max(start - window, 0) - 1, -1)) + list(range(end, min(end + window, len(lines))))
    for k in candidates:
        if _TABLE_CAPTION.match(lines[k].strip()):
            return lines[k].strip()
    return ""


def gpu_peak_tracker():
    """Return (reset, read) callables for peak GPU memory in MB, or no-ops without torch/CUDA."""
    try:
        import torch

        if torch.cuda.is_available():
            def reset() -> None:
                torch.cuda.reset_peak_memory_stats()

            def read() -> float:
                return torch.cuda.max_memory_allocated() / 1e6

            return reset, read
    except ImportError:
        pass
    return (lambda: None), (lambda: None)
