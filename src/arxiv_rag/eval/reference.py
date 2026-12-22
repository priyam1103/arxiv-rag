"""The answer key for the parsing experiment.

arXiv renders most new papers to HTML from the authors' LaTeX (with LaTeXML).
That HTML has the true text, section headings and tables, so we use it as the
reference a parser's output is scored against.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import lxml.html

# Elements that are not body text (or that parsers are not expected to reproduce).
_DROP_CLASSES = ("ltx_bibliography", "ltx_authors", "ltx_page_footer", "ltx_page_header", "ltx_dates")
_DROP_TAGS = ("math", "script", "style", "nav", "header", "footer", "img", "svg", "button")
_HEADING_LEVELS = {
    "ltx_title_section": 1,
    "ltx_title_appendix": 1,
    "ltx_title_subsection": 2,
    "ltx_title_subsubsection": 3,
}


@dataclass
class Reference:
    paper_id: str
    title: str = ""
    abstract: str = ""
    headings: list[tuple[int, str]] = field(default_factory=list)  # (level, heading)
    n_tables: int = 0
    n_references: int = 0
    text: str = ""  # body text including abstract, excluding bibliography

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: Path) -> Reference:
        d = json.loads(path.read_text())
        d["headings"] = [tuple(h) for h in d["headings"]]
        return cls(**d)


def _has_class(el, cls: str) -> bool:
    return cls in (el.get("class") or "").split()


def _clean(text: str) -> str:
    return " ".join(text.split())


def _text(el) -> str:
    # Join text nodes with spaces so block elements don't run together ('IntroductionBody').
    return _clean(" ".join(el.itertext()))


def extract_reference(paper_id: str, html: bytes | str) -> Reference | None:
    """Parse arXiv LaTeXML HTML into a Reference. Returns None if it isn't a LaTeXML paper page."""
    root = lxml.html.fromstring(html)
    articles = root.find_class("ltx_document")
    if not articles:
        return None
    article = articles[0]
    ref = Reference(paper_id=paper_id)

    ref.n_references = len(article.find_class("ltx_bibitem"))
    ref.n_tables = sum(1 for fig in article.iter("figure") if _has_class(fig, "ltx_table"))

    titles = article.find_class("ltx_title_document")
    if titles:
        ref.title = _text(titles[0])

    for el in list(article.iter()):
        if el.getparent() is None:
            continue
        if el.tag in _DROP_TAGS or any(_has_class(el, c) for c in _DROP_CLASSES):
            el.drop_tree()

    abstracts = article.find_class("ltx_abstract")
    if abstracts:
        abs_el = abstracts[0]
        for h in abs_el.find_class("ltx_title_abstract"):
            h.drop_tree()
        ref.abstract = _text(abs_el)

    for el in article.iter():
        classes = (el.get("class") or "").split()
        for cls, level in _HEADING_LEVELS.items():
            if cls in classes:
                ref.headings.append((level, _text(el)))
                break

    ref.text = _text(article)
    return ref
