"""Recognise papers named in a question ("ENCORE", "SpreadRAG", an arXiv ID, an uploaded title).

Uploaded PDFs (data/uploads/<id>/meta.json, written when an upload is ready) are matched by
their short name (same rule as arXiv titles, case-sensitive) and by their full title or the
part before a colon (case-insensitive). The upload list is re-read whenever it changes.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from arxiv_rag import DATA_DIR, METADATA_PATH

ARXIV_ID = re.compile(r"\b(\d{4}\.\d{4,5})(v\d+)?\b")


def _short_name(title: str) -> str | None:
    """'ENCORE: Private Retrieval ...' -> 'ENCORE'; 'PharmkGPT A KG Enhanced ...' -> 'PharmkGPT'."""
    head = title.split(":", 1)[0].strip()
    if ":" in title and len(head.split()) <= 3:
        return head
    first = title.split()[0]
    if sum(ch.isupper() for ch in first) >= 2 and len(first) >= 4:
        return first
    return None


@lru_cache(maxsize=1)
def paper_index() -> dict[str, list[str]]:
    """short name -> [paper_id, ...] for every paper in the corpus."""
    index: dict[str, list[str]] = {}
    for line in METADATA_PATH.read_text().splitlines():
        rec = json.loads(line)
        name = _short_name(rec["title"])
        if name:
            index.setdefault(name, []).append(rec["id"])
    return index


@lru_cache(maxsize=1)
def arxiv_ids() -> dict[str, str]:
    """arXiv ID without version -> paper_id."""
    out = {}
    for line in METADATA_PATH.read_text().splitlines():
        pid = json.loads(line)["id"]
        out[pid.rsplit("v", 1)[0]] = pid
    return out


UPLOADS_DIR = DATA_DIR / "uploads"


def _uploads_signature() -> tuple:
    files = sorted(UPLOADS_DIR.glob("upload-*/meta.json"))
    return tuple((f.parent.name, f.stat().st_mtime_ns) for f in files)


@lru_cache(maxsize=4)
def _upload_names(signature: tuple) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(short name -> ids, case-sensitive; lowercased title phrase -> ids, case-insensitive)."""
    short: dict[str, list[str]] = {}
    phrases: dict[str, list[str]] = {}
    for pid, _ in signature:
        try:
            title = " ".join(json.loads((UPLOADS_DIR / pid / "meta.json").read_text())["title"].split())
        except (OSError, ValueError, KeyError):
            continue
        name = _short_name(title)
        if name:
            short.setdefault(name, []).append(pid)
        for phrase in {title, title.split(":", 1)[0].strip()}:
            if len(phrase) >= 12 and len(phrase.split()) >= 2:  # long enough not to match by accident
                phrases.setdefault(phrase.lower(), []).append(pid)
    return short, phrases


def upload_index() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    if not UPLOADS_DIR.exists():
        return {}, {}
    return _upload_names(_uploads_signature())


def _mentions(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


def named_papers(question: str) -> list[str]:
    """Paper IDs whose short name appears in the question as a whole word (case-sensitive),
    plus uploads whose title is quoted in it (case-insensitive)."""
    found: list[str] = []
    for name, ids in paper_index().items():
        if _mentions(name, question):
            found.extend(ids)
    short, phrases = upload_index()
    for name, ids in short.items():
        if _mentions(name, question):
            found.extend(ids)
    folded = " ".join(question.split()).lower()
    for phrase, ids in phrases.items():
        if _mentions(phrase, folded):
            found.extend(ids)
    return list(dict.fromkeys(found))


def explicit_arxiv_ids(question: str) -> list[str]:
    known = arxiv_ids()
    return [known[m.group(1)] for m in ARXIV_ID.finditer(question) if m.group(1) in known]
