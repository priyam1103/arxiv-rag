"""Recognise papers named in a question ("ENCORE", "SpreadRAG", an arXiv ID)."""

from __future__ import annotations

import json
import re
from functools import lru_cache

from arxiv_rag import METADATA_PATH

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


def named_papers(question: str) -> list[str]:
    """Paper IDs whose short name appears in the question as a whole word (case-sensitive)."""
    found: list[str] = []
    for name, ids in paper_index().items():
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", question):
            found.extend(ids)
    return found


def explicit_arxiv_ids(question: str) -> list[str]:
    known = arxiv_ids()
    return [known[m.group(1)] for m in ARXIV_ID.finditer(question) if m.group(1) in known]
