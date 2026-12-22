"""The stored chunk format and shared helpers (token counting, ids, I/O)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

TOKENIZER_NAME = "Qwen/Qwen3-Embedding-4B"  # count tokens the way the embedding model will


@dataclass
class Chunk:
    chunk_id: str
    strategy: str
    paper_id: str
    title: str
    chunk_type: str  # text | abstract | table | figure
    text: str  # what the LLM reads
    embed_text: str  # what gets embedded (may carry a title/section prefix)
    token_count: int  # tokens in embed_text
    section_path: list[str] = field(default_factory=list)
    position: int = 0  # order within the paper
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    published: str | None = None
    page: int | None = None
    image_path: str | None = None
    parent_id: str | None = None
    prev_id: str | None = None
    next_id: str | None = None


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False))


def make_chunk_id(strategy: str, paper_id: str, position: int) -> str:
    """Stable id: the same strategy, paper and position always give the same id,
    so re-running overwrites chunks instead of duplicating them."""
    return hashlib.sha1(f"{strategy}|{paper_id}|{position}".encode()).hexdigest()[:16]


def link_neighbours(chunks: list[Chunk]) -> list[Chunk]:
    for i, c in enumerate(chunks):
        c.position = i
        c.prev_id = chunks[i - 1].chunk_id if i > 0 else None
        c.next_id = chunks[i + 1].chunk_id if i + 1 < len(chunks) else None
    return chunks


def write_jsonl(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[$\\])")


def split_sentences(text: str) -> list[str]:
    """Light sentence splitter: break after . ! ? when the next sentence starts with a
    capital, bracket or math. Good enough for chunk boundaries; not linguistics."""
    return [s for s in _SENTENCE_END.split(text) if s.strip()]
