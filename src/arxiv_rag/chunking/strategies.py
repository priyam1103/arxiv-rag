"""Chunking strategies. Each takes a ParsedDoc plus paper metadata and returns Chunks.

S1 fixed       cut every N tokens with overlap; knows only size
S2 recursive   LangChain RecursiveCharacterTextSplitter: paragraphs > lines > words
S3 structure   sections first, then paragraphs/sentences inside; title + section prefix;
               abstract, tables and figures become their own chunks
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from arxiv_rag.parsing.base import ParsedDoc

from .base import Chunk, count_tokens, link_neighbours, make_chunk_id, split_sentences, tokenizer

DEFAULT_MAX_TOKENS = 512


@dataclass
class PaperMeta:
    paper_id: str
    title: str
    authors: list[str]
    categories: list[str]
    published: str | None


def _new_chunk(strategy: str, meta: PaperMeta, i: int, text: str, embed_text: str, **kw) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(strategy, meta.paper_id, i),
        strategy=strategy,
        paper_id=meta.paper_id,
        title=meta.title,
        chunk_type=kw.pop("chunk_type", "text"),
        text=text,
        embed_text=embed_text,
        token_count=count_tokens(embed_text),
        authors=meta.authors,
        categories=meta.categories,
        published=meta.published,
        **kw,
    )


# ---------------------------------------------------------------------------
# S1: fixed-size token windows
# ---------------------------------------------------------------------------


def chunk_fixed(doc: ParsedDoc, meta: PaperMeta, max_tokens: int = DEFAULT_MAX_TOKENS, overlap: int = 64) -> list[Chunk]:
    name = f"s1_fixed_{max_tokens}"
    text = doc.markdown
    enc = tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    chunks: list[Chunk] = []
    step = max_tokens - overlap
    for start in range(0, len(offsets), step):
        window = offsets[start : start + max_tokens]
        piece = text[window[0][0] : window[-1][1]]
        chunks.append(_new_chunk(name, meta, len(chunks), piece, piece))
        if start + max_tokens >= len(offsets):
            break
    return link_neighbours(chunks)


# ---------------------------------------------------------------------------
# S2: LangChain recursive splitter, measured in bge-m3 tokens
# ---------------------------------------------------------------------------


def chunk_recursive(
    doc: ParsedDoc, meta: PaperMeta, max_tokens: int = DEFAULT_MAX_TOKENS, overlap: int = 77
) -> list[Chunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    name = f"s2_recursive_{max_tokens}"
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer(), chunk_size=max_tokens, chunk_overlap=overlap
    )
    pieces = splitter.split_text(doc.markdown)
    return link_neighbours([_new_chunk(name, meta, i, p, p) for i, p in enumerate(pieces)])


# ---------------------------------------------------------------------------
# S3: structure-aware
# ---------------------------------------------------------------------------

_NUMBERED = re.compile(r"^\**\s*((?:\d+|[A-Z])(?:\.\d+)*)\.?\s+\S")
_TOP_LEVEL_NAMES = {
    "abstract", "acknowledgments", "acknowledgements", "acknowledgment", "limitations",
    "ethics statement", "ethical considerations", "conclusion", "conclusions", "appendix",
    "supplementary material", "references",
}
_FIGURE_LINK = re.compile(r"!\[figure (\d+)\]\(([^)]+)\)")
_FIG_NUMBER = re.compile(r"\bFig(?:ure|\.)?\s*(\d+)", re.IGNORECASE)
MIN_SECTION_TOKENS = 50  # smaller sections are merged into the next one


def _plain_heading(h: str) -> str:
    return re.sub(r"[*_`]", "", h).strip()


def _heading_level(heading: str, last_numbered_level: int) -> int:
    h = _plain_heading(heading)
    m = _NUMBERED.match(h)
    if m:
        return m.group(1).count(".") + 1
    if h.lower().rstrip(":") in _TOP_LEVEL_NAMES:
        return 1
    # An unnumbered heading inside a numbered section (often a bold run-in label
    # that the parser promoted) is treated as a child of that section.
    return last_numbered_level + 1 if last_numbered_level else 1


def _strip_tables(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("|"))


def _pack(units: list[str], budget: int, overlap: int) -> list[str]:
    """Greedily pack paragraphs (split further into sentences, then token windows,
    when too big) into pieces of at most `budget` tokens. Consecutive pieces share
    up to `overlap` tokens of trailing sentences."""
    atoms: list[tuple[str, int]] = []
    for u in units:
        n = count_tokens(u)
        if n <= budget:
            atoms.append((u, n))
            continue
        for s in split_sentences(u):
            m = count_tokens(s)
            if m <= budget:
                atoms.append((s, m))
            else:  # a single huge "sentence" (long equation, list): hard token split
                ids = tokenizer().encode(s, add_special_tokens=False)
                for k in range(0, len(ids), budget):
                    part = tokenizer().decode(ids[k : k + budget])
                    atoms.append((part, count_tokens(part)))

    pieces: list[str] = []
    current: list[tuple[str, int]] = []
    size = 0
    for atom, n in atoms:
        if current and size + n > budget:
            pieces.append("\n\n".join(a for a, _ in current))
            tail: list[tuple[str, int]] = []
            tail_size = 0
            for s in reversed(split_sentences(pieces[-1])):
                m = count_tokens(s)
                if tail_size + m > overlap:
                    break
                tail.insert(0, (s, m))
                tail_size += m
            if tail and tail_size + n > budget:  # overlap would push the next piece over
                tail, tail_size = [], 0
            current = [(" ".join(s for s, _ in tail), tail_size)] if tail else []
            size = tail_size
        current.append((atom, n))
        size += n
    if current:
        pieces.append("\n\n".join(a for a, _ in current))
    return pieces


def chunk_structure(
    doc: ParsedDoc, meta: PaperMeta, max_tokens: int = DEFAULT_MAX_TOKENS, overlap: int = 77
) -> list[Chunk]:
    name = f"s3_structure_{max_tokens}"

    # 1. Skip the title/author block: everything before the Abstract heading.
    sections = list(doc.sections)
    abstract_idx = next((i for i, s in enumerate(sections) if _plain_heading(s.heading).lower() == "abstract"), None)
    if abstract_idx is not None:
        sections = sections[abstract_idx:]
    elif sections:
        sections = sections[1:]

    # 2. Walk sections, tracking the heading path and where each figure appears.
    entries: list[tuple[list[str], str, str]] = []  # (path, chunk_type, text)
    figure_paths: dict[int, list[str]] = {}
    section_paths: dict[int, list[str]] = {}  # id(section) -> full heading path
    stack: list[tuple[int, str]] = []
    last_numbered = 0
    carry = ""
    for sec in sections:
        heading = _plain_heading(sec.heading)
        level = _heading_level(sec.heading, last_numbered)
        if _NUMBERED.match(heading):
            last_numbered = level
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        path = [h for _, h in stack]
        section_paths[id(sec)] = path

        for m in _FIGURE_LINK.finditer(sec.text):
            figure_paths[int(m.group(1))] = path
        text = _strip_tables(_FIGURE_LINK.sub("", sec.text)).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        if carry:
            text = f"{carry}\n\n{text}".strip()
            carry = ""
        if count_tokens(text) < MIN_SECTION_TOKENS and heading.lower() != "abstract":
            carry = f"{heading}\n{text}".strip() if text else ""
            continue
        kind = "abstract" if heading.lower() == "abstract" else "text"
        entries.append((path, kind, text))
    if carry and entries:
        path, kind, text = entries[-1]
        entries[-1] = (path, kind, f"{text}\n\n{carry}")

    def prefix(path: list[str]) -> str:
        return f"{meta.title}\n{' > '.join(path)}\n\n"

    chunks: list[Chunk] = []

    def add(path: list[str], kind: str, text: str, embed_extra: str = "", **kw) -> None:
        # Final guard: anything still over the limit (a giant table row, a run-on
        # caption) is cut into token windows so no chunk exceeds max_tokens.
        # `embed_extra` is appended to what gets embedded only (not what the LLM reads).
        budget = max_tokens - count_tokens(prefix(path) + embed_extra) - 2
        ids = tokenizer().encode(text, add_special_tokens=False)
        parts = [text] if len(ids) <= budget else [tokenizer().decode(ids[k : k + budget]) for k in range(0, len(ids), budget)]
        for part in parts:
            chunks.append(
                _new_chunk(
                    name, meta, len(chunks), part, prefix(path) + part + embed_extra,
                    chunk_type=kind, section_path=path, **kw,
                )
            )

    # 3. Text and abstract chunks, packed within each section.
    for path, kind, text in entries:
        budget = max_tokens - count_tokens(prefix(path)) - 8  # small margin for joining whitespace
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for piece in _pack(paragraphs, budget, overlap):
            add(path, kind, piece)

    # 4. One chunk per table (split by rows, header repeated, if too long).
    for table in doc.tables:
        path = _find_section(sections, section_paths, table.caption[:60]) if table.caption else []
        body = table.content.strip()
        budget = max_tokens - count_tokens(prefix(path) + table.caption) - 4
        lines = body.splitlines()
        header, rows = lines[:2], lines[2:]
        groups: list[list[str]] = [[]]
        for row in rows:
            if groups[-1] and count_tokens("\n".join(header + groups[-1] + [row])) > budget:
                groups.append([])
            groups[-1].append(row)
        for g in groups:
            add(path, "table", f"{table.caption}\n\n" + "\n".join(header + g))

    # 5. One chunk per captioned figure: caption + sentences that mention it.
    # Candidate sentences for "mentions": prose paragraphs only (no table rows, no
    # figure links), and short enough to be a real sentence.
    body_sentences = [
        s.strip()
        for e in entries
        for para in e[2].split("\n\n")
        if not para.lstrip().startswith(("|", "$$"))
        for s in split_sentences(para.replace("\n", " "))
        if count_tokens(s) <= 80
    ]
    for i, fig in enumerate(doc.figures, start=1):
        page_text = _figure_words(fig.page_text) if fig.page_text else ""
        if not fig.caption and not page_text:
            continue  # nothing to embed; uncaptioned crops are usually panels or logos
        mentions: list[str] = []
        num = _FIG_NUMBER.search(fig.caption)
        if num:
            pattern = re.compile(rf"\bFig(?:ure|\.)?\s*{num.group(1)}\b", re.IGNORECASE)
            mentions = [s for s in body_sentences if pattern.search(s) and fig.caption[:40] not in s][:3]
        text = (fig.caption or "(figure without caption)") + ("\n\n" + "\n".join(mentions) if mentions else "")
        extra = f"\n\nText in figure: {page_text}" if page_text else ""
        add(figure_paths.get(i, []), "figure", text, embed_extra=extra, page=fig.page, image_path=fig.image_path)

    return link_neighbours(chunks)


FIGURE_TEXT_MAX_TOKENS = 150


def _figure_words(page_text: str) -> str:
    """Turn text read from a figure's pixels into a short, searchable word list:
    drop lines with no real words (axis ticks, numbers), drop repeats (multi-panel
    charts repeat their legend), and cap the length."""
    seen: set[str] = set()
    keep: list[str] = []
    for line in page_text.splitlines():
        line = re.sub(r"[|#*_`<>]+", " ", line).strip(" -:")
        line = " ".join(line.split())
        if not re.search(r"[A-Za-z]{3,}", line) or line.lower() in seen:
            continue
        seen.add(line.lower())
        keep.append(line)
    joined = ", ".join(keep)
    ids = tokenizer().encode(joined, add_special_tokens=False)
    return tokenizer().decode(ids[:FIGURE_TEXT_MAX_TOKENS]) if len(ids) > FIGURE_TEXT_MAX_TOKENS else joined


def _find_section(sections, section_paths: dict[int, list[str]], needle: str) -> list[str]:
    """Heading path of the section whose text contains the table caption."""
    for sec in sections:
        if needle and needle in sec.text:
            return section_paths.get(id(sec), [_plain_heading(sec.heading)])
    return []


STRATEGIES = {
    "s1_fixed": chunk_fixed,
    "s2_recursive": chunk_recursive,
    "s3_structure": chunk_structure,
}
