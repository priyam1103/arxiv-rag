"""Automatic scores comparing a parser's output with the answer key.

Every score is in [0, 1], higher is better, so they can be averaged and weighted.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from arxiv_rag.parsing.base import clean_heading

_WORD = re.compile(r"[a-z]{2,}")


def words(text: str) -> list[str]:
    """Lowercase alphabetic words of 2+ letters. Numbers, math and punctuation are
    ignored, so formatting differences between parsers don't count as errors."""
    text = unicodedata.normalize("NFKC", text).lower()  # NFKC also unfolds ligatures like 'ﬁ'
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)  # rejoin 'retrie- val'
    return _WORD.findall(text)


# --- 1. Completeness ---------------------------------------------------------


def completeness(reference_text: str, parsed_text: str) -> float:
    """Share of the answer key's words that appear in the output (multiset recall)."""
    ref, got = Counter(words(reference_text)), Counter(words(parsed_text))
    total = sum(ref.values())
    if not total:
        return 0.0
    return sum(min(n, got[w]) for w, n in ref.items()) / total


# --- 2. Reading order --------------------------------------------------------


def _shingles(tokens: list[str], n: int) -> dict[tuple[str, ...], int]:
    """Position of each n-word sequence that occurs exactly once."""
    seen: dict[tuple[str, ...], int] = {}
    dupes: set[tuple[str, ...]] = set()
    for i in range(len(tokens) - n + 1):
        key = tuple(tokens[i : i + n])
        if key in seen:
            dupes.add(key)
        else:
            seen[key] = i
    return {k: v for k, v in seen.items() if k not in dupes}


def _lis_length(seq: list[int]) -> int:
    tails: list[int] = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def reading_order(reference_text: str, parsed_text: str, n: int = 5) -> float:
    """How much of the shared text appears in the same order.

    Take every 5-word sequence that occurs once in both texts, list their positions
    in the output in answer-key order, and measure the longest increasing run.
    Text from two columns interleaved line by line breaks those runs.
    """
    ref = _shingles(words(reference_text), n)
    got = _shingles(words(parsed_text), n)
    common = sorted((ref[k], got[k]) for k in ref.keys() & got.keys())
    if not common:
        return 0.0
    return _lis_length([pos for _, pos in common]) / len(common)


# --- 3. Section detection ----------------------------------------------------


def _norm_heading(h: str) -> str:
    return " ".join(words(clean_heading(h)))


def section_f1(reference_headings: list[str], parsed_headings: list[str], threshold: float = 0.8) -> dict:
    """Precision, recall and F1 of headings, matched one-to-one by fuzzy string similarity."""
    ref = [h for h in (_norm_heading(x) for x in reference_headings) if h]
    got = [h for h in (_norm_heading(x) for x in parsed_headings) if h]
    if not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    unmatched = list(got)
    hits = 0
    for r in ref:
        best, best_i = 0.0, -1
        for i, g in enumerate(unmatched):
            score = SequenceMatcher(None, r, g).ratio()
            if score > best:
                best, best_i = score, i
        if best >= threshold:
            hits += 1
            unmatched.pop(best_i)
    precision = hits / len(got) if got else 0.0
    recall = hits / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


# --- 4. Noise ----------------------------------------------------------------

_LIGATURES = re.compile("[ﬀ-ﬆ]")
_BROKEN_HYPHEN = re.compile(r"\b[a-z]{2,}-\s+[a-z]{2,}\b")
_PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,3}\s*$", re.MULTILINE)
_ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d", re.IGNORECASE)


def noise(parsed_text: str) -> dict:
    """Count leftovers that pollute chunks, per 1,000 words of output."""
    n_words = max(len(parsed_text.split()), 1)
    lines = [ln.strip() for ln in parsed_text.splitlines() if len(ln.strip()) > 10]
    repeated = sum(c for c in Counter(lines).values() if c >= 3)  # running headers/footers
    counts = {
        "ligatures": len(_LIGATURES.findall(parsed_text)),
        "broken_hyphens": len(_BROKEN_HYPHEN.findall(parsed_text)),
        "page_number_lines": len(_PAGE_NUMBER_LINE.findall(parsed_text)),
        "arxiv_stamps": len(_ARXIV_STAMP.findall(parsed_text)),
        "repeated_lines": repeated,
    }
    per_1k = sum(counts.values()) * 1000 / n_words
    counts["per_1k_words"] = per_1k
    counts["score"] = max(0.0, 1.0 - per_1k / 20.0)  # 20+ junk items per 1k words scores 0
    return counts


# --- 5. Tables ---------------------------------------------------------------


def tables_score(reference_count: int, parsed_count: int) -> float:
    """1.0 when the counts match; falls off for both missing and extra tables."""
    if reference_count == 0:
        return 1.0 if parsed_count == 0 else 0.5
    return max(0.0, 1.0 - abs(parsed_count - reference_count) / reference_count)


# --- 7. Speed ----------------------------------------------------------------

# Budget: ~17,000 pages (1,000 papers) in ~8 hours = ~1.7 s/page.
SPEED_FULL_MARKS_S = 0.5
SPEED_BUDGET_S = 1.7


def speed_score(seconds_per_page: float) -> float:
    """1.0 at or under 0.5 s/page, falling linearly to 0 at the 1.7 s/page budget."""
    if seconds_per_page <= SPEED_FULL_MARKS_S:
        return 1.0
    return max(0.0, 1.0 - (seconds_per_page - SPEED_FULL_MARKS_S) / (SPEED_BUDGET_S - SPEED_FULL_MARKS_S))


# --- Weighted total ----------------------------------------------------------

WEIGHTS = {
    "text": 0.35,  # mean of completeness and reading order
    "sections": 0.25,
    "tables": 0.15,
    "noise": 0.10,
    "speed": 0.15,
}


def weighted_total(text: float, sections: float, tables: float, noise_score: float, speed: float) -> float:
    parts = {"text": text, "sections": sections, "tables": tables, "noise": noise_score, "speed": speed}
    return sum(WEIGHTS[k] * v for k, v in parts.items())
