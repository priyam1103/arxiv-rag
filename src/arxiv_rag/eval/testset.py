"""The test-question set (eval/questions.jsonl): load, save, and look up gold chunks."""

from __future__ import annotations

import json
from pathlib import Path

from arxiv_rag import PROJECT_ROOT

TESTSET_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
STATUSES = ("draft", "accepted", "rejected")


def load(path: Path = TESTSET_PATH) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(questions: list[dict], path: Path = TESTSET_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))
    tmp.replace(path)  # atomic: a crash never leaves a half-written file


def usable(questions: list[dict], include_drafts: bool = False) -> list[dict]:
    """Questions to evaluate on: accepted ones (plus drafts if asked), never rejected."""
    ok = {"accepted", "draft"} if include_drafts else {"accepted"}
    return [q for q in questions if q.get("status") in ok]


def gold_ids(q: dict) -> set[str]:
    """Chunk IDs that count as finding the answer."""
    return {q["gold_chunk_id"], *q.get("alt_chunk_ids", [])} if q.get("gold_chunk_id") else set()
