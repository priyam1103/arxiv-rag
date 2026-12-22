"""Draft a test-question set from the indexed chunks, using gemma4:12b.

Usage:
    uv run scripts/make_testset.py                  # ~60 answerable + ~8 unanswerable drafts
    uv run scripts/make_testset.py --answerable 80 --unanswerable 10 --seed 3

For each sampled chunk the model writes a question that the chunk answers, in different
words, plus a short reference answer. The chunk is the question's gold source; chunks that
overlap it heavily (neighbours sharing the same sentences) also count as correct.

Writes eval/questions.jsonl with status "draft". Review them in the app's "Test set" page
(accept / edit / reject) before trusting any numbers. Existing reviewed questions are kept:
re-running only adds new drafts.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from arxiv_rag import PROJECT_ROOT
from arxiv_rag.chunking import read_jsonl

CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks" / "s3_structure_512"
OUT = PROJECT_ROOT / "eval" / "questions.jsonl"

# How many drafts of each chunk type (proportions of --answerable)
MIX = {"text": 0.58, "table": 0.17, "figure": 0.13, "abstract": 0.12}
MIN_TOKENS = {"text": 120, "table": 80, "figure": 40, "abstract": 100}


class QA(BaseModel):
    question: str = Field(description="A question a researcher might ask that this passage answers")
    answer: str = Field(description="A short answer (one or two sentences) taken from the passage")


class Unanswerable(BaseModel):
    questions: list[str]


ANSWERABLE_PROMPT = """You write test questions for a search system over recent arXiv papers about retrieval-augmented generation.

Given ONE passage from a paper, write ONE question that this passage answers.
Rules:
- Ask what a researcher would naturally ask. Do not copy phrases from the passage; paraphrase.
- The question must make sense on its own, without seeing the passage. If it is about a specific method,
  system or paper, name it (e.g. "In ENCORE, ..."); never say "this paper", "the authors" or "the passage".
- Ask about a specific fact, result, design choice or definition that the passage actually states.
- The answer must be fully supported by the passage. Keep it to one or two sentences."""

UNANSWERABLE_PROMPT = """You write test questions for a search system over a small collection of recent arXiv papers about
retrieval-augmented generation (RAG). Write {n} questions that sound like they belong to this field but that such
a collection would almost certainly NOT answer: e.g. exact hyperparameters of well-known older models, company
facts, events, or details of systems that are not RAG papers. Each must be a single clear question."""


def word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def alternates(chunk, paper_chunks) -> list[str]:
    """Other chunks of the same paper that share most of this chunk's text (overlap
    between neighbours). Finding one of them counts as finding the answer."""
    src = word_ngrams(chunk.text)
    if not src:
        return []
    out = []
    for c in paper_chunks:
        if c.chunk_id == chunk.chunk_id:
            continue
        shared = len(src & word_ngrams(c.text)) / len(src)
        if shared >= 0.4:
            out.append(c.chunk_id)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answerable", type=int, default=60)
    ap.add_argument("--unanswerable", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="gemma4:12b")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_paper = {f.stem: read_jsonl(f) for f in sorted(CHUNKS_DIR.glob("*.jsonl"))}
    existing = [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []
    used = {q.get("gold_chunk_id") for q in existing}

    # Sample: per type, spread across papers (at most 2 per paper per type), skipping short chunks.
    picks = []
    for ctype, share in MIX.items():
        want = round(args.answerable * share)
        pool = [
            c for chunks in by_paper.values() for c in chunks
            if c.chunk_type == ctype and c.token_count >= MIN_TOKENS[ctype] and c.chunk_id not in used
        ]
        rng.shuffle(pool)
        per_paper: dict[str, int] = {}
        for c in pool:
            if len([p for p in picks if p.chunk_type == ctype]) >= want:
                break
            if per_paper.get(c.paper_id, 0) >= 2:
                continue
            per_paper[c.paper_id] = per_paper.get(c.paper_id, 0) + 1
            picks.append(c)

    llm = ChatOllama(model=args.model, temperature=0.3, num_ctx=4096, reasoning=False, keep_alive="30m")
    writer = llm.with_structured_output(QA, method="json_schema")
    new: list[dict] = []
    for i, c in enumerate(picks, start=1):
        passage = f"Paper: {c.title}\nSection: {' > '.join(c.section_path) or c.chunk_type}\n\n{c.text}"
        try:
            qa = writer.invoke([SystemMessage(ANSWERABLE_PROMPT), HumanMessage(passage)])
        except Exception as exc:
            print(f"[{i:>3}] {c.chunk_id} failed: {exc}")
            continue
        new.append({
            "id": uuid.uuid4().hex[:10],
            "status": "draft",
            "answerable": True,
            "question": qa.question.strip(),
            "reference_answer": qa.answer.strip(),
            "chunk_type": c.chunk_type,
            "paper_id": c.paper_id,
            "gold_chunk_id": c.chunk_id,
            "alt_chunk_ids": alternates(c, by_paper[c.paper_id]),
            "source": "gemma4:12b",
        })
        print(f"[{i:>3}/{len(picks)}] {c.chunk_type:<8} {c.paper_id}  {qa.question[:90]}")

    if args.unanswerable:
        try:
            out = llm.with_structured_output(Unanswerable, method="json_schema").invoke(
                [SystemMessage(UNANSWERABLE_PROMPT.format(n=args.unanswerable)), HumanMessage("Write them now.")]
            )
            for q in out.questions[: args.unanswerable]:
                new.append({
                    "id": uuid.uuid4().hex[:10], "status": "draft", "answerable": False, "question": q.strip(),
                    "reference_answer": "", "chunk_type": None, "paper_id": None, "gold_chunk_id": None,
                    "alt_chunk_ids": [], "source": "gemma4:12b",
                })
                print(f"[ unans ] {q[:100]}")
        except Exception as exc:
            print(f"unanswerable questions failed: {exc}")

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for q in existing + new:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"\n{len(new)} new drafts; {len(existing) + len(new)} questions in {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
