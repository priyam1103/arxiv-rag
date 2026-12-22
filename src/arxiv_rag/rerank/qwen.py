"""Qwen3-Reranker-0.6B: scores how well each candidate passage answers the question.

It is a small LLM asked a yes/no question per (question, passage) pair:
"Does this document meet the requirements of the query?" The score is P("yes"), 0..1.
Prompt format and scoring follow the model card (Qwen/Qwen3-Reranker-0.6B).

Runs in-process with transformers, on the GPU if there is room, otherwise on the CPU.
"""

from __future__ import annotations

import logging
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger(__name__)

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_INSTRUCTION = "Given a question about research papers, judge whether the passage helps answer the question"
MAX_DOC_TOKENS = 700  # our chunks are <= 512 tokens plus a title/section prefix
GPU_HEADROOM_GB = 1.8  # free GPU memory needed to load on CUDA (weights ~1.2 GB + activations)

_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def pick_device(requested: str = "auto") -> str:
    if requested in ("cpu", "cuda"):
        return requested if requested == "cpu" or torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free / 1e9 >= GPU_HEADROOM_GB:
            return "cuda"
    return "cpu"


class QwenReranker:
    def __init__(self, device: str = "auto", batch_size: int = 8, instruction: str = DEFAULT_INSTRUCTION):
        self.device = pick_device(device)
        self.batch_size = batch_size
        self.instruction = instruction
        start = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(self.device).eval()
        if self.device == "cpu":
            torch.set_num_threads(max(1, torch.get_num_threads()))
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")
        self._prefix_ids = self.tok.encode(_PREFIX, add_special_tokens=False)
        self._suffix_ids = self.tok.encode(_SUFFIX, add_special_tokens=False)
        self.load_seconds = round(time.perf_counter() - start, 1)
        log.info("Qwen3-Reranker on %s (loaded in %.1fs)", self.device, self.load_seconds)

    def _encode(self, query: str, doc: str) -> list[int]:
        doc_ids = self.tok.encode(doc, add_special_tokens=False)[:MAX_DOC_TOKENS]
        body = f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: "
        return self._prefix_ids + self.tok.encode(body, add_special_tokens=False) + doc_ids + self._suffix_ids

    @torch.no_grad()
    def score(self, query: str, docs: list[str]) -> list[float]:
        """P(yes) for each document, in input order."""
        scores: list[float] = []
        for i in range(0, len(docs), self.batch_size):
            batch = [self._encode(query, d) for d in docs[i : i + self.batch_size]]
            enc = self.tok.pad({"input_ids": batch}, padding=True, return_tensors="pt").to(self.device)
            # logits_to_keep=1: only score the last position (all we need), instead of
            # batch x seq_len x 151k-word vocabulary, which needs >1 GB of GPU memory.
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1).float()
            scores.extend(torch.softmax(pair, dim=1)[:, 1].tolist())
        return scores

    def score_candidates(self, query: str, candidates) -> list[float]:
        """Score search Candidates (payload must include text, title and section_path)."""
        docs = [doc_text(c.payload) for c in candidates]
        return self.score(query, docs)


def doc_text(payload: dict) -> str:
    """What the reranker reads: title and section path (like the embedded text), then the chunk."""
    where = " > ".join(payload.get("section_path") or []) or payload.get("chunk_type", "")
    return f"{payload.get('title', '')}\n{where}\n\n{payload.get('text', '')}"
