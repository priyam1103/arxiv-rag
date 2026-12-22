"""Reranking: re-score search candidates against the question with a cross-encoder-style model."""

from __future__ import annotations

from functools import lru_cache

from .qwen import MODEL_NAME, QwenReranker, doc_text, pick_device


@lru_cache(maxsize=2)
def get_reranker(device: str = "auto") -> QwenReranker:
    """One loaded reranker per device, reused across questions."""
    return QwenReranker(device=device)


__all__ = ["MODEL_NAME", "QwenReranker", "doc_text", "get_reranker", "pick_device"]
