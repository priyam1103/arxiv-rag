"""Turning text into vectors.

Dense:  qwen3-embedding:4b through Ollama (2,560 dims, normalised).
        Documents are embedded as-is; QUERIES get an instruction prefix, as the
        Qwen3-Embedding model card asks.
Sparse: BM25 term weights from FastEmbed ("Qdrant/bm25"); Qdrant adds the IDF part.

Dense vectors are cached on disk per paper, keyed by a hash of the exact text that
was embedded, so re-running only embeds chunks whose text actually changed.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests

from arxiv_rag import DATA_DIR

from .schema import DENSE_DIM, EMBED_MODEL, EMBED_TAG

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_CACHE_DIR = DATA_DIR / "embeddings" / EMBED_TAG
QUERY_INSTRUCTION = "Given a question about research papers, retrieve passages that answer the question"


def format_query(question: str, instruction: str | None = None) -> str:
    """Qwen3-Embedding expects queries (not documents) in this instruction format."""
    return f"Instruct: {instruction or QUERY_INSTRUCTION}\nQuery: {question}"


def embed_dense(
    texts: list[str],
    batch_size: int = 16,
    num_ctx: int | None = None,
    keep_alive: str | None = None,
    num_gpu: int | None = None,
) -> np.ndarray:
    """Embed texts with Ollama. Returns float32 array of shape (n, DENSE_DIM), L2-normalised.

    num_ctx: context window to load the model with. Queries use a small one (see
    embed_queries) so the embedding model fits on the GPU next to gemma4:12b.
    """
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        body: dict = {"model": EMBED_MODEL, "input": texts[i : i + batch_size], "truncate": False}
        options = {}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if num_gpu is not None:
            options["num_gpu"] = num_gpu  # 0 = run on the CPU
        if options:
            body["options"] = options
        if keep_alive:
            body["keep_alive"] = keep_alive
        resp = requests.post(
            f"{OLLAMA_URL}/api/embed",
            # truncate=False: fail loudly instead of silently cutting a too-long input
            json=body,
            timeout=600,
        )
        resp.raise_for_status()
        out.extend(resp.json()["embeddings"])
    arr = np.asarray(out, dtype=np.float32)
    if arr.shape[1] != DENSE_DIM:
        raise ValueError(f"expected {DENSE_DIM} dims, got {arr.shape[1]}")
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)  # Ollama already normalises; be sure
    return arr


QUERY_NUM_CTX = 512  # questions are short
QUERY_KEEP_ALIVE = "30m"
# Query embeddings run on the CPU (num_gpu=0): one short question takes ~0.17 s there, and it
# leaves the GPU to gemma4:12b plus the reranker (which scores 30-50 passages and needs the GPU).
QUERY_ON_CPU = True


def embed_queries(queries: list[str], instruction: str | None = None) -> np.ndarray:
    """Dense vectors for questions (instruction-prefixed)."""
    return embed_dense(
        [format_query(q, instruction) for q in queries],
        num_ctx=QUERY_NUM_CTX,
        keep_alive=QUERY_KEEP_ALIVE,
        num_gpu=0 if QUERY_ON_CPU else None,
    )


@lru_cache(maxsize=1)
def _bm25():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding("Qdrant/bm25")


def embed_sparse(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    """BM25 document vectors as (indices, values) pairs."""
    return [(e.indices.tolist(), e.values.tolist()) for e in _bm25().embed(texts)]


def embed_sparse_query(text: str) -> tuple[list[int], list[float]]:
    e = next(iter(_bm25().query_embed(text)))
    return e.indices.tolist(), e.values.tolist()


# --- disk cache ---------------------------------------------------------------


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def cache_path(strategy_dir: str, paper_id: str) -> Path:
    return EMBED_CACHE_DIR / strategy_dir / f"{paper_id}.npz"


def load_cache(path: Path) -> dict[str, np.ndarray]:
    """{text_hash: vector} for a paper, or {} if nothing is cached yet."""
    if not path.exists():
        return {}
    data = np.load(path)
    return dict(zip(data["hashes"].tolist(), data["vectors"]))


def save_cache(path: Path, hashes: list[str], vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, hashes=np.asarray(hashes), vectors=vectors.astype(np.float32))
