"""Qdrant schema for chunk search (decided 2026-12-22, see README "Qdrant schema").

- One collection per experiment: arxiv_chunks__<strategy>__<embedding>
- The app always queries the alias ALIAS, which points at the active collection.
- One point per chunk; point id = uuid5(chunk_id), so re-runs overwrite.
- Two named vectors: dense (qwen3-embedding:4b, 2,560 dims, cosine) and bm25 (sparse, IDF).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from arxiv_rag.chunking import Chunk

ALIAS = "arxiv_chunks"
DENSE = "dense"
SPARSE = "bm25"
DENSE_DIM = 2560
EMBED_TAG = "qwen3e4b"  # short name of the embedding model, used in collection names
EMBED_MODEL = "qwen3-embedding:4b"
SCHEMA_VERSION = 1

# Fixed namespace so the same chunk_id always maps to the same point id.
_POINT_NAMESPACE = uuid.UUID("6f1c2e4a-8b7d-4c1e-9a3f-2d5e7b9c1a04")

# Payload fields that get an index for filtering. Everything else is stored but not indexed.
PAYLOAD_INDEXES: dict[str, qm.PayloadSchemaType] = {
    "chunk_id": qm.PayloadSchemaType.KEYWORD,
    "paper_id": qm.PayloadSchemaType.KEYWORD,
    "arxiv_id": qm.PayloadSchemaType.KEYWORD,
    "chunk_type": qm.PayloadSchemaType.KEYWORD,
    "top_section": qm.PayloadSchemaType.KEYWORD,
    "authors": qm.PayloadSchemaType.KEYWORD,
    "categories": qm.PayloadSchemaType.KEYWORD,
    "primary_category": qm.PayloadSchemaType.KEYWORD,
    "published": qm.PayloadSchemaType.DATETIME,
    "text_source": qm.PayloadSchemaType.KEYWORD,
}


def collection_name(strategy_dir: str, dense_dim: int = DENSE_DIM) -> str:
    """'s3_structure_512' -> 'arxiv_chunks__s3-512__qwen3e4b-2560'."""
    prefix, *_, size = strategy_dir.split("_")
    return f"{ALIAS}__{prefix}-{size}__{EMBED_TAG}-{dense_dim}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def create_collection(client: QdrantClient, name: str, dense_dim: int = DENSE_DIM, recreate: bool = False) -> None:
    """Create the collection with both named vectors and all payload indexes."""
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE: qm.VectorParams(
                size=dense_dim,
                distance=qm.Distance.COSINE,
                hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=128),
            )
        },
        sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(collection_name=name, field_name=field, field_schema=schema)


def point_alias_to(client: QdrantClient, collection: str, alias: str = ALIAS) -> None:
    """Atomically make `alias` point at `collection` (replacing any previous target)."""
    client.update_collection_aliases(
        change_aliases_operations=[
            qm.DeleteAliasOperation(delete_alias=qm.DeleteAlias(alias_name=alias)),
            qm.CreateAliasOperation(create_alias=qm.CreateAlias(collection_name=collection, alias_name=alias)),
        ]
        if alias in {a.alias_name for a in client.get_aliases().aliases}
        else [qm.CreateAliasOperation(create_alias=qm.CreateAlias(collection_name=collection, alias_name=alias))]
    )


def build_payload(
    chunk: Chunk,
    *,
    primary_category: str | None,
    parser: str,
    page_sources: dict[str, str] | None = None,
) -> dict:
    """The JSON stored on each point (see README for the field list)."""
    source = "text_layer"
    if chunk.page is not None and page_sources and str(chunk.page) in page_sources:
        source = page_sources[str(chunk.page)].split("->")[0]  # "ocr->figure" -> "ocr"
    return {
        # identity
        "chunk_id": chunk.chunk_id,
        "paper_id": chunk.paper_id,
        "arxiv_id": chunk.paper_id.rsplit("v", 1)[0],
        # content
        "text": chunk.text,
        "chunk_type": chunk.chunk_type,
        "section_path": chunk.section_path,
        "top_section": chunk.section_path[0] if chunk.section_path else None,
        "position": chunk.position,
        "token_count": chunk.token_count,
        # paper
        "title": chunk.title,
        "authors": chunk.authors,
        "categories": chunk.categories,
        "primary_category": primary_category,
        "published": chunk.published,
        # figures
        "image_path": chunk.image_path,
        "page": chunk.page,
        # links
        "parent_id": chunk.parent_id,
        "prev_id": chunk.prev_id,
        "next_id": chunk.next_id,
        # provenance
        "strategy": chunk.strategy,
        "parser": parser,
        "embed_model": EMBED_MODEL,
        "text_source": source,
        "schema_version": SCHEMA_VERSION,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }
