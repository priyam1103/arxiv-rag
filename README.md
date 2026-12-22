# arxiv-rag

A hands-on RAG project over arXiv papers (cs.CL + cs.IR), built step by step to learn
each layer in depth.

**Stack decided so far:** full-PDF arXiv papers · LangChain (indexing) · LangGraph (query
flow) · Ollama local models (**gemma4:12b** main LLM, also reads figure images and writes
test questions; **qwen3-embedding:4b** for embeddings, chosen over bge-m3 on English MTEB
retrieval, 68.5 vs. unranked; judge not decided, gemma4:26b-a4b proposed) ·
Qdrant in Docker (hybrid dense + sparse search) · **Docling (rich) for PDF parsing**:
layout + table models, equations to LaTeX, figures saved as PNG crops with captions.

## Parsing decision (2026-12-22)

Compared on 50 papers (45 with an arXiv-HTML answer key):

| Parser | Text | Sections | Tables | Noise | s/page | Total | Equations | Figures |
|---|---|---|---|---|---|---|---|---|
| PyMuPDF4LLM | 0.957 | 0.892 | 0.894 | 0.828 | 0.22 | 0.924 | garbled OCR | OCR'd text only |
| Docling | 0.961 | 0.875 | 0.951 | 0.904 | 0.16 | 0.938 | dropped | placeholder |
| **Docling (rich)** | 0.961 | 0.875 | 0.951 | 0.984 | 0.29 | 0.935 | **LaTeX** | **PNG + caption** |

Chosen: Docling (rich). GROBID was not run: arXiv's API already gives clean metadata and
Docling separated references in every paper. Known weak spots: multi-panel figures are
split into pieces with the caption on one of them, some bold labels become headings, and
a few LaTeX tokens are misread.

## Layout

```
src/arxiv_rag/
  parsing/            one adapter per parser, all returning ParsedDoc
    base.py           ParsedDoc, Section, Table + shared Markdown helpers
    pymupdf_parser.py docling_parser.py grobid_parser.py
  eval/
    reference.py      answer key built from arXiv's HTML version of each paper
    parsing_metrics.py
scripts/
  fetch_papers.py          download metadata + PDFs
  fetch_reference_html.py  download arXiv HTML and build the answer key
  run_parsers.py           run parsers over the PDFs
  eval_parsing.py          score parsers -> results/parse_eval.csv
data/                      (git-ignored) raw PDFs, answer key, parser output
```

## Current experiment: which PDF parser?

Parsers: **PyMuPDF4LLM** (fast baseline), **Docling** (layout + table models),
**GROBID** (built for scientific papers, runs in Docker).

Automatic scores, all 0–1 and higher is better:

| Score | Meaning | Weight |
|---|---|---|
| completeness + reading order | words recovered, and in the right order (catches two-column mixing) | 35% |
| section F1 | headings found vs. the answer key | 25% |
| tables | table count vs. the answer key | 15% |
| noise | page numbers, running headers, ligatures, broken hyphens per 1k words | 10% |
| speed | full marks ≤ 0.5 s/page, zero at the 1.7 s/page budget (1,000 papers overnight) | 15% |

Plus a manual 1–5 review of tables, equations and readability on 10 papers.

## Commands

```bash
uv run scripts/fetch_papers.py --max 50
uv run scripts/fetch_reference_html.py
uv sync --extra pymupdf            # or --extra docling, or --all-extras
docker compose up -d grobid
uv run scripts/run_parsers.py --parser all
uv run scripts/eval_parsing.py
uv run scripts/run_chunking.py                       # S1-S3 chunks -> data/chunks/
docker compose up -d qdrant                          # http://localhost:6333/dashboard
uv run --directory scripts python index_chunks.py    # embed S3 chunks + load Qdrant
```

Indexing measured on the RTX 3060: 3,282 S3 chunks (50 papers) in 332 s, about 10 chunks/s
for qwen3-embedding:4b, so about 2 hours for 1,000 papers. Re-runs reuse the disk cache (2 s).

## Qdrant schema (decided 2026-12-22)

- **Collections:** one per experiment, named `arxiv_chunks__<strategy>__<embedding>`, e.g.
  `arxiv_chunks__s3-512__qwen3e4b-2560`. The app always queries the alias **`arxiv_chunks`**,
  so switching versions is one alias change.
- **Point = one chunk.** ID = `uuid5(namespace, chunk_id)`: stable, so re-runs overwrite.
- **Vectors:**
  - `dense`: 2,560 dims (qwen3-embedding:4b, full size), cosine, HNSW m=16, ef_construct=128
  - `bm25`: sparse, IDF modifier (term weights from FastEmbed BM25)
- **Payload:**

| Group | Fields | Indexed for filtering |
|---|---|---|
| Identity | chunk_id, paper_id, arxiv_id | all three |
| Content | text, chunk_type, section_path, top_section, position, token_count | chunk_type, top_section |
| Paper | title, authors, categories, primary_category, published | authors, categories, primary_category, published |
| Figures | image_path, page | — |
| Links | parent_id, prev_id, next_id | — (looked up by ID) |
| Provenance | strategy, parser, embed_model, text_source, schema_version, indexed_at | text_source |

- **Disk cache:** `data/embeddings/qwen3e4b/<paper_id>.npz` keeps full dense vectors, so any
  collection can be rebuilt in seconds without re-embedding.
