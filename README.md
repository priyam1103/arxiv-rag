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

## Query pipeline (in design)

A LangGraph graph; one question's path:

0. **Load chat**: `PostgresSaver` checkpointer loads the thread (messages, active papers)
1. **Understand**: regex hints (arXiv ID, Fig/Table, year, paper title); LLM condensation only for follow-ups
2. **Hybrid search**: dense + BM25 legs, plus soft scoped legs (named paper, figures/tables) when detected
3. **Rerank**: cross-encoder over ~50 candidates
4. **Build context**: ~8 chunks / ~5k tokens, per-paper cap, grouped by paper; figure PNG when asked
5. **Generate**: gemma4:12b with numbered sources `[n]`, streamed; below the evidence threshold reply "not in the papers"
6. **Check**: citations point to real sources (entailment check later)
7. **Reply**: answer + sources + figures
8. **Save**: messages, cited chunk IDs and active papers to PostgreSQL (never chunk text)

**Decided (2026-12-22):**
- **PostgreSQL** for chats, users and LangGraph state (replaces the SQLite idea)
- **Fusion in Python**: Qdrant runs each leg; our code merges with RRF (k=60 to start, per-leg
  weights) and keeps every chunk's per-leg rank, so dense-only, BM25-only, weighted and
  score-based fusion are one setting away

Research behind the design: `reports/RAG query pipeline methods.md`.

**Baseline built** (`src/arxiv_rag/query/`, no reranker yet):

```bash
docker compose up -d qdrant postgres
uv run scripts/ask.py "How does ENCORE keep the query private?"
uv run scripts/ask.py --chat my-chat "Does it work for images too?"   # follow-up, same chat
uv run scripts/ask.py --debug "..."                                   # show context + per-leg ranks
uv run streamlit run app.py               # chat UI at http://localhost:8501
uv run scripts/check_system.py            # 32 health checks incl. test questions (~20 s)
uv run scripts/check_system.py --quick    # services, data, Qdrant, search only (no LLM)
```

**Chat UI** (`app.py`, Streamlit): streamed answers, chat list and follow-ups (stored in Postgres,
shared with `ask.py --chat`), sources with arXiv links, cited figure images shown inline, and a
"How this answer was made" panel with hints, step timings and per-leg ranks of every source.

**Traces** (`pages/1_Traces.py`, table `query_traces` in Postgres): every question gets a full
trace, written step by step: hints and follow-up rewrite, each search leg's results (rank,
Qdrant score, paper, section), the fused list with each leg's RRF contribution, rerank
(empty until a reranker exists), the context chunks plus skipped candidates with reasons, the
exact prompt, raw and final answer, citation check, settings and timings. Open it from the
sidebar or "View full trace" under any answer.

**Reranker** (`src/arxiv_rag/rerank/`): Qwen3-Reranker-0.6B re-scores the top 20 fused candidates
(P("yes, this passage answers the question"), 0-1) on the GPU in about 1 s. If the best score is
below 0.5 the answer is "not in the papers" without calling the LLM. To make room on the 12 GB
GPU, query embeddings now run on the CPU (0.17 s per question).

**Test set and retrieval evaluation**: `uv run scripts/make_testset.py` drafts questions from chunks
with gemma4:12b into `eval/questions.jsonl`; review them on the app's **Test set** page; then
`uv run scripts/eval_retrieval.py [--rerank] [--include-drafts] --label NAME` writes per-question
results and appends to `results/eval/summary.csv`. On the 60 draft questions (unreviewed):

| | recall@50 | hit@1 | hit@5 | hit@8 | MRR@10 | s/question |
|---|---|---|---|---|---|---|
| fusion only | 1.00 | 0.63 | 0.97 | 0.98 | 0.77 | 0.04 |
| + reranker, top 20 | 1.00 | **0.80** | 0.98 | **1.00** | **0.89** | 1.2 |
| + reranker, top 50 | 1.00 | 0.80 | 0.98 | 1.00 | 0.89 | 2.6 |

Best rerank score: answerable questions all >= 0.99; unanswerable median 0.05 (7 of 8 below 0.5).

**Settings** (`pages/2_Settings.py`, table `rag_settings`): all tunable parameters in one place.
Search & fusion (method rrf / dense_only / bm25_only, k, leg weights, results per leg, candidates
kept, hnsw_ef, paper/figure legs on or off, query instruction), follow-up rewriting (on/off,
history length, prompt), context (chunks, tokens, per-paper cap and when it applies) and
answering (model, temperature, context window, thinking mode, answer prompt). Every save is a
new version and becomes active; the next question uses it, no restart. Earlier versions can be
re-activated, and each trace records the version it ran with. Pipeline code changes are picked up by the
running app automatically (no restart needed after the first one).

Measured on the RTX 3060 with both models resident: about 7 s per answer, first words after
about 3 s; search 0.1-0.2 s. Query embeddings load qwen3-embedding:4b with a 512-token context
(about 2.6 GB) so it fits beside gemma4:12b; with the default context Ollama swapped the two
models on every question (first words after about 9-13 s).
