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
docker compose up -d qdrant postgres redis
uv run scripts/ask.py "How does ENCORE keep the query private?"
uv run scripts/ask.py --chat my-chat "Does it work for images too?"   # follow-up, same chat
uv run scripts/ask.py --debug "..."                                   # show context + per-leg ranks
uv run streamlit run app.py               # chat UI at http://localhost:8501
uv run scripts/check_system.py            # 36 health checks incl. test questions (~20 s)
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

**Test set**: `uv run scripts/make_testset.py` drafts questions from chunks with gemma4:12b into
`eval/questions.jsonl`; review them on the app's **Test set** page.

**Evaluation through the agent** (`src/arxiv_rag/eval/agent.py`): every test question is sent to the
same compiled LangGraph app the chat uses (own thread, Postgres checkpointer, active settings), and
the scores are read from the trace the agent stored. The eval has no search code of its own. Setting
overrides for a run go in the graph config (`settings_overrides`) and are recorded in each trace.
Eval chats and traces are deleted afterwards (`--keep` to inspect them on the Traces page).
Stop the Streamlit app first: only one copy of the reranker fits on the GPU.

```bash
uv run scripts/eval_agent.py --include-drafts --label rerank                      # retrieval mode: paused before generate
uv run scripts/eval_agent.py --include-drafts --mode full --label full            # whole agent incl. the answer
uv run scripts/eval_agent.py --include-drafts --set reranker_enabled=false --label no-rerank
uv run scripts/eval_compare.py --include-drafts      # 5 retrieval setups -> app's Eval page (bar charts)
```

The **Eval** page (`pages/4_Eval.py`) compares dense only, BM25 only, dense + BM25 with score
fusion, dense + BM25 with RRF, and RRF + reranker: recall, precision, hit rate and MRR at any k,
per gold chunk type, plus a per-question table where they disagree.

Results on the 68 draft questions (60 answerable, 8 unanswerable; not yet reviewed), 2026-12-22:

| Setup (retrieval mode) | Recall@5 | Precision@5 | Hit@1 | Hit@5 | MRR@5 | gold in context | unanswerable refused | s/q |
|---|---|---|---|---|---|---|---|---|
| Dense only | 0.70 | 0.23 | 0.50 | 0.82 | 0.61 | 0.87 | 0/8 | 0.23 |
| BM25 only | 0.91 | 0.29 | 0.75 | 0.97 | 0.84 | 0.97 | 0/8 | 0.22 |
| Dense + BM25, score fusion | 0.88 | 0.28 | 0.72 | 0.95 | 0.81 | 0.97 | 0/8 | 0.22 |
| Dense + BM25, RRF | 0.88 | 0.29 | 0.62 | 0.97 | 0.75 | 0.97 | 0/8 | 0.22 |
| RRF + reranker (top 20) | 0.91 | 0.28 | 0.82 | 0.98 | 0.90 | 1.00 | 7/8 | 1.21 |

Full mode (answer written): reranker off 4.7 s/q, gold chunk cited in 93% of answers, 6/8
unanswerable refused by the LLM itself; reranker on 5.6 s/q, gold cited in 97%, 7/8 refused by the
evidence gate; 0 invalid citations in both. The one unanswerable question that gets through ("exact
number of GPUs used to train Llama 3", best rerank score 0.93) is close to text in the papers.
Caution: the questions were written by an LLM from single chunks, so they share wording with their
gold chunk, which favours BM25; dense retrieval should be re-checked on reviewed, paraphrased questions.

**Answer cache** (`src/arxiv_rag/cache/`, Redis 8 in Docker): repeated questions skip the LLM.

| Tier | Checked | Key | Hit costs |
|---|---|---|---|
| 1 | right after understanding the question (not for follow-ups) | normalised question + all settings + `index:version` | ~0.01 s |
| 2 | after rerank, before `generate` | question sent to the LLM + generation settings + hash of every numbered source as it appears in the prompt | ~1.2 s (search + rerank, no LLM) |

Papers changing never serves an old answer:
- Tier 2 contains the sources themselves, so a deleted paper, a new paper that ranks into the
  context, or a re-parsed chunk all change the key.
- Tier 1 includes `index:version`, which ingest and delete raise with `cache.bump_index_version()`.
- `cache.purge_paper(id)` also removes a deleted paper's cached answers right away, through the reverse
  index `paper:<id>:keys`.
- Any settings change starts fresh.

Other behaviour:
- Two identical new questions at the same time: only one generates, the other waits for its answer
  (Redis lock).
- Answers are kept 7 days, "not in the papers" 1 day; both are set on the Settings page, where the
  cache can also be switched off.
- Redis evicts only expiring keys (`volatile-lru`, 512 MB), so the job queue and the index version
  are never evicted.
- If Redis is down, questions are answered normally.
- Evals always run with the cache off.
- Hits are marked under the answer and on the Traces page, with a link to the original trace.

```bash
docker compose up -d redis
uv run scripts/check_cache.py    # 12 end-to-end cache checks through the real graph (~1 min)
```

**Upload your own PDFs** (`pages/5_Upload.py`, `src/arxiv_rag/ingest/`): any PDF up to 50 MB / 100 pages
goes through the same parse → chunk → embed → index code as the arXiv papers (the batch scripts now
call the same functions). A Redis + RQ worker (`uv run scripts/ingest_worker.py`) runs one job at a
time, with status in the `ingest_jobs` table. Delete removes an upload's points, files and cached
answers. Details: `docs/upload.md`.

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
