# arXiv RAG

**A retrieval-augmented question-answering system over arXiv research papers that runs entirely on
one consumer GPU.** Ask a question in a chat, get an answer written from the papers with numbered
citations, the sections and pages they came from, and the figures they point to. You can upload
your own PDFs and ask about them too.

It was built step by step to understand every layer of a production RAG system, not just to make
one work. Each stage was designed on a whiteboard first, the alternatives were compared, one was
chosen for stated reasons, and then it was measured. This README is that decision log: what was
built, why, what else was considered, and what the numbers say.

![System architecture](docs/architecture.svg)

<sub>Numbered circles follow one paper into the index (1–3) and one question through the system
(4–11). Red arrows are planned work. Regenerate with `uv run python docs/make_architecture.py`;
a PNG copy is in `docs/architecture.png`.</sub>

---

## Highlights

- **Fully local.** gemma4:12b (answers, figure reading, OCR), qwen3-embedding:4b and
  Qwen3-Reranker-0.6B, all on an RTX 3060 with 12 GB. No paid APIs, no data leaves the machine.
- **Hybrid search done in the open.** Dense and BM25 searches run in Qdrant. The fusion runs in our
  own Python (RRF, k = 60), so every chunk keeps its rank in every search list and you can see
  exactly why it ranked where it did.
- **Measured, not assumed.** The evaluation runs the *same* LangGraph app the chat uses, with five
  retrieval setups compared on recall, precision, hit rate and MRR. The reranker lifts hit@1 from
  **0.62 to 0.82** and MRR@5 from **0.75 to 0.90**, and refuses **7 of 8** unanswerable
  questions before the LLM is called.
- **Grounded or silent.** An evidence gate answers "not in the papers" when the best reranked
  passage scores below 0.5, and every `[n]` citation is checked against the real sources.
  In full runs **0 invalid citations** came back, and the correct passage was cited in **97%** of answers.
- **Every question is traceable.** A full trace for each question shows: the follow-up rewrite,
  each search list's results, the fused list with per-list contributions, reranker scores, the
  context, and skipped chunks with the reason they were skipped. It also stores the exact prompt,
  the raw and final answer, the settings version used and timings.
- **Production concerns handled.** There's a two-tier Redis answer cache (0.01 s for a repeated
  question) that can never serve a stale answer when papers are added or deleted. PDF uploads go
  through a background job queue. Settings are versioned and changeable at runtime, and 41
  automated health checks plus 12 cache checks run end to end.

## Contents

1. [Quick start](#quick-start)
2. [Constraints that shaped everything](#constraints-that-shaped-everything)
3. [Decision log](#decision-log)
   1. [Scope: data, framework, models](#1-scope-data-framework-and-models)
   2. [Parsing PDFs](#2-parsing-pdfs-docling-rich-mode)
   3. [Chunking](#3-chunking-structure-aware-s3)
   4. [Vector database and schema](#4-vector-database-and-schema-qdrant)
   5. [Embedding and indexing](#5-embedding-and-indexing)
   6. [The query pipeline](#6-the-query-pipeline-langgraph)
   7. [Hybrid search and fusion](#7-hybrid-search-and-fusion)
   8. [Reranking and the evidence gate](#8-reranking-and-the-evidence-gate)
   9. [Answering and citations](#9-answering-and-citations)
   10. [Fitting it all on 12 GB](#10-fitting-it-all-on-12-gb)
   11. [Observability: traces and versioned settings](#11-observability-traces-and-versioned-settings)
   12. [Evaluation](#12-evaluation-through-the-real-agent)
   13. [Answer cache](#13-answer-cache-redis-two-tiers)
   14. [Uploading your own PDFs](#14-uploading-your-own-pdfs)
4. [Results at a glance](#results-at-a-glance)
5. [Repository layout](#repository-layout)
6. [Command reference](#command-reference)
7. [What's next](#whats-next)

---

## Quick start

**Needs:** Linux, an NVIDIA GPU with 12 GB, Docker, [uv](https://docs.astral.sh/uv/),
[Ollama](https://ollama.com), Tesseract (only for the OCR fallback), Python ≥ 3.12.

```bash
# 1. services: Qdrant (vectors), Postgres (chats, traces, settings, jobs), Redis (cache, job queue)
docker compose up -d qdrant postgres redis

# 2. models (about 11 GB; the reranker downloads from Hugging Face on first use)
ollama pull gemma4:12b
ollama pull qwen3-embedding:4b

# 3. Python environment (Docling for parsing is an extra)
uv sync --extra docling

# 4. build the index: fetch papers, parse, chunk, embed + load Qdrant
uv run scripts/fetch_papers.py --max 50
uv run scripts/run_parsers.py --parser docling_rich
uv run scripts/run_chunking.py --strategy s3_structure
uv run --directory scripts python index_chunks.py

# 5. run it
uv run streamlit run app.py                # chat UI at http://localhost:8501
uv run scripts/ingest_worker.py            # optional: processes PDF uploads
uv run scripts/check_system.py             # 41 health checks, end to end (~30 s)
```

Command-line use without the UI:

```bash
uv run scripts/ask.py "How does ENCORE keep the query private?"
uv run scripts/ask.py --chat my-chat "Does it work for images too?"   # follow-up in the same chat
```

---

## Constraints that shaped everything

| Constraint | Consequence |
|---|---|
| One **RTX 3060, 12 GB**, 30 GB RAM | The LLM, reranker and embedder must share 12 GB. Every model choice and memory trick in §10 follows from this. |
| **Local only**, no paid APIs | Ollama for the LLM and embeddings, transformers for the reranker, Docker for all stores. |
| **Learning project** | Prefer components whose internals are visible: fusion in our code, traces of every step, settings changeable at runtime. |
| **~1,000 papers** target (50 indexed so far) | Small enough for one Qdrant node and full-size vectors; big enough that retrieval quality matters. |

---

## Decision log

### 1. Scope: data, framework and models

| Decision | Chosen | Why | Considered |
|---|---|---|---|
| Data source | **arXiv, full PDFs**, categories cs.CL + cs.IR, query "retrieval augmented generation" | Free API with clean metadata, and real-world messiness: two columns, tables, equations, figures | Abstracts only (too shallow for "how does method X work") |
| Framework | **LangChain** for indexing helpers, **LangGraph** for the query flow | A graph makes each step a node you can trace, branch, pause (used by the eval) and checkpoint | From scratch (more to build, less to learn per hour) |
| Model runtime | **Ollama** | Simple local serving, structured output, keep-alive control | vLLM (heavier on 12 GB) |
| Main LLM | **gemma4:12b** | Fits beside a reranker on 12 GB, reads images (figure crops, OCR), reliable structured output for test-question drafting | Larger models do not fit with the reranker |
| Embeddings | **qwen3-embedding:4b**, full 2,560 dims | 68.5 on English MTEB retrieval vs. bge-m3 unranked there; instruction-aware queries | bge-m3 |
| Reranker | **Qwen3-Reranker-0.6B** | Small enough for the GPU next to gemma4, strong in the research review | bge-reranker-v2-m3 |
| Chat memory | **PostgreSQL** (LangGraph `PostgresSaver`) | One durable database for chats, traces, settings and jobs | SQLite (single-writer), MySQL (no advantage here) |

### 2. Parsing PDFs: Docling, rich mode

Parsers were scored automatically on 50 papers against an answer key built from each paper's
arXiv HTML version (45 had one):

| Score | Meaning | Weight |
|---|---|---|
| completeness + reading order | words recovered, in the right order (catches two-column mixing) | 35% |
| section F1 | headings found vs. the answer key | 25% |
| tables | table count vs. the answer key | 15% |
| noise | page numbers, running headers, ligatures, broken hyphens per 1k words | 10% |
| speed | full marks ≤ 0.5 s/page, zero at 1.7 s/page (the budget for 1,000 papers overnight) | 15% |

| Parser | Text | Sections | Tables | Noise | s/page | **Total** | Equations | Figures |
|---|---|---|---|---|---|---|---|---|
| PyMuPDF4LLM | 0.957 | 0.892 | 0.894 | 0.828 | 0.22 | 0.924 | garbled | OCR'd text only |
| Docling | 0.961 | 0.875 | 0.951 | 0.904 | 0.16 | 0.938 | dropped | placeholder |
| **Docling (rich)** | 0.961 | 0.875 | 0.951 | **0.984** | 0.29 | 0.935 | **314 as LaTeX** | **286 PNG crops + captions** |

**Chosen: Docling (rich).** It scores within 0.003 of plain Docling, but it keeps equations as LaTeX
and saves every figure as an image with its caption, which plain Docling throws away. That costs
0.29 s/page (about 2 hours for 1,000 papers) and 2.2 GB of GPU at peak.

Other parsers were reviewed and not run:

- **GROBID** isn't needed: the arXiv API already gives clean metadata, and Docling separated the references in every paper.
- **Marker** is GPL and GPU-heavy.
- **Nougat** can hallucinate.
- **Unstructured** isn't tuned for papers.
- **Per-page vision LLMs** are too slow on 12 GB.

**OCR fallback.** A page is flagged when its text layer is missing or garbled. It then goes to
Tesseract, and if that fails too, to gemma4:12b as a vision model. Text found on a figure-only page is attached to
that figure, not mixed into the body text. Known weak spots: multi-panel figures split into
pieces, some bold labels promoted to headings, and a few LaTeX tokens misread.

### 3. Chunking: structure-aware (S3)

Eight strategies were compared on paper; three were built and measured.

| Strategy | Idea | Verdict |
|---|---|---|
| Fixed-size | cut every N tokens | teaching baseline only |
| Recursive | paragraphs → sentences → words | used *inside* long sections |
| **Structure-aware** | sections first, then recursive | **chosen** |
| Semantic | split where sentence similarity drops | experiment; inconsistent gains in the literature |
| Parent-child | search small chunks, return the section | strong candidate for later |
| Contextual | LLM writes context for each chunk | ~50,000 LLM calls for 1,000 papers: hours on this GPU |
| Late chunking | pool token vectors of the whole paper | needs token embeddings, which Ollama does not expose |
| Proposition | LLM rewrites text into facts | most expensive, loses original wording |

Structural quality of the three built strategies (50 papers, 512-token limit, tokens counted with
the Qwen3-Embedding tokenizer):

| | chunks | text / table / figure | median tokens | over limit | starts mid-sentence | ends mid-sentence | spans sections | splits a table |
|---|---|---|---|---|---|---|---|---|
| S1 fixed 512 | 1,847 | 1,847 / 0 / 0 | 512 | 0.7% | 40.9% | 83.6% | 53.8% | 4.7% |
| S2 recursive 512 | 2,180 | 2,180 / 0 / 0 | 438 | 0% | 4.8% | 23.7% | 44.6% | 11.8% |
| **S3 structure 512** | **3,280** | **2,056 / 1,002 / 222** | 362 | **0%** | **1.6%** | **7.5%** | **0%** | **2.6%** |

**Chosen: S3.** It never crosses a section boundary, almost never cuts a sentence, and keeps
tables and figures as their own chunks, so "what does Table 3 show" can retrieve the table itself.

Each chunk carries:
- `embed_text` = paper title + section path + text: cheap context, so a chunk about "the
  loss" still knows which paper and section it is from;
- `chunk_type`, `page`, `image_path`;
- links to neighbouring chunks.

References are kept out of the index.

### 4. Vector database and schema: Qdrant

| Option | Hybrid search | Fit |
|---|---|---|
| **Qdrant** | built in: dense + sparse vectors, payload filters | **chosen**: native hybrid, rich filters, light enough to run beside Ollama |
| pgvector | Postgres full-text + vectors, fusion in SQL | runner-up: one database for everything |
| OpenSearch / Elasticsearch | real BM25 + k-NN | strongest keyword search, but a JVM needing 2–4 GB RAM |
| Chroma | no true BM25 locally | outgrown as soon as hybrid search is tested |
| Weaviate, Milvus | built in | heavier than needed for 1,000 papers |
| LanceDB | full-text + vector, file based | smaller ecosystem |
| FAISS | vectors only, no filters | a library, not a database |

**Schema** (`src/arxiv_rag/index/schema.py`):

- **Collections:**
  - one collection per experiment, e.g. `arxiv_chunks__s3-512__qwen3e4b-2560`;
  - the app always queries the alias **`arxiv_chunks`**, so switching experiments is one alias change.
- **Points:**
  - one point = one chunk;
  - the ID is `uuid5(chunk_id)`, so re-runs overwrite instead of duplicating.
- **Vectors:**
  - `dense`: 2,560-d cosine, HNSW m = 16, ef_construct = 128;
  - `bm25`: sparse, FastEmbed term weights with Qdrant's IDF modifier.
- **Payload indexes (10):**
  - identity: `chunk_id`, `paper_id`, `arxiv_id`;
  - content: `chunk_type`, `top_section`;
  - paper: `authors`, `categories`, `primary_category`, `published`;
  - provenance: `text_source`.

### 5. Embedding and indexing

- Full 2,560 dimensions are kept: at 1,000 papers the memory is trivial, and nothing is lost to truncation.
- Query embeddings use Qwen's instruction format (`Instruct: … Query: …`); documents are embedded as is.
- Dense vectors are cached on disk per paper (`data/embeddings/…/<paper>.npz`, keyed by text
  hash), so a collection rebuilds in about 2 s instead of re-embedding.
- **Measured:**
  - 3,282 chunks (50 papers) embedded in 332 s on the RTX 3060, about 10 chunks/s, so about 2 hours for 1,000 papers;
  - re-runs from the cache take about 2 s.

### 6. The query pipeline: LangGraph

The design came from a research review of current RAG methods
([`reports/RAG query pipeline methods.md`](reports/RAG%20query%20pipeline%20methods.md)). Its
conclusion was to **rerank first, loop rarely, and verify citations**:

- A tuned hybrid search plus a small cross-encoder carries most of the quality.
- Agentic retry loops only earn their latency on multi-hop questions.
- On 12 GB there is room for one LLM call on the critical path.

So the graph is a fixed pipeline, not an agent loop:

```
START → understand → cache tier 1 ─┬→ search → rerank → build context ─┬→ cache tier 2 ─┬→ generate → check → END
                                   │                                    │                └→ cached reply → END
                                   │                                    └→ "not in the papers" → END
                                   └→ cached reply → END
```

| Step | What it does |
|---|---|
| **Load chat** | `PostgresSaver` loads the thread: messages and the papers being discussed |
| **Understand** | regex hints (arXiv ID, "Figure/Table", named paper); **only follow-ups** are rewritten by the LLM into a standalone question |
| **Search** | hybrid search with optional extra search lists (§7) |
| **Rerank** | Qwen3-Reranker over the top 20 (§8) |
| **Build context** | about 8 chunks / 5k tokens in rerank order, a per-paper cap only for broad questions, then grouped by paper and put back in document order |
| **Gate** | best rerank score below 0.5 → "not in the papers", with no LLM call |
| **Generate** | gemma4:12b with numbered sources, streamed |
| **Check** | every `[n]` must point to a real source; invalid ones are dropped |
| **Save** | messages, cited chunk IDs and the papers being discussed go to Postgres; **chunk text never goes into the chat state** (it is fetched from Qdrant when needed) |

**Follow-ups.** "Does it work for images too?" is rewritten using the chat history. The rewrite is
*added* as extra search lists next to the user's own words, not swapped in for them, so a bad
rewrite can't hide the original question. "It" resolves to the papers the chat was already about.

### 7. Hybrid search and fusion

Search runs several lists in **one batched Qdrant request**:

| List | When | Size |
|---|---|---|
| dense (question embedding) | always | top 50 |
| BM25 (question words) | always | top 50 |
| dense + BM25 for the rewritten follow-up | follow-ups | top 50 each |
| dense, one paper only | a paper is named, or "it" refers to one | top 20 |
| dense, figures and tables only | the question mentions a figure, table, chart… | top 20 |

**Fusion runs in Python, not in Qdrant.** This was a deliberate choice: our code merges the lists
with reciprocal rank fusion, score = Σ weight / (k + rank) with k = 60. It keeps every
candidate's rank in every list, which makes the trace explainable ("ranked #2 in BM25, #31 in
dense"). It also puts dense-only, BM25-only, weighted RRF and score fusion one setting away. The
research review also warned that Qdrant's built-in RRF uses k = 2 by default, and that
equal-weight fusion can lose to dense-only search.

**Filters.**
- A hard filter is used only for an explicit arXiv ID in the question.
- Named papers and figure questions add extra search lists instead of filtering. A wrong guess
  then only adds candidates; it never removes the right one.

### 8. Reranking and the evidence gate

- **Qwen3-Reranker-0.6B** scores the top 20 fused candidates as P("yes, this passage answers the
  question"), from 0 to 1. On the GPU this takes about 1 s.
- **Top 20 vs. top 50:** in testing they gave the same quality, and top 50 took twice as long.
- **The evidence gate:** if the best score is below **0.5**, the reply is "not in the papers"
  without calling the LLM. Answerable questions scored ≥ 0.99 at best, while unanswerable ones
  mostly scored below 0.4.
- **Memory fix:** computing scores for the whole vocabulary allocated 1.28 GB of GPU memory.
  Asking for only the last position's logits (`logits_to_keep=1`) brought the peak to 1.87 GB,
  so it fits next to gemma4.

### 9. Answering and citations

- **Answer prompt:**
  - numbered sources, each labelled with title, arXiv ID, section and page;
  - "answer only from the sources, cite each claim with [n]";
  - an exact refusal marker the code can detect;
  - the prompt is editable and versioned on the Settings page.
- **Citation check:** invalid `[n]` are dropped in code, never trusted from the model. An
  entailment check (does source n really support the sentence?) is planned.
- **Reply:** the answer plus its sources (title, section, page, arXiv link) and the cited figure
  images, shown inline.

### 10. Fitting it all on 12 GB

| Problem | Fix | Effect |
|---|---|---|
| Ollama swapped gemma4 and the embedder on every question (9–13 s to first word) | query embedder loaded with a 512-token context | both resident; first words after about 3 s |
| Reranker out of memory next to gemma4 | **query embeddings moved to the CPU** (0.17 s per query), freeing about 2.6 GB | reranker fits on the GPU |
| Reranker needed 1.28 GB just for logits | `logits_to_keep=1` | 1.87 GB peak |
| Reranker on the CPU took 39 s for 30 passages | kept on the GPU; only one copy fits, so evals run with the app stopped | ~1 s per question |
| Upload ingest competing for the GPU | uploads embed on the CPU; Docling uses the GPU only if 3 GB are free; one worker | chat stays fast during uploads |

Resident at steady state: gemma4:12b about 8.7 GB, reranker about 1.9 GB, embedder on the CPU.

### 11. Observability: traces and versioned settings

- **Traces** (`query_traces` table, **Traces** page). Every question records:
  - the follow-up rewrite and hints;
  - each search list's hits;
  - the fused list with per-list contributions;
  - reranker scores and how far each chunk moved;
  - the context, plus skipped candidates with the reason;
  - the exact prompt, raw and final answer, and the citation check;
  - the answer-cache tier;
  - the settings version and timings.

  Every answer in the chat links to its trace.
- **Settings** (`rag_settings` table, **Settings** page). 34 parameters can be changed at runtime:
  - fusion method, k, list weights and sizes, `hnsw_ef`;
  - reranker on/off, top N, threshold, device;
  - follow-up rewriting;
  - context limits;
  - model, temperature, context window, prompts;
  - the cache.

  Every save is a new version and the next question uses it, with no restart. Earlier versions can
  be restored.
- **Health checks.** `scripts/check_system.py` runs 41 checks across services, models, data,
  Qdrant, embedding, search, end-to-end answers (citation, follow-up, figure, refusal), GPU
  residency and upload consistency.

### 12. Evaluation through the real agent

**The principle: the eval runs the same graph the chat uses.** An earlier version re-implemented
search inside the eval script. It was thrown away, because a separate copy can drift from the
real pipeline and measure something nobody runs. Now each test question is sent to the compiled
LangGraph app in its own chat thread, and the metrics are read from the trace it stores.

```mermaid
flowchart LR
  T[Test set<br/>68 questions] --> A[The chat's LangGraph app<br/>+ per-run setting overrides]
  A --> P[(Trace in Postgres)]
  P --> S[Score: gold chunk's rank,<br/>in context?, refused?, cited?]
  S --> D[Eval page<br/>bar charts at any k]
```

- **Two modes.**
  - **Retrieval mode** pauses the graph just before `generate` (LangGraph `interrupt_before`),
    so everything except writing the answer runs: 0.2–1.2 s per question.
  - **Full mode** runs the whole agent, about 5 s per question.
- **Comparisons are overrides, not code.** Something like `reranker_enabled=false` goes into the
  graph config, flows through the normal settings code, and is recorded in each trace.
- **Test set.**
  - 68 questions: gemma4:12b drafted 60 answerable ones from specific chunks, and 8 unanswerable
    ones were added.
  - Each answerable question has a gold chunk ID. They can be reviewed on the **Test set** page.
- **Metrics** are at chunk level: a hit means the exact gold chunk.
  - **Recall@k:** gold chunks found ÷ all gold chunks.
  - **Precision@k:** gold chunks in the top k ÷ k. With one gold chunk per question it tops out
    near 1/k, so it is only comparative.
  - **Hit@k:** at least one gold chunk in the top k.
  - **MRR@k:** 1 ÷ rank of the first gold chunk.

**Five retrieval setups, same questions, same graph** (k = 5; 60 answerable + 8 unanswerable,
drafts not yet reviewed):

| Setup | Recall@5 | Precision@5 | Hit@1 | Hit@5 | MRR@5 | Gold chunk in context | Unanswerable refused | s / question |
|---|---|---|---|---|---|---|---|---|
| Dense only | 0.70 | 0.23 | 0.50 | 0.82 | 0.61 | 0.87 | 0/8 | 0.23 |
| BM25 only | **0.91** | 0.29 | 0.75 | 0.97 | 0.84 | 0.97 | 0/8 | 0.22 |
| Dense + BM25, score fusion | 0.88 | 0.28 | 0.72 | 0.95 | 0.81 | 0.97 | 0/8 | 0.22 |
| Dense + BM25, RRF | 0.88 | 0.29 | 0.62 | 0.97 | 0.75 | 0.97 | 0/8 | 0.22 |
| **RRF + reranker (top 20)** | **0.91** | 0.28 | **0.82** | **0.98** | **0.90** | **1.00** | **7/8** | 1.21 |

**Full mode (the answer is written):**

| | Answered | Gold chunk cited | Invalid citations | Unanswerable refused | s / question |
|---|---|---|---|---|---|
| Reranker off | 60/60 | 93% | 0 | 6/8 (by the LLM itself) | 4.7 |
| **Reranker on** | 60/60 | **97%** | 0 | **7/8 (by the evidence gate)** | 5.6 |

**Hit@1 by type of gold chunk** (the reranker helps plain text most):

| Gold chunk type | n | RRF | RRF + reranker |
|---|---|---|---|
| text | 35 | 0.46 | **0.83** |
| table | 10 | 0.90 | 0.80 |
| figure | 8 | 0.88 | 0.88 |
| abstract | 7 | 0.71 | 0.71 |

**What the numbers say:**

1. **The reranker improves order, not recall.** It reorders the top 20 but can't find new chunks,
   so recall@5 stays at 0.91. What it changes is that the right chunk lands at #1 far more often,
   and it is the only setup that can refuse before the LLM runs.
2. **BM25 alone looks strongest, with a caveat.** The questions were drafted from single chunks
   and reuse their wording and rare terms (system names, metrics), which favours keyword search.
   Scientific jargon does genuinely help BM25. Even so, dense search needs re-testing on
   paraphrased questions before tuning the list weights.
3. **Plain RRF ranks below BM25 alone** (hit@1 0.62 vs 0.75), because the weaker dense ranking
   pulls the fused order down. Tuning the list weights is the next fusion experiment.
4. **The one unanswerable question that gets through** ("the exact number of GPUs used to train
   Llama 3", best score 0.93) is close to text that really is in the papers.

Reproduce:

```bash
uv run scripts/eval_agent.py --include-drafts --label rerank                       # retrieval mode
uv run scripts/eval_agent.py --include-drafts --mode full --label full             # with answers
uv run scripts/eval_agent.py --include-drafts --set reranker_enabled=false --label no-rerank
uv run scripts/eval_compare.py --include-drafts      # all five setups → the Eval page
```

Results are stored under `results/eval/` (per-question CSV/JSONL plus `summary.csv`). The
answer cache is always off during evals, so they measure the pipeline and not the cache.

### 13. Answer cache: Redis, two tiers

**The problem:** repeated questions should skip the ~10 s LLM call. The cache must never return a
stale answer after papers are added, deleted or re-parsed, or after any setting changes.

| Tier | Checked | Key (SHA-256 of) | Hit costs |
|---|---|---|---|
| 1 | right after "understand", before search | normalised question + all settings + `index:version` | **0.01 s** |
| 2 | after rerank, before `generate` | the question sent to the LLM + generation settings + **a hash of every source exactly as it appears in the prompt** | **1.2 s** (search + rerank, no LLM) |

**Why two tiers?** Tier 1 is near-instant, but it forgets everything whenever any paper or setting
changes, because they are part of its key. Tier 2 re-runs retrieval and reuses the answer only if
*this* question still gets *the same sources*. Its key is the prompt itself, so a wrong reuse is
impossible by construction.

| You ask | Tier 1 | Tier 2 | Time |
|---|---|---|---|
| a question for the first time | miss | miss | ~12 s, stored in both |
| the same question again (any chat, any case or "?") | **hit** | — | 0.01 s |
| the question + extra words | miss | miss | ~12 s (a different question may need a different answer) |
| after a paper was added somewhere | miss | **hit** if the sources didn't change | 1.2 s |
| after a search setting changed | miss | **hit** if the sources didn't change | 1.2 s |
| after a paper it used was deleted | miss | miss | ~12 s, a new answer |
| after a model, temperature or prompt change | miss | miss | ~12 s |
| a follow-up | skipped | **hit** if rewritten to an earlier question with the same sources | 1.2 s |

**Production details:**
- **`index:version`** goes up on every ingest or delete.
- **`purge_paper(id)`** deletes a removed paper's cached answers at once, via a reverse index
  (`paper:<id>:keys`).
- **A Redis lock** (`SET NX`) means two identical new questions generate once: the second waits
  for the first one's answer.
- **Eviction is `volatile-lru`**, so only expiring cache keys are ever evicted, never the upload
  queue or the index version.
- **Expiry** is 7 days for answers and 1 day for "not in the papers" (a new paper may answer it).
- **If Redis is down,** questions are answered normally.
- **Hits are visible** under the answer and in the trace.

`scripts/check_cache.py` verifies all of this end to end through the real graph (12/12 checks).

### 14. Uploading your own PDFs

Any PDF goes through **the same ingest code** as the arXiv corpus. The batch scripts and the upload
worker both call `parse_one`, `chunk_one` and `index_one` in `src/arxiv_rag/ingest/pipeline.py`.

```mermaid
flowchart LR
  U[Upload page] --> C{Checks<br/>%PDF, ≤ 50 MB, ≤ 100 pages,<br/>SHA-256 duplicate}
  C --> Q[[Redis + RQ queue]]
  Q --> W[Worker: parse in a subprocess<br/>→ metadata → chunk → embed → upsert]
  W --> I[(Qdrant)]
  W --> J[(ingest_jobs: status, step,<br/>timings, error)]
  I --> R[Ready in chat<br/>index:version + 1]
```

- **Identity.**
  - `paper_id = upload-<sha256[:12]>`: the same file is never indexed twice, including files
    already in the arXiv corpus.
  - Parsing runs in a child process with a timeout, so a broken PDF can't hang the worker.
- **Metadata is the new problem.** There's no arXiv API for uploads, so title and authors come from:
  - the PDF's own metadata;
  - then the first heading or first page;
  - then gemma4:12b for messy cases.

  They're editable on the Upload page, and uploaded titles trigger the paper filter in search.
- **Delete** removes the Qdrant points, the files, the job row and the paper's cached answers.

Details: [`docs/upload.md`](docs/upload.md).

---

## Results at a glance

| Area | Number |
|---|---|
| Parser quality (Docling rich, 45 papers vs. arXiv HTML) | 0.935 total, 314 equations as LaTeX, 286 figures |
| Parsing speed | 0.29 s/page median, 2.2 GB GPU peak |
| Chunks (S3, 50 papers) | 3,280: 2,056 text, 1,002 table, 222 figure; 0% cross sections |
| Indexing | ~10 chunks/s; collection rebuild from cache ~2 s |
| Retrieval, RRF + reranker | hit@1 0.82, hit@5 0.98, MRR@5 0.90, gold chunk in context 100% |
| Answers | gold chunk cited 97%, 0 invalid citations, 7/8 unanswerable refused |
| Latency | search 0.1–0.2 s · rerank ~1 s · full answer ~5–12 s · cache hit 0.01 s / 1.2 s |
| Health checks | 41/41 system, 12/12 cache |

---

## Repository layout

```
app.py                    Streamlit chat (streamed answers, sources, figures, cache note, trace links)
pages/                    Traces · Settings · Test set · Eval dashboard · Upload
src/arxiv_rag/
  parsing/                parser adapters (PyMuPDF4LLM, Docling, GROBID) → ParsedDoc; OCR fallback
  chunking/               S1 fixed, S2 recursive, S3 structure-aware; Chunk records
  index/                  Qdrant schema, embeddings (dense + BM25, disk cache), hybrid search + fusion
  rerank/                 Qwen3-Reranker-0.6B (transformers, GPU, logits_to_keep=1)
  query/                  LangGraph graph: nodes, state, prompts, versioned settings, tracing
  cache/                  two-tier Redis answer cache, index version, purge
  ingest/                 shared per-paper pipeline, upload checks, metadata, jobs, RQ worker tasks
  eval/                   parsing metrics, test set, evaluation through the agent
scripts/                  fetch, parse, chunk, index, ask, eval, health checks, ingest worker
docs/                     architecture diagram (+ generator), upload guide
reports/, research_notes/ research review behind the query pipeline design
results/                  parsing scores, chunk statistics, evaluation runs
eval/questions.jsonl      the test set
docker-compose.yml        Qdrant 1.21, Postgres 18, Redis 8 (GROBID optional)
```

`data/` (PDFs, parsed papers, chunks, embeddings) is not in the repository: the papers' licenses
don't allow redistributing their text. The scripts rebuild it.

## Command reference

| Task | Command |
|---|---|
| Fetch papers | `uv run scripts/fetch_papers.py --max 50` |
| Parse / compare parsers | `uv run scripts/run_parsers.py --parser all` · `uv run scripts/eval_parsing.py` |
| Chunk | `uv run scripts/run_chunking.py` |
| Index into Qdrant | `uv run --directory scripts python index_chunks.py` |
| Chat UI | `uv run streamlit run app.py` |
| CLI question | `uv run scripts/ask.py [--chat ID] [--debug] "question"` |
| Upload worker | `uv run scripts/ingest_worker.py` |
| Draft test questions | `uv run scripts/make_testset.py` |
| Evaluate | `uv run scripts/eval_agent.py …` · `uv run scripts/eval_compare.py …` |
| Health checks | `uv run scripts/check_system.py [--quick]` · `uv run scripts/check_cache.py` |
| Redraw the diagram | `uv run python docs/make_architecture.py` |

## What's next

- **Paraphrased test set**, then **tune the list weights**, to settle the BM25 vs dense question
  fairly. Review the drafted questions on the Test set page.
- **Citation entailment check:** does source [n] really support the sentence it is attached to?
- **Similar-question cache:** reuse an answer when the sources are identical and the question
  embedding is very close (cosine ≥ 0.95). Same sources is the safety net: "Table 2" and
  "Table 3" pull different chunks.
- **Parent-child chunking** and the Docling HybridChunker against S3, measured with the same eval.
- **Scale to ~1,000 papers** (about 2 hours of parsing and 2 hours of embedding on this GPU).
- **Per-user uploads** in private collections.

## License

The code is released under the [MIT License](LICENSE). The arXiv papers it indexes keep their
own licenses; their text is not included in this repository.
