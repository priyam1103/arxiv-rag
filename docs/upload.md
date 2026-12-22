# Upload your own PDFs

Any PDF uploaded on the app's **Upload** page goes through the same ingest pipeline as the arXiv
papers and becomes searchable in chat.

```bash
docker compose up -d qdrant postgres redis
uv run scripts/ingest_worker.py        # one worker, keep it running beside the app
uv run streamlit run app.py            # sidebar -> Upload
```

## One pipeline

`src/arxiv_rag/ingest/pipeline.py` holds the per-paper core used by both paths:

| Step | Function | Batch script that calls it |
|---|---|---|
| Docling rich parse, OCR / vision-LLM fallback for bad pages | `parse_one` | `scripts/run_parsers.py` |
| S3 structure chunking at 512 tokens | `chunk_one` | `scripts/run_chunking.py` |
| qwen3-embedding:4b dense (disk-cached) + BM25, upsert, delete stale points | `index_one` | `scripts/index_chunks.py` |
| all three for one PDF | `ingest_one` | uploads (`ingest/uploads.py`) |

The refactor was checked against the old code: re-running chunking gives byte-identical S3 files
for all 50 papers, and re-indexing gives the same 3,282 points (all vectors from the cache).

Differences for uploads (by design):
- Parsing runs in a child process (`python -m arxiv_rag.ingest.parse_cli`) that is killed after
  `UPLOAD_PARSE_TIMEOUT` seconds (default 900). Docling uses the GPU only if at least 3 GB are free
  (`UPLOAD_PARSE_DEVICE=auto|gpu|cpu`); with gemma4:12b and the reranker resident it runs on the CPU.
  Its models leave memory when the child exits.
- Chunks are embedded on the CPU with the same Ollama options as query embeddings (512-token context,
  `num_gpu=0`), so the already-loaded CPU copy of qwen3-embedding:4b is reused and nothing is added to the GPU.

## Checks

Before queuing (and again in the worker): the file starts with `%PDF`, at most 50 MB, at most 100
pages, and opens with PDFium (corrupt and encrypted files are rejected). Identity is SHA-256: a file
already uploaded, or identical to one of the arXiv PDFs, is refused with a message naming it.
Re-uploading a file whose job failed retries it.

## Identity and payload

- `paper_id = "upload-" + sha256[:12]`
- Qdrant payload as for arXiv chunks, plus `source: "upload"`, `filename`; `arxiv_id: ""`,
  `categories: []`, `published: null`. A `source` keyword index is created on first upload.
  (arXiv points carry no `source` field; treat missing as arXiv.)
- Title and authors (`ingest/metadata.py`): the PDF's own metadata if it looks like a real title,
  else Docling's first heading / the first lines of page 1; if the title is doubtful or no authors
  were found, gemma4:12b reads page 1 and returns `{title, authors}` (`UPLOAD_LLM_METADATA=0` turns
  this off). The source is shown on the Upload page. Both are editable there: saving updates
  Qdrant payloads, `chunks.jsonl`, `meta.json` and the job row (the embedded text keeps the old
  title prefix until the PDF is uploaded again).

## Files

```
data/uploads/<paper_id>/source.pdf  parsed.json  chunks.jsonl  embeddings.npz  meta.json
data/figures/<paper_id>/            figure crops (same place as arXiv figures)
```

`meta.json` is written only when the upload is ready; `query/papers.py` reads these files, so
questions that name an uploaded paper (its short name, its full title, or the part before a colon)
get that paper's filter leg. The list is re-read whenever a `meta.json` changes.

## Background job

Redis + RQ, queue `ingest`, one worker (`scripts/ingest_worker.py` refuses to start a second).
Table `ingest_jobs` (PostgreSQL, created on first use):

`queued -> parsing -> chunking -> embedding -> ready`, or `failed` with the error. Each row has
`step` (what runs now), `pages`, `chunks`, `bytes`, `title`, `authors`, `metadata_source`,
`timings` (`parse`, `metadata`, `chunk`, `embed_index`, `total`), `started_at`, `finished_at`.
A failed job removes any points it already wrote. Jobs left mid-step by a stopped worker are marked
failed when the worker starts again (press **Retry**).

Measured on a 1-page born-digital PDF with gemma4:12b and the reranker resident: about 25 s total
(parse on CPU 11-12 s, gemma4 metadata 8-10 s, chunk 3 s, embed + index 2-3 s).

## Delete

The Upload page's **Delete** (after a confirm tick) removes the Qdrant points (filter on
`paper_id`), `data/uploads/<id>/`, `data/figures/<id>/` and the job row. Uploads that are being
processed can't be deleted; queued ones are cancelled.

## Cache contract

Through `arxiv_rag.cache` (`ingest/cache_contract.py` wraps it so a Redis outage never fails an
ingest or delete):
- after a paper is added, deleted or edited: `INCR index:version` (also once at the end of
  `index_chunks.py`);
- on delete and on edit: `SMEMBERS paper:<paper_id>:keys`, `DEL` each key, then `DEL` the set.

## Health checks

`uv run scripts/check_system.py` now counts ready uploads in "point count matches chunks on disk"
and has a section **9. Uploads**: Redis reachable, ingest workers running (info only), every ready
upload has a `ready` job row, its parsed + chunk files and its points in Qdrant, and there are no
upload points without a ready upload (incomplete deletes).

## After rebuilding the collection

`index_chunks.py --recreate` only knows the arXiv papers. Put the uploads back without re-embedding:

```bash
uv run scripts/ingest_worker.py --reindex
```
