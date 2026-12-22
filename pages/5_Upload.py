"""Upload your own PDFs: they go through the same ingest pipeline as the arXiv papers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from arxiv_rag.ingest import jobs, uploads
from arxiv_rag.ingest.checks import MAX_BYTES, MAX_PAGES, UploadRejected

st.set_page_config(page_title="Upload · arXiv RAG", page_icon="📤", layout="wide")

STATUS_ICON = {"queued": "⏳", "parsing": "🔍", "chunking": "✂️", "embedding": "🧮", "ready": "✅", "failed": "❌"}


def worker_running() -> bool | None:
    try:
        from rq import Worker

        q = uploads.queue()
        return any(uploads.QUEUE_NAME in w.queue_names() for w in Worker.all(connection=q.connection))
    except Exception:
        return None  # Redis down


st.title("📤 Upload PDFs")
st.caption(
    f"Any PDF up to {MAX_BYTES // (1024 * 1024)} MB and {MAX_PAGES} pages. It is parsed with Docling (OCR where the "
    "text layer is missing), cut into S3 chunks of 512 tokens, embedded (qwen3-embedding:4b + BM25) and added to "
    "the `arxiv_chunks` index, so chat can search it. The same file is never indexed twice."
)

alive = worker_running()
if alive is None:
    st.error("Redis is not reachable. Start it with `docker compose up -d redis`.")
elif not alive:
    st.warning("No ingest worker is running, so uploads wait in the queue. Start one with `uv run scripts/ingest_worker.py`.")

# --- Add files -------------------------------------------------------------------------

st.session_state.setdefault("uploader_key", 0)
files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True, key=f"uploader_{st.session_state.uploader_key}")
if files and st.button("Add to the index", type="primary"):
    messages = []  # shown after the rerun below, which clears the picker
    for f in files:
        try:
            row = uploads.submit(f.getvalue(), f.name)
            messages.append(("success", f"**{f.name}**: queued ({row['pages']} pages)"))
        except UploadRejected as exc:
            messages.append(("error", f"**{f.name}**: {exc}"))
        except Exception as exc:
            messages.append(("error", f"**{f.name}**: could not queue the file ({type(exc).__name__}: {exc})"))
    st.session_state.uploader_key += 1  # clear the picker
    st.session_state["upload_messages"] = messages
    st.rerun()
for kind, text in st.session_state.pop("upload_messages", []):
    (st.success if kind == "success" else st.error)(text)

# --- Status list (refreshes itself while something is in progress) -----------------------------


def _seconds(row: dict) -> str:
    t = (row.get("timings") or {}).get("total")
    if t is not None:
        return f"{t:.0f} s"
    if row.get("started_at") and row["status"] in jobs.RUNNING:
        return f"{(pd.Timestamp.now(tz='UTC') - pd.Timestamp(row['started_at'])).total_seconds():.0f} s…"
    return ""


@st.fragment(run_every=3)
def status_table() -> None:
    try:
        rows = jobs.list_all()
    except Exception as exc:
        st.error(f"PostgreSQL is not reachable: {exc}")
        return
    if not rows:
        st.info("No uploads yet.")
        return
    active = sum(r["status"] in ("queued", *jobs.RUNNING) for r in rows)
    st.subheader(f"Uploads ({len(rows)}" + (f", {active} in progress)" if active else ")"))
    table = pd.DataFrame(
        {
            "status": [f"{STATUS_ICON.get(r['status'], '')} {r['status']}" for r in rows],
            "title": [r["title"] or "—" for r in rows],
            "authors": [", ".join(r["authors"] or []) for r in rows],
            "file": [r["filename"] for r in rows],
            "pages": [r["pages"] for r in rows],
            "chunks": [r["chunks"] for r in rows],
            "time": [_seconds(r) for r in rows],
            "step / error": [r["error"] or r["step"] or "" for r in rows],
            "paper_id": [r["paper_id"] for r in rows],
            "uploaded": [r["created_at"].strftime("%Y-%m-%d %H:%M") for r in rows],
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    # When a job finishes, rerun the whole page once so the manage section sees the new state.
    done = {r["paper_id"]: r["status"] for r in rows}
    if st.session_state.get("last_statuses") not in (None, done):
        st.session_state["last_statuses"] = done
        st.rerun(scope="app")
    st.session_state["last_statuses"] = done


status_table()

# --- Manage one upload -----------------------------------------------------------------------------

rows = jobs.list_all()
if rows:
    st.subheader("Manage")
    labels = {r["paper_id"]: f"{STATUS_ICON.get(r['status'], '')} {r['title'] or r['filename']}  ·  {r['paper_id']}" for r in rows}
    pid = st.selectbox("Upload", list(labels), format_func=labels.get)
    row = next(r for r in rows if r["paper_id"] == pid)

    left, right = st.columns([3, 2])
    with left:
        if row["status"] == "ready":
            with st.form(f"edit_{pid}"):
                title = st.text_input("Title", value=row["title"] or "")
                authors = st.text_area("Authors (one per line)", value="\n".join(row["authors"] or []), height=120)
                st.caption(f"Read from: {row['metadata_source'] or '—'}. Saving updates the search index and clears cached answers about this paper.")
                if st.form_submit_button("Save title and authors"):
                    try:
                        uploads.edit_metadata(pid, title, authors.splitlines())
                        st.success("Saved.")
                        st.rerun()
                    except UploadRejected as exc:
                        st.error(str(exc))
        elif row["status"] == "failed":
            st.error(row["error"] or "failed")
            if st.button("Retry"):
                try:
                    uploads.retry(pid)
                    st.rerun()
                except UploadRejected as exc:
                    st.error(str(exc))
        else:
            st.info(f"{row['status']}: {row['step'] or ''}. Title and authors can be edited once it is ready.")
    with right:
        st.markdown(
            f"**File** {row['filename']} · {(row['bytes'] or 0) / 1e6:.1f} MB · {row['pages'] or '?'} pages · "
            f"{row['chunks'] or 0} chunks  \n**SHA-256** `{row['sha256'][:16]}…`"
        )
        if row.get("timings"):
            st.caption("Timings (s): " + ", ".join(f"{k} {v}" for k, v in row["timings"].items()))
        busy = row["status"] in jobs.RUNNING
        confirm = st.checkbox("Yes, delete this upload everywhere", key=f"confirm_{pid}", disabled=busy)
        if st.button("🗑️ Delete", disabled=busy or not confirm, help="Removes its chunks from Qdrant, its files under data/, its job row and cached answers that used it."):
            try:
                out = uploads.delete(pid)
                st.toast(f"Deleted {pid} (index version {out.get('index_version')})", icon="🗑️")
                st.rerun()
            except UploadRejected as exc:
                st.error(str(exc))
