"""Chat UI for the arXiv RAG system.

Run:
    uv run streamlit run app.py

It calls the same LangGraph pipeline as scripts/ask.py. Chats are stored in PostgreSQL
by the LangGraph checkpointer, so they survive restarts and also show up for `ask.py --chat`.
"""

from __future__ import annotations

import importlib
import time
import uuid

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from arxiv_rag import PROJECT_ROOT
from arxiv_rag.query.config import DATABASE_URL, NOT_IN_PAPERS

st.set_page_config(page_title="arXiv RAG", page_icon="📄", layout="wide")

STEP_LABELS = {
    "understand": "Understanding the question",
    "cache_t1": "Checking the answer cache",
    "cache_t2": "Checking the answer cache for these sources",
    "search": "Searching the papers",
    "rerank": "Reranking the best matches",
    "build_context": "Choosing sources",
    "generate": "Writing the answer",
    "check": "Checking citations",
}


# --- Pipeline ------------------------------------------------------------------------------
# The database connection is created once. The pipeline itself is rebuilt automatically
# whenever a file under src/arxiv_rag/ changes (prompts, settings, nodes...), so code
# edits take effect on the next question without restarting Streamlit.

PIPELINE_MODULES = [  # reloaded in dependency order when the code changes
    "arxiv_rag.index.embed", "arxiv_rag.index.search",
    "arxiv_rag.query.config", "arxiv_rag.query.prompts", "arxiv_rag.query.papers",
    "arxiv_rag.query.tracing", "arxiv_rag.query.settings", "arxiv_rag.query.state",
    "arxiv_rag.cache", "arxiv_rag.query.nodes", "arxiv_rag.query.graph",
]


@st.cache_resource
def get_db():
    pool = ConnectionPool(
        DATABASE_URL,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver, pool


@st.cache_resource
def _pipeline_holder() -> dict:
    return {"version": None, "app": None}


def get_app(saver):
    version = max(p.stat().st_mtime for p in (PROJECT_ROOT / "src" / "arxiv_rag").rglob("*.py"))
    holder = _pipeline_holder()
    if holder["version"] != version:
        if holder["version"] is not None:
            for name in PIPELINE_MODULES:
                importlib.reload(importlib.import_module(name))
            st.toast("Pipeline code changed: reloaded.")
        graph = importlib.import_module("arxiv_rag.query.graph")
        holder.update(app=graph.build_graph().compile(checkpointer=saver), version=version)
    return holder["app"]


saver, pool = get_db()
app = get_app(saver)


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def list_chats(limit: int = 30) -> list[tuple[str, str]]:
    """(thread_id, title) for recent chats, newest first. Title = first question."""
    with pool.connection() as conn:
        rows = conn.execute(
            "select thread_id, max(checkpoint_id) as last from checkpoints "
            "where checkpoint_ns = '' group by thread_id order by last desc limit %s",
            (limit,),
        ).fetchall()
    titles = st.session_state.setdefault("titles", {})
    chats = []
    for row in rows:
        tid = row["thread_id"]
        if tid not in titles:
            msgs = app.get_state(config_for(tid)).values.get("messages", [])
            first = next((m.content for m in msgs if isinstance(m, HumanMessage)), "(empty chat)")
            titles[tid] = first[:60] + ("…" if len(first) > 60 else "")
        chats.append((tid, titles[tid]))
    return chats


# --- Rendering ---------------------------------------------------------------------------


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    lines = []
    for s in sources:
        where = " › ".join(s.get("section_path") or []) or s.get("chunk_type", "")
        page = f", p. {s['page']}" if s.get("page") else ""
        lines.append(f"**[{s['n']}]** {s['title']} — *{where}{page}* · [arXiv {s['paper_id']}](https://arxiv.org/abs/{s['paper_id']})")
    st.markdown("**Sources**\n\n" + "\n\n".join(lines))
    figures = [s for s in sources if s.get("image_path")]
    if figures:
        cols = st.columns(min(len(figures), 2))
        for col, s in zip(cols, figures[:2]):
            path = PROJECT_ROOT / s["image_path"]
            if path.exists():
                col.image(str(path), caption=f"[{s['n']}] {s['title'][:60]}", use_container_width=True)


def render_debug(debug: dict) -> None:
    if not debug:
        return
    cache_info = debug.get("cache") or {}
    hit = next((tier for tier in ("tier1", "tier2") if cache_info.get(tier) == "hit"), None)
    if hit:
        st.caption(f"⚡ From the answer cache ({'tier 1: same question' if hit == 'tier1' else 'tier 2: same question and sources'})"
                   + (f" · [original trace](/Traces?trace_id={cache_info['from_trace']})" if cache_info.get("from_trace") else ""))
    if debug.get("trace_id"):
        st.markdown(f"[🔎 View full trace: search legs, fusion, context, prompt](/Traces?trace_id={debug['trace_id']})")
    with st.expander("How this answer was made"):
        if debug.get("standalone_query"):
            st.markdown(f"**Understood as:** {debug['standalone_query']}")
        hints = debug.get("hints", {})
        st.markdown(
            f"**Hints:** follow-up: `{hints.get('follow_up')}` · figure question: `{hints.get('figures')}` · "
            f"named papers: `{hints.get('named_papers') or '-'}` · arXiv IDs: `{hints.get('arxiv_ids') or '-'}`"
        )
        timings = debug.get("timings", {})
        if timings:
            st.markdown("**Time per step:** " + " · ".join(f"{k} {v:.1f}s" for k, v in timings.items()))
        ctx = debug.get("context", [])
        if ctx:
            st.markdown("**Sources given to the model** (rank in each search leg; 1 = top)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "#": c["n"],
                            "paper": c["paper_id"],
                            "type": c["chunk_type"],
                            "section": " › ".join(c.get("section_path") or []),
                            "rerank score": c.get("rerank_score"),
                            "fused rank": c.get("fused_rank"),
                            "fused score": c.get("score"),
                            **{f"rank: {leg}": r for leg, r in (c.get("ranks") or {}).items()},
                        }
                        for c in ctx
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )


def render_message(msg) -> None:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)
            render_sources(msg.additional_kwargs.get("sources", []))
            render_debug(msg.additional_kwargs.get("debug", {}))


def stream_answer(thread_id: str, question: str, status) -> None:
    """Run the pipeline, show step progress, and stream the answer text as it is written."""

    def tokens():
        held, streaming = "", False
        for mode, data in app.stream(
            {"messages": [HumanMessage(question)]}, config_for(thread_id), stream_mode=["updates", "messages"]
        ):
            if mode == "updates":
                for node, update in data.items():
                    if node == "cached_reply":  # served from the answer cache: show it at once
                        yield update["messages"][-1].content
                        continue
                    nxt = {"understand": "cache_t1", "cache_t1": "search", "search": "rerank",
                           "rerank": "build_context", "build_context": "cache_t2", "cache_t2": "generate",
                           "generate": "check"}.get(node)
                    if nxt in STEP_LABELS:
                        status.update(label=STEP_LABELS[nxt] + "…")
                continue
            chunk, meta = data
            if meta.get("langgraph_node") != "generate" or not getattr(chunk, "content", ""):
                continue
            if streaming:
                yield chunk.content
                continue
            held += chunk.content  # hold the first characters in case it is the refusal marker
            if len(held) >= len(NOT_IN_PAPERS) and not held.lstrip().startswith(NOT_IN_PAPERS):
                streaming = True
                yield held

    st.write_stream(tokens())


# --- Page --------------------------------------------------------------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"

with st.sidebar:
    st.title("📄 arXiv RAG")
    st.caption("Questions about 50 recent cs.CL / cs.IR papers on RAG. Answers cite their sources.")
    if st.button("➕ New chat", use_container_width=True):
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
        st.rerun()
    st.markdown("**Recent chats**")
    for tid, title in list_chats():
        current = tid == st.session_state.thread_id
        if st.button(("▶ " if current else "") + title, key=f"chat-{tid}", use_container_width=True, disabled=current):
            st.session_state.thread_id = tid
            st.rerun()
    st.divider()
    if st.button("🗑 Delete this chat", use_container_width=True):
        saver.delete_thread(st.session_state.thread_id)
        st.session_state.get("titles", {}).pop(st.session_state.thread_id, None)
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
        st.rerun()

thread_id = st.session_state.thread_id
history = app.get_state(config_for(thread_id)).values.get("messages", [])
if not history:
    st.markdown("### Ask about the papers")
    st.caption("Try: *How does ENCORE keep the user's query private?* · *What does Figure 4 of PharmkGPT show?* · "
               "*Which papers compare sparse, dense and hybrid retrieval?*")
for msg in history:
    render_message(msg)

if question := st.chat_input("Ask a question about the papers"):
    render_message(HumanMessage(question))
    with st.chat_message("assistant"):
        start = time.perf_counter()
        with st.status("Understanding the question…", expanded=False) as status:
            stream_answer(thread_id, question, status)
            status.update(label=f"Done in {time.perf_counter() - start:.1f} s", state="complete")
    st.session_state.get("titles", {}).pop(thread_id, None)
    st.rerun()  # redraw from the saved chat: clean citations, sources, figures, debug panel
