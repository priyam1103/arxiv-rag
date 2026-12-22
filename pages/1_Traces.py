"""Traces: everything that happened inside the pipeline for each question.

Opened from the sidebar, or from "View trace" under an answer (?trace_id=...).
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from arxiv_rag.query import tracing

st.set_page_config(page_title="Traces · arXiv RAG", page_icon="🔎", layout="wide")


def table(rows: list[dict], **kwargs) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, **kwargs)
    else:
        st.caption("(nothing recorded)")


# --- Pick a trace -----------------------------------------------------------------------

recent = tracing.recent(limit=200)
if not recent:
    st.info("No traces yet. Ask a question in the chat first.")
    st.stop()

with st.sidebar:
    st.title("🔎 Traces")
    chats = sorted({r["thread_id"] for r in recent})
    chat_filter = st.selectbox("Chat", ["All chats", *chats])
rows = [r for r in recent if chat_filter == "All chats" or r["thread_id"] == chat_filter]

labels = {
    str(r["trace_id"]): f"{r['created_at']:%b %d %H:%M:%S} · {r['status'] or 'running'} · "
    f"{(r['total_seconds'] or 0):.1f}s · {r['question'][:70]}"
    for r in rows
}
wanted = st.query_params.get("trace_id")
ids = list(labels)
index = ids.index(wanted) if wanted in ids else 0
trace_id = st.selectbox("Question", ids, index=index, format_func=labels.get)
st.query_params["trace_id"] = trace_id
t = tracing.get(trace_id)

# --- Header -----------------------------------------------------------------------------

st.markdown(f"## {t['question']}")
st.markdown(
    f"**Status:** `{t['status'] or 'running'}` · **Total time:** {(t['total_seconds'] or 0):.1f} s · "
    f"**Chat:** `{t['thread_id']}` · **When:** {t['created_at']:%Y-%m-%d %H:%M:%S}"
)
if t["error"]:
    st.error(t["error"])
cache_info = t.get("cache") or {}
if cache_info:
    hit = next((tier for tier in ("tier1", "tier2") if cache_info.get(tier) == "hit"), None)
    msg = (f"**Answer cache:** tier 1 `{cache_info.get('tier1')}` · tier 2 `{cache_info.get('tier2')}`"
           + (" · waited for an identical question" if cache_info.get("waited") else ""))
    if hit:
        st.info(msg + f" → served from the cache"
                + (f" ([original trace](/Traces?trace_id={cache_info['from_trace']}))" if cache_info.get("from_trace") else ""))
    else:
        st.caption(msg)

tabs = st.tabs(["1 · Question", "2 · Search legs", "2b · Fusion", "3 · Rerank", "4 · Context",
                "5 · Prompt & answer", "Settings & timings"])

# 1 · Question
with tabs[0]:
    st.markdown(f"**User's words:** {t['question']}")
    st.markdown(f"**Understood as (follow-up rewrite):** {t['standalone_query'] or '— not a follow-up, used as is'}")
    hints = t["hints"] or {}
    table([
        {"hint": "follow-up", "value": str(hints.get("follow_up")), "effect": "adds dense/BM25 legs for the rewritten question"},
        {"hint": "named papers", "value": ", ".join(hints.get("named_papers") or []) or "-", "effect": "adds the soft 'paper' leg"},
        {"hint": "arXiv IDs", "value": ", ".join(hints.get("arxiv_ids") or []) or "-", "effect": "hard filter on every leg"},
        {"hint": "figure/table question", "value": str(hints.get("figures")), "effect": "adds the soft 'figures' leg"},
    ])

# 2 · Search legs
with tabs[1]:
    legs = t["legs"] or {}
    st.caption("What Qdrant returned for each search leg, before fusion. Score = cosine similarity for dense legs, "
               "BM25 score for keyword legs.")
    if legs:
        top_n = st.slider("Show top", 5, 50, 15, key="legs_top")
        leg_cols = st.columns(min(len(legs), 3))
        for i, (leg, hits) in enumerate(legs.items()):
            with leg_cols[i % len(leg_cols)]:
                st.markdown(f"**{leg}** · {len(hits)} results")
                table([{k: h[k] for k in ("rank", "score", "paper_id", "chunk_type", "section")} for h in hits[:top_n]])
    else:
        st.caption("(nothing recorded)")

# 2b · Fusion
with tabs[2]:
    fused = t["fused"] or []
    settings = t["settings"] or {}
    st.caption(f"RRF: score = Σ weight / (k + rank), k = {settings.get('rrf_k')}, "
               f"weights = {settings.get('leg_weights')}. A leg where the chunk is missing adds 0.")
    leg_names = sorted({leg for f in fused for leg in f["ranks"]})
    table([
        {
            "fused rank": f["rank"],
            "Fused score": f["rrf_score"],
            **{f"rank: {leg}": f["ranks"].get(leg) for leg in leg_names},
            **{f"+ {leg}": f["contributions"].get(leg) for leg in leg_names},
            "paper": f["paper_id"],
            "type": f["chunk_type"],
            "section": f["section"],
        }
        for f in fused
    ])

# 3 · Rerank
with tabs[3]:
    if t["rerank"]:
        st.caption(f"{settings.get('reranker')} re-scored the top {len(t['rerank'])} fused candidates "
                   f"(score = how well the chunk answers the question, 0-1). 'moved' = places gained vs fusion. "
                   f"'Not in the papers' threshold: {settings.get('rerank_min_score')}.")
        table([{k: r[k] for k in ("rerank_rank", "fused_rank", "moved", "rerank_score", "paper_id", "chunk_type",
                                  "section")} for r in t["rerank"]])
    else:
        st.info("The reranker was off for this question (or it ran before the reranker existed).")

# 4 · Context
with tabs[4]:
    ctx = t["context"] or []
    total_tokens = sum(c.get("token_count") or 0 for c in ctx)
    st.caption(f"{len(ctx)} chunks given to the model, about {total_tokens} tokens, numbered as the model saw them.")
    table([
        {
            "[n]": c["n"],
            "fused rank": c.get("fused_rank"),
            "paper": c["paper_id"],
            "type": c["chunk_type"],
            "section": " > ".join(c.get("section_path") or []),
            "page": c.get("page"),
            "tokens": c.get("token_count"),
            "RRF score": c.get("score"),
        }
        for c in ctx
    ])
    skipped = t["skipped"] or []
    if skipped:
        with st.expander(f"Candidates skipped ({len(skipped)})"):
            table(skipped)

# 5 · Prompt & answer
with tabs[5]:
    cit = t["citations"] or {}
    st.markdown(f"**Citations:** valid {cit.get('valid', [])} · invalid (removed) {cit.get('invalid', []) or 'none'}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Final answer (after checks)**")
        st.markdown(t["answer"] or "_(none)_")
    with right:
        st.markdown("**Raw model output**")
        st.code(t["draft"] or "(none)", language=None, wrap_lines=True)
    with st.expander("Exact prompt sent to the model"):
        st.code(t["prompt"] or "(no prompt: the model was not called)", language=None, wrap_lines=True)

# Settings & timings
with tabs[6]:
    timings = t["timings"] or {}
    if timings:
        st.bar_chart(pd.Series(timings, name="seconds"))
    st.markdown("**Settings used for this question**")
    st.code(json.dumps(t["settings"], indent=2), language="json")
