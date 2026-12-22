"""Test set: review the draft test questions (accept / edit / reject)."""

from __future__ import annotations

import collections

import streamlit as st
from qdrant_client import QdrantClient

from arxiv_rag import PROJECT_ROOT
from arxiv_rag.eval import testset
from arxiv_rag.index import ALIAS, point_id
from arxiv_rag.query.config import QDRANT_URL

st.set_page_config(page_title="Test set · arXiv RAG", page_icon="🧪", layout="wide")


@st.cache_resource
def qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def source_chunk(chunk_id: str) -> dict | None:
    pts = qdrant().retrieve(ALIAS, ids=[point_id(chunk_id)], with_payload=True)
    return pts[0].payload if pts else None


questions = testset.load()
st.title("🧪 Test set")
if not questions:
    st.info("No questions yet. Run: `uv run scripts/make_testset.py`")
    st.stop()

counts = collections.Counter(q["status"] for q in questions)
st.caption(
    f"{len(questions)} questions · ✅ {counts['accepted']} accepted · 📝 {counts['draft']} to review · "
    f"❌ {counts['rejected']} rejected. Evaluation uses accepted questions "
    f"(or drafts too, with `--include-drafts`)."
)
st.progress((counts["accepted"] + counts["rejected"]) / len(questions))

with st.sidebar:
    st.title("🧪 Review")
    show = st.radio("Show", ["To review", "Accepted", "Rejected", "All"], index=0)
    kind = st.radio("Kind", ["All", "Answerable", "Unanswerable"], index=0)
    st.markdown(
        "**What makes a good test question**\n"
        "- Makes sense without seeing the passage\n"
        "- The passage clearly answers it\n"
        "- Not just copied wording from the passage\n"
        "- Unanswerable ones: on-topic, but not covered by these papers"
    )

wanted = {"To review": {"draft"}, "Accepted": {"accepted"}, "Rejected": {"rejected"},
          "All": set(testset.STATUSES)}[show]
items = [
    (i, q) for i, q in enumerate(questions)
    if q["status"] in wanted and (kind == "All" or q["answerable"] == (kind == "Answerable"))
]
if not items:
    st.success("Nothing left in this view. 🎉")
    st.stop()

pos = st.session_state.get("ts_pos", 0) % len(items)
idx, q = items[pos]

nav = st.columns([1, 1, 4])
if nav[0].button("◀ Previous"):
    st.session_state.ts_pos = pos - 1
    st.rerun()
if nav[1].button("Next ▶"):
    st.session_state.ts_pos = pos + 1
    st.rerun()
nav[2].markdown(f"Question **{pos + 1} / {len(items)}** in this view · status `{q['status']}` · "
                f"{'answerable' if q['answerable'] else 'unanswerable'}"
                + (f" · {q['chunk_type']} chunk from `{q['paper_id']}`" if q["answerable"] else ""))

left, right = st.columns([1, 1])
with left:
    with st.form(f"edit-{q['id']}"):
        text = st.text_area("Question", q["question"], height=110)
        answer = st.text_area("Reference answer", q.get("reference_answer", ""), height=90,
                              disabled=not q["answerable"])
        answerable = st.checkbox("Answerable from the papers", q["answerable"])
        b = st.columns(3)
        accept = b[0].form_submit_button("✅ Accept", type="primary")
        reject = b[1].form_submit_button("❌ Reject")
        keep = b[2].form_submit_button("💾 Save as draft")
    if accept or reject or keep:
        q.update(question=text.strip(), reference_answer=answer.strip(), answerable=answerable,
                 status="accepted" if accept else "rejected" if reject else "draft")
        if not answerable:
            q.update(gold_chunk_id=None, alt_chunk_ids=[], chunk_type=None, paper_id=None)
        questions[idx] = q
        testset.save(questions)
        if accept or reject:  # this item leaves the "to review" view; stay at the same position
            st.session_state.ts_pos = pos
        st.rerun()

with right:
    if q["answerable"] and q.get("gold_chunk_id"):
        src = source_chunk(q["gold_chunk_id"])
        if src:
            st.markdown(f"**Source chunk** · {src['title']}  \n*{' › '.join(src.get('section_path') or [])}*"
                        + (f" · page {src['page']}" if src.get("page") else ""))
            st.markdown(f"<div style='max-height:420px;overflow:auto;padding:8px;border:1px solid #8884;"
                        f"border-radius:6px;font-size:0.9em'>{src['text']}</div>", unsafe_allow_html=True)
            if src.get("image_path") and (PROJECT_ROOT / src["image_path"]).exists():
                st.image(str(PROJECT_ROOT / src["image_path"]), use_container_width=True)
            if q.get("alt_chunk_ids"):
                st.caption(f"{len(q['alt_chunk_ids'])} overlapping chunk(s) also count as correct.")
        else:
            st.warning("Source chunk not found in Qdrant (re-indexed since?).")
    else:
        st.info("Unanswerable question: no source chunk. The system should reply "
                "\"not in the papers\" (or retrieve nothing relevant).")
