"""Settings: tune the RAG system. Saving creates a new version that the next question uses."""

from __future__ import annotations

import pandas as pd
import requests
import streamlit as st

from arxiv_rag.index.embed import OLLAMA_URL
from arxiv_rag.index.search import FUSION_METHODS
from arxiv_rag.query import settings as rs
from arxiv_rag.query.config import NOT_IN_PAPERS

st.set_page_config(page_title="Settings · arXiv RAG", page_icon="⚙️", layout="wide")

current = rs.load_active()
version = current.pop("_version")
D = rs.DEFAULTS

st.title("⚙️ Settings")
st.caption(
    f"Active: **version {version}**" + (" (defaults, nothing saved yet)" if version == 0 else "")
    + ". Saving creates a new version and the **next question** uses it; no restart needed. "
    "Each trace records the settings it ran with, so you can compare."
)

changed = rs.diff_from_defaults(current)
if changed:
    with st.expander(f"{len(changed)} setting(s) differ from the defaults"):
        st.dataframe(pd.DataFrame([{"setting": k, "default": str(d), "now": str(v)} for k, (d, v) in changed.items()]),
                     hide_index=True, use_container_width=True)


@st.cache_data(ttl=60)
def chat_models() -> list[str]:
    try:
        names = [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]]
    except Exception:
        names = []
    return sorted(n for n in names if "embed" not in n) or [D["llm_model"]]


def hint(key: str) -> str:
    return f"Default: {D[key]}"


new: dict = {}
with st.form("settings"):
    search_tab, rerank_tab, question_tab, context_tab, answer_tab = st.tabs(
        ["🔍 Search & fusion", "🏅 Reranker", "💬 Understanding the question", "📚 Context", "✍️ Answering"]
    )

    with rerank_tab:
        st.caption("Qwen3-Reranker-0.6B re-reads the question with each of the top candidates and scores "
                   "how well it answers it (0-1). On the test set it raised hit@1 from 63% to 80%.")
        rc = st.columns(4)
        new["reranker_enabled"] = rc[0].checkbox("Use the reranker", current["reranker_enabled"])
        new["rerank_top_n"] = rc[1].number_input(
            "Candidates to rerank", 5, 50, current["rerank_top_n"],
            help=hint("rerank_top_n") + ". About 0.05 s per candidate on the GPU. On the test set 20 was as "
                 "good as 50.")
        new["rerank_min_score"] = rc[2].slider(
            "'Not in the papers' below", 0.0, 1.0, float(current["rerank_min_score"]), 0.05,
            help=hint("rerank_min_score") + ". If even the best candidate scores below this, the answer is "
                 "'not in the papers' without calling the LLM. Test set: answerable questions scored >= 0.99, "
                 "most unanswerable ones < 0.4.")
        devices = ["auto", "cuda", "cpu"]
        new["reranker_device"] = rc[3].selectbox(
            "Run on", devices, index=devices.index(current["reranker_device"]),
            help="auto = GPU if about 1.8 GB is free, else CPU. On the CPU it is very slow (~1 s per candidate).")

    with search_tab:
        c1, c2 = st.columns(2)
        with c1:
            new["fusion_method"] = st.selectbox(
                "Fusion method", FUSION_METHODS, index=FUSION_METHODS.index(current["fusion_method"]),
                help="rrf: combine all legs by rank. score: combine all legs by their normalised Qdrant scores. dense_only / bm25_only: only those legs decide the order "
                     "(the others are still searched and shown in traces, for comparison).")
            new["rrf_k"] = st.number_input("RRF k", 1, 500, current["rrf_k"], help=hint("rrf_k") +
                ". Small k rewards being #1 in one list; large k rewards agreement between lists.")
            new["fused_candidates"] = st.number_input("Candidates kept after fusion", 5, 200, current["fused_candidates"],
                                                      help=hint("fused_candidates"))
            new["hnsw_ef"] = st.number_input("HNSW search effort (hnsw_ef)", 16, 1024, current["hnsw_ef"],
                                             help=hint("hnsw_ef") + ". Higher = more exact dense search, slightly slower.")
        with c2:
            st.markdown("**Leg weights** (how much each search counts in fusion)")
            for leg in ("dense", "bm25", "paper", "figures"):
                new[f"weight_{leg}"] = st.slider(f"{leg} weight", 0.0, 3.0, float(current[f"weight_{leg}"]), 0.1,
                                                 help=hint(f"weight_{leg}"))
        st.markdown("**Results per leg** (top N each search returns)")
        lc = st.columns(4)
        for col, leg in zip(lc, ("dense", "bm25", "paper", "figures")):
            new[f"limit_{leg}"] = col.number_input(f"{leg}", 5, 200, current[f"limit_{leg}"], help=hint(f"limit_{leg}"))
        oc = st.columns(2)
        new["use_paper_leg"] = oc[0].checkbox("Use the 'paper' leg when a paper is named", current["use_paper_leg"])
        new["use_figures_leg"] = oc[1].checkbox("Use the 'figures' leg for figure/table questions", current["use_figures_leg"])
        new["query_instruction"] = st.text_area(
            "Query instruction for the embedding model", current["query_instruction"], height=80,
            help="Qwen3-Embedding puts this before every question. Documents were embedded without it.")

    with question_tab:
        new["condense_follow_ups"] = st.checkbox(
            "Rewrite follow-up questions into standalone questions (one extra LLM call)", current["condense_follow_ups"])
        new["condense_history_messages"] = st.number_input(
            "Messages of history shown to the rewrite", 1, 30, current["condense_history_messages"],
            help=hint("condense_history_messages"))
        new["condense_system_prompt"] = st.text_area("Rewrite prompt", current["condense_system_prompt"], height=180)

    with context_tab:
        cc = st.columns(3)
        new["max_context_chunks"] = cc[0].number_input("Max chunks given to the model", 1, 40,
                                                       current["max_context_chunks"], help=hint("max_context_chunks"))
        new["max_context_tokens"] = cc[1].number_input("Max tokens of sources", 500, 30000,
                                                       current["max_context_tokens"], step=500,
                                                       help=hint("max_context_tokens") +
                                                       ". Must fit in the model's context window with the answer.")
        new["max_chunks_per_paper"] = cc[2].number_input("Max chunks per paper", 1, 40,
                                                         current["max_chunks_per_paper"], help=hint("max_chunks_per_paper"))
        new["cap_only_broad_questions"] = st.checkbox(
            "Apply the per-paper cap only to broad questions (not when a paper is named)",
            current["cap_only_broad_questions"])

    with answer_tab:
        ac = st.columns(4)
        models = chat_models()
        new["llm_model"] = ac[0].selectbox("Model", models, index=models.index(current["llm_model"])
                                           if current["llm_model"] in models else 0)
        new["llm_temperature"] = ac[1].slider("Temperature", 0.0, 1.5, float(current["llm_temperature"]), 0.05,
                                              help=hint("llm_temperature") + ". Low = more faithful and repeatable.")
        ctx_options = [4096, 8192, 12288, 16384, 32768]
        new["llm_num_ctx"] = ac[2].selectbox(
            "Context window (tokens)", ctx_options,
            index=ctx_options.index(current["llm_num_ctx"]) if current["llm_num_ctx"] in ctx_options else 1,
            help=hint("llm_num_ctx") + ". Bigger uses more GPU memory; above 8192 the embedding model may no "
                 "longer fit beside gemma4:12b and Ollama will swap them (slower).")
        new["llm_reasoning"] = ac[3].checkbox("Thinking mode", current["llm_reasoning"],
                                              help="gemma4's step-by-step thinking. Slower; off by default.")
        new["answer_system_prompt"] = st.text_area(
            "Answer prompt (system)", current["answer_system_prompt"], height=260,
            help=f"Keep the rule that tells the model to reply exactly {NOT_IN_PAPERS} when the sources "
                 f"don't answer; the app relies on it to show the 'not in the papers' message.")
        st.markdown("**Answer cache** (Redis): repeated questions skip the LLM. Changing any other setting, "
                    "or adding/deleting papers, never serves an old answer.")
        cc = st.columns(3)
        new["answer_cache_enabled"] = cc[0].checkbox("Answer cache on", current["answer_cache_enabled"])
        new["cache_ttl_hours"] = cc[1].number_input("Keep answers (hours)", 1, 24 * 90, current["cache_ttl_hours"])
        new["cache_refusal_ttl_hours"] = cc[2].number_input(
            "Keep 'not in the papers' (hours)", 1, 24 * 90, current["cache_refusal_ttl_hours"],
            help="Shorter: a newly added paper may answer the question.")

    note = st.text_input("Note for this version (optional)", placeholder="e.g. dense weight 1.5, k=20")
    saved = st.form_submit_button("💾 Save settings", type="primary")

if saved:
    if NOT_IN_PAPERS not in new["answer_system_prompt"]:
        st.warning(f"The answer prompt no longer mentions {NOT_IN_PAPERS}; refusals may not be detected.")
    v = rs.save(new, note)
    st.success(f"Saved as version {v}. The next question uses it.")
    st.rerun()

st.divider()
left, right = st.columns([3, 1])
with right:
    if st.button("↩️ Reset to defaults", use_container_width=True):
        v = rs.save(dict(D), "reset to defaults")
        st.success(f"Defaults saved as version {v}.")
        st.rerun()

with left:
    st.subheader("Version history")
hist = rs.history()
if not hist:
    st.caption("No versions saved yet.")
else:
    st.dataframe(
        pd.DataFrame([
            {
                "version": h["version"],
                "active": "✅" if h["active"] else "",
                "saved": f"{h['created_at']:%Y-%m-%d %H:%M}",
                "note": h["note"] or "",
                "differs from defaults": ", ".join(
                    f"{k}={v}" for k, (_, v) in rs.diff_from_defaults(rs.validate(h["settings"])).items()
                    if not k.endswith("prompt") and k != "query_instruction"
                ) or "(defaults)",
            }
            for h in hist
        ]),
        hide_index=True, use_container_width=True,
    )
    choices = [h["version"] for h in hist if not h["active"]]
    if choices:
        ac1, ac2 = st.columns([1, 3])
        pick = ac1.selectbox("Switch back to version", choices)
        if ac2.button(f"Activate version {pick}"):
            rs.activate(pick)
            st.rerun()
