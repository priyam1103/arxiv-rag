"""Eval dashboard: compare retrieval configurations run through the agent (scripts/eval_compare.py)."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from arxiv_rag import RESULTS_DIR
from arxiv_rag.eval.agent import CONFIGS, ranking_metrics

st.set_page_config(page_title="Eval · arXiv RAG", page_icon="📊", layout="wide")
st.title("Retrieval evaluation")

COMPARE_DIR = RESULTS_DIR / "eval" / "compare"
runs = sorted((d for d in COMPARE_DIR.glob("*") if (d / "meta.json").exists()), reverse=True) if COMPARE_DIR.exists() else []
if not runs:
    st.info("No comparison runs yet. Stop this app, then run\n\n"
            "`uv run scripts/eval_compare.py --include-drafts`")
    st.stop()

ORDER = [c for c in CONFIGS]  # bar order = pipeline order
COLORS = ["#8da0cb", "#fc8d62", "#a6d854", "#66c2a5", "#e78ac3"]

with st.sidebar:
    run = st.selectbox("Run", runs, format_func=lambda d: d.name)
    k = st.select_slider("k (top results looked at)", [1, 3, 5, 8, 10, 20, 50], value=5)

meta = json.loads((run / "meta.json").read_text())
rows = {p.stem: [json.loads(line) for line in p.open()] for p in run.glob("*.jsonl")}
configs = [c for c in ORDER if c in rows] + [c for c in rows if c not in ORDER]
types = sorted({r["chunk_type"] or "?" for rs in rows.values() for r in rs if r["answerable"]})
with st.sidebar:
    ctype = st.selectbox("Gold chunk type", ["all", *types])

st.caption(
    f"Run {meta['when']} · {meta['questions']} questions ({meta['drafts_included']} unreviewed drafts) · "
    f"settings v{meta['settings_version']} · every question ran through the chat's LangGraph app with "
    "only these setting overrides, paused before the answer is written.")


def answerable(rs):
    return [r for r in rs if r["answerable"] and (ctype == "all" or (r["chunk_type"] or "?") == ctype)]


# --- Main bar chart -----------------------------------------------------------------------
records = []
for c in configs:
    for metric, v in ranking_metrics(answerable(rows[c]), k).items():
        records.append({"config": c, "metric": metric.split("@")[0], "value": v})
df = pd.DataFrame(records)
n_ans = len(answerable(rows[configs[0]]))
st.subheader(f"Recall, precision, hit rate and MRR at k = {k}  ·  {n_ans} answerable questions"
             + ("" if ctype == "all" else f" ({ctype})"))

color = alt.Color("config:N", sort=configs, scale=alt.Scale(domain=configs, range=COLORS[: len(configs)]),
                  legend=alt.Legend(orient="top", title=None))
base = alt.Chart(df).encode(
    x=alt.X("metric:N", sort=["Recall", "Precision", "Hit", "MRR"], title=None,
            axis=alt.Axis(labelAngle=0, labelFontSize=13)),
    xOffset=alt.XOffset("config:N", sort=configs),
    y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1.05]), title=None),
)
bars = base.mark_bar().encode(color=color, tooltip=["config", "metric", alt.Tooltip("value:Q", format=".3f")])
labels = base.mark_text(dy=-6, fontSize=10).encode(text=alt.Text("value:Q", format=".2f"))
st.altair_chart((bars + labels).properties(height=380), width="stretch")
st.caption("Recall@k: share of gold chunks found in the top k · Precision@k: gold chunks in the top k ÷ k "
           "(with one gold chunk per question its maximum is 1/k) · Hit@k: questions with a gold chunk in "
           "the top k · MRR@k: mean of 1 / rank of the first gold chunk (0 if not in the top k). "
           "Order = after fusion, or after the reranker for \"RRF + rerank\".")

# --- Table + hit rate over k ----------------------------------------------------------------
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("**All numbers**")
    table = []
    for c in configs:
        all_rows = rows[c]
        una = [r for r in all_rows if not r["answerable"]]
        m = ranking_metrics(answerable(all_rows), k)
        table.append({
            "configuration": c,
            **{key: round(v, 3) for key, v in m.items()},
            "found in pool": round(sum(1 for r in answerable(all_rows) if r["gold_ranks"]) / max(n_ans, 1), 3),
            "gold in context": round(sum(r["in_context"] for r in answerable(all_rows)) / max(n_ans, 1), 3),
            "unanswerable refused": f"{sum(r['refused'] for r in una)}/{len(una)}" if una else "—",
            "s / question": round(sum(r["seconds"] for r in all_rows) / len(all_rows), 2),
        })
    st.dataframe(pd.DataFrame(table).set_index("configuration"), width="stretch")
    st.caption("Unanswerable refused: the evidence gate needs reranker scores, so only \"RRF + rerank\" can refuse "
               "before the answer step (without it, only the LLM's own \"not in the papers\" reply can).")
with c2:
    st.markdown("**Hit rate as k grows**")
    curve = [{"config": c, "k": kk, "Hit": ranking_metrics(answerable(rows[c]), kk).get(f"Hit@{kk}", 0)}
             for c in configs for kk in (1, 2, 3, 5, 8, 10, 20, 50)]
    line = alt.Chart(pd.DataFrame(curve)).mark_line(point=True).encode(
        x=alt.X("k:Q", scale=alt.Scale(type="log"), axis=alt.Axis(values=[1, 2, 3, 5, 8, 10, 20, 50])),
        y=alt.Y("Hit:Q", scale=alt.Scale(domain=[0, 1])), color=color,
        tooltip=["config", "k", alt.Tooltip("Hit:Q", format=".3f")])
    st.altair_chart(line.properties(height=300), width="stretch")

# --- Per question -------------------------------------------------------------------------
with st.expander("Per question: rank of the first gold chunk in each configuration"):
    by_q: dict[str, dict] = {}
    for c in configs:
        for r in answerable(rows[c]):
            d = by_q.setdefault(r["qid"], {"question": r["question"], "type": r["chunk_type"]})
            d[c] = min(r["gold_ranks"]) if r["gold_ranks"] else None
    per_q = pd.DataFrame.from_dict(by_q, orient="index")
    only_diff = st.checkbox("Only questions where the configurations disagree", value=True)
    if only_diff and not per_q.empty:
        per_q = per_q[per_q[configs].nunique(axis=1, dropna=False) > 1]
    st.dataframe(per_q, width="stretch")
