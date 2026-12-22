"""Evaluate the agent on the test set, through the same LangGraph app the chat uses.

Usage:
    uv run scripts/eval_agent.py --label baseline                        # accepted questions, retrieval mode
    uv run scripts/eval_agent.py --include-drafts --label baseline       # also unreviewed drafts
    uv run scripts/eval_agent.py --mode full --label full                # include writing the answer
    uv run scripts/eval_agent.py --set reranker_enabled=false --label no-rerank
    uv run scripts/eval_agent.py --keep --label inspect                  # keep chats + traces for the Traces page

Settings: the active version from the Settings tab, plus any --set overrides (recorded in traces).
Writes results/eval/<label>.csv (per question) and appends to results/eval/summary.csv (summary_full.csv in full mode).

Stop the Streamlit app first: only one copy of the reranker fits on the GPU.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime

from arxiv_rag import RESULTS_DIR
from arxiv_rag.eval import agent, testset
from arxiv_rag.query import settings as rag_settings

OUT_DIR = RESULTS_DIR / "eval"


def parse_set(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, _, raw = item.partition("=")
        if key not in rag_settings.DEFAULTS:
            raise SystemExit(f"unknown setting {key!r}; see the Settings tab for names")
        try:
            out[key] = json.loads(raw)  # numbers, true/false
        except json.JSONDecodeError:
            out[key] = raw  # plain strings
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    ap.add_argument("--include-drafts", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="setting override for this run")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--keep", action="store_true", help="keep eval chats and traces (inspect on the Traces page)")
    args = ap.parse_args()

    questions = testset.usable(testset.load(), include_drafts=args.include_drafts)[: args.limit]
    if not questions:
        raise SystemExit("No usable questions. Review some on the app's Test set page, or pass --include-drafts.")
    overrides = parse_set(args.set)
    active = rag_settings.load_active()

    def progress(i, n, r):
        if r.answerable:
            mark = "miss" if r.final_rank is None else f"#{r.final_rank}" + ("" if r.in_context else " !ctx")
        else:
            mark = "refused" if r.refused else "ANSWERED"
        print(f"\r[{i:>3}/{n}] {mark:<9} {r.question[:66]:<66}", end="", flush=True)

    results, run_id = agent.evaluate(questions, mode=args.mode, overrides=overrides, keep=args.keep,
                                     progress=progress)
    print()
    summary = agent.summarize(results, args.mode)
    drafts = sum(1 for q in questions if q["status"] == "draft")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["qid", "answerable", "chunk_type", "status", "fused_rank", "final_rank", "in_context",
              "gold_ranks", "n_gold", "best_rerank", "cited_gold", "invalid_citations", "seconds", "trace_id", "question"]
    with (OUT_DIR / f"{args.label}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: getattr(r, k) for k in fields})
    row = {"when": f"{datetime.now():%Y-%m-%d %H:%M}", "label": args.label, "mode": args.mode,
           "settings_version": active["_version"], "overrides": json.dumps(overrides) if overrides else "",
           "questions": len(questions), "drafts_included": drafts, **summary}
    summary_path = OUT_DIR / ("summary.csv" if args.mode == "retrieval" else "summary_full.csv")
    new_file = not summary_path.exists()
    with summary_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)

    print(f"\n{args.label} ({args.mode} mode, run {run_id}): {len(questions)} questions "
          f"({drafts} unreviewed drafts), settings v{active['_version']}" + (f", overrides {overrides}" if overrides else ""))
    for k, v in summary.items():
        print(f"  {k:<26} {v}")
    print("\nBy chunk type (answerable):")
    for t, m in agent.by_type(results, args.mode).items():
        print(f"  {t:<9} n={m['answerable']:<3} recall@pool {m['recall@pool']:.2f}  hit@1 {m['hit@1']:.2f}  "
              f"hit@5 {m['hit@5']:.2f}  in context {m['gold_in_context']:.2f}  mrr@10 {m['mrr@10']:.2f}")
    if args.keep:
        print(f"\nChats and traces kept (threads eval-{run_id}-*): open them on the Traces page.")


if __name__ == "__main__":
    main()
