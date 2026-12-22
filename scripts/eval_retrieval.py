"""Measure retrieval on the test set: fusion only, or fusion + reranker.

Usage:
    uv run scripts/eval_retrieval.py --label baseline                 # accepted questions, current settings
    uv run scripts/eval_retrieval.py --include-drafts --label baseline # also unreviewed drafts
    uv run scripts/eval_retrieval.py --rerank --rerank-top-n 30 --label qwen3-top30

Writes results/eval/<label>.csv (one row per question) and appends a line to
results/eval/summary.csv so runs can be compared over time.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime

from arxiv_rag import RESULTS_DIR
from arxiv_rag.eval import retrieval, testset
from arxiv_rag.query import settings as rag_settings

OUT_DIR = RESULTS_DIR / "eval"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--include-drafts", action="store_true")
    ap.add_argument("--rerank", action="store_true", help="rerank with the configured reranker")
    ap.add_argument("--rerank-top-n", type=int, default=50)
    ap.add_argument("--device", default=None, help="reranker device: cuda / cpu (default: from settings)")
    args = ap.parse_args()

    questions = testset.usable(testset.load(), include_drafts=args.include_drafts)
    if not questions:
        raise SystemExit("No usable questions. Review some in the app's Test set page, or pass --include-drafts.")
    s = rag_settings.load_active()

    reranker = None
    if args.rerank:
        from arxiv_rag.rerank import get_reranker

        reranker = get_reranker(device=args.device or s.get("reranker_device", "auto")).score_candidates

    def progress(i, n, r):
        mark = "-" if not r.answerable else ("miss" if r.gold_rank is None else f"#{r.gold_rank}")
        print(f"\r[{i:>3}/{n}] {mark:<5} {r.question[:70]:<70}", end="", flush=True)

    results = retrieval.evaluate(questions, reranker=reranker, rerank_top_n=args.rerank_top_n,
                                 settings=s, progress=progress)
    print()
    summary = retrieval.summarize(results)
    drafts = sum(1 for q in questions if q["status"] == "draft")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / f"{args.label}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answerable", "chunk_type", "gold_rank", "pool", "top_score", "seconds", "question"])
        for r in results:
            w.writerow([r.qid, r.answerable, r.chunk_type, r.gold_rank, r.pool_size, r.top_score, r.seconds, r.question])
    summary_path = OUT_DIR / "summary.csv"
    row = {"when": f"{datetime.now():%Y-%m-%d %H:%M}", "label": args.label,
           "settings_version": s["_version"], "rerank": args.rerank,
           "rerank_top_n": args.rerank_top_n if args.rerank else "", "questions": len(questions),
           "drafts_included": drafts, **summary}
    new_file = not summary_path.exists()
    with summary_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            w.writeheader()
        w.writerow(row)

    print(f"\n{args.label}: {len(questions)} questions ({drafts} unreviewed drafts), settings v{s['_version']}"
          + (f", reranked top {args.rerank_top_n}" if args.rerank else ""))
    for k, v in summary.items():
        print(f"  {k:<32} {v}")
    print("\nBy chunk type (answerable):")
    for t, m in retrieval.by_type(results).items():
        print(f"  {t:<9} n={m['answerable']:<3} recall@pool {m['recall@pool']:.2f}  hit@5 {m['hit@5']:.2f}  "
              f"hit@8 {m['hit@8']:.2f}  mrr@10 {m['mrr@10']:.2f}")


if __name__ == "__main__":
    main()
