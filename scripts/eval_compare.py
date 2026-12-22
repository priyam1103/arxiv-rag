"""Compare retrieval configurations through the agent: the same test questions are run through the
chat's LangGraph app once per configuration (retrieval mode, setting overrides only), e.g.
dense only, BM25 only, dense+BM25 score fusion, dense+BM25 RRF, RRF + reranker.

Usage:
    uv run scripts/eval_compare.py --include-drafts               # all configurations
    uv run scripts/eval_compare.py --include-drafts --only "BM25 only" "Dense only"

Writes results/eval/compare/<timestamp>/<config>.jsonl (one row per question) + meta.json.
View it on the app's Eval page. Stop the Streamlit app first (GPU reranker).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime

from arxiv_rag import RESULTS_DIR
from arxiv_rag.eval import agent, testset
from arxiv_rag.query import settings as rag_settings

OUT_DIR = RESULTS_DIR / "eval" / "compare"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-drafts", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(agent.CONFIGS), default=list(agent.CONFIGS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    questions = testset.usable(testset.load(), include_drafts=args.include_drafts)[: args.limit]
    if not questions:
        raise SystemExit("No usable questions. Review some on the Test set page, or pass --include-drafts.")
    active = rag_settings.load_active()
    run_dir = OUT_DIR / f"{datetime.now():%Y-%m-%d_%H%M}"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"when": f"{datetime.now():%Y-%m-%d %H:%M}", "settings_version": active["_version"],
            "questions": len(questions), "drafts_included": sum(q["status"] == "draft" for q in questions),
            "configs": {name: agent.CONFIGS[name] for name in args.only}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    for name in args.only:
        def progress(i, n, r, name=name):
            print(f"\r{name:<22} [{i:>3}/{n}]", end="", flush=True)

        results, _ = agent.evaluate(questions, mode="retrieval", overrides=agent.CONFIGS[name], progress=progress)
        with (run_dir / f"{name}.jsonl").open("w") as f:
            for r in results:
                row = asdict(r)
                row.pop("extra")
                row["refused"] = r.refused
                f.write(json.dumps(row) + "\n")
        m = agent.ranking_metrics([asdict(r) for r in results if r.answerable], 5)
        refused = agent.summarize(results, "retrieval")["correctly_refused"]
        print("  " + "  ".join(f"{k} {v:.2f}" for k, v in m.items()) + f"  unanswerable refused {refused}")
    print(f"\nSaved {run_dir}. Open the app's Eval page to compare.")


if __name__ == "__main__":
    main()
