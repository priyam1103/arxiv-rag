"""Ask questions about the indexed papers.

Usage:
    uv run scripts/ask.py "How does ENCORE keep the query private?"
    uv run scripts/ask.py --chat my-chat "Does it work for images too?"   # follow-up in the same chat
    uv run scripts/ask.py --chat my-chat                                  # interactive, Ctrl-D to quit
    uv run scripts/ask.py --debug "..."                                   # also show candidates + per-leg ranks

The answer streams as it is written. Conversations are stored in PostgreSQL by chat ID,
so a later call with the same --chat continues the conversation.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid

from langchain_core.messages import HumanMessage

from arxiv_rag.query import open_app
from arxiv_rag.query.config import NOT_IN_PAPERS


def ask(app, chat_id: str, question: str, debug: bool) -> None:
    config = {"configurable": {"thread_id": chat_id}}
    start = time.perf_counter()
    first_token = None
    held = ""  # hold the first characters until we know it isn't the refusal marker
    streaming = False
    print()
    for chunk, meta in app.stream({"messages": [HumanMessage(question)]}, config, stream_mode="messages"):
        if meta.get("langgraph_node") != "generate" or not getattr(chunk, "content", ""):
            continue
        if first_token is None:
            first_token = time.perf_counter() - start
        if streaming:
            print(chunk.content, end="", flush=True)
            continue
        held += chunk.content
        if len(held) >= len(NOT_IN_PAPERS) and not held.lstrip().startswith(NOT_IN_PAPERS):
            streaming = True
            print(held, end="", flush=True)
    total = time.perf_counter() - start

    state = app.get_state(config).values
    final = state["messages"][-1].content
    if not streaming:
        print(final, end="")  # refusal, or an answer too short to have started streaming
    # Note: the live stream shows the model's raw text. The answer SAVED in the chat is the
    # checked one (citations normalised to [1][3], invalid numbers removed).
    print("\n")

    if state.get("standalone_query"):
        print(f"(understood as: {state['standalone_query']})")
    if state.get("sources"):
        print("Sources:")
        for s in state["sources"]:
            where = " > ".join(s["section_path"] or []) or s["chunk_type"]
            page = f", p.{s['page']}" if s.get("page") else ""
            img = f"  [figure: {s['image_path']}]" if s.get("image_path") else ""
            print(f"  [{s['n']}] {s['title']} | {where}{page} | https://arxiv.org/abs/{s['paper_id']}{img}")
    t = state.get("timings", {})
    ftt = f", first words after {first_token:.1f} s" if first_token else ""
    print(f"\n({state.get('status')}; {total:.1f} s total{ftt}; steps: " + ", ".join(f"{k} {v:.1f}s" for k, v in t.items()) + ")")

    if debug:
        hints = state.get("hints", {})
        print(f"\nhints: {hints}")
        for c in state.get("context", []):
            print(f"  ctx [{c['n']}] {c['paper_id']} {c['chunk_type']:<8} score {c['score']:.4f} ranks {c['ranks']}  {' > '.join(c['section_path'] or [])[:50]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--chat", default=None, help="chat ID; reuse it to continue a conversation")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    chat_id = args.chat or f"chat-{uuid.uuid4().hex[:8]}"
    print(f"chat: {chat_id}")

    with open_app() as app:
        if args.question:
            ask(app, chat_id, args.question, args.debug)
            return
        print("Ask a question (Ctrl-D to quit).")
        for line in sys.stdin:
            if line.strip():
                ask(app, chat_id, line.strip(), args.debug)
                print("\n> ", end="", flush=True)


if __name__ == "__main__":
    main()
