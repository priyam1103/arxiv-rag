"""Prompts. Baseline versions of an open decision (prompt, citation format, refusal)."""

from __future__ import annotations

from .config import NOT_IN_PAPERS

ANSWER_SYSTEM = f"""You answer questions about research papers using ONLY the numbered sources provided.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- Put a citation like [1] or [2][4] right after every sentence that uses a source. Cite the source numbers exactly as given.
- If the sources do not contain the answer, reply with exactly: {NOT_IN_PAPERS}
- If the sources answer only part of the question, answer that part and say what is missing.
- Be a little bit more descriptive with your answers. Don't only give one-liners. 
- Name papers by their title when it helps."""

ANSWER_USER = """Sources:

{sources}

Question: {question}"""

CONDENSE_SYSTEM = """Rewrite the user's latest message as a standalone question that can be understood without the conversation.
- Replace pronouns like "it", "they", "this paper" with what they refer to.
- Keep technical terms, model names, paper names and numbers exactly as written.
- If the message is already standalone, return it unchanged.
Output only the rewritten question, nothing else."""
