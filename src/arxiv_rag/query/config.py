"""Settings for the query pipeline. Baseline defaults for the open decisions are here,
so changing them later is a one-line edit."""

from __future__ import annotations

import os

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://arxiv_rag:arxiv_rag_dev@localhost:5432/arxiv_rag")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# Main LLM
LLM_MODEL = os.environ.get("LLM_MODEL", "gemma4:12b")
LLM_TEMPERATURE = 0.2  # low: we want faithful, repeatable answers
LLM_NUM_CTX = 8192  # sources (~5k tokens) + instructions + answer
LLM_KEEP_ALIVE = "30m"  # keep the model loaded between questions

# Context building (step 4): open decision, baseline values
MAX_CONTEXT_CHUNKS = 8
MAX_CONTEXT_TOKENS = 5000
MAX_CHUNKS_PER_PAPER = 4

# Refusal (step 5/6)
NOT_IN_PAPERS = "NOT_IN_PAPERS"
NOT_IN_PAPERS_REPLY = "I couldn't find an answer to that in the indexed papers."

# Follow-up handling (step 1)
CONDENSE_HISTORY_MESSAGES = 6  # last N messages shown to the condensing call
