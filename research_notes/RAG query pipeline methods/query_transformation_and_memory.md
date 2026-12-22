# Query Understanding/Transformation Techniques and Conversation Memory for a Local RAG Pipeline (late 2026)

Context: ~1,000 arXiv papers (cs.CL + cs.IR), local LLM gemma4:12b via Ollama on an RTX 3060 12 GB, LangGraph orchestration. Research done Dec 2026. Note: most numbers below come from arXiv preprints; peer-review status is flagged where known. Several key sources were read only at abstract/summary level (flagged).

## Q1. Query rewriting, multi-query (RAG-Fusion), HyDE, step-back, decomposition, routing, self-query: when does each help vs hurt (2024-2026 evidence)?

### Takeaway
The consistent 2024-2026 finding is that LLM query transformation is **conditional**: it helps weak/lexical retrievers, vocabulary-mismatch and genuinely multi-hop queries, and hurts strong retrievers, precise/entity-specific queries, queries the LLM does not know, and ambiguous queries. For a scientific-paper corpus with a decent hybrid retriever, the evidence favors cheap defaults (no rewrite for well-formed queries; decomposition only for real multi-part questions; HyDE/multi-query only to widen recall, never as the sole scoring query) over always-on transformation.

### Cited Findings

**General / comparative studies**
- Weller et al. (Findings of EACL 2024; foundational): 11 expansion techniques x 12 datasets x 24 retrievers; strong negative correlation between retriever strength and gains from expansion — expansion helps weak models (BM25, DPR) but generally harms stronger ones (e.g., MonoT5). Hypothesis: expansions add noise that blurs distinctions among top relevant docs. Rule of thumb: use expansion for weak models or strong distribution shift (e.g., very long/odd-format queries); otherwise avoid. — [Weller et al., arXiv 2309.08541](https://arxiv.org/abs/2309.08541v1); [ACL Anthology](https://aclanthology.org/2024.findings-eacl.134)
- Sadeghi & Lin (SIGIR-AP 2026, peer-reviewed), "LLM-based Query Expansion Under Control": 13 expansion methods (incl. HyDE, Query2doc, MuGI, CSQE, LameR, ThinkQE, ADORE), 22 LLM configs, 25 collections (TREC DL, BEIR, BRIGHT), **fixed BM25 retriever only** (no dense/hybrid/reranking). Findings: gains over BM25 in almost all reproductions; no meaningful average gain going from Qwen2.5-32B to 72B; ADORE best but most compute, MuGI gives most of ADORE's gain at much lower cost; post-retrieval (PRF-style, iterative) methods are strongest; combining multiple expansions and generating passages/answers (vs keywords) helps; extra iterations give limited gains. — [Sadeghi & Lin, SIGIR-AP 2026 PDF](https://cs.uwaterloo.ca/%7Ejimmylin/publications/Sadeghi_Lin_SIGIR-AP2026b.pdf); code: https://github.com/castorini/expandorini
- Same paper: higher nDCG@10 does not always mean higher recall — on one collection (RAGgy-dev) all shown configs improved nDCG@10 but reduced Recall@1000 (0.501–0.570 vs 0.574 for BM25). — [Sadeghi & Lin 2026](https://cs.uwaterloo.ca/%7Ejimmylin/publications/Sadeghi_Lin_SIGIR-AP2026b.pdf)
- Kotte (Adobe, arXiv Mar 2026), "Not All Queries Need Rewriting": prompt-only rewriting with Ministral 8B in front of 110M dense retrievers (mpnet, bge-base). Rewriting **lowered nDCG@10 by 9.0% on FiQA** (−6.1% to −10.9%, p<0.001), +5.1% on TREC-COVID (marginal after correction), +0.3% on SciFact (n.s.). Mechanism: degradation tracks reduced query–document lexical overlap; gains come from normalizing to corpus vocabulary (e.g., "2019-nCOV" → "COVID-19"). A learned gate to decide per query whether to rewrite reached only AUC 0.593 and was not significantly better than never rewriting (0.563 vs 0.556; always-rewrite 0.554); per-query oracle only 0.604. — [Kotte, arXiv 2603.13301](https://arxiv.org/html/2603.13301v1)
- Abe et al. (SIGIR 2025 short): LLM-based QE (Query2Expansion, Query2Doc, GaQR; GPT-3.5 and Llama-3-8B) degrades when the LLM is unfamiliar with the query topic (can introduce non-existent entities) and lowers recall for highly ambiguous queries (expansions follow the dominant/popular interpretation). Authors advocate adaptive QE gated on LLM knowledge confidence and query ambiguity. — [Abe et al., arXiv 2505.12694](https://arxiv.org/abs/2505.12694)
- Wang et al., "Searching for Best Practices in RAG" (EMNLP 2024; foundational): "Hybrid with HyDE" got the top retrieval/RAG score (reported 0.58) but at ~11.71 s/query; a single hypothetical document is a reasonable perf/latency trade-off; adding a query-classification ("does this need retrieval?") module reportedly raised overall score 0.428→0.443 and cut latency 16.41 s→11.58 s. Numbers here taken from secondary summaries, not verified against the paper tables. — [Wang et al., arXiv 2407.01219](https://www.arxiv.org/pdf/2407.01219); [summary blog](https://aiexpjourney.substack.com/p/the-best-practices-of-rag) (secondary)
- A 2025 survey of query expansion in the PLM/LLM era exists with practical guidance (not read in full). — [arXiv 2509.07794](https://arxiv.org/html/2509.07794v1)

**HyDE**
- Original (Gao et al., arXiv Dec 2022; later ACL 2023): generate a hypothetical answer document, embed it, retrieve real neighbors; claims to "significantly outperform" unsupervised Contriever and be comparable to fine-tuned retrievers in zero-shot settings. Abstract gives no numbers. — [Gao et al., arXiv 2212.10496](https://arxiv.org/abs/2212.10496)
- Astrophysics literature RAG (arXiv 2609.28579, abstract/snippet-level): HyDE improved candidate-pool coverage but gave no measurable improvement in ranking for multi-paper retrieval, and **significantly degraded ranking of the target paper for single-paper retrieval**; authors suggest using HyDE only to widen the pool and scoring with the original query. Very close analog to an arXiv-paper corpus. — [arXiv 2609.28579](https://arxiv.org/pdf/2609.28579)
- Financial-document RAG study (arXiv 2604.01733, snippet-level): HyDE, multi-query and adaptive retrieval offer limited benefit for precise numerical queries. — [arXiv 2604.01733](https://arxiv.org/pdf/2604.01733)
- HyDE can be substantially improved by weighting expansion terms with Rocchio-style feedback (snippet-level). — [arXiv 2511.19349](https://arxiv.org/pdf/2511.19349v1)
- Medical-domain industrial RAG (2026): pseudo-response (HyDE-style) generation increased latency by ~30.1% in their pipeline; a DeBERTa-base query classifier ran in <20 ms. — [arXiv 2602.03368](https://arxiv.org/html/2602.03368v1)

**Multi-query / RAG-Fusion**
- Original RAG-Fusion (Rackauckas, 2024): generate several query variants, retrieve for each, fuse with Reciprocal Rank Fusion; evaluated only on Infineon product questions with **manual** judging — claims more accurate/comprehensive answers; also notes answers can drift off-topic when generated queries diverge. Vendor/single-domain evidence. — [arXiv 2402.03367](https://arxiv.org/abs/2402.03367v1)
- Follow-up with RAGElo (LLM-as-judge pairwise): RAG-Fusion gave more complete answers per expert annotation and better answers per RAGElo (same authors/domain). — [arXiv 2406.14783](https://www.arxiv.org/pdf/2406.14783)
- Independent student replication on MS MARCO: naive RAG slightly better on most metrics (weak ground truth, BM25-derived). — [LMU seminar slides](https://www.cis.lmu.de/~stef/seminare/Suchmaschinen24/RAG-fusion.pdf) (low-quality source)
- Dell industry evaluation (2026): fusion increases candidate diversity but gains are often neutralized under realistic pipeline constraints (e.g., once a reranker/fixed top-k is applied). — [arXiv 2603.02153](https://arxiv.org/html/2603.02153v1) (snippet-level)
- Sadeghi & Lin: combining multiple expansions is beneficial (e.g., MuGI, which generates several pseudo-docs) under BM25. — [Sadeghi & Lin 2026](https://cs.uwaterloo.ca/%7Ejimmylin/publications/Sadeghi_Lin_SIGIR-AP2026b.pdf)

**Step-back prompting**
- Original (Zheng et al., Google DeepMind, ICLR 2024; foundational): ask a more abstract "step-back" question, retrieve for both. TimeQA: step-back + RAG 68.7% vs 41.5% baseline vs 57.4% plain RAG (PaLM-2L). Error analysis: 45% of remaining errors were retrieval failures. — [arXiv 2310.06117](https://arxiv.org/pdf/2310.06117)
- 2025 follow-on ("Say Less, Mean More") uses a step-back query plus pragmatic filtering of passages: up to +19.7% relative on PubHealth, +10% ARC-Challenge vs conventional RAG. A new method, not a replication. — [arXiv 2502.17839](https://arxiv.org/html/2502.17839v2)
- I found no 2025-2026 independent replication of step-back for retrieval on current small models.

**Query decomposition (multi-hop)**
- Ammann, Golde & Akbik (ACL SRW 2025): LLM decomposes into sub-queries, retrieve per sub-query, merge, cross-encoder rerank. On MultiHop-RAG / HotpotQA: +36.7% relative MRR@10 and +11.6% F1 over standard RAG. Pitfall: LLM produced ~5 sub-queries for nearly every question regardless of actual reasoning depth. Latency: **18.9 s/query vs 0.03 s for naive RAG** (16.7 s decomposition LLM call, 0.88 s reranking). — [arXiv 2507.00355](https://arxiv.org/html/2507.00355v1); [ACL Anthology](https://aclanthology.org/2025.acl-srw.32)
- "Dissecting Agentic RAG" (arXiv Jun 2026, abstract-level), local Qwen2.5-7B-Instruct, 5,000 HotpotQA distractor questions: full agentic pipeline EM 53.2 / F1 61.6 vs single-pass dense 43.1 / 54.0. Decomposition (p≈0.004) and cross-encoder reranking (p<0.001) give significant but smaller gains; **fixed RRF hybrid beat rule-based adaptive routing by +1.8 EM / +1.9 F1** (router over-picked BM25 because entities are in nearly every sub-question); 2 retrieval iterations captured 95% of the gain of 5. "Most of the gain comes from running a short retrieval loop." — [arXiv 2606.21553](https://arxiv.org/pdf/2606.21553)
- Dual-entity-recovery paper: one-step decomposition, ChainRAG-style rewriting and two-way decomposition perform within a narrow range on HotpotQA (mostly 2-hop). — [arXiv 2609.06065](https://arxiv.org/pdf/2609.06065) (snippet-level)

**Routing / "no retrieval needed"**
- Adaptive-RAG (Jeong et al., NAACL 2024; foundational): small trained classifier routes no-retrieval / single-step / multi-step; reportedly matched multi-step accuracy at ~44% of per-query time with GPT-3.5 (figure via vendor blog). — [arXiv 2403.14403](https://web3.arxiv.org/pdf/2403.14403v1); [Kore.ai blog (vendor)](https://www.kore.ai/blog/adaptive-rag-match-retrieval-effort-to-query-complexity)
- RAGRouter-Bench (2026): 7,727 queries / 21,460 docs, five RAG paradigms; follow-up baseline study finds lightweight classifier routing works better by query **type** (factual / reasoning / summarization) than by complexity alone. — [arXiv 2602.00296](https://arxiv.org/html/2602.00296); [arXiv 2604.03455](https://arxiv.org/pdf/2604.03455)
- Decide-Then-Retrieve (2026): training-free, uses the LLM's own generation uncertainty to skip retrieval on confident queries. — [arXiv 2601.03908](https://arxiv.org/html/2601.03908v1)
- Counter-evidence: Kotte's learned rewrite gate (AUC 0.593) and the 7B agentic ablation's router (lost to fixed hybrid) both show that per-query routing is hard to get right. — [arXiv 2603.13301](https://arxiv.org/html/2603.13301v1); [arXiv 2606.21553](https://arxiv.org/pdf/2606.21553)

**Self-query (LLM-extracted metadata filters)**
- 2026 study of LLM-generated metadata filters (Gemini, GPT, Claude, Mistral) for nutrition RAG: works when constraints are explicitly expressible in the metadata schema; struggles when queries exceed the schema's representational scope; frames it as analogous to NL2SQL and suggests NL2SQL-style error correction. — [arXiv 2603.09704](https://arxiv.org/html/2603.09704v2)
- Elastic (vendor) notes self-querying depends on the LLM correctly extracting filters and can give incorrect/incomplete results when queries are ambiguous or metadata poorly defined. — [Elastic Search Labs (vendor)](https://www.elastic.co/search-labs/kr/blog/self-querying-retrievers)

### Inferences
- For an arXiv cs.CL/cs.IR corpus queried by technical users, queries typically contain precise jargon (model names, datasets, method names) that already match corpus vocabulary — exactly the regime (FiQA-like precise queries; single-paper lookup in the astrophysics study) where rewriting/HyDE hurt. Default should be: **always retrieve with the original query**; add transformed queries as extra RRF inputs rather than replacements.
- HyDE is risky with a 12B model on niche/recent papers: the LLM likely does not "know" 2025-2026 papers (Abe et al.'s unfamiliar-query failure) and may hallucinate entities into the pseudo-doc. If used, fuse HyDE results with original-query results.
- Decomposition is the best-supported technique for genuinely multi-part questions ("compare X and Y", "which papers on A also use B") but should be gated (only when the query is compositional) and capped (2–3 sub-queries) given the "always ~5 sub-queries" pitfall and ~17 s decomposition latency reported.
- Simple deterministic routing (regex/keyword: "figure", "table", "Fig. 3", year ranges, author names, arXiv IDs) is likely more reliable than LLM routing at 12B; LLM self-query for metadata (year/author/category) is plausible because the schema is small and explicit — the regime where the 2026 study says it works — but must be validated against the actual field values (author name normalization, year bounds).
- A cross-encoder reranker over the fused candidate pool appears to deliver more reliable gains than more query-side LLM calls (it appears as significant in both decomposition studies, and the Weller result suggests strong rankers don't benefit from expansion noise).

### Gaps
- No 2025-2026 head-to-head study of all of rewrite / multi-query / HyDE / step-back / decomposition on a scientific-literature corpus with a strong hybrid retriever + reranker. Sadeghi & Lin is the most rigorous but BM25-only.
- The 2604.06097 study (query enhancement effect on dense-retriever biases, 5 methods x 6 retrievers) surfaced but its findings were not retrieved.
- The "Dissecting Agentic RAG" and astrophysics HyDE results were read at abstract/snippet level only; per-component effect sizes and latency not verified.
- No quantitative precision/recall numbers for LangChain's SelfQueryRetriever specifically.

## Q2. Conversational query condensation ("standalone question" rewriting): best practices and pitfalls

### Takeaway
Rewriting follow-ups into standalone queries remains the standard approach (TREC iKAT-style Conversational Query Reformulation vs. conversational dense retrieval), and recent work shows LLM/synthetic rewrites can match or beat human rewrites; but the condensation step inherits all rewriting failure modes above, and literature with hard numbers on pitfalls for small models is thin.

### Cited Findings
- Synthetic rewriter trained on synthetic data and refined with DPO using RAG-system feedback matches or beats human-written rewrites (authors attribute to annotators' limited expressiveness). — [arXiv 2509.22325](https://arxiv.org/pdf/2509.22325)
- CompCQR (Findings of EMNLP 2026): two LLM calls build candidate query variants, then combine them; up to +22.5% relative MRR over previous best on dense and +14.7% on sparse retrievers, with far fewer LLM calls than prior multi-call methods. — [ACL Anthology 2026.findings-emnlp.1225](https://aclanthology.org/2026.findings-emnlp.1225.pdf) (snippet-level)
- Production-style pipeline: LoRA-tuned Qwen2.5-7B rewrites follow-ups into standalone queries using up to 10 turns of history, feeding hybrid BM25 + dense retrieval. — [arXiv 2605.12028](https://arxiv.org/pdf/2605.12028) (snippet-level)
- TREC iKAT 2025 participant compares Conversational Dense Retrieval (encode history + query jointly) vs Conversational Query Reformulation (rewrite first) and uses rank fusion across reformulations. — [arXiv 2509.15588](https://arxiv.org/html/2509.15588v1)
- MTRAG benchmark covers multi-turn RAG including unanswerable and partially answerable follow-ups. — [arXiv 2603.10524](https://arxiv.org/html/2603.10524)
- CHIQ (EMNLP 2024) improves rewriting by first enhancing/cleaning the conversation history with the LLM before rewriting. — [arXiv 2410.15576](https://arxiv.org/html/2410.15576v2)
- General rewriting pitfall that applies directly: rewrites substitute terms in ~95% of cases, and outcome depends on whether substitution moves toward or away from corpus vocabulary. — [Kotte, arXiv 2603.13301](https://arxiv.org/html/2603.13301v1)

### Inferences
- Best practice for this system: (1) skip the condense call on the first turn and when the message is already self-contained (cheap heuristic: no pronouns/deictics like "it/they/this paper/that method", no ellipsis); (2) give the rewriter only the last few turns plus a running summary, not the full history; (3) instruct it to **resolve references and preserve the user's exact technical terms, paper titles and arXiv IDs verbatim** (to avoid the FiQA-style vocabulary drift); (4) retrieve with both the original follow-up and the condensed query and fuse (RRF), so a bad rewrite cannot zero out recall; (5) carry forward "active paper IDs" from prior turns in state so follow-ups like "what dataset did they use?" can be resolved by metadata filter rather than by text rewriting.
- Known pitfalls (inferred from general rewriting evidence, not measured here): topic-switch detection failures (rewriter drags stale context into a new question), over-specification (injecting the previous answer's content into the query), dropping constraints, and answering instead of rewriting — the latter is a common small-model failure that a structured output field mitigates.

### Gaps
- No 2025-2026 study found that quantifies condensation error rates for 7-14B local models, or directly compares "rewrite" vs "retrieve with raw history" in a RAG QA setting with small models.

## Q3. How reliable are small local LLMs (7-14B) at these transformations, incl. structured/JSON output?

### Takeaway
Quality of query expansion drops with model size but plateaus surprisingly early (7-14B is usable for most methods; 32B→72B gives nothing on average under BM25). JSON format compliance is the bigger practical risk: naive prompting of 7-9B models can yield 0% schema-valid output; Ollama's JSON-schema `format` (constrained decoding) fixes syntax but has reported latency/accuracy costs.

### Cited Findings
- Sadeghi & Lin: expansion gets less reliable with smaller LLMs — with Qwen2.5-0.5B, 62.8% of 78 method–collection combos fail to beat BM25 (mean nDCG@10 0.4249 vs BM25 0.4365); with 72B only 3.8% fail. At Qwen2.5-7B, median run-to-run std of nDCG@10 is 0.0068 and ADORE, ThinkQE, LameR, CSQE, MuGI gain ≥9x their std on every TREC DL collection. Even at 0.5B, ADORE (+0.042), LameR (+0.039), ThinkQE (+0.036), MuGI (+0.019) still help, while Q2E (−0.068), GenQREnsemble (−0.049), GenQR (−0.043) hurt the most. Qwen3.5-9B (thinking off) improved slightly over Qwen2.5-7B. Model families evaluated included Gemma-2 2B/9B/27B. — [Sadeghi & Lin 2026](https://cs.uwaterloo.ca/%7Ejimmylin/publications/Sadeghi_Lin_SIGIR-AP2026b.pdf)
- Local Qwen2.5-7B agentic multi-hop pipeline gets +10.1 EM over single-pass dense on HotpotQA — i.e., 7B models can drive decomposition + retrieval loops usefully. — [arXiv 2606.21553](https://arxiv.org/pdf/2606.21553)
- Ministral 8B used as a rewriter produced the domain-dependent hurt/help pattern above (not purely a model-size issue; GPT-4o-mini robustness check used). — [arXiv 2603.13301](https://arxiv.org/html/2603.13301v1)
- Structured output, 7-9B models (arXiv 2605.02363): naive prompting reached up to 85% task accuracy on GSM8K yet **0% output (format) accuracy**; a minimal hand-written JSON instruction prompt still gave 0% for 2 of 4 models; **constrained decoding enforced valid syntax but added 3.6x–8.2x latency and substantially degraded task performance in several settings**; an optimized system prompt reached 84–87% joint output accuracy. GPT-4o also failed with the reference prompt (markdown-fence wrapping). — [arXiv 2605.02363](https://arxiv.org/abs/2605.02363)
- Ollama accepts a JSON Schema in the `format` parameter (since v0.5) and enforces it at token level (practitioner guide, not benchmarked). — [InsiderLLM PDF (practitioner)](https://insiderllm.com/pdfs/structured-output-local-llms.pdf)
- Benchmarks for structured output exist (StructEval, LLMStructBench, JSONSchemaBench) but none found with Ollama/gemma-12B-specific numbers. — [StructEval arXiv 2505.20139](https://arxiv.org/pdf/2505.20139v2); [LLMStructBench arXiv 2602.14743](https://arxiv.org/html/2602.14743v1)
- Decomposition LLMs over-generate sub-queries (~5 per question regardless of depth). — [arXiv 2507.00355](https://arxiv.org/html/2507.00355v1)

### Inferences
- For gemma4:12b: keep schemas tiny and flat (e.g., `{"needs_retrieval": bool, "route": enum, "standalone_query": str, "subqueries": [str] (maxItems 3), "filters": {"year_min": int|null, "author": str|null, "category": enum|null}}`), use Ollama `format=<schema>` plus temperature 0, and validate with Pydantic with a deterministic fallback (use the raw query, no filters) on failure. Measure latency of constrained vs unconstrained on the actual model, since the 3.6–8.2x overhead in 2605.02363 may not transfer to llama.cpp grammar-based decoding (uncertain).
- Merge several query-analysis decisions (condense + route + filters + optional decomposition) into **one** structured LLM call rather than a chain of calls; this is the main lever on latency at 12B.
- Enums for routes/categories (e.g., cs.CL / cs.IR) are far more reliable than free-text fields for small models (inference; consistent with the "works when constraints are explicit" metadata-filter finding).

### Gaps
- No published reliability numbers for Gemma 3/4 12B specifically on query-rewrite or JSON-schema tasks; must be measured locally (e.g., 100–200 labeled queries, report schema-valid rate, route accuracy, filter exact-match).

## Q4. LangGraph conversation memory: current recommended patterns (2026)

### Takeaway
LangGraph separates short-term (thread-scoped) memory via a **checkpointer** keyed by `thread_id`, and long-term cross-thread memory via a **Store** with namespaces and optional semantic search. Context growth is handled by trimming (`trim_messages` at call time), deletion (`RemoveMessage`), or summarization (langmem `SummarizationNode`, or the newer LangChain `SummarizationMiddleware` for `create_agent`). For a single-user local app, `SqliteSaver`/`AsyncSqliteSaver` is the natural fit; Postgres is the documented production choice.

### Cited Findings
- Short-term memory = thread-level persistence; compile with `builder.compile(checkpointer=...)` and pass `{"configurable": {"thread_id": "1"}}` on each call; different thread IDs = separate conversations. `InMemorySaver` for development; `PostgresSaver`/`AsyncPostgresSaver` (also MongoDB, Redis, Oracle savers) for production; call `checkpointer.setup()` once before first use. Checkpointer passed to the parent graph propagates to subgraphs. — [LangGraph docs: add memory](https://docs.langchain.com/oss/python/langgraph/add-memory.md)
- SQLite: `pip install langgraph-checkpoint-sqlite`; `SqliteSaver` (`langgraph.checkpoint.sqlite`) and `AsyncSqliteSaver` (`langgraph.checkpoint.sqlite.aio`, needs `aiosqlite`); `SqliteSaver.from_conn_string("checkpoints.sqlite")` as a context manager; the sync saver is described as suited to lightweight/synchronous use and not scaling to multiple threads — docs point to `AsyncSqliteSaver` or `PostgresSaver` for async/production. Latest release seen: 3.1.0 (May 12, 2026), Python ≥3.10. — [LangChain reference: SqliteSaver](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver); [PyPI](https://pypi.org/project/langgraph-checkpoint-sqlite)
- Trimming: `trim_messages` (from `langchain_core.messages.utils`) inside the model-calling node; state is not modified. Example params: `strategy="last"`, `token_counter=count_tokens_approximately`, `max_tokens=...`, `start_on="human"`, `end_on=("human","tool")`. — [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/add-memory.md)
- Deletion: return `RemoveMessage(id=m.id)` (requires `add_messages` reducer, e.g., `MessagesState`); `RemoveMessage(id=REMOVE_ALL_MESSAGES)` clears history; ensure the remaining history stays valid (tool calls need matching tool results). — [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/add-memory.md)
- Summarization: packaged `SummarizationNode` from `langmem.short_term` (params `token_counter`, `model`, `max_tokens`, `max_tokens_before_summary`, `max_summary_tokens`; running summary kept in a `context` state key of type `dict[str, RunningSummary]`), or a custom node that keeps a `summary` key, extends it from recent messages, and returns `RemoveMessage`s for old messages. — [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/add-memory.md)
- Newer LangChain (v1) agent docs implement trimming with `@before_model` middleware and summarization with `SummarizationMiddleware`; a forum example uses a cheaper model for summarization. Two API generations coexist in the docs — pick the one matching the installed version. — [LangChain short-term memory docs](https://docs.langchain.com/oss/python/langchain/short-term-memory); [LangChain forum](https://forum.langchain.com/t/langgraph-postgresql-chat-history-and-summarization-best-practice/3521)
- Trimming only affects what the model sees (state intact); deletion is permanent; summarization is preferred when information loss matters (tutorial). — [wikidocs tutorial](https://wikidocs.net/318944) (secondary)
- Checkpoint management: `graph.get_state(config)`, `graph.get_state_history(config)`, `checkpoint_id` in `configurable` to address a specific checkpoint, `checkpointer.delete_thread(thread_id)`. — [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/add-memory.md)
- Long-term memory: `InMemoryStore` (dev) / `PostgresStore` (prod), `builder.compile(store=store)`, accessed in nodes via `runtime.store` (`Runtime[Context]`), tuple namespaces e.g. `("memories", user_id)`, `store.put/search`, semantic search via `index={"embed": embeddings, "dims": ...}`. — [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/add-memory.md)

### Inferences
- Recommended design for this project: `MessagesState` subclass with extra fields (`summary`, `standalone_query`, `active_paper_ids`, `route`, `filters`); `AsyncSqliteSaver` (or `SqliteSaver` if the app is synchronous/single-user) in a local file; one `thread_id` per chat session; trim to a fixed token budget (e.g., last ~6 turns) for the condense/route call, and summarize older turns only when history exceeds a threshold (summarization costs an extra 12B call, so do it off the critical path, after the answer is streamed, if possible).
- Do not store retrieved chunks in message history (bloats checkpoints and context); store only paper IDs/chunk IDs in state.
- Long-term Store is optional for a single-user research tool; useful only for persistent user preferences (e.g., favorite categories) — low priority.

### Gaps
- Official LangGraph docs page fetched did not list SQLite savers alongside the others; confirm current SQLite API on the reference page before implementing. No official guidance found on summarization thresholds for small-context local models.

## Q5. Latency budget on a single consumer GPU (RTX 3060 12 GB, gemma4:12b)

### Takeaway
Every extra sequential LLM call on this hardware costs roughly 1–5 s (prefill of a short prompt is fast; output decoding at ~13–33 tok/s dominates), so query-side techniques must be budgeted by **output tokens**: classification/routing with short JSON is cheap, while HyDE pseudo-documents, multi-query lists and decompositions are expensive. Published pipelines with decomposition report ~17–19 s/query even on better setups.

### Cited Findings
- Generation speed estimates for 12B Gemma on an RTX 3060 12 GB range ~13–33 tok/s depending on quant/version (Gemma 3 12B Q4_K_M ~13 tok/s estimate; Gemma 4 12B ~33 tok/s at Q5_K_XL community figure); one reported prefill figure ~1,152 tok/s at 4K context for Gemma 4 12B Q4. These are hobbyist/aggregator sites, not rigorous benchmarks. — [gemma4all.com (unofficial)](https://gemma4all.com/blog/gemma-4-on-rtx-3060); [willitrunai.com (estimates)](https://willitrunai.com/de/can-run/gemma-4-12b-on-rtx-3060-12gb); [mustafa.net](https://mustafa.net/can-rtx-3060-run-gemma-3-12b/)
- Decomposition: 16.7 s for the LLM decomposition call + 0.88 s reranking, 18.9 s total vs 0.03 s naive. — [arXiv 2507.00355](https://arxiv.org/html/2507.00355v1)
- HyDE-hybrid ~11.71 s/query in Wang et al.; query classification cut average latency 16.41 → 11.58 s (secondary summaries). — [arXiv 2407.01219](https://www.arxiv.org/pdf/2407.01219); [summary](https://aiexpjourney.substack.com/p/the-best-practices-of-rag)
- Pseudo-response generation +30.1% latency; DeBERTa-base classifier <20 ms. — [arXiv 2602.03368](https://arxiv.org/html/2602.03368v1)
- Constrained decoding added 3.6–8.2x latency for 7-9B models in one study. — [arXiv 2605.02363](https://arxiv.org/abs/2605.02363)
- Multi-step retrieval loops: 2 iterations capture ~95% of the gain of 5. — [arXiv 2606.21553](https://arxiv.org/pdf/2606.21553)

### Inferences
- Rough per-call estimates at ~20–30 tok/s (inference, to be measured with `ollama run gemma4:12b --verbose`): a combined condense+route+filters JSON (~60–100 output tokens) ≈ 2–5 s; a HyDE passage (~150–250 tokens) ≈ 5–12 s; 3–4 multi-query variants (~80 tokens) ≈ 3–4 s; final answer (300–600 tokens) ≈ 10–30 s. A reasonable budget: ≤1 query-analysis LLM call on the critical path (~3 s) + retrieval/rerank (<1 s) + streamed answer; conditional extra calls (decomposition, HyDE) only for routed query types.
- VRAM contention: gemma 12B (~7–9 GB at Q4) plus embedding model and a cross-encoder reranker on the same 12 GB card may force Ollama to unload/reload models (keep `keep_alive` long; run small embedder/reranker on CPU or ensure they fit). Model swapping, not compute, can dominate latency (inference; uncertain).
- Since the same GPU serves both, parallel multi-query LLM calls give no real speedup; generating variants in one call is preferable.
- Cheap non-LLM alternatives first: regex/heuristic routing for figure/table/arXiv-ID/year queries, BM25+dense RRF hybrid, and a cross-encoder reranker are likely to give better quality-per-second than LLM query expansion for this corpus.

### Gaps
- No rigorous benchmark of gemma4:12b on an RTX 3060 under Ollama (prefill and decode); speed figures above are unofficial estimates and should be replaced with local measurements.
- No study found that reports end-to-end latency vs quality trade-offs for query transformations specifically on consumer GPUs.
