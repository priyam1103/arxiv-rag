# Corrective, Self-Reflective, Adaptive and Agentic RAG for Query-Time Pipelines (late 2026, local ~12B model)

Scope: CRAG, Self-RAG, Adaptive-RAG, IRCoT / ReAct-style / Search-R1-style iterative retrieval, retrieval-grading loops, and LangGraph "agentic RAG". Target deployment: local-only, gemma4:12b via Ollama on an RTX 3060 12 GB.

Research budget note: about 16 tool calls. Several 2026 arXiv items are single-author preprints and are flagged as such. Where I cite an abstract from memory of the primary paper rather than a fetched page, I say so.

## Method-by-method summary (mechanism, benefit, cost, failure modes, 12B-local fit)

### Takeaway
Of the named methods, only the training-free ones transfer directly to a local gemma 12B: CRAG-style grading, Adaptive-RAG-style routing, IRCoT/ReAct-style iteration, and the LangGraph grade-and-rewrite loop. Self-RAG and Search-R1 need a specially trained model to get their published gains. Across the methods, the measured gains are concentrated on multi-hop QA and are modest (+2 to +10 EM).

### Cited Findings
**CRAG (Corrective RAG, Yan et al. 2024)**
- Mechanism: a lightweight retrieval evaluator (fine-tuned T5-large) scores each retrieved doc. Thresholds then trigger one of three actions: Correct (refine the docs by decompose-then-recompose into "strips" and filter them), Incorrect (discard and use web search), or Ambiguous (use both). The paper describes it as plug-and-play on top of any RAG. — [CRAG paper](https://arxiv.org/pdf/2401.15884)
- 2026 open reproduction (single-author preprint): Phi-3-mini generator, original T5-large evaluator, Wikipedia API in place of web search. Results: PopQA 54.4 vs vanilla RAG 51.4 (original CRAG 54.9); ARC-Challenge 85.2 vs 84.8 vanilla. Single run, no confidence intervals. — [Open-source CRAG reproduction, arXiv 2603.16169](https://arxiv.org/html/2603.16169v1)
- Action distribution on PopQA (n=1,385): Correct 54.4% of questions (78.1% accuracy), Ambiguous 27.4% (19.3%, rising to 23.0% with Wikipedia search), Incorrect 18.2% (36.1%). On ARC-Challenge the evaluator labelled 88.3% of questions Ambiguous, because it was trained on entity-centric questions. — [arXiv 2603.16169](https://arxiv.org/html/2603.16169v1)
- SHAP analysis (9 samples): the T5 evaluator relies mainly on named-entity overlap, not semantic relevance. It transfers poorly to science and non-entity questions. Religion questions reached only 5% accuracy even when the evaluator said "Correct". Thresholds were τ+=0.59 and τ−=−0.99, copied from the original without re-tuning. — [arXiv 2603.16169](https://arxiv.org/html/2603.16169v1)
- CRAG kept competitive performance when the generator was switched from SelfRAG-LLaMA2-7b to plain LLaMA2-7b. Self-RAG dropped significantly under the same switch because it needs critic-token instruction tuning. — [CRAG paper](https://arxiv.org/pdf/2401.15884) (per search-result summary)

**Self-RAG (Asai et al. 2023)**
- Mechanism: the generator is fine-tuned to emit reflection tokens. These are Retrieve (decide on demand), ISREL (is the passage relevant), ISSUP (is the output supported), and ISUSE (is it useful), and they drive segment-level beam selection. The paper reports outperforming ChatGPT and retrieval-augmented Llama2-chat with 7B/13B models on open-domain QA, reasoning and fact verification, plus better citation accuracy on long-form generation. — [Self-RAG paper](https://arxiv.org/abs/2310.11511) (abstract, from knowledge of the primary paper)
- Independent re-benchmark (FlashRAG; Llama3-8B-instruct generator for the other rows, e5-base-v2, 5 docs): the trained selfrag-llama2-7B scored NQ 36.4 / TriviaQA 38.2 / HotpotQA 29.6 / 2Wiki 25.1 / PopQA 32.7. Standard RAG scored 35.1 / 58.9 / 35.3 / 21.0 / 36.7. So Self-RAG underperformed plain RAG on most datasets in this third-party setting. — [FlashRAG README](https://github.com/RUC-NLPIR/FlashRAG)
- Self-RAG cannot be used with closed or untuned models because they cannot add special tokens. RAGLAB had to fine-tune "selfrag-llama3-8B" to reproduce it. — [RAGLAB, arXiv 2408.11381](https://arxiv.org/pdf/2408.11381)

**Adaptive-RAG (Jeong et al., NAACL 2024)**
- Mechanism: a T5-large (770M) query-complexity classifier routes each query to no retrieval (A), single-step (B) or multi-step IRCoT (C). It is trained on auto-generated labels. — [Adaptive-RAG](https://arxiv.org/html/2403.14403)
- FLAN-T5-XL (3B) results, averaged over SQuAD/NQ/TriviaQA/MuSiQue/HotpotQA/2Wiki (time is relative to single-step):

  | Method | F1 | Steps | Relative time |
  |---|---|---|---|
  | Single-step | 44.31 | 1.00 | 1.00 |
  | IRCoT | 48.85 | 4.69 | 8.81 |
  | Adaptive-RAG | 46.94 | 2.17 | 3.60 |

  — [Adaptive-RAG](https://arxiv.org/html/2403.14403)
- GPT-3.5 results (same averaging):

  | Method | F1 | Steps | Relative time |
  |---|---|---|---|
  | Single-step | 46.99 | 1.00 | 1.00 |
  | IRCoT | 50.87 | 2.81 | 3.33 |
  | Adaptive-RAG | 50.91 | 1.03 | 1.46 |

  Adaptive-RAG roughly matches IRCoT quality at about 40% of its time. — [Adaptive-RAG](https://arxiv.org/html/2403.14403)
- Classifier accuracy is only 54.5% overall: 30.5% on "no retrieval", 66.3% on single, 65.5% on multi. The authors acknowledge a gap to the oracle and that the labels may be noisy. — [Adaptive-RAG](https://arxiv.org/html/2403.14403)
- In the FlashRAG re-benchmark (Llama3-8B), Adaptive-RAG scored HotpotQA 39.1 and 2Wiki 28.4, against Standard RAG's 35.3 and 21.0. It scored lower on TriviaQA (56.6 vs 58.9). — [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)

**IRCoT / ReAct-style iteration**
- IRCoT interleaves CoT sentences with retrieval: each new reasoning sentence becomes the next query. The paper reports gains of up to 21 points in retrieval and up to 15 points in QA on HotpotQA, 2Wiki, MuSiQue and IIRC, and says it works with small models (Flan-T5). — [IRCoT paper](https://arxiv.org/abs/2212.10509) (abstract, from knowledge of the primary paper)
- FlashRAG (Llama3-8B) re-benchmark: IRCoT scored HotpotQA 41.5 / 2Wiki 32.4 / PopQA 45.6, against Standard RAG's 35.3 / 21.0 / 36.7. On NQ it scored slightly worse (33.3 vs 35.1). FLARE (active retrieval) was no better than no retrieval at all (NQ 22.5 vs 22.6). — [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)
- ReAct: the model alternates Thought / Action (search) / Observation. It is the basis of tool-calling agents, including the LangGraph agentic RAG. — [ReAct](https://arxiv.org/abs/2210.03629)

**Search-R1-style RL-trained reasoning-retrieval**
- Mechanism: RL with an outcome-only reward trains the LLM to emit search queries mid-reasoning (multi-turn). Retrieved tokens are masked out of the loss. The paper reports gains of 41% (Qwen2.5-7B) and 20% (3B) "over various RAG baselines" on 7 QA datasets. The abstract does not say whether these gains are relative or absolute. — [Search-R1](https://arxiv.org/abs/2503.09516)
- FlashRAG reasoning table, using trained checkpoints:

  | Checkpoint | NQ EM | HotpotQA F1 | 2Wiki F1 | MuSiQue F1 |
  |---|---|---|---|---|
  | Search-R1 (Qwen2.5-7B, PPO) | 45.2 | 54.5 | 42.6 | 29.2 |
  | CoRAG-Llama3.1-8B | 40.9 | 56.6 | 60.7 | 31.9 |

  This is a separate table from the standard-RAG one, so the numbers are not strictly comparable. — [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)
- The gains belong to the trained checkpoint. A general instruct model such as gemma 12B given a search tool is a ReAct agent, not Search-R1. — inference from [Search-R1](https://arxiv.org/abs/2503.09516)

### Inferences
- For gemma4:12b without fine-tuning, the following are realistic options:
  - an LLM-as-grader (a CRAG analogue, replacing the T5 evaluator);
  - an LLM or rule-based router (an Adaptive-RAG analogue);
  - IRCoT/ReAct-style loops capped at 2 rounds;
  - a final groundedness check.
- Self-RAG and Search-R1 are not drop-in. Using them would mean swapping the generator for their 7B checkpoints, which are older and weaker as generalists than gemma 12B.
- The CRAG reproduction shows the evaluator is the weak point: it is entity-biased and its thresholds are not portable. The same risk applies to an LLM grader whose prompt was tuned on a different corpus, such as arXiv papers vs the Wikipedia/PopQA data CRAG was tuned on.

### Gaps
- No numbers found for CRAG or Self-RAG using a 12B instruct model as the grader, or on scientific-paper corpora.
- No fetched source gives a per-call latency for CRAG's refinement step.

## When does agentic/iterative retrieval beat a strong single-pass (hybrid + rerank) pipeline?

### Takeaway
Iteration helps mainly on multi-hop and bridge questions: +7 to +10 EM on HotpotQA-type data with 7-8B local models. Almost all of that gain comes from the second retrieval round. On single-fact questions it adds cost for no gain, and cost-aware studies find agentic RAG is not universally better. Strengthening the single-pass retriever (hybrid fusion + rerank) is the cheaper first lever.

### Cited Findings
- **Local 7B component ablation, HotpotQA distractor, 5,000 questions** (single-author preprint, June 2026; Qwen2.5-7B-Instruct on Ollama, RTX A6000). — [Dissecting Agentic RAG, arXiv 2606.21553](https://arxiv.org/html/2606.21553v1)

  | System | EM | F1 | Mean latency |
  |---|---|---|---|
  | Single-pass dense baseline (BGE-small top-10, one LLM call) | 43.1 | 54.0 | 546 ms |
  | Full agentic pipeline | 53.2 | 61.6 | 5,642 ms |
  | Hybrid-only (fixed RRF, inside the agentic pipeline) | 55.0 | 63.5 | 5,688 ms |

  The full pipeline is about 10x slower than the baseline. Fixed RRF hybrid beat the rule-based adaptive retrieval router by +1.8 EM. Other results from the same paper:
  - Steps: 1 step gives 46.1 EM, 2 steps 52.9, 3 steps 53.2. Two steps capture about 95% of the gain of five.
  - Removing query decomposition costs −1.4 EM but halves latency (2,546 ms).
  - Removing the cross-encoder reranker costs −1.7 EM / −2.1 F1, and reranking adds negligible latency.
  - Failure modes: the rule router over-selects BM25 (72% of calls). With 1 step the model stops early and says "insufficient information".
  - The paper has no grader or verifier component, so it says nothing about grader reliability.
- HotpotQA hobby benchmark (GitHub, unreviewed): iterative retrieval gained +14 points strict EM at roughly 6x latency per question. — [iterative-rag-benchmark](https://github.com/souradipdey166/iterative-rag-benchmark) (per search snippet; not fetched)
- Adaptive-RAG shows that routing recovers most of the multi-hop gain while simple queries stay on the fast path. With GPT-3.5 it averaged 1.03 steps and 1.46x time for IRCoT-level F1. — [Adaptive-RAG](https://arxiv.org/html/2403.14403)
- Cost-aware findings:
  - Ferrazzi et al. (2026) found neither enhanced nor agentic RAG universally superior, with agentic RAG up to 3.6x more expensive.
  - Kapoor et al. (2025) showed simple baselines can match complex agents once cost is reported.

  Both are second-hand via the MARO paper; I could not read the primary sources. — [MARO, arXiv 2611.35619](https://arxiv.org/pdf/2611.35619) (per search snippet)
- Agent-Orchestrated Adaptive RAG (Maharjan et al., June 2026; MuSiQue + structured domain) reportedly found that query decomposition improved retrieval in the structured domain but reduced ranking precision in the multi-hop setting. I could not parse the PDF to verify this. — [arXiv 2606.05658](https://arxiv.org/pdf/2606.05658) (per search summary; unverified)
- LogicalRAG (May 2026) reports that logical query expressions plus inverted-index retrieval matched a strong agentic hybrid baseline at much lower cost. — [arXiv 2605.27123](https://arxiv.org/html/2605.27123) (per search snippet)
- Benchmarks report that even state-of-the-art LLMs degrade severely on complex multi-hop agentic reasoning. — [AgenticRAGTracer, arXiv 2602.19127](https://arxiv.org/html/2602.19127) (per search snippet)
- FlashRAG (Llama3-8B): every iterative method lost to Standard RAG on single-hop NQ or TriviaQA, or barely tied:

  | Method | NQ | TriviaQA |
  |---|---|---|
  | Standard RAG | 35.1 | 58.9 |
  | IRCoT | 33.3 | 56.9 |
  | Iter-RetGen | 36.8 | 60.1 |
  | Self-RAG | 36.4 | 38.2 |

  The gains show up on HotpotQA, 2Wiki and PopQA. — [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)

### Inferences
- Question types for an arXiv corpus, judged by analogy to the benchmarks:
  - **Multi-hop/bridge** ("method X uses dataset Y; what's Y's size?"): the likeliest to benefit.
  - **Comparison across papers** ("A vs B on metric M"): decomposition into per-entity sub-queries is natural here (one retrieval per paper). This is the comparison analogue of HotpotQA's comparison questions.
  - **Aggregation** ("which papers in 2025 propose…"): this is a recall problem. More top-k, metadata filters or a structured index likely beat an LLM loop. I found no benchmark evidence specific to aggregation.
- A strong single-pass pipeline (hybrid RRF + cross-encoder rerank) should be built and measured first. The 7B ablation's best configuration was essentially "hybrid + rerank + one extra hop".
- Cap loops at 2 retrieval rounds. Rounds 3 and beyond show no measurable gain in the evidence found.

### Gaps
- I found no study that directly pits a tuned hybrid+rerank single-pass pipeline against agentic RAG on scientific-literature QA (cross-paper comparison or aggregation).
- The Ferrazzi and Kapoor results are only second-hand.

## Retrieval graders / relevance checks with small LLMs: reliability and cost

### Takeaway
Small-model graders are cheap: a short structured yes/no output per chunk, or one batched call. Their reliability is unproven at the per-document level. Grader errors lead to wasted rewrites (false "no") or passing junk through (false "yes"). Self-critique by 7-9B models can actively hurt. A cross-encoder reranker score threshold is a cheaper and often more stable relevance gate.

### Cited Findings
- CRAG's dedicated T5-large grader is entity-overlap driven and mis-transfers out of domain (88% Ambiguous on ARC). — [arXiv 2603.16169](https://arxiv.org/html/2603.16169v1)
- The LLM-judge relevance literature mostly reports system-ranking agreement, for example Kendall τ > 0.85 between human and LLM labels. That is not per-document precision. Llama 3.2 vs gpt-4o judging was compared in SIGIR 2025 reproductions. — [Does UMBRELA work on other LLMs?](https://arxiv.org/html/2507.09483v1)
- Concerns about LLM overconfidence in relevance labels have been raised. A 2026 paper proposes calibrating with a regression model on a few graded assessments. — [Fine-grained evaluation of LLMs-as-judges, arXiv 2601.08919](https://arxiv.org/html/2601.08919v1)
- A fine-tuned Llama-3.2-1B relevance grader for RAG reportedly raised precision from 0.13 to 0.78 (IEEE ICICT 2025, single paper). This implies that an untuned 1B grader is very poor. — per search summary; primary not fetched
- Self-critique and verification prompts in 7-9B models (Llama-3-8B, Mistral-7B, Qwen-2.5-7B) reduced reasoning integrity in 78% of conditions (d ≈ −0.14 to −0.33). Self-critique increased hallucinations (+2.0) and logical leaps (+2.4), which the authors call "pseudo-reflection". A distilled verifier reached 0.86 macro-F1. — [When Small Models Are Right for Wrong Reasons, arXiv 2601.00513](https://arxiv.org/html/2601.00513v1)
- The official LangGraph grader is a single binary `yes`/`no` structured output (Pydantic `GradeDocuments.binary_score`). The prompt counts a doc as relevant if it shares keywords or semantic meaning, which is a deliberately lenient bar. — [LangGraph agentic RAG docs](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
- In the 7B ablation, the cross-encoder reranker over 20 candidates added negligible latency for +1.7 EM. — [arXiv 2606.21553](https://arxiv.org/html/2606.21553v1)

### Inferences
- Grading 5-10 chunks individually with gemma 12B costs 5-10 prefill passes. Batching them into one call that returns a JSON list of relevant IDs costs about one prefill of all chunks plus a few output tokens, roughly 2-4 s on a 3060 (see the latency section).
- A hybrid gate is likely more robust than either signal alone: use reranker score thresholds as the primary filter and call the LLM grader only in an "ambiguous band", mirroring CRAG's three-way split.
- The grader should be validated on about 100 labelled (question, chunk) pairs from the actual arXiv corpus before it is trusted to trigger rewrites.

### Gaps
- No per-document precision/recall figures were found for a ~12B instruct model (gemma/Qwen/Llama) used as a zero-shot RAG relevance grader.

## Local equivalent of CRAG's web-search fallback

### Takeaway
Without web search, the "Incorrect/Ambiguous" branch should re-query the same corpus differently. The options are an LLM query rewrite, decomposition into sub-queries, HyDE-style expansion, relaxing metadata filters, a larger top-k, switching retrievers (BM25 vs dense), or an abstain answer ("not found in corpus"). The CRAG reproduction shows a secondary local knowledge source can substitute, with a smaller gain.

### Cited Findings
- The CRAG reproduction replaced web search with a multi-stage Wikipedia pipeline: direct lookup, typed-suffix lookup, search API, disambiguation. It reached an 82.3% hit rate on Ambiguous PopQA questions, but end accuracy was 53.2 with the Wikipedia branch vs 54.4 without it. The fallback did not help net. — [arXiv 2603.16169](https://arxiv.org/html/2603.16169v1)
- The official LangGraph agentic RAG uses a `rewrite_question` node as its "fallback". It asks the model to reason about the question's underlying semantic intent, then loops back to `generate_query_or_respond` to retrieve again. — [LangGraph agentic RAG docs](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
- The LangGraph local adaptive RAG tutorial (llama3.2 via Ollama, Nomic embeddings) combines routing, corrective fallback and self-correction. It uses Tavily web search as the fallback, which would have to be replaced in a local-only setup. — [LangGraph local RAG agent tutorial](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_adaptive_rag_local) (per search summary; the page now redirects)
- Query decomposition gave +1.4 EM on multi-hop in the 7B ablation at about 2x latency. — [arXiv 2606.21553](https://arxiv.org/html/2606.21553v1)

### Inferences
Recommended local fallback ladder:
1. Rewrite the query, or split it into per-entity/per-paper sub-queries.
2. Widen filters (date range, category) and raise top-k.
3. Run a lexical-only BM25 pass for exact terms, method names and acronyms.
4. If grading still fails, abstain explicitly rather than generate.

Abstention is the honest local analogue of "go to the web".

### Gaps
- No benchmark directly compares rewrite-and-re-retrieve vs filter-broadening as CRAG fallbacks on a closed corpus.

## LangGraph reference implementations and node graphs

### Takeaway
The current official LangGraph 1.x docs present a single "agentic RAG" pattern. It is a ReAct-style tool-calling node plus a binary document grader and a rewrite loop, built on `StateGraph(MessagesState)` and `ToolNode`. The older adaptive, corrective and self-RAG notebooks (including local Ollama variants) still exist but are legacy tutorials. In the official agentic graph the rewrite loop has no explicit cap.

### Cited Findings
- The official agentic RAG graph (2026 docs) has nodes `generate_query_or_respond`, `retrieve` (`ToolNode` wrapping a retriever tool), `rewrite_question` and `generate_answer`. — [LangGraph agentic RAG](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
  - Edges: START → generate_query_or_respond → (tool calls?) retrieve : END. Then retrieve → `grade_documents` conditional → generate_answer | rewrite_question. Finally rewrite_question → generate_query_or_respond, and generate_answer → END.
  - Model: `openai:gpt-5.4-mini` at temperature 0 via `init_chat_model`. A custom `route_on_tool_calls` is used instead of `tools_condition`.
  - Chunking: 100-token chunks with 50 overlap.
  - Answer prompt: three sentences maximum, context treated as data.
  - The page does not mention a recursion or loop limit.
- The legacy local tutorial (LangGraph + llama3.2 + Ollama) has this flow: router (vectorstore vs web search), then retrieve, then grade_documents, then decide_to_generate (web search if any doc is irrelevant), then generate, then grade_generation_v_documents_and_question. The last step checks for hallucination against the docs and whether the answer addresses the question, and loops or regenerates. — [LangGraph local RAG agent](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_adaptive_rag_local); [Elastic: local RAG agent with LangGraph + Llama3](https://www.elastic.co/search-labs/en/blog/local-rag-agent-elasticsearch-langgraph-llama3) (node names from my knowledge of the tutorial; the page now redirects and could not be re-fetched)
- Community local notebook series (unofficial): langgraph-ollama-local covers Basic RAG, Self-RAG, CRAG, Adaptive RAG and Agentic RAG, with Tavily optional for CRAG. — [PyPI langgraph-ollama-local](https://pypi.org/project/langgraph-ollama-local/)
- LongRAG reimplemented Self-RAG and CRAG in LangGraph. It found they produce overly long responses, which made F1 comparison hard. — [LongRAG, arXiv 2410.18050](https://arxiv.org/pdf/2410.18050) (per search summary)

### Inferences
- For a local graph, the following matter:
  - add an explicit retry counter in state (for example `max_rewrites=1`), plus LangGraph's `recursion_limit` as a backstop;
  - enforce structured output via Ollama JSON-schema `format`;
  - put a cheap router up front, so simple questions go START → retrieve → generate → END with exactly one LLM call.
- The tool-calling entry node (`generate_query_or_respond`) itself costs one LLM call before any retrieval. For a RAG-only app, a deterministic "always retrieve" first step saves a call.

### Gaps
- Could not re-fetch the legacy adaptive/CRAG/self-RAG tutorial pages to confirm their current URLs or whether they were updated for LangGraph 1.x.

## Latency: 1, 2, 3 LLM calls with a 12B model on a 12 GB consumer GPU

### Takeaway
On an RTX 3060, gemma 4 12B at ~Q4/Q5 does roughly 1,100 tok/s prefill and ~33 tok/s decode under llama.cpp; Ollama numbers are not confirmed. At that speed:
- a short-output grader or router call costs about 1-4 s;
- an answer call with ~3k tokens of context and ~300 output tokens costs about 10-12 s;
- a 3-call pipeline (route + grade + answer) costs roughly 15-20 s.

Decode length, not call count, dominates, so keep grader outputs to a few tokens.

### Cited Findings
- Gemma 4 12B on an RTX 3060 12 GB (community benchmark, llama.cpp CUDA, Flash Attention, Q8_0 KV cache, Q5_K_XL): about 1,152 tok/s prompt processing at 4K context and 33.3 tok/s generation. The article quotes 7-8.6 GB of VRAM in practice. No Ollama-specific speed figures are given. — [gemma4all: Gemma 4 on RTX 3060](https://gemma4all.com/blog/gemma-4-on-rtx-3060)
- Other estimators give much lower figures (about 7.5-21 tok/s for gemma 4 12B, and about 13 tok/s with a 14.8 s TTFT for gemma 3 12B Q4_K_M). These are model-based estimates, not measurements. — [willitrunai](https://willitrunai.com/de/can-run/gemma-4-12b-on-rtx-3060-12gb); [theaitechpulse gemma3-12b](https://www.theaitechpulse.com/local-llm-benchmarks/gemma3-12b) (per search snippets)
- Ollama's `--verbose` "eval rate" covers generation only, so prompt-eval rate must be read separately. `ollama ps` should show 100% GPU. — per search summary of [bestllmfor RTX 3060 guide](https://bestllmfor.com/guide/llm-rtx-3060-12gb/)
- Measured local analogue: a Qwen2.5-7B single-pass answer took 546 ms mean on an A6000. A full 2-LLM-call agentic pipeline took 5.6 s, and dropping decomposition (one LLM call) brought it to 2.5 s. HotpotQA answers are short. — [arXiv 2606.21553](https://arxiv.org/html/2606.21553v1)
- Adaptive-RAG relative-time data: IRCoT costs 3.3-8.8x single-step time, and adaptive routing costs 1.5-3.6x. — [Adaptive-RAG](https://arxiv.org/html/2403.14403)

### Inferences
These are my own arithmetic from the figures above, not measurements.

| Call | Prompt / output tokens | Estimated time on a 3060 |
|---|---|---|
| Router (short prompt, one-word JSON) | ~300 / ~10 | ~0.5-1 s |
| Batched grader over 8 chunks | ~3k / ~30 | ~3-4 s |
| Answer | ~4k / ~300-400 | ~13-16 s |
| Rewrite | ~200 / ~40 | ~1.5 s |

- Fast path (1 call): about 10-15 s, dominated by answer decode.
- 2 calls (grade + answer): about 15-20 s.
- 3 calls with one rewrite loop (grade → rewrite → re-retrieve → grade → answer): about 25-30 s.
- If thinking mode is enabled on gemma 4 (if supported), hidden reasoning tokens can multiply decode time. Disable it for grader and router calls.

Strategies to keep latency acceptable:
- use a rule-based or embedding router (no LLM call) for the fast path;
- use reranker-score gating so the LLM grader runs only in the ambiguous band;
- run a single batched grader call;
- cap the rewrite loop at 1 retry;
- keep a constant system prompt so the KV/prompt cache is reused;
- keep `num_ctx` modest so the model and KV cache stay 100% on GPU;
- keep the embedder/reranker on CPU or small, so the 12 GB GPU is not split, or accept the model-swap cost;
- stream the final answer so perceived latency is time-to-first-token.

### Gaps
- No measured Ollama prefill or decode numbers for gemma4:12b on a 3060 were found. The user should benchmark locally with `ollama run gemma4:12b --verbose`.
- Unknown: the VRAM headroom when a reranker and embedder share the GPU.

## Evidence on hallucination reduction from self-checking / groundedness checks

### Takeaway
Evidence that a same-model groundedness check reliably reduces RAG hallucination with small models is weak. Self-RAG's gains come from a trained critic, and prompted self-critique in 7-9B models often hurts. Dedicated small verifiers (NLI classifiers, purpose-trained 4B models, distilled verifiers) look more promising than asking gemma to grade itself.

### Cited Findings
- Self-RAG reports improved factuality and citation accuracy, but via fine-tuned reflection tokens. A third-party re-benchmark showed it underperforming standard RAG on most short-form QA sets. — [Self-RAG](https://arxiv.org/abs/2310.11511); [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)
- Self-critique/verification prompts in 7-9B models raised hallucinations (+2.0) and logical leaps (+2.4) while cutting calculation errors (−4.2). Verification had d = −0.15 on reasoning integrity. Retrieval with oracle context helped more (d 0.51-0.93 on HotpotQA). — [arXiv 2601.00513](https://arxiv.org/html/2601.00513v1)
- HalluGuard proposes a 4B "small reasoning model" specialised for detecting and mitigating hallucination in RAG. — [HalluGuard, arXiv 2510.00880](https://arxiv.org/html/2510.00880) (per search snippet; numbers not fetched)
- A video-QA self-verification ablation found a small NLI classifier was a more stable verifier than an LLM judge. — [arXiv 2608.15574](https://arxiv.org/pdf/2608.15574) (per search snippet; different modality)
- A study combining CoT, RAG, self-consistency and self-verification reports reduced hallucination, but its verifier had access to the ground-truth answer. That weakens it as evidence for deployable checkers. — [arXiv 2505.09031](https://arxiv.org/pdf/2505.09031) (per search summary)
- Practitioner report (local RAG + verify layer): flagged "hallucinations" were often retrieval misses, and a same-model verifier shares the generator's blind spots. — [DEV Community post](https://dev.to/sysoft/i-added-a-verify-layer-to-my-local-rag-to-catch-hallucinations-it-caught-me-being-wrong-twice-1jm) (anecdotal)
- In the CRAG reproduction, a high-confidence "Correct" evaluator label did not guarantee the answer was in the docs (religion questions: 5% accuracy). — [arXiv 2603.16169](https://arxiv.org/html/2603.16169v1)

### Inferences
- In a local stack, these are cheaper and better evidenced than an LLM "is this grounded?" loop:
  - require inline citations to chunk IDs;
  - verify mechanically that every cited ID exists in context;
  - optionally run a small NLI or cross-encoder entailment check per claim-sentence.
- If an LLM groundedness check is used, it should only gate (answer vs abstain or "partially supported"). It should not trigger unbounded regeneration.

### Gaps
- No 2025-2026 controlled measurement was found of hallucination-rate reduction from a prompted groundedness check with a ~12B open model in RAG.
- I did not fetch the HalluGuard numbers.
