# Generation stage of RAG: grounded answering, citations, refusals and context handling (as of Dec 2026)

Scope: evidence-based practices for producing faithful, cited answers from retrieved arXiv-paper chunks with a local ~12B LLM (gemma4:12b via Ollama). Research notes compiled 2026-12-22. Searches were budget-limited (about 15 tool calls), so several findings rest on paper abstracts rather than full texts. This is flagged where it matters.

### Target model facts (Gemma 4 12B, official model card)
- Gemma 4 comes in E2B, E4B, 12B ("12B Unified", 11.95B params, 48 layers, sliding window 1024), 26B A4B MoE and 31B. The 12B context length is **256K tokens**. E2B and E4B have 128K. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Long-context quality is far below the nominal window. On **MRCR v2 8-needle at 128k**, 12B scores **43.4%**, against 66.4% for 31B and 13.5% for Gemma 3 27B. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Other 12B instruction-tuned scores: MMLU Pro 77.2%, GPQA Diamond 78.8%, BigBench Extra Hard 53.0%, Tau2 69.0%. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Gemma 4 adds **native `system` role support** and configurable thinking. Thinking is enabled with a `<|think|>` token at the start of the system prompt. With thinking disabled, the 12B still emits an empty thought block. Earlier turns' thoughts must not be kept in multi-turn history. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Recommended sampling: temperature=1.0, top_p=0.95, top_k=64. This conflicts with the Ollama structured-output advice to use temperature 0; see Q5. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- A 2026 citation-recovery study reports that **Gemma 4 31B IT** did best of all models tested at 72.0% target-match. That is a different task (finding the cited paper for a passage) and a larger model, but it is evidence that the Gemma 4 family is competitive on scientific attribution. — [ATTRICITE, arXiv 2609.14248](https://arxiv.org/abs/2609.14248)

---

## 1. Grounded-generation prompting patterns and citation formats; evidence on citation accuracy (ALCE and successors) and small models

### Takeaway
Inline `[n]` citations mapped to chunk IDs are still the standard format, and they are what ALCE-style metrics measure. Even strong models leave many statements unsupported, and prompting alone does not reliably make small models cite well. The most robust low-cost improvements are: a strict per-sentence citation instruction, short numbered chunks with stable IDs, and **post-hoc citation verification or correction** (an NLI check or a light LLM check). Citations can be "correct" without being "faithful" (post-rationalization), so they should be verified, not trusted.

### Cited Findings
- ALCE (EMNLP 2023) is the reference benchmark for LLM-generated text with citations. It scores fluency, correctness and citation quality (citation recall and precision, judged by an NLI model), and these metrics correlate strongly with human judgement. On ELI5, "even the best models lack complete citation support 50% of the time". — [ALCE, arXiv 2305.14627](https://arxiv.org/abs/2305.14627)
- Trust-Score (ICLR 2025) combines grounded refusals (F1_GR), answer correctness (F1_AC) and grounded citations (F1_GC: citation precision and recall). It found that "various prompting methods, such as in-context learning, fail to effectively adapt LLMs to the RAG task". Its alignment method (Trust-Align, DPO) improved 26 of 27 models. For LLaMA-3-8B it beat the FRONT baseline by +12.56 (ASQA), +36.04 (QAMPARI) and +17.69 (ELI5). — [Trust-Align, arXiv 2409.11242](https://arxiv.org/abs/2409.11242); [ICLR 2025 slides](https://iclr.cc/media/iclr-2025/Slides/30139.pdf); [code](https://github.com/declare-lab/trust-align)
- CiteFix (2025, an industry RAG product) says LLMs "often struggle with source attribution" and cites about **74% citation accuracy** for popular generative search engines. Post-processing that cross-checks each citation against the retrieved documents (keyword plus semantic matching, a fine-tuned BERTScore model, or a lightweight LLM check) gave a **15.46% relative improvement** in overall accuracy. The authors say this could let them move to a model about 12x cheaper and 3x faster at comparable quality. This is a vendor/industry self-report. — [CiteFix, arXiv 2504.15629](https://arxiv.org/abs/2504.15629)
- "Correctness is not Faithfulness in RAG Attributions" separates citation correctness (the cited doc supports the statement) from citation faithfulness (the model actually used that doc). It reports widespread **post-rationalization**, where models attach a supporting-looking citation to content generated from parametric memory. — [arXiv 2412.18004](https://arxiv.org/abs/2412.18004)
- A mechanistic study of Llama-3.1-8B-Instruct finds that the decision to cite is a distributed "attributional ensemble" of attention heads and MLP layers, not a single component. — [How Do LLMs Cite?, arXiv 2606.28358](https://arxiv.org/abs/2606.28358)
- In 2026 deep-research-agent evaluations, even the strongest frontier models get only **39–77% factual accuracy** for inline citations checked against the cited source, although link validity is above 94% and relevance above 80%. **"Fewer than half of open-source models successfully generate cited reports in a one-shot setting."** — [Cited but Not Verified, arXiv 2605.06635](https://arxiv.org/abs/2605.06635)
- On scientific citation attribution (REASONS benchmark, 12 arXiv categories), advanced RAG lowered the hallucination rate versus naive RAG (65.4% vs 87.6%) but dropped the abstention rate from 5.0% to 0%. Human evaluation found a 12.7:1 ratio of factual hallucinations to acceptable paraphrases. This benchmark is about attributing authors and titles, not answer chunks, but it applies directly to arXiv-paper RAG. — [REASONS, arXiv 2405.02228](https://arxiv.org/abs/2405.02228)
- In a medical RAG framework, "citation-aware reasoning" requires every generated claim to be grounded in a retrieved document, and uses explicit "Negative Knowledge Assertions" when evidence is insufficient. This is a prompt/structure pattern that combines per-claim citation with explicit abstention. — [MedTrust-RAG, arXiv 2510.14400](https://arxiv.org/abs/2510.14400)

### Inferences
- Recommended format for this project: number the chunks `[1]..[k]` in the prompt. Each chunk header should carry the arXiv ID, title and section, mapped in code to `chunk_id`. Require at least one `[n]` at the end of every factual sentence, and allow only numbers that appear in the context. Then **validate in code**:
  - drop or flag citation numbers that do not exist;
  - run an NLI or LLM entailment check of each sentence against its cited chunk(s), in the style of the ALCE citation-recall and precision metrics;
  - optionally re-assign citations to the best-matching chunk, CiteFix-style.

  The evidence above (ALCE, Trust-Align, CiteFix) suggests the verifier matters more for a 12B model than further prompt tweaking.
- Quote-then-answer (extract supporting quotes first, then answer) is widely used in practice. I found **no 2024–2026 controlled study isolating its effect on small models** in this pass. Treat it as a hypothesis to A/B test, for example with Gemma's thinking mode or a two-pass "extract evidence sentences, then compose" design.
- Because of post-rationalization (2412.18004), a high ALCE-style citation precision does not prove the model *used* the chunk. For a research-QA tool, entailment-based verification of each cited sentence is the practical safeguard.

### Gaps
- No published ALCE or Trust-Score numbers specifically for Gemma 4 12B were found. The project should measure them on its own data.
- No head-to-head study was found comparing inline `[n]` against quote-then-answer against JSON per-sentence attribution for ~10B models in 2025–2026.

---

## 2. Abstention: "the papers don't say"

### Takeaway
Abstention is hard for every model size, and instructions alone are unreliable. Small models tend toward both errors: they hallucinate or abstain often, even when the context is sufficient. Large models instead over-answer when the context is insufficient. The best-supported technique is **selective generation driven by an explicit sufficiency signal**: an autorater or classifier that judges whether the retrieved context suffices, combined with model confidence, rather than a raw retrieval-score threshold. Expect a precision/coverage trade-off and measure over-refusal explicitly.

### Cited Findings
- Sufficient Context (Google, ICLR 2025) stratifies errors by whether the retrieved context is sufficient. Larger models (Gemini 1.5 Pro, GPT-4o, Claude 3.5) answer well when the context is sufficient but "often output incorrect answers instead of abstaining when the context is not". **Smaller models (Mistral 3, Gemma 2) "hallucinate or abstain often, even with sufficient context."** A selective-generation method that uses the sufficiency signal for guided abstention raised the share of correct answers among answered queries by **2–10%** for Gemini, GPT and Gemma. — [Sufficient Context, arXiv 2411.06037](https://arxiv.org/abs/2411.06037); [author GitHub](https://github.com/hljoren)
- RefusalBench (Oct 2025) tested 30+ models. Even frontier models fall **below 50% refusal accuracy on multi-document tasks**, showing "either dangerous overconfidence or overcaution". "Neither scale nor extended reasoning improves performance". Selective refusal is "trainable, alignment-sensitive". Static benchmarks are gamed through dataset artifacts. — [RefusalBench, arXiv 2510.10390](https://arxiv.org/abs/2510.10390)
- Trust-Score treats grounded refusal as a first-class metric (F1_ref plus F1_ans), and found that in-context-learning prompting does not fix it. — [Trust-Align, arXiv 2409.11242](https://arxiv.org/abs/2409.11242)
- REASONS: retrieval-augmented variants "frequently maintain near-zero abstention" even when wrong. Under adversarial metadata, several systems exceed 85% hallucination rate. — [REASONS, arXiv 2405.02228](https://arxiv.org/abs/2405.02228)
- Instruction tuning amplifies refusal or abstention behaviour when the context is unhelpful (summary of a 2026 representation-analysis paper; secondary aggregator page, not verified against the full text). — [llmpedia summary of arXiv 2602.20091](https://llmpedia.ai/papers/2602.20091)
- SURE-RAG (2026) frames selective answering as evidence-sufficiency verification. A verifier receives the question, the candidate answer and the retrieved evidence, and decides whether to release the answer. This is the post-generation counterpart of the Sufficient Context autorater. — [SURE-RAG, ADS abstract arXiv 2605.03534](https://ui.adsabs.harvard.edu/abs/arXiv:2605.03534)
- A 2026 edge-RAG security paper reports **pre-registered negative results on abstention and context pruning** as defences in its offline-RAG setting. This is a caution against assuming abstention heuristics generalize. — [Signed but Steerable, arXiv 2611.06498](https://arxiv.org/abs/2611.06498)

### Inferences
- Practical design for gemma4:12b:
  1. Use an explicit system instruction with an exact abstention string, for example "If the provided excerpts do not contain the answer, reply exactly: `NOT_IN_PAPERS` and state what is missing".
  2. Add a cheap pre-generation **sufficiency check**: a separate short LLM call asking "Does this context contain enough to answer? yes/no/partial", in the style of the Sufficient Context autorater.
  3. Add a post-generation groundedness check (NLI or HHEM entailment of answer claims against the cited chunks). Downgrade to "partial answer" or abstain if support falls below a threshold.
- Raw retrieval-score thresholds (cosine or reranker score) are a weak abstention signal on their own. I found no strong 2025–2026 evidence that they work well alone. A reranker score is better calibrated than a raw embedding score, but the threshold must be tuned on the project's own labelled answerable and unanswerable questions. This is an inference, not a cited finding.
- Over-refusal is a real risk for a 12B model (Sufficient Context finding on Gemma 2). Build an evaluation set with both answerable and unanswerable arXiv questions, and report refusal precision and recall (Trust-Score F1_GR) rather than only accuracy.

### Gaps
- No published abstention numbers for Gemma 4 (as opposed to Gemma 2) were found.
- No 2025–2026 study was found quantifying retrieval-score-threshold abstention against LLM sufficiency classification head-to-head.

---

## 3. Context ordering: does "lost in the middle" still matter, and how many chunks?

### Takeaway
Lost-in-the-middle (LITM) is much reduced in frontier long-context models for simple needle-style retrieval, but it persists for multi-document reasoning and in smaller open models. Gemma 4 12B's weak 128k multi-needle score (43.4% MRCR) argues for keeping the context short and ordered. Best practice for a 12B local model: a **small number of high-quality reranked chunks (roughly 5–10, a few thousand tokens), best-first ordering**, and optionally placing the strongest chunk last as well (a "sandwich" or reverse ordering), with the question repeated after the context. Removing distractors matters more than clever ordering.

### Cited Findings
- Original LITM (TACL 2023/2024): performance is highest when relevant information is at the beginning or end of the context, and it "significantly degrades" in the middle, "even for explicitly long-context models". — [Liu et al., arXiv 2307.03172](https://arxiv.org/abs/2307.03172)
- Found in the Middle (ACL Findings 2024) traces LITM to a U-shaped intrinsic attention bias toward the start and end of the input "regardless of their relevance". Calibrating this bias improved RAG by up to 15 points. — [arXiv 2406.16008](https://arxiv.org/abs/2406.16008)
- Nov 2025: **Gemini 2.5 Flash shows no LITM effect for simple factoid needle-in-a-haystack QA**, even near its context limit. The paper is only 3 pages, tests one proprietary model, and covers only simple factoid QA. — [Retrieval Quality at Context Limit, arXiv 2511.05850](https://arxiv.org/abs/2511.05850)
- Contrary 2026 evidence: RAG LLMs "systematically underutilize evidence in the middle of multi-document contexts". Reordering and attention steering "reduce boundary bias but remain brittle in noisy settings". Quality-aware evidence pruning plus sentence-level refinement improved accuracy by 3.0% and gold-evidence recall by 9.4% over the strongest baseline. — [DuQUAD, arXiv 2610.37701](https://arxiv.org/abs/2610.37701)
- Dec 2025: a fixed top-k brings in distractors that degrade output, and position also matters. A per-query **context-size classifier** that predicts how many documents to include beat fixed-k baselines. — [Dynamic Context Selection, arXiv 2512.14313](https://arxiv.org/abs/2512.14313)
- More retrieved context can hurt: in a 2026 retrieval study, a larger retrieval budget improved Hit@K and Recall@K "but can reduce accuracy by introducing ... plausible distractors". — [arXiv 2610.31284](https://arxiv.org/abs/2610.31284)
- Gemma 4 12B: MRCR v2 8-needle at 128k is 43.4%, so effective long-context use is well below the nominal 256K window. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- LongLLMLingua's multi-doc QA results by gold-document position (1st, 5th, 10th, 15th, 20th) show the original U-shape on uncompressed prompts. Compressing and reordering flattened it (for example 75.0/71.8/71.2/71.2/74.7 with a "Reorder" column at 75.5). — [LongLLMLingua project page](https://llmlingua.com/longllmlingua.html); [ACL 2024 paper](https://aclanthology.org/2024.acl-long.91.pdf)

### Inferences
- For gemma4:12b, treat the effective budget as roughly **4K–16K tokens of retrieved context**, even though 256K is supported. Positional and multi-needle degradation, plus Ollama latency and VRAM for the KV cache, both argue for this.
- Ordering recommendation:
  - rank by reranker score;
  - put the top chunk first;
  - optionally use "sandwich" ordering, with the best chunks at both ends and the weakest in the middle;
  - place the user question (or a restated question) and the output instructions **after** the context.

  These are low-cost and consistent with the U-shaped bias findings. Their marginal benefit on 2026 models is uncertain and should be tested.
- Number of chunks: start with top 5–8 reranked chunks of about 300–600 tokens each, and tune k on the evaluation set, or add a dynamic-k/score-gap cutoff (2512.14313). Deduplicate overlapping chunks from the same paper and group them by paper so citations stay legible.

### Gaps
- No 2025–2026 study was found measuring LITM specifically on Gemma 4 or other ~12B open models in a RAG setting. The Gemini 2.5 Flash result should not be extrapolated to 12B local models.
- No controlled evidence was found comparing "sandwich" with best-first ordering on current models.

---

## 4. Context compression and selection

### Takeaway
For RAG QA, **extractive compression (reranking chunks, or selecting query-relevant sentences) beats token-pruning methods** in the most careful independent comparison. It reaches about 10x compression with minimal accuracy loss. For a local 12B model the main gains are latency, prefill cost and distractor removal. A cross-encoder reranker plus optional sentence-level filtering is the evidence-backed default. LLMLingua-style token pruning can harm citation fidelity because it rewrites the chunk text the citation points to.

### Cited Findings
- Characterizing Prompt Compression (Jha et al. 2024): "extractive compression often outperforms all the other approaches, and enables up to 10× compression with minimal accuracy degradation". Reranker plus token pruning "trails the reranker on question-answering tasks". The methods compared were LongLLMLingua, extractive RECOMP, a reranker, and hybrids. — [arXiv 2407.08892 (HTML)](https://arxiv.org/html/2407.08892v1); [OpenReview PDF](https://openreview.net/pdf?id=vs6CCDuK7l)
- RECOMP: trained extractive (sentence-selection) and abstractive compressors reach compression "as low as 6% with minimal loss in performance". The compressor can return an empty string when documents are irrelevant ("selective augmentation"), and its summaries are "largely faithful". — [RECOMP, arXiv 2310.04408](https://arxiv.org/abs/2310.04408)
- LongLLMLingua (ACL 2024): on about 10K-token prompts at 2x–6x compression, end-to-end latency improved 1.4x–2.6x. On LongBench it scored an average of 48.8 at 3x (3,283 tokens) and 48.3 at 6x (1,822 tokens). The authors also report position robustness in multi-doc QA. Vendor/author-reported (Microsoft). — [Microsoft Research](https://www.microsoft.com/en-us/research/project/llmlingua/longllmlingua/); [ACL paper](https://aclanthology.org/2024.acl-long.91.pdf)
- RAGMark (2026): reranking and compression "produce compounding benefits", reducing prefill and KV-cache costs and **lowering energy by up to 66%** on small multi-GPU setups. Autoregressive generation dominates latency in naive pipelines. — [RAGMark, arXiv 2609.05760](https://arxiv.org/abs/2609.05760)
- LASAGNA (2026, 450 configurations, 8 benchmarks): techniques do not compose additively. Three retrieval techniques predicted +47% together but delivered +17%. "Optimizing one [retrieval quality vs faithfulness] can hurt the other", and the best composition changes with corpus size. — [RAG Compositionality, arXiv 2610.29722](https://arxiv.org/abs/2610.29722)
- DuQUAD (2026): sentence-level refinement and quality-aware pruning of candidate evidence improved multi-doc QA accuracy (+3.0%) and evidence recall (+9.4%). — [arXiv 2610.37701](https://arxiv.org/abs/2610.37701)

### Inferences
- Recommended order of operations for this project:
  1. Hybrid retrieval of about 20–50 candidates.
  2. Cross-encoder rerank.
  3. Keep the top 5–8 chunks within a token budget of about 4–8K.
  4. Optionally apply query-aware sentence filtering inside long chunks (embedding similarity or a small cross-encoder). Keep the original sentences verbatim so `[n]` citations still point to real text.

  Avoid token-level pruning (LLMLingua) for a citation-centric tool.
- Because LASAGNA shows non-additive effects and faithfulness/retrieval trade-offs, any compression step should be gated by end-to-end faithfulness and citation metrics, not retrieval metrics alone.
- Ollama's context window (`num_ctx`) must be set explicitly to cover the prompt plus the answer. Too small a value silently truncates the context. This comes from general Ollama knowledge and was **not verified in this research pass**; check the current Ollama docs for the default `num_ctx`.

### Gaps
- No 2025–2026 study was found measuring compression benefits specifically on ~12B local models such as Gemma 4. Most evidence uses GPT-3.5/4, Mixtral or LLaMA-2/3-class models.
- Current Ollama default `num_ctx` behaviour was not verified.

---

## 5. Structured output (answer plus citations as JSON) with local models and Ollama

### Takeaway
Ollama supports schema-constrained JSON through `format` (a JSON schema, for example from Pydantic). This makes *syntactic* validity reliable, but it does not make the citations *correct*. Format restrictions can degrade reasoning quality. A safe pattern is to let the model write free-text markdown with `[n]` markers and parse it, or to use a minimal schema (`answer` string with inline markers, `citations` list of ints, `abstained` bool) with validation in Pydantic. Do not force elaborate nested per-sentence JSON.

### Cited Findings
- Ollama structured outputs: pass `format: "json"` or a full JSON schema in `/api/chat`. The docs recommend Pydantic `model_json_schema()` plus `model_validate_json`. "It is ideal to also pass the JSON schema as a string in the prompt to ground the model's response." Tips: lower the temperature (for example to 0) for deterministic output. Also works through the OpenAI-compatible `response_format`. "Ollama's cloud currently does not support structured outputs" (local only). The docs' vision example uses `model='gemma4'`. — [Ollama Structured Outputs docs](https://docs.ollama.com/capabilities/structured-outputs)
- "Let Me Speak Freely?" (2024): "a significant decline in LLMs' reasoning abilities under format restrictions", and "stricter format constraints generally lead to greater performance degradation in reasoning tasks." — [arXiv 2408.02442](https://arxiv.org/abs/2408.02442)
- Gemma 4's model card recommends temperature 1.0, top_p 0.95 and top_k 64 for all use cases. This conflicts with Ollama's temperature-0 tip for structured output. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- In a deep-research citation benchmark, fewer than half of open-source models produced cited reports one-shot. Format compliance with citations is a real failure mode for open models. — [arXiv 2605.06635](https://arxiv.org/abs/2605.06635)

### Inferences
- Recommended: put a `reasoning`/`evidence` field *before* the `answer` field in the schema, or use Gemma's thinking mode. This lets the model work through the evidence before it is constrained, which partly mitigates the 2408.02442 degradation. Alternatively, generate free text, then parse `[n]` markers with a regex. That is simpler and avoids constrained-decoding effects.
- Use a moderate temperature (about 0.2–0.7) as a compromise between Gemma's recommended 1.0 and determinism for evaluation. Validate this on the project's own evaluation set. No study tested this specific setting.
- Constrained decoding cannot stop the model citing `[7]` when only 5 chunks exist, unless the schema uses an `enum` of valid IDs. Generating a per-request schema with `enum` chunk IDs is a cheap, robust trick, though its reliability in Ollama was untested here.

### Gaps
- No published reliability numbers (JSON validity rate, citation-in-range rate) were found for Gemma 4 12B under Ollama structured outputs.
- The "Let Me Speak Freely" findings were later disputed by practitioners (for example the .txt/Outlines team). I did not retrieve that rebuttal in this pass, so treat the degradation magnitude as contested.

---

## 6. Evaluation of answer quality

### Takeaway
Use claim-level, reference-free metrics (RAGAS faithfulness, answer relevancy, context precision and recall) together with ALCE/Trust-Score-style citation recall and precision and refusal F1. The weak point is the judge: **only the largest judges align reasonably with humans, and small judges are lenient and prompt-sensitive**. With local-only constraints, use the strongest local model available as judge (for example Gemma 4 31B or 26B A4B rather than the 12B generator). Prefer specialized entailment models (HHEM-2.1-Open, NLI) for claim checks, and calibrate against a small human-labelled set (ARES-style prediction-powered inference).

### Cited Findings
- RAGAS: a reference-free framework evaluating retrieval relevance and focus, faithfulness, and generation quality "without having to rely on ground truth human annotations." — [RAGAS, arXiv 2309.15217](https://arxiv.org/abs/2309.15217)
- RAGAS Faithfulness = (claims in the response supported by the retrieved context) / (total claims). It is computed by an LLM that splits the answer into statements and checks each one. A variant, `FaithfulnesswithHHEM`, uses **Vectara's HHEM-2.1-Open**, a small open T5 hallucination classifier, for the verification step. It runs on CPU by default with batch size 10. The legacy metrics API is deprecated in v0.4 and removed in v1.0, so use the "collections" API. — [RAGAS Faithfulness docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
- ARES (NAACL 2024) fine-tunes lightweight LM judges on synthetic data for context relevance, answer faithfulness and answer relevance. It uses **prediction-powered inference with a few hundred human annotations** to correct judge errors, and stays accurate under domain shift. — [ARES, arXiv 2311.09476](https://arxiv.org/abs/2311.09476)
- Judging the Judges (GEM 2025): across 13 judge models, "only the best (and largest) models achieve reasonable alignment with humans", and they still sit "quite far behind inter-human agreement", with scores up to 5 points off. Smaller models and even a lexical "contains" metric can still *rank* systems reasonably. Judges are sensitive to prompt complexity and length and **tend toward leniency**. High percent agreement can hide large score differences. — [arXiv 2406.12624](https://arxiv.org/abs/2406.12624)
- "Correlation Is Not Agreement" (2026 OpenReview submission): judge validation should use agreement metrics rather than correlation, and reports a meta-level agreement of r_meta = 0.40 with "no single threshold". Seen only as a search snippet; not read in full. — [OpenReview](https://openreview.net/pdf?id=67Z2nGMzNI)
- ALCE's automatic citation metrics (NLI-based citation recall and precision) correlate strongly with human judgement. They are cheap enough to run locally with an NLI model. — [ALCE, arXiv 2305.14627](https://arxiv.org/abs/2305.14627)
- Trust-Score's components (refusal F1, answer-correctness F1, citation F1) cover abstention, which RAGAS does not directly measure. — [Trust-Align, arXiv 2409.11242](https://arxiv.org/abs/2409.11242)
- Practitioner report (r/Rag): building a claim-level faithfulness eval for a policy RAG assistant, "the judge was wrong before the generator was". Anecdotal; only the title and snippet were seen. — [Reddit r/Rag](https://www.reddit.com/r/Rag/comments/1yglg3z/what_i_learned_building_a_faithfulness_eval_for_a/)
- 2026 citation-evaluation frameworks use rubric-based LLM judges "calibrated through human review". — [arXiv 2605.06635](https://arxiv.org/abs/2605.06635)

### Inferences
- Local evaluation stack for this project:
  1. A test set of about 100–300 arXiv questions, including unanswerable ones, with gold paper/chunk IDs and short reference answers.
  2. Retrieval metrics: recall@k and nDCG on gold chunks.
  3. Generation metrics:
     - RAGAS faithfulness, with HHEM or NLI for verification to reduce judge dependence;
     - answer relevancy;
     - ALCE citation recall and precision via NLI;
     - refusal precision and recall (Trust-Score F1_GR);
     - reference-based answer correctness, from a larger local judge or simple token-F1 for short factoids.
  4. A larger local judge (Gemma 4 31B or 26B A4B) than the generator. Avoid self-judging with the 12B.
  5. Hand-label about 50–100 items to measure judge agreement (Cohen's kappa, not just % agreement), and apply PPI/ARES-style correction if comparing configurations.
- Because small judges are lenient, absolute faithfulness scores from a local judge will likely be inflated. Use them mainly for **relative comparison** between pipeline variants, which Judging the Judges suggests smaller judges do acceptably.

### Gaps
- No 2025–2026 study was found quantifying RAGAS metric agreement with humans when the judge is a local ~12–31B model. Gemma 4 31B as a judge is untested in the literature found.
- ARES's synthetic-data fine-tuning may be heavyweight for this project. Its benefit over HHEM or NLI with PPI correction was not compared in sources found.
