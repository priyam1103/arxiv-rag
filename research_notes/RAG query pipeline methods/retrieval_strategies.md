# Retrieval-stage strategies for a hybrid RAG query pipeline (Qdrant, ~1,000 arXiv papers), as of Dec 2026

Context assumed: Qdrant with dense qwen3-embedding:4b (2,560-d) plus BM25 sparse (IDF) fused with RRF; payload filters; structure-aware chunks of 512 tokens or less with section paths; separate table and figure chunks; local-only.

Source-quality note: many of the 2026 arXiv items below are single-group preprints (often without peer review). They are labelled "preprint". Qdrant documentation is a vendor source. It is reliable for *what the API does*. Its statements on *which method works better* are vendor guidance. Older foundational work is labelled [foundational].

---

## 1. Hybrid fusion: RRF vs score-based fusion (DBSF, convex combination); tuning; Qdrant Query API support

### Takeaway
No fusion method wins everywhere. Equal-weight RRF is a safe default when there are no labels. When the dense retriever is clearly stronger than BM25, which is likely with qwen3-embedding-4B on scientific prose, RRF can *underperform dense-only*. Tuned dense-weighted fusion (weighted RRF or convex/score mix) usually beats equal RRF, but the weights do not transfer across corpora. Tune them on a held-out split of your own QA set. Also note that **Qdrant's RRF default is k=2, not the usual 60**. Since v1.16 you can set k, and since v1.17 you can set per-prefetch weights.

### Cited Findings
**Qdrant Query API capabilities (vendor docs, current as of v1.21):**
- The Query API, with `prefetch` sub-queries, is available from v1.10. Prefetches can be nested up to 64 levels deep. The main query is applied to the results of the prefetches, which enables multi-stage pipelines (e.g. hybrid retrieve, then rerank) — [Qdrant Hybrid Queries docs](https://qdrant.tech/documentation/search/hybrid-queries/)
- Built-in fusion methods are `rrf` and `dbsf`. Any combination of prefetches can be fused (dense + sparse, dense + BM25 full-text on a payload field, etc.) — [Qdrant Hybrid Queries docs](https://qdrant.tech/documentation/search/hybrid-queries/)
- **Qdrant's RRF constant k defaults to 2**, and ranks are zero-based (the top result has rank 0). k is settable from **v1.16.0** (`Rrf(k=60)`) — [Qdrant Hybrid Queries docs](https://qdrant.tech/documentation/search/hybrid-queries/)
- **Weighted RRF is available from v1.17.0** (`Rrf(weights=[3.0, 1.0])`, one weight per prefetch in order). Negative weights are allowed and demote a prefetch's points. From v1.21.0, NaN and infinite weights are rejected with a 400 error. The docs give an example: with weights 3:1, the 3rd result of list 1 scores the same as the 1st result of list 2 — [Qdrant Hybrid Queries docs](https://qdrant.tech/documentation/search/hybrid-queries/)
- Qdrant's tuning guidance (vendor):
  - With an eval set, tune weights on one half of the queries and measure on the other half.
  - Without an eval set, leave weights at (1.0, 1.0), because "hand-tuned weights without measurement are unlikely to beat the default reliably".
  - Retune when the embedding model, chunking or corpus changes.
  - A `tune_rrf_weights` grid-search helper is provided in the "Choosing a Fusion Method" notebook.
  - Source: [Qdrant Hybrid Queries docs](https://qdrant.tech/documentation/search/hybrid-queries/)
- **DBSF (from v1.11.0):**
  - How it works: for each prefetch result set, Qdrant computes the mean and sample standard deviation. It then maps each score into the [μ−3σ, μ+3σ] range and sums the normalized scores across retrievers.
  - Vendor claim: it "can outperform tuned weighted RRF" on well-calibrated retrievers; "neither dominates".
  - Caveats: the statistics come from the prefetch top-k (a small sample), and one outlier can skew the normalization. Qdrant advises increasing the prefetch `limit` if rankings are unstable.
  - Source: [Qdrant Hybrid Queries docs](https://qdrant.tech/documentation/search/hybrid-queries/)
- **Score boosting with formula queries (from v1.14):** you can rescore prefetch results with custom formulas over `$score[i]` and payload values. Available pieces include `mult`, `decay` (linear/exp/gaussian), and `max`/`min` (v1.19.1+). Defaults can be set for points missing from a prefetch. This makes a **convex combination of normalized scores implementable server-side**, e.g. weight × `$score[0]` + (1−weight) × `$score[1]`. Note that the raw BM25 and cosine scales differ, so normalization would be needed — [Qdrant Search Relevance docs](https://qdrant.tech/documentation/search/search-relevance/)
- From v1.21.0, `max_sparse_dims` can truncate a sparse query to its largest-weight dimensions. This makes sparse search approximate; it is unset (exact) by default — [Qdrant Search docs](https://qdrant.tech/documentation/search/search/)

**Evidence on which fusion works better:**
- [foundational, 2022/TOIS 2023] Bruch et al. compared fusion methods:
  - A convex combination (CC) of lexical and semantic scores outperforms RRF both in-domain and out-of-domain.
  - RRF is *sensitive to its parameters*, contrary to the common belief that it needs no tuning.
  - CC is largely agnostic to the choice of normalization, and it is sample-efficient: a small labelled set suffices to tune its single weight.
  - Source: [Bruch, Gai, Ingber, arXiv:2210.11934](https://arxiv.org/abs/2210.11934)
- **"The Fusion Tax"** (preprint, Oct 2026; DOI listed as IEEE Access). Setup: BM25 plus 5 dense encoders (22M–596M parameters), SPLADE, and a cross-encoder, evaluated on 7 BEIR datasets with 3 fusion functions. Findings:
  - Even the best method (dense-weighted score interpolation) ranks relevant docs below the better single retriever on 13–48% of queries. It ranks them below dense-only on 8–21% of queries.
  - "RRF carries the higher tax wherever the dense retriever is clearly stronger and only beats dense-only where the two components are balanced."
  - A cross-encoder recovers part of the loss, but only where the cross-encoder is reliable.
  - The authors recommend basing the fusion decision on the measured sparse/dense balance of the target corpus.
  - Source: [Chauhan & Agarwal, arXiv:2610.30612](https://arxiv.org/abs/2610.30612)
- **Parameterized dense-sparse fusion on SciFact (scientific claims), built with Qdrant** (preprint, Sep 2026):
  - A tuned rank-score mix (dense prior α=0.8, score-vs-rank mix λ=0.75, RRF κ=20) reached **0.753 nDCG@10**. Dense BGE alone reached 0.742, and **equal-weight RRF only 0.707**.
  - On a 9-dataset BEIR macro-average, equal RRF (0.479) did not beat dense (0.519).
  - A per-unit train-then-freeze sweep beat equal RRF on 20/20 units and dense on 16/20 (mean 0.467 vs 0.462 dense vs 0.420 RRF).
  - A router that switches sparse search off was rejected: skipping sparse on about 50% of queries lost nDCG.
  - The authors warn that the coefficients are dataset-specific: reuse the ranges, not the point values.
  - Source: [Pati & Patil, arXiv:2609.22770](https://arxiv.org/abs/2609.22770)
- **Query-adaptive weighted RRF** (preprint, Oct 2026, Thomson Reuters authors): 8 dynamic-weight strategies × 4 datasets × 4 sparse/dense pairs.
  - The per-query optimal weight is usually an *interval*, not a single point.
  - 74 of 128 dynamic configurations beat standard RRF significantly (after FDR correction).
  - Latency/quality trade-offs differ between methods, so the authors give a tiered decision framework.
  - Code: github.com/thomsonreuters/query-based-rrf.
  - Source: [Ma et al., arXiv:2610.24341](https://arxiv.org/abs/2610.24341)
- **DAT (Dynamic Alpha Tuning)**: an LLM judges the top-1 result of the dense retriever and of BM25, and the weighting α is set per query from those judgments. It is reported to consistently beat fixed weighting. This costs one extra LLM call per query — [Hsu et al., arXiv:2503.23013](https://arxiv.org/abs/2503.23013)
- **"Balancing the Blend"** (Infinity DB team, Aug 2025): FTS, sparse, dense and tensor (late-interaction) paths evaluated on 11 datasets. Findings:
  - A **"weakest link" effect**: one weak retrieval path can substantially degrade the fused result, so check the quality of each path before fusing.
  - There is no one-size-fits-all configuration.
  - Tensor-based re-ranking fusion is an efficient strong option.
  - Source: [Wang et al., arXiv:2508.01405](https://arxiv.org/abs/2508.01405)
- [industry blog, 2023] Elastic tested RRF with k and N (prefetch depth) varied on BEIR:
  - The best and worst (k, N) combinations differed by only about 5% in NDCG@10.
  - With k=20 and N=1000, RRF(BM25 + ELSER) improved average NDCG@10 by 1.4% over ELSER alone and 18% over BM25 alone.
  - Hybrid works best "when both methods have similar overall accuracy".
  - A well-calibrated weighted sum beat RRF.
  - Source: [Elastic Search Labs](https://www.elastic.co/search-labs/blog/improving-information-retrieval-elastic-stack-hybrid)
- Counter-example where RRF won: on TREC-COVID (scientific literature, 171k papers), RRF of SPLADE + BGE reached nDCG@10 0.828. That was +6.1% over dense-only and +14.9% over sparse-only — [Prajapati, arXiv:2604.13728](https://arxiv.org/abs/2604.13728) (preprint, single author). On a code-mixed FIRE 2025 task, RRF (0.376 nDCG@10) also beat a weighted fusion (0.361) — [CEUR Vol-4173](https://ceur-ws.org/Vol-4173/T3-7.pdf)
- Directly relevant to this stack (Qasper, qwen3-embedding): in "Upgrade the Retriever First" (preprint, pre-registered), exploratory analyses attribute part of the hybrid gain from LLM enrichment to "repairing an untuned rank fusion". The implication is that untuned fusion was itself leaving recall on the table — [arXiv:2603.23533](https://arxiv.org/abs/2603.23533)
- Once a strong cross-encoder reranker is present, rank fusion gave "no reliable gain" across HetDocQA (mixed formats, including scientific PDFs and tables), MuSiQue and **QASPER** — [Beyond the Reranker, arXiv:2606.28367](https://arxiv.org/abs/2606.28367) (preprint)
- Prefetch depth: DiBud shows that a fixed truncation depth L for the per-retriever lists "may not transfer across changing queries and corpora". Completing an exact top-20 of RRF has long-tailed access costs. A budgeted, certified prefix kept 95–97.7% of nDCG@20 with far fewer accesses — [Zhang, arXiv:2609.15143](https://arxiv.org/abs/2609.15143) (preprint; algorithmic, not available in Qdrant)

### Inferences
- With qwen3-embedding-4B, a strong modern encoder, on arXiv prose, dense is likely the stronger leg. If so, both the Fusion Tax results and the SciFact/Qdrant results predict that equal RRF may tie or lose to dense-only. Measure dense-only, BM25-only and fused on a labelled set before assuming hybrid helps.
- Practical Qdrant recipe:
  - Prefetch dense and sparse with `limit` of about 50–100 each. For 1,000 papers, perhaps 50k–150k chunks, so this costs little.
  - Set `Rrf(k=60)` explicitly or tune k; the k=2 default is very top-heavy.
  - Try weighted RRF with dense favoured (e.g. 2:1 to 4:1) and compare it against DBSF and a formula-based convex mix.
  - Choose using a train/validation split of the QA set.
  - Keep BM25 in the pipeline for identifier-, acronym- and equation-name-heavy queries, where dense is weak.
- If a cross-encoder reranker is added, the choice of fusion method matters less (Beyond the Reranker). Fusion then mainly matters for *recall of the candidate pool*, so the union and its depth matter more than the fused order.

### Gaps
- I found no published head-to-head comparison of Qdrant DBSF vs RRF on a scientific-paper QA set. Qdrant's claim that DBSF "can outperform tuned weighted RRF" is unquantified in the docs.
- I could not verify the exact Qdrant release in which formula `$score` arithmetic became usable for a fully server-side normalized convex combination. Min-max normalization over a prefetch is not a built-in expression, as far as I could see.
- I did not open Qdrant's "Choosing a Fusion Method" notebook, so I have no numbers from it.

---

## 2. Top-k: candidates before reranking vs chunks passed to the LLM; context size vs answer quality

### Takeaway
Retrieve wide and pass narrow. Fetch tens to low hundreds of candidates per retriever for recall. Pass roughly 5–15 chunks (about 2–6k tokens) to the generator, ideally with an adaptive cutoff. Several 2025–2026 studies find that quality plateaus or drops beyond about 15 snippets or about 2.5k tokens of context, and that the *number* of documents hurts independently of total length. Hard distractors are what hurt most.

### Cited Findings
- For long-form QA in two domains, with 8 LLMs and BM25/semantic retrievers, "final QA performance improves steadily with up to 15 snippets but stagnates or declines beyond that" — [arXiv:2502.14759](https://arxiv.org/abs/2502.14759) (2025)
- In an industrial chunking study (SPLADE + Mistral-8B on Natural Questions):
  - A "context cliff" reduces quality beyond **2.5k tokens** of context.
  - Overlap gave no measurable benefit.
  - Sentence chunking was the most cost-effective method, matching semantic chunking up to 5k tokens.
  - The optimal context depends on the metric: semantic quality peaks at small contexts, exact match at larger ones.
  - Source: [arXiv:2601.14123](https://arxiv.org/abs/2601.14123) (preprint, Jan 2026)
- With context length and evidence position held constant, increasing the *number of documents* reduced performance by up to 20% for most LLMs. Qwen2.5 was a notable exception, staying robust — [More Documents, Same Length, arXiv:2503.04388](https://arxiv.org/abs/2503.04388)
- A matched-control study found that reader failures are partly due to *semantic competition* from hard, relevant-looking passages, not just context length. Replacing hard competitors with less competitive passages of the same length partially restored performance — [arXiv:2605.27294](https://arxiv.org/abs/2605.27294) (preprint)
- **Adaptive-k** picks the number of passages from the distribution of query–passage similarity scores, in a single pass with no extra LLM calls. It matched or beat fixed-k while using up to 10× fewer tokens than full context and retaining about 70% of relevant passages — [arXiv:2506.08479](https://arxiv.org/abs/2506.08479)
- A reproducibility study of "lost in the middle" found that position and context-size effects "interact strongly with retrieval quality and model choice". Conclusions from idealised oracle setups do not always transfer to real pipelines, and small topic sets can mask or exaggerate ordering effects — [arXiv:2605.27105](https://arxiv.org/abs/2605.27105) (preprint)
- "Recall Is Not Enough": what matters is whether the gold evidence *survives into the packed context* ("answer-in-context"). This adds ΔR² = 0.17–0.27 over recall@k in predicting answer quality on multi-hop sets — [arXiv:2607.00725](https://arxiv.org/abs/2607.00725) (preprint)
- **DOS RAG**: plain retrieve-then-read that *restores the original document order* of retrieved passages matched or beat RAPTOR and ReadAgent across scaled token budgets. The authors recommend it as the baseline — [arXiv:2506.03989](https://arxiv.org/abs/2506.03989)
- In a text+table financial QA benchmark (23k queries), a two-stage pipeline of hybrid retrieval plus neural reranking reached Recall@5 0.816 and MRR@3 0.605, beating all single-stage methods "by a large margin". The paper includes ablations on fusion method and reranker depth — [arXiv:2604.01733](https://arxiv.org/abs/2604.01733) (preprint)
- Domain-mismatch warning: on CORD-19 scientific RAG, an MS MARCO-trained cross-encoder *reduced* precision — [SciRet, arXiv:2608.03860](https://arxiv.org/abs/2608.03860) (preprint; the labels are pseudo-relevance labels from the hybrid system itself, so this is weak evidence)
- "Vector search dilution": in a deployed hybrid system, growing the corpus from 54 to 1,128 docs cut precision@10 by 63% and answer-document recall by 23%. Soft metadata scoping fixed it more safely than hard partitioning — [arXiv:2606.11350](https://arxiv.org/abs/2606.11350) (preprint). That corpus size is comparable to the ~1,000 arXiv papers here.
- Arize benchmark (vendor blog): K, the number of returned chunks, is one of the most important parameters, and 300–500-token chunks are a good target — [Arize](https://arize.com/blog-course/evaluation-of-llm-rag-chunking-strategy/) (vendor, older)

### Inferences
- A reasonable starting point for this corpus:
  - Prefetch 50–100 per leg.
  - Fuse to about 50–100 candidates.
  - Rerank down to about 8–12 chunks (roughly 4–6k tokens at ≤512 tokens each).
  - Optionally apply an adaptive score cutoff (Adaptive-k style, or a reranker-score threshold).
  - Order the final chunks by paper and then by position in the paper (DOS RAG), not by score.
- If the generator is small, e.g. a local 7–14B model, budget fewer and more diverse chunks. The document-count and distractor effects are strongest for weaker readers.
- Choose any reranker carefully for scientific text, and verify that it actually helps on your eval set.

### Gaps
- I found no study that sweeps top-k specifically on QASPER/arXiv with a local reader and reports a curve. The 15-snippet and 2.5k-token thresholds come from other domains.
- Optimal prefetch depth for qwen3-embedding + BM25 on ~100k chunks has not been measured; it needs an in-house sweep.

---

## 3. Context expansion: parent-child / small-to-big, sentence-window, neighbor chunks, section expansion

### Takeaway
Expansion improves recall of evidence split across chunk boundaries. Static expansion inflates tokens and can dilute context. The 2025–2026 evidence favours *selective/adaptive* expansion and structure-respecting units (section-level parents, document order). With structure-aware chunks up to 512 tokens, the marginal value of blanket expansion is likely smaller than with fixed windows.

### Cited Findings
- **SCAR** (preprint, Jun 2026) expands a neighboring chunk only when its query relevance is high relative to the retrieved chunk, with a continuity penalty. Results:
  - 92.8% recall on boundary-fragmented queries using 7.84 chunks, vs 10.16 for static windowing (22.9% fewer chunks, p<0.0001).
  - The recall loss vs static windowing was small (d=−0.33).
  - It transferred across 3 embedders with one hyperparameter setting.
  - It reduced context tokens by 27.1% while preserving RAGAS faithfulness.
  - Corpora: RFC, GDPR, 10-K, merger agreement — not scientific papers.
  - The paper notes that "static windowing and parent retrieval improve recall [but] introduce significant token overhead".
  - Source: [arXiv:2606.16661](https://arxiv.org/abs/2606.16661)
- **HRR**: retrieve over sentence-level and 512-token chunks, rerank at 512-token granularity, then map the top chunks to 2,048-token parents for the LLM. This is a small-to-big design. The abstract gives no quantitative gain — [arXiv:2503.02401](https://arxiv.org/abs/2503.02401)
- **MacRAG**: multi-scale retrieval that starts at the finest level and adaptively expands to chunk and document level. It reported consistent gains over baseline RAG on LongBench HotpotQA, 2Wiki and MuSiQue with Llama-3.1-8B, Gemini-1.5-pro and GPT-4o — [arXiv:2505.06569](https://arxiv.org/abs/2505.06569)
- **H-RAG at SemEval-2026 Task 8**: sentence-based child chunks are used for retrieval and full-document parents are reconstructed for generation — [arXiv:2605.00631](https://arxiv.org/abs/2605.00631) (shared-task system; not a controlled comparison)
- "Replace, don't expand" (SEAL-RAG): simply expanding context causes *context dilution*, where distractors crowd out relevant evidence. Replacing evidence under a fixed k works better for multi-hop — [arXiv:2512.10787](https://arxiv.org/abs/2512.10787) (preprint)
- **Directly relevant (Qasper + qwen3-embedding):** "Upgrade the Retriever First" (preprint, pre-registered):
  - Header-led chunks beat 512-character windows.
  - A free **section-path prefix** on chunks is a strong baseline. 7B LLM enrichment beat it by +5.5 recall points on Qasper under a hybrid retriever, but under qwen3-embedding + a reranker the difference fell within equivalence margins.
  - **Late chunking lowered Qasper recall.**
  - Qasper answer F1 (7B reader) was equivalent across the main contrasts.
  - Source: [arXiv:2603.23533](https://arxiv.org/abs/2603.23533)
- Structure- and diversity-aware "context bubbles" assemble coherent, citable bundles of spans under a strict token budget, organized by document structure (sections, table rows), to counter fragmentation, over-retrieval and duplication — [arXiv:2601.10681](https://arxiv.org/abs/2601.10681) (preprint; no numbers in the abstract)
- Once a strong reranker exists, hierarchical summarization and graph/pool expansion gave no reliable gain on QASPER, MuSiQue or HetDocQA — [arXiv:2606.28367](https://arxiv.org/abs/2606.28367) (preprint)
- Enriching context with metadata or structure "mostly reduces accuracy" in a controlled 24k-response study (6 benchmarks, 4 models) — [arXiv:2606.29645](https://arxiv.org/abs/2606.29645) (preprint). This is a caution against stuffing in section paths or extra wrappers without testing.
- Qdrant has native support for document-level lookups: `group_by` with `with_lookup` attaches a shared per-document record, such as title, abstract or a parent text, from a second collection to each group of chunks at query time — [Qdrant Search docs](https://qdrant.tech/documentation/search/search/)

### Inferences
- Recommended expansion for this pipeline:
  - Store `paper_id`, `section_path`, `chunk_index` and `prev_id`/`next_id` in the payload.
  - After reranking, expand selectively: add a neighbor only if it is in the same section and either scores above a relative threshold (SCAR-like) or the hit is a short chunk, a table/figure caption, or ends mid-argument.
  - Merge adjacent hits from the same paper into one contiguous span.
  - Cap the total token budget.
- For table and figure chunks, attach the referencing paragraph or caption, and attach the table to a hit on a paragraph that cites it. This is the most likely high-value "expansion" for arXiv. It is an inference only; I found no direct study.
- Section-level expansion (whole section as parent) suits summary or "explain method X" queries. For factoid queries it risks the >2.5k-token context cliff.

### Gaps
- I did not obtain the LangChain docs for ParentDocumentRetriever, MultiVectorRetriever or EnsembleRetriever in this session, so they are not cited here. From background knowledge: ParentDocumentRetriever indexes small child chunks and returns their parent docs, and EnsembleRetriever applies weighted RRF. Verify before citing.
- I found no controlled comparison of sentence-window vs neighbor-chunk vs section-parent expansion on QASPER or arXiv papers.

---

## 4. Diversity: MMR, per-document grouping, avoiding one-paper domination

### Takeaway
Qdrant offers two native tools. MMR (v1.15+, a `diversity` parameter on a nearest query) gives embedding-level diversity. The Groups API (`group_by=paper_id`, `group_size`) gives a per-paper cap. Evidence shows MMR buys diversity at a real relevance cost (about 20–25% nDCG@10 in one scientific-literature study). Use it only for broad, survey-style questions, and prefer per-paper caps or quotas for "which papers…" queries.

### Cited Findings
- Qdrant MMR is available from **v1.15.0**:
  - Formula: argmax[λ·sim(D,Q) − (1−λ)·max sim(D, selected)], where λ = 1 − `diversity`.
  - `diversity` runs from 0 (pure relevance) to 1 (pure diversity).
  - `candidates_limit` sets the size of the preselected pool (100 in the docs example).
  - Caveat: results are returned in MMR selection order, and the scores shown are similarity to the query, so the output is not sorted by score.
  - Source: [Qdrant Search Relevance docs](https://qdrant.tech/documentation/search/search-relevance/)
- Qdrant Groups API: `group_by` on a payload field such as `document_id`, `group_size` for the maximum points per group, and `limit` for the number of groups. `group_size` is best effort. If the field is an array, a point can join several groups. `with_lookup` attaches the per-document record from another collection — [Qdrant Search docs](https://qdrant.tech/documentation/search/search/)
- On TREC-COVID scientific literature, MMR reranking increased intra-list diversity by 23.8–24.5% at a **20.4–25.4% nDCG@10 cost** — [arXiv:2604.13728](https://arxiv.org/abs/2604.13728) (preprint)
- Context-bubble construction combines structure awareness with diversity constraints under a token budget, specifically to counter duplication and over-retrieval — [arXiv:2601.10681](https://arxiv.org/abs/2601.10681) (preprint)
- [foundational, 1998] The original MMR paper is linked from the Qdrant docs — [Carbonell & Goldstein](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf)

### Inferences
- Route by query type:
  - Specific or single-paper questions: no diversity.
  - Broad, comparative or survey questions ("what approaches exist for X"): use the groups query (e.g. `group_by=paper_id`, `group_size=2`, `limit=8`) or a post-rerank per-paper cap. Use MMR with low diversity (0.1–0.3) only if near-duplicate chunks remain.
- Prefer applying diversity *after* reranking: rerank about 50 candidates, then greedily pick with a per-paper cap. Applying MMR on dense similarity before reranking removes candidates that the reranker would have ranked highly.
- MMR uses vector similarity only. With hybrid prefetches it applies to one vector space, so the BM25 signal is not considered in the diversity term. This is an inference from the docs' description of MMR as a parameter of a nearest query.

### Gaps
- I could not confirm whether Qdrant's MMR can be the final stage over fused (RRF) prefetch results, or whether it only works as a nearest-neighbor query with its own candidate pool. Check the API reference.
- I found no evidence specific to scientific QA on the answer-quality effect (as opposed to nDCG) of per-document caps.

---

## 5. Metadata filtering, self-query, and filtered HNSW behavior

### Takeaway
Qdrant's filterable HNSW plus payload indexes handle most filters. A query planner chooses between full scan, payload-index retrieval, filterable HNSW and ACORN based on estimated cardinality. ACORN (v1.16+) fixes recall loss under restrictive multi-condition filters at about 2–10× cost. For a corpus of 1,000 papers, *soft* scoping (boosting) is safer than hard LLM-generated filters.

### Cited Findings
- You should create a payload index on every filtered field.
- Query planning is per segment and heuristic, and it can change between releases:
  - Full scan below a threshold.
  - Payload-index retrieval when the estimated filtered cardinality is low.
  - Filterable HNSW when cardinality is high.
  - **ACORN when selectivity is low but cardinality is still high.**
- Source: [Qdrant Search docs, Query Planning](https://qdrant.tech/documentation/search/search/)
- ACORN (v1.16.0, based on ACORN-1, arXiv:2403.04871):
  - It explores second-hop neighbors when first-hop neighbors are filtered out.
  - It is disabled by default. Its selectivity threshold parameter defaults to 0.4.
  - It is "significantly slower (approximately 2-10x in typical scenarios) but improves recall for restrictive filters".
  - Source: [Qdrant Search docs](https://qdrant.tech/documentation/search/search/); [Qdrant ACORN article](https://qdrant.tech/articles/filtered-vector-search-acorn/)
- `exact=true` bypasses HNSW for a full scan, which is viable for small filtered sets — [Qdrant Search docs](https://qdrant.tech/documentation/search/search/)
- In "When More Documents Hurt RAG" (MASDR-RAG), "domain scoping is the load-bearing component". **Hard partitioning was unsafe; training-free soft scoping is safe when the scope structure is real.** The authors recommend "soft-scope first, then perform a single synthesis call" — [arXiv:2606.11350](https://arxiv.org/abs/2606.11350) (preprint)
- Soft boosting can be done in Qdrant with formula queries, e.g. a multiplicative boost when a payload condition matches, or a decay on year — [Qdrant Search Relevance docs](https://qdrant.tech/documentation/search/search-relevance/)

### Inferences
- With roughly 100k chunks, most filters (by paper, year, category, chunk type) will use the payload index or filterable HNSW without trouble. Enable ACORN only if you combine several selective filters and observe recall loss; test with `exact=true` as ground truth.
- For self-query (LLM-extracted filters):
  - Use hard filters only for explicit constraints, such as "in paper X", "after 2024", or "tables only".
  - Use soft formula boosts for inferred topical scope.
  - Log and fall back to unfiltered search when a filtered query returns too few results.
- Filter on `chunk_type` (text/table/figure) for queries that ask for numbers or results. Otherwise let table chunks compete normally.

### Gaps
- I found no 2025–2026 benchmark of LLM self-query filter extraction accuracy on scientific corpora.
- I have no published latency numbers for ACORN at this corpus scale.

---

## 6. Late interaction (ColBERT / multivector in Qdrant) as retrieval or rerank stage

### Takeaway
Qdrant stores multivectors natively, with the MaxSim comparator. The recommended pattern is to use them as a *rerank* stage over hybrid prefetch results, with HNSW disabled (`m=0`) on the multivector field. Late interaction is cheaper than a cross-encoder and usually better than single-vector dense. However, with a strong 4B dense embedder plus a cross-encoder, any additional gain on arXiv QA is unproven, and storage cost is roughly one vector per token.

### Cited Findings
- Qdrant's official tutorial pipeline:
  - Hybrid retrieval (dense + BM25), then reranking with late-interaction embeddings (`answerdotai/answerai-colbert-small-v1`, 96-d per token).
  - The multivector config uses `comparator: max_sim`, and **`hnsw_config: {m: 0}` disables HNSW** because the vectors are only used for reranking.
  - Source: [Qdrant Hybrid Search with Reranking tutorial](https://qdrant.tech/documentation/tutorials-basics/reranking-hybrid-search/)
- "Balancing the Blend" (Infinity DB team) identified **tensor-based re-ranking fusion** as "a high-efficacy alternative to mainstream fusion methods, offering the semantic power of tensor search at a fraction of the computational and memory cost" — [arXiv:2508.01405](https://arxiv.org/abs/2508.01405) (from a database vendor's team, so treat it as a partly vendor claim)
- In biomedical RAG, ModernBERT retrieval followed by ColBERTv2 reranking improved Recall@3 by up to 4.2 points — [arXiv:2510.04757](https://arxiv.org/abs/2510.04757) (fine-tuned on PubMedQA)
- PLAID reproducibility study: ColBERTv2 as a reranker over BM25 gives a better efficiency/effectiveness trade-off at low latency. It cannot reach exhaustive-ColBERT effectiveness because of BM25's recall limits, but pulling in neighbors of top documents closes the gap — [arXiv:2404.14989](https://arxiv.org/abs/2404.14989) (2024)
- [foundational] ColBERTv2 residual compression cuts the space footprint by 6–10× — [arXiv:2112.01488](https://arxiv.org/abs/2112.01488). Lossless token pruning keeps ColBERT performance with about 30% of the tokens — [arXiv:2504.12778](https://arxiv.org/abs/2504.12778)
- MICE (2026) is a minimal-interaction cross-encoder that retains most cross-encoder quality with up to 2.5× fewer FLOPs. MICE-P reaches late-interaction throughput with cross-encoder effectiveness — [arXiv:2602.16299](https://arxiv.org/abs/2602.16299); [arXiv:2610.31932](https://arxiv.org/abs/2610.31932) (preprints; not packaged for Qdrant)
- In "Beyond the Reranker", a strong cross-encoder reranker "accounts for most of the pipeline's quality" on QASPER and the heterogeneous corpus — [arXiv:2606.28367](https://arxiv.org/abs/2606.28367)

### Inferences
- Rough storage cost for this corpus: about 100k chunks × ~400 tokens × 96-d (or 128-d) float32 is about 15–20 GB uncompressed. This is manageable locally, especially with quantization, but it is not trivial.
- Options in order of likely value per effort:
  1. A local cross-encoder reranker (e.g. a Qwen3-Reranker or bge-reranker class model) over the top 50–100 fused candidates. This is the best-evidenced option.
  2. A ColBERT multivector rerank inside Qdrant (a single query; no extra service). Good when GPU budget for a cross-encoder is limited.
  3. Both, in sequence: ColBERT prunes to about 30, then the cross-encoder picks the final set.
- Check domain fit. MS MARCO-only rerankers have hurt scientific precision (SciRet).

### Gaps
- I found no 2025–2026 study comparing ColBERT rerank vs cross-encoder rerank on QASPER or arXiv QA under the same first stage.
- I have no measured latency for Qdrant MaxSim rerank over about 100 candidates with ~512-token chunks.

---

## 7. 2025–2026 benchmark studies comparing retrieval configurations for scientific-paper QA

### Takeaway
The most directly relevant studies are "Upgrade the Retriever First" (Qasper, qwen3-embedding, hybrid, pre-registered), "Beyond the Reranker" (QASPER + mixed formats), SciRet (CORD-19 scaling) and the SciFact/Qdrant fusion study. Their consensus: a better retriever plus a strong reranker dominates. Section-path prefixes are a cheap strong baseline. Untuned RRF leaves gains on the table. Most add-ons (fusion variants, hierarchical summaries, graph expansion, late chunking) give no reliable gain once a good reranker is in place.

### Cited Findings
- **Upgrade the Retriever First** (arXiv:2603.23533; pre-registered; Qasper + FreshStack; eight retrievers including qwen3-embedding and a reranker):
  - "Upgrade the retriever first, chunk at headers, and enrich mainly for lexical retrieval."
  - Under BM25, LLM enrichment gains +8.7, but under qwen3-embedding + reranker the gain is within equivalence margins.
  - Contextual retrieval costs 5.8–8.7× the input tokens for an equivalent effect.
  - The free section-path prefix under a strong retriever beats hybrid enrichment by 3.4–6.3 points.
  - Late chunking lowers Qasper recall.
  - Source: [arXiv:2603.23533](https://arxiv.org/abs/2603.23533)
- **Beyond the Reranker** (HetDocQA + MuSiQue + QASPER; bootstrap CIs and multiple-comparison correction):
  - Beyond the cross-encoder, only query expansion and a per-source calibrated corrector (SSCC) gave reliable gains. SSCC helped only on heterogeneous data.
  - Rank fusion, routing, hierarchical summarization and graph expansion gave no reliable gain.
  - Source: [arXiv:2606.28367](https://arxiv.org/abs/2606.28367)
- **SciRet** (CORD-19; 1K/5K/15K papers):
  - Pipeline: sentence-window chunking, BM25, BGE-M3 dense, RRF.
  - Hybrid was more robust than either single retriever (Recall@10 = 1.0 at 1K and 15K).
  - The MS MARCO cross-encoder *reduced* precision.
  - Caveat: the authors used pseudo-labels from the hybrid system, which biases the results toward hybrid.
  - Source: [arXiv:2608.03860](https://arxiv.org/abs/2608.03860)
- **SciFact + Qdrant fusion tuning**: tuned rank-score mix 0.753 nDCG@10 vs dense 0.742 vs equal RRF 0.707 — [arXiv:2609.22770](https://arxiv.org/abs/2609.22770)
- **TREC-COVID**: RRF 0.828 nDCG@10, +6.1% over dense; MMR cost 20–25% nDCG for about 24% more diversity — [arXiv:2604.13728](https://arxiv.org/abs/2604.13728)
- Chunk size in a 2025 domain-specific benchmark of 90 chunker–model combinations: moderate sizes of 256–512 tokens are optimal — [Stäbler et al., DLR 2025](https://elib.dlr.de/221921/1/COINS_CAMERA_READY_IEEE_APPROVED.pdf)

### Inferences
- The current stack (qwen3-embedding-4B, BM25, section-aware ≤512-token chunks) already matches what the best-controlled Qasper study recommends. The highest-value next steps are:
  - A domain-appropriate reranker.
  - Fusion that is tuned or verified against dense-only.
  - A narrow, document-ordered final context.
- More pipeline complexity (graph expansion, RAPTOR-style summaries, per-query routing) is not supported by the 2026 controlled evidence once a reranker is present.

### Gaps
- I found no 2025–2026 LitSearch- or SciQA-specific retrieval-configuration benchmark in this session's searches. These datasets may have results I did not surface.
- Most 2026 items are unreviewed preprints with a single evaluation setting. Effect sizes should be re-measured on an in-house arXiv QA set.
