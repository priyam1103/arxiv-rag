# Reranking for Local RAG Pipelines (single RTX 3060 12 GB, late 2026)

Context for the report writer: the target box already holds gemma4:12b (~8 GB) + qwen3-embedding:4b (~2.5–3.4 GB) = ~10.5–11.4 GB of the 3060's 12 GB, leaving roughly 0.6–1.5 GB of headroom (arithmetic from the brief, not a measurement). Workload: rerank 20–50 hybrid-search candidates per question over arXiv chunks of 512 tokens or less, including table and figure-caption chunks.

Vendor caveat that applies throughout: nearly every benchmark table below comes from a vendor that has its own model in it (Qwen, Jina, Mixedbread). Scores from different vendors' tables are not on one scale, because the first-stage retriever, the candidate depth and the dataset subsets differ ([reranker.uk](https://reranker.uk/guides/compare-rerankers)).

## Current best open cross-encoder / LLM-style rerankers (sizes, licenses, benchmarks)

### Takeaway
Of the open rerankers, Qwen3-Reranker-4B (Apache 2.0) has the most consistent quality lead. On a 12 GB card already holding gemma4:12b, though, the realistic choices are the ~0.6B class: Qwen3-Reranker-0.6B, bge-reranker-v2-m3, mxbai-rerank-base-v2, and jina-reranker-v3/v3.5 (non-commercial license). The largest 2025–2026 additions are Jina's listwise v3 (Sep 2025) and v3.5 (Jul 2026). In Jina's own run, v3.5 at 0.6B scores about the same as 1.5B–4B models on BEIR.

### Cited Findings
**Model facts (size / license)**
- Qwen3-Reranker comes in 0.6B (28 layers), 4B (36 layers) and 8B (36 layers), all with 32K context and instruction-aware input — [Qwen3-Reranker-0.6B card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). All three are Apache 2.0, with exact parameter counts of 596M, 4.0B and 8.2B — [recal (Aug 2026)](https://www.recal.so/blog/best-local-reranker-models-2026)
- bge-reranker-v2-m3: 568M, Apache 2.0, ~18.9M HF downloads, the most-used open reranker — [recal](https://www.recal.so/blog/best-local-reranker-models-2026). Note that one aggregator lists it as "MIT" ([llms.blog](https://www.llms.blog/posts/reranking-engines-in-production-rag-comparing-bge-reranker-qwen3-reranker-cohere-rerank-jina-colbert-and-flashrank-architecture-latency-quality-and-self-hosted-economics)), so check the card.
- bge-reranker-v2-gemma: 2.5B LLM-based, Apache 2.0 — [recal](https://www.recal.so/blog/best-local-reranker-models-2026). This contradicts llms.blog, which calls it "9B Gemma" ([llms.blog](https://www.llms.blog/posts/reranking-engines-in-production-rag-comparing-bge-reranker-qwen3-reranker-cohere-rerank-jina-colbert-and-flashrank-architecture-latency-quality-and-self-hosted-economics)). The recal figure comes from safetensors metadata and is the more credible one.
- A "bge-reranker-v2.5-gemma…" model appears on Jina's BEIR Pareto chart, but I did not verify its size, license or release date — [jina.ai v3 page](https://jina.ai/models/jina-reranker-v3/)
- ms-marco-MiniLM-L6-v2: 22.7M, Apache 2.0, English-only, ~86.8M downloads. bge-reranker-base: 278M, MIT — [recal](https://www.recal.so/blog/best-local-reranker-models-2026)
- mxbai-rerank-base-v2: 494M (0.5B). mxbai-rerank-large-v2 (a.k.a. ProRank-1.5B): HF lists it as "2B params". Both are Apache 2.0, Qwen2-based, have sentence-transformers and TEI tags, and support 100+ languages and code — [mxbai-rerank-large-v2 card](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2); [recal](https://www.recal.so/blog/best-local-reranker-models-2026)
- jina-reranker-v2-base-multilingual: 278M, **CC BY-NC 4.0** (no commercial use) — [recal](https://www.recal.so/blog/best-local-reranker-models-2026)
- jina-reranker-v3: 597M, built on Qwen3-0.6B, listwise "last but not late" interaction, 131K context, **CC BY-NC 4.0**, released 2025-10-01, with GGUF and MLX builds — [jina.ai](https://jina.ai/models/jina-reranker-v3/)
- jina-reranker-v3.5 (arXiv 2607.18152, Jul 2026): 0.6B, built on Qwen3-0.6B with hybrid sliding-window/global attention, and ranks a whole list of documents in one forward pass. **CC BY-NC 4.0**. GGUF and MLX builds exist. It runs through `transformers` with `trust_remote_code` via `model.rerank(query, docs)` — [HF card](https://huggingface.co/jinaai/jina-reranker-v3.5)
- GTE rerankers: 149M (English) and 306M (70+ languages), Apache 2.0. Alibaba publishes their results only as a chart. hs-rerank-1 (Hindsight): 114M, MIT, int8 ONNX for CPU, results published only as an image — [reranker.uk](https://reranker.uk/guides/compare-rerankers)
- ZeroEntropy (zerank-2) joined Notion and shut its API down on 4 Sep 2026 — [reranker.uk](https://reranker.uk/guides/compare-rerankers)

**Benchmarks: Qwen's run** (vendor-reported, reranking the top-100 from Qwen3-Embedding-0.6B) — [Qwen3-Reranker card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B); [GitHub](https://github.com/QwenLM/Qwen3-Embedding)

| Model | MTEB-R | CMTEB-R | MMTEB-R | MLDR | MTEB-Code | FollowIR |
|---|---|---|---|---|---|---|
| bge-reranker-v2-m3 (0.6B) | 57.03 | 72.16 | 58.36 | 59.51 | 41.38 | -0.01 |
| Qwen3-Reranker-0.6B | 65.80 | 71.31 | 66.36 | 67.28 | 73.42 | 5.41 |
| Qwen3-Reranker-4B | 69.76 | 75.94 | 72.74 | 69.97 | 81.20 | 14.84 |
| Qwen3-Reranker-8B | 69.02 | 77.45 | 72.94 | 70.19 | 81.22 | 8.05 |

- In Qwen's own run, 8B is not clearly better than 4B: it is behind on English MTEB-R and only ahead on Chinese — [reranker.uk](https://reranker.uk/guides/compare-rerankers)

**Benchmarks: Jina's 2026 unified run** (vendor-reported nDCG@10, reranking the top-100 from jina-embeddings-v5-text-small) — [jina-reranker-v3.5 card](https://huggingface.co/jinaai/jina-reranker-v3.5)

| Model | Size | BEIR | MIRACL | RTEB | Struct-IR |
|---|---|---|---|---|---|
| jina-reranker-v3.5 | 0.6B | 63.20 | 74.11 | 70.95 | 48.3 |
| jina-reranker-v3 | 0.6B | 62.10 | 72.20 | 68.01 | 38.7 |
| Qwen3-Reranker-4B | 4.0B | 62.28 | 76.56 | 77.68 | 55.6 |
| Qwen3-Reranker-0.6B | 0.6B | 56.94 | 67.12 | 68.41 | 41.9 |
| mxbai-rerank-large-v2 | 1.5B | 62.45 | 69.65 | 70.81 | 43.0 |
| mxbai-rerank-base-v2 | 0.5B | 59.58 | 64.90 | 61.44 | 30.4 |

- Struct-IR (structured data, relevant to table chunks) and RTEB (professional domains): Qwen3-Reranker-4B leads clearly. On plain BEIR the top three are within about a point of each other — [reranker.uk](https://reranker.uk/guides/compare-rerankers)
- Jina says v3 scores 61.94 BEIR nDCG@10, beating mxbai-rerank-large (61.44) with 2.5× fewer parameters and bge-reranker-v2-m3 by 5.43% — [jina.ai](https://jina.ai/models/jina-reranker-v3/) (vendor)
- Mixedbread's own table: large-v2 scores 57.49 BEIR avg with 0.89 s latency; base-v2 scores 55.57 with 0.67 s; both latencies on an A100. Different protocol from Jina's, so the numbers are not comparable — [mxbai card](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2)
- Third-party run by AIMultiple (protocol details not visible in the excerpt): nDCG@10 is 0.829 for Qwen3-4B, 0.816 for bge-v2-m3 and 0.798 for Qwen3-0.6B. Hit@1 rises by +0.15, +0.147 and +0.11 respectively — [aimultiple](https://aimultiple.com/rerankers). So bge-v2-m3 roughly matched Qwen3-0.6B or beat it here, unlike in Qwen's table.

**BRIGHT (reasoning-intensive retrieval)**
- BRIGHT leaderboard: ReasonIR + Rank-R1-32B scores 38.8 (entry dated May 2025) — [BRIGHT](https://brightbenchmark.github.io/)
- Rank1-7B (a reasoning reranker) averages 27.5 nDCG@10 on BRIGHT, against 17.5 without reasoning. Another 2025 study found non-reasoning variants won by about 3 points from 1.5B to 7B — [Splunk summary](https://www.splunk.com/en_us/blog/artificial-intelligence/reranker-models.html); see also [OpenReview "Why CoT falls short"](https://openreview.net/forum?id=txmqENuRcc)
- ERank-4B reports 38.7 nDCG@10 on BRIGHT (author-reported) — [HF papers snippet](https://huggingface.co/papers?q=base%20reranker); ReasonRank reranks the ReasonIR top-100 — [ReasonRank](https://arxiv.org/html/2508.07050v3)

### Inferences
- Most arXiv-QA questions are factoid or locate-the-passage questions, not BRIGHT-style reasoning queries. BEIR/MTEB-R and Struct-IR are the more relevant signals, and Struct-IR matters for the table chunks.
- If the project is or may become commercial, the Jina models are out (CC BY-NC). The Apache-licensed shortlist is then Qwen3-Reranker-0.6B, bge-reranker-v2-m3, mxbai-rerank-base-v2/large-v2, and Qwen3-Reranker-4B if memory allows.
- The vendor tables disagree on Qwen3-0.6B vs bge-v2-m3: Qwen's table shows a big Qwen lead, while AIMultiple shows near-parity. That disagreement is itself the argument for a small in-domain eval (30–50 labeled arXiv questions).

### Gaps
- I did not retrieve a live MTEB/RTEB reranking leaderboard snapshot, so I cannot quote an independent leaderboard ranking as of Dec 2026.
- I could not verify bge-reranker-v2.5-gemma, a "newer BGE" model, from a primary source.
- I found no SciDocs/SciFact-specific scores per reranker for arXiv-like content, and no reranker evals specifically on table or figure-caption chunks beyond Jina's Struct-IR.
- I could not confirm current details for gte-reranker-modernbert scores (published as a chart only).

## LLM-as-reranker (local 12B listwise/pointwise) vs cross-encoders

### Takeaway
LLM listwise rerankers can reach the highest effectiveness, but at large compute cost. On strong first-stage results, cross-encoders stay competitive, and small fine-tuned cross-encoders can beat much larger LLM rerankers. For a 3060 already running gemma4:12b for generation, a 12B LLM reranking 20–50 chunks of 512 tokens means one extra 10–25K-token prefill per question. A dedicated ~0.6B reranker is almost certainly the better trade.

### Cited Findings
- On strong retrievers, "traditional cross-encoders remain very competitive" with GPT-4 zero-shot reranking. Out of domain, both model type and rerank depth matter — [Déjean et al., arXiv 2403.10407](https://arxiv.org/abs/2403.10407)
- In a 2025 empirical study, listwise approaches (Zephyr-7B: 74.22 DL19; ListT5-3B: 71.80 DL19) "achieve the highest effectiveness but at significant computational cost". Smaller in-context models like InContext-Mistral-7B (59.2 DL19) "falter due to context constraints" — [arXiv 2508.16757](https://arxiv.org/html/2508.16757v1)
- Medical-procedure reranking, 2026: a 109M MedCPT cross-encoder fine-tuned with listwise loss scored 0.961 NDCG@3. It beat a prompt-optimized Qwen3-Reranker-4B by 2.6 pp NDCG@3 with 37× fewer parameters — [arXiv 2608.09650](https://arxiv.org/html/2608.09650v1)
- A FLOPs-based efficiency–effectiveness metric for LLM rerankers was proposed because the trade-off is usually ignored — [arXiv 2507.06223](https://arxiv.org/html/2507.06223v2)
- Rank-DistiLLM distills LLM rankings into cross-encoders to close the effectiveness gap — [arXiv 2405.07920](https://arxiv.org/html/2405.07920v3)
- Qwen3-Reranker and mxbai-v2 are themselves "LLM-style" rerankers: small decoder LMs fine-tuned for relevance scoring. They capture much of the LLM benefit at 0.6–1.5B — [recal](https://www.recal.so/blog/best-local-reranker-models-2026); [mxbai card](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2)

### Inferences
- With gemma4:12b, listwise reranking of 50 chunks × ~512 tokens is a ~25K-token prompt, plus permutation output that can be malformed. On a 3060 this probably adds several seconds per query and competes with answer generation for the same GPU. I found no measured number for this exact setup.
- A middle path would be pointwise yes/no scoring with gemma4 using logprobs. But it costs N forward passes, and Ollama's API is not designed for batched scoring, so a dedicated reranker dominates.

### Gaps
- I found no published latency measurement of a 12B LLM doing listwise reranking on an RTX 3060 or similar 12 GB consumer GPU.
- I found no study comparing a Gemma-family 12B local LLM reranker head-to-head with Qwen3-Reranker on scientific QA.

## ColBERT / late-interaction rerankers as an alternative

### Takeaway
Modern ColBERT models (GTE-ModernColBERT-v1 ~54.7 BEIR, ColBERT-Zero 55.4) are strong first-stage or reranking models and very cheap. But as rerankers they score well below 0.6B cross-encoders and listwise rerankers on BEIR. They fit best as a CPU-friendly fallback or as a retrieval upgrade, not as a quality-maximizing reranker.

### Cited Findings
- GTE-ModernColBERT-v1 scores 54.67 BEIR avg (SciFact 76.34, SCIDOCS 19.06). ColBERT-Zero scores 55.43 and is trained only on public data — [ColBERT-Zero card](https://huggingface.co/lightonai/ColBERT-Zero-supervised)
- Jina's BEIR Pareto chart places ColBERT-Zero, GTE-ModernColBERT-v1, jina-colbert-v2 and LFM2.5-ColBERT-350M below the 0.6B listwise and cross-encoder rerankers — [jina.ai](https://jina.ai/models/jina-reranker-v3/) (chart only; exact values not extracted)
- Reason-ModernColBERT (LightOn) is a reasoning-oriented ColBERT variant; PyLate is the library for training and running ColBERT models, including reranking — [Reason-ModernColBERT](https://huggingface.co/lightonai/Reason-ModernColBERT/discussions); [PyLate blog](https://blog.lighton.ai/blog-posts/pylate-flexible-training-and-retrieval-for-colbert-models-1)
- answerai-colbert-small-v1 is offered as a reranker ("reorders the top 50") on Superlinked's SIE — [Superlinked](https://superlinked.com/models/answerdotai-answerai-colbert-small-v1--score)

### Inferences
- Note that the BEIR numbers above are ColBERT used as a retriever over the full corpus. As a reranker over a hybrid pool, ColBERT mostly adds a token-level lexical-semantic signal that overlaps with the BM25+dense fusion already in place, so the expected gain is smaller than a cross-encoder's.
- answerai-colbert-small (~33M) runs comfortably on CPU, so it is a viable "zero-VRAM" option, but bge-reranker-base or MiniLM via FastEmbed is equally cheap.

### Gaps
- I found no head-to-head reranking-only (fixed pool) comparison of ColBERT vs cross-encoders with 2026 models.

## How much rerankers help (recall@k / nDCG / answer quality) and when they do not

### Takeaway
Reranking is usually the single largest retrieval-quality lever in a RAG pipeline. In a 2026 ablation that included QASPER (scientific papers), the cross-encoder reranker was the largest effect, and most other tricks added nothing once it was present. It cannot fix a candidate pool that lacks the answer, and on some datasets (e.g. SciFact) a small reranker made things slightly worse.

### Cited Findings
- "Beyond the Reranker" (arXiv 2606.28367, 2026) evaluated eight methods on HetDocQA (a mixed-format set including scientific PDFs and tables), with MuSiQue and QASPER as controls. Its pipeline was bge-m3 + jina-reranker-v3 + gpt-4.1-mini.
  - On HetDocQA, removing the reranker dropped nDCG@10 from 0.644 to 0.034, Success@10 from 0.87 to 0.08, and answer F1 by 30 points.
  - Once the reranker was present, HyDE-free pool expansion, RAPTOR-style hierarchy, graph expansion, routing and RRF fusion gave "no reliable gain". Only query expansion and a per-source calibration method helped.
  - Caveat: the near-zero no-reranker nDCG is partly an artifact of the authors' enlarged multi-source pool, as they note themselves. A preliminary check with bge-reranker-v2-m3 was also run.
  - [arXiv 2606.28367](https://arxiv.org/html/2606.28367v1)
- On text-and-table documents, reranker depth matters: performance reached 0.826 at 50 candidates and 0.888 at 100. Related work reports up to 28% nDCG@10 improvement from cross-encoder reranking at modest latency cost — [arXiv 2604.01733](https://arxiv.org/html/2604.01733v1)
- AIMultiple's benchmark: rerankers raised Hit@1 by +0.11 to +0.15 and Hit@10 by +0.08 to +0.10 over the first-stage results — [aimultiple](https://aimultiple.com/rerankers)
- Anecdotal (GitHub commenter, own BEIR runs with a small default reranker): FiQA +0.11 and NFCorpus +0.05 nDCG@10, but SciFact −0.009 — [ollama issue #3368](https://github.com/ollama/ollama/issues/3368)
- A reranker only reorders the pool it is given. If pool recall is 60%, even a perfect reranker fails 40% of the time, so measure pool recall first. Hybrid BM25 + vector retrieval fixes missing exact identifiers; a reranker fixes ordering — [recal](https://www.recal.so/blog/best-local-reranker-models-2026)
- On a domain-specific task, a prompt-optimized general reranker (Qwen3-Reranker-4B) lost to a small fine-tuned domain cross-encoder — [arXiv 2608.09650](https://arxiv.org/html/2608.09650v1)

### Inferences
- For arXiv QA with 20–50 hybrid candidates, expect the reranker to matter most for top-3 to top-5 precision, i.e. what actually reaches gemma4's context. Measure recall@50 of the hybrid pool first. If it is low, widen k or fix chunking before upgrading the reranker.
- SciFact is the most arXiv-like BEIR set, and small rerankers sometimes hurt there. That is another reason to A/B test on in-domain questions.

### Gaps
- I found no study specifically on reranking table and figure-caption chunks from arXiv papers, beyond the Struct-IR and text-table benchmarks above.
- I did not read the full numeric QASPER rows from 2606.28367 (only the HetDocQA ablation).

## Can Ollama serve rerankers natively (late 2026)? Simplest local serving path

### Takeaway
No. As of Dec 2026, Ollama still has no rerank endpoint. Issue #3368 has been open since March 2024, a community PR (#7219) was never merged, and the Ollama API docs do not mention reranking. The simplest paths are:
1. In-process `sentence-transformers` `CrossEncoder`, or FastEmbed `TextCrossEncoder` for ONNX/CPU.
2. `llama-server --reranking` (llama.cpp) with a Qwen3-Reranker or bge GGUF, which exposes a Cohere/Jina-style `/v1/rerank`.
3. TEI, Infinity or vLLM as a separate server.

### Cited Findings
- Ollama issue #3368 "Reranking models" is still **Open**, with comments as recent as June and Dec 2026. A community PR #7219 implementing reranking (routes.go/server.go) was submitted but not merged. A maintainer-side commenter (June 2026) said "there are bigger issues that take priority" — [GitHub #3368](https://github.com/ollama/ollama/issues/3368)
- "Ollama has no rerank endpoint … 113 comments and 381 reactions as of October 2026 … no merged pull request, and the current API docs do not mention reranking" — [ollamaherd guide](https://ollamaherd.com/guides/ollama-rerank)
- Community "rerankers" exist on ollama.com, e.g. xitao/bge-reranker-v2-m3 (32.1K pulls, tagged *embedding*) and awenleven/Qwen3-Reranker-4B. They load as embedding or chat models, not as true rerank endpoints — [ollama.com search](https://ollama.com/search?q=rerank). One user-published model, AuditAid/Qwen3_Reranker:0.6B_Q8, claims a workaround — [#3368 comment](https://github.com/ollama/ollama/issues/3368). Unverified.
- llama.cpp merged Qwen3 reranker support (this needs a reconverted GGUF) — [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1nqd3fo/llamacpp_now_supports_qwen3_reranker/). `llama-server --reranking` exposes `POST /v1/rerank` — [llama-server reranker doc](https://gitee.com/fb4213/gbrain/blob/master/docs/ai-providers/llama-server-reranker.md). Some third-party Qwen3-Reranker GGUFs do not work, so use ggml-org's builds — [HF discussion](https://huggingface.co/Mungert/Qwen3-Reranker-4B-GGUF/discussions/1); [ggml-org Q8_0 GGUF link via #3368](https://github.com/ollama/ollama/issues/3368)
- sentence-transformers `CrossEncoder("mixedbread-ai/mxbai-rerank-large-v2")` works directly, with `.predict(pairs)` and `.rank(query, docs)` — [mxbai card](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2). For Qwen3-Reranker, a sequence-classification conversion for CrossEncoder/TEI-style use exists at tomaarsen/Qwen3-Reranker-0.6B-seq-cls — [HF](https://huggingface.co/tomaarsen/Qwen3-Reranker-0.6B-seq-cls). vLLM supports reranker "score" pooling — [vLLM docs](https://docs.vllm.ai/en/v0.14.0/examples/pooling/score/)
- FastEmbed-backed reranking (as used by Ollama Herd's `/v1/rerank`) offers ms-marco-MiniLM-L-6-v2 (80 MB, the default), MiniLM-L-12 (120 MB), jina-reranker-v1-tiny/turbo-en (130/150 MB), bge-reranker-base (1.04 GB) and jina-reranker-v2-base-multilingual (1.11 GB) — [ollamaherd](https://ollamaherd.com/guides/ollama-rerank)
- jina-reranker-v3.5 runs via `transformers` (`trust_remote_code=True`, `model.rerank`) and has GGUF/MLX builds — [HF card](https://huggingface.co/jinaai/jina-reranker-v3.5)
- TEI (text-embeddings-inference) serves cross-encoder rerankers. mxbai-rerank-v2 is tagged TEI-compatible — [Spheron TEI guide](https://www.spheron.network/blog/self-host-embedding-reranker-tei-gpu-cloud/); [mxbai card](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2)

### Inferences
- For a Python RAG app, the least-moving-parts option is in-process `sentence-transformers` CrossEncoder: bge-reranker-v2-m3 or mxbai-rerank-base-v2 directly, Qwen3-Reranker-0.6B via the seq-cls conversion or the official transformers snippet. A llama-server sidecar on a different port is the cleanest option if you want GGUF quantization and an HTTP API next to Ollama.

### Gaps
- I did not verify FastEmbed's late-2026 reranker list directly from its docs (it comes via Ollama Herd), nor TEI/Infinity's current support for Qwen3-Reranker's native format.

## VRAM coexistence and measured latency on modest hardware

### Takeaway
After gemma4:12b plus qwen3-embedding:4b, only about 1 GB is free. That fits a quantized ~0.6B reranker (Q8 GGUF of Qwen3-Reranker-0.6B, or an fp16 MiniLM/bge-base), but not Qwen3-Reranker-4B (~8 GB). Plausible strategies:
1. A 0.6B reranker in Q8/fp16 on GPU with a small batch.
2. CPU reranking (MiniLM, bge-base or hs-rerank-1 via ONNX/FastEmbed). Fine for 20–50 short chunks with a small model; slow with 0.6B models.
3. Swap models: rerank first, then let Ollama load gemma. This costs load time on every query.

Published latencies vary widely by hardware and harness.

### Cited Findings
- Approximate VRAM: Qwen3-Reranker-0.6B ~2 GB, Qwen3-Reranker-4B ~8 GB, bge-reranker-v2-m3 ~2.5 GB — [Spheron (Apr 2026)](https://www.spheron.network/blog/self-host-embedding-reranker-tei-gpu-cloud/)
- An official ggml-org Q8_0 GGUF of Qwen3-Reranker-0.6B exists (weights ≈0.6 GB at 8-bit; this size is my inference from 0.6B params × 1 byte) — [link in #3368](https://github.com/ollama/ollama/issues/3368)
- For 4B/8B on laptops, "quantization is close to mandatory" — [recal](https://www.recal.so/blog/best-local-reranker-models-2026)
- GPU latency per query reranking 100 candidates (AIMultiple; GPU model not shown in excerpt):

  | Model | Mean | P95 |
  |---|---|---|
  | jina-reranker-v3 | 167 ms | 310 ms |
  | bge-reranker-base | 176 ms | 278 ms |
  | Qwen3-Reranker-0.6B | 445 ms | 775 ms |
  | bge-reranker-v2-m3 | 527 ms | 800 ms |
  | Qwen3-Reranker-4B | 1079 ms | 1654 ms |

  — [aimultiple](https://aimultiple.com/rerankers)
- Apple M5 Max with MLX Q4, 100 candidates: BGE reranker v2 (large) 84 ms median (p99 142 ms); Qwen3-Reranker-4B 312 ms (p99 478 ms) — [contracollective (Jun 2026)](https://contracollective.com/blog/bge-reranker-v2-vs-cohere-rerank-3-vs-qwen3-reranker-m5-max-mlx-2026)
- L40S, batch 32, 512-token pairs: MiniLM-L12 ~4 ms/pair; bge-v2-m3 ~12 ms/pair (~1.2 s per 100); Qwen3-Reranker-8B ~38 ms/pair — [llms.blog](https://www.llms.blog/posts/reranking-engines-in-production-rag-comparing-bge-reranker-qwen3-reranker-cohere-rerank-jina-colbert-and-flashrank-architecture-latency-quality-and-self-hosted-economics). Low-confidence aggregator: it also claims "BEIR avg ~71.5" for bge-v2-m3 and a 9B gemma reranker, both inconsistent with primary sources.
- bge-reranker-v2-m3 on-GPU p50 is 0.018 s per decision (single pair), p95 0.043 s — [Benchmark Heaven](https://benchmarkheaven.com/jev-models/bge-reranker-v2-m3)
- On-device worst case: selecting top-5 of 20 with a 0.6B cross-encoder took 5,754 ms and 1,184 MB peak memory on a Mac Mini (baseline before the paper's optimization) — [arXiv 2510.15620](https://arxiv.org/html/2510.15620v2)
- jina-reranker-v3.5 is 1.22–1.56× faster than v3 for listwise inference (A100, FlashAttention-2) — [HF card](https://huggingface.co/jinaai/jina-reranker-v3.5) (vendor)
- Ollama Herd recommends starting with the 80 MB MiniLM default and moving up only when measured, because "a reranker runs over every candidate on every query" — [ollamaherd](https://ollamaherd.com/guides/ollama-rerank)

### Inferences
- Scaling the 100-candidate figures linearly to 20–50 candidates of ≤512 tokens, a 0.6B reranker on a 3060 should land around 100–300 ms per query. That is small next to gemma4:12b generation time. This is an estimate, not a measurement.
- Recommended trial order for this box:
  1. Qwen3-Reranker-0.6B (Q8 GGUF via llama-server, or fp16 via transformers) or bge-reranker-v2-m3 fp16 on GPU (~1–2.5 GB). Lowering gemma4's context or KV cache, or `OLLAMA_MAX_LOADED_MODELS`, may be needed to free headroom.
  2. If VRAM OOMs, run bge-reranker-base or MiniLM on CPU via FastEmbed.
  3. Try jina-reranker-v3.5 only for non-commercial research use.
  4. Qwen3-Reranker-4B is feasible only with model swapping: unload gemma during the rerank step, which costs several seconds of reload per query.
- Cap rerank input at ~512 tokens per chunk to keep batch memory predictable. The chunks already fit this cap.

### Gaps
- I found no measured reranker latency specifically on an RTX 3060, nor measured VRAM for Qwen3-Reranker GGUF quantizations at batch 20–50.
- I found no data on the quality loss from Q4/Q8 quantization of Qwen3-Reranker.
