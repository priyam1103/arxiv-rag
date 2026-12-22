# Multimodal RAG for scientific figures and tables at query time (as of Dec 2026)

Context: local arXiv RAG. Figures are stored as PNG crops with caption + mention sentences embedded as text chunks (image path in payload). Tables are stored as Markdown chunks. The answering model is gemma4:12b via Ollama on an RTX 3060 (12 GB) and can read images.

Research budget note: about 15 tool calls. Several numbers below come from aggregators or secondary write-ups and are flagged as such. Benchmark numbers are vendor-reported unless stated otherwise.

## Pattern A: retrieve figure chunks by caption text, then pass the image to a VLM at answer time (how accurate are 2025-2026 open VLMs on scientific charts?)

### Takeaway
Gemma 4 12B is a strong small open VLM on paper (MMMU-Pro 69.1%, MATH-Vision 79.7%, vendor-reported). Scientific-chart *reasoning* is still the weak spot for all models. On CharXiv the original human baseline is 80.5%. Small open models of the Qwen3-VL-4B/8B class score around 50-55% on CharXiv reasoning (secondary source). Models lean on printed numbers and labels rather than estimating values visually. Passing the image helps on figure questions, but expect errors on exact value reading. Use the highest visual token budget for charts.

### Cited Findings
- Gemma 4 12B ("12B Unified") is encoder-free. It projects raw image patches straight into the LLM embedding space through lightweight linear layers ("eliminates these encoders entirely"). It has 11.95B params and a 256K context, and handles text, image and audio. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Vendor-reported vision scores for Gemma 4 12B: MMMU-Pro 69.1%, MATH-Vision 79.7%, OmniDocBench 1.5 edit distance 0.164 (lower is better), MedXPertQA MM 48.7%. For comparison, Gemma 4 31B scores 76.9% on MMMU-Pro, Gemma 4 E4B 52.6% and Gemma 3 27B 49.7%. The card reports no CharXiv or ChartQA number for Gemma 4. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Gemma 4 supports a configurable visual token budget per image: **70, 140, 280, 560, 1120** tokens. Google recommends higher budgets for "OCR, document parsing, or reading small text" and lower budgets for classification and captioning. Best practice is to place the image **before** the text in the prompt. Recommended sampling is temperature 1.0, top_p 0.95, top_k 64. Thinking mode is enabled with a `<|think|>` token in the system prompt. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- The card lists "chart comprehension" among Gemma 4's image capabilities, but gives no chart-specific benchmark. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Hardware (practitioner video, not verified): Gemma 4 12B "peaks around 9GB of VRAM" in a test across 43 GPUs. — [YouTube: Gemma 4: What GPU Do You Need?](https://www.youtube.com/watch?v=4Y6MKSa_trk) (search snippet only)
- About CharXiv: 2,323 real charts from arXiv papers, with descriptive and reasoning questions. In the original paper, GPT-4o scored 47.1% on reasoning, the best open model of that time (InternVL Chat V1.5) 29.2%, and humans 80.5%. — [CharXiv project page](https://princeton-nlp.github.io/CharXiv/)
- Qwen3-VL 4B/8B CharXiv (RQ) scores appear in a community benchmark gist as values such as 50.3 and 53.0, but the gist's column mapping is ambiguous. Treat this as approximate: roughly 50-55% reasoning for 4B-8B instruct models. The official Qwen3-VL-8B model card shows its scores only as an image. — [Qwen3-VL benchmark gist](https://gist.github.com/karminski/aa56b5b73e2f3070a7530dfe11c2ddb3); [Qwen3-VL-8B-Instruct card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- Scores for the flagship Qwen3-VL-235B as reported in press coverage of its tech report: DocVQA 96.5%, MathVista 85.8%, MMMU-Pro 69.3% (GPT-5: 78.4%). — [Unite.AI on Qwen3-VL tech report](https://www.unite.ai/alibaba-releases-qwen3-vl-technical-report-detailing-two-hour-video-analysis/)
- ChartQA is saturated. The top aggregator entries are around 89-91% (e.g., Qwen2.5-VL-72B 89.5%), so it says little about arXiv-style charts. — [ChartQA leaderboard aggregator](https://anotherwrapper.com/tools/llm-pricing/evals/chartqa) (aggregator; metric mixing possible per [BenchLM note](https://benchlm.ai/benchmarks/chartqa))
- Common error mode: "Do MLLMs Really Understand the Charts?" (ChartVRBench) finds that current MLLMs "primarily rely on textual recognition rather than authentic interpretation of graphical data." Performance drops on charts without data-value annotations, where values must be estimated visually. The paper adds RL fine-tuning (GRPO) to improve numeric estimation, and its model improves 3.9% on CharXiv reasoning over the Qwen2.5-VL-7B base. — [arXiv 2509.04457](https://arxiv.org/html/2509.04457v2)

### Inferences
- For questions like "what trend does Fig. 3 show" or "which method is best in Fig. 5", sending the PNG with its caption to Gemma 4 12B is likely to work most of the time. For questions like "what is the exact value at x=0.3", expect wrong answers unless the value is printed on the chart or stated in the text. The answer prompt should tell the model to prefer numbers stated in the text or tables and to flag visually estimated values as approximate.
- Use a 1120 (or at least 560) token budget for chart crops: arXiv figures have small tick labels and legends. On a 12 GB card, each 1120-token image costs about as much context as 1120 text tokens, so 2-3 images are affordable within a modest num_ctx. This is an inference; Ollama's exact handling of Gemma 4 budgets was not verified.
- Since no CharXiv number exists for Gemma 4 12B, run a small local evaluation (e.g., 50-100 CharXiv validation items) before relying on chart reading. Use the same Ollama quantization you deploy.

### Gaps
- No published CharXiv, SciFIBench, ChartQA or ChartQAPro score for Gemma 4 12B was found. The Gemma 4 tech report (arXiv 2607.02770) was not read.
- Exact Qwen3-VL-4B/8B CharXiv numbers could not be confirmed from a primary source. The numbers in the card are an image.
- No SciFIBench results for 2025-2026 open models were retrieved.
- No measurement was found of how Ollama's GGUF quantization (Q4_K_M etc.) affects Gemma 4 vision accuracy, or whether Ollama exposes the token-budget setting.

## Pattern B: page-image retrieval (ColPali/ColQwen, ViDoRe) vs text-based figure retrieval

### Takeaway
On ViDoRe V3 (2025-2026), visual late-interaction retrievers beat text retrievers on average by about 5-10 nDCG points. The authors also find that hybrid or visual contexts improve answer generation. However, a 2026 study shows that most of the gap on figure-heavy pages comes from *missing figure text*, not from the retriever. Adding even coarse figure descriptions recovers up to +31 Top-5 points for BM25. This system already has captions and mention sentences and can add VLM descriptions. Page-image retrieval is therefore a lower priority than better figure text, and costs significant extra GPU memory and storage.

### Cited Findings
- ViDoRe V3 has 26,000 pages and 3,099 human-verified queries across 10 enterprise-style datasets (8 public, 2 private), including computer science and physics sets. — [ViDoRe HF org](https://huggingface.co/vidore)
- ViDoRe V3 conclusion: "visual retrievers outperform textual ones, late-interaction models and textual reranking substantially improve performance, and hybrid or purely visual contexts enhance answer generation quality." — [ViDoRe V3, ACL 2026](https://aclanthology.org/2026.acl-long.755/)
- ViDoRe V3 monolingual nDCG table (paper appendix): ColEmbed-3B-v2 average 66.0 (Computer Science subset 78.6), ColQwen2.5 (3B) 59.2 (CS 75.2), ColPali 53.0. Best text retriever Qwen3-8B embedding 56.6 (CS 73.5), BM25S 53.0 (CS 64.7), BGE-M3 47.9. On the Physics subset all models are low: ColEmbed-3B-v2 48.2, ColQwen2.5 47.8, Jina-v4 (text) 44.0, BM25S 39.8. — [ViDoRe V3 arXiv 2601.08620](https://arxiv.org/html/2601.08620v1)
- 2026 open visual retrievers (as compiled by a third party): Tencent EVIE-8B 66.24 and EVIE-4.5B 65.70 ViDoRe V3 nDCG@10 (vendor card); tomoro-colqwen3-embed-8b 61.59; colqwen3.5-4.5B-v3 61.46 at "about 8.7 GB memory"; ColQwen2.5 v0.2 51.90. The same compilation notes that jina-embeddings-v4 plus a text reranker (0.631 nDCG@5, English) beat Nemotron ColEmbed VL 8B V2 alone (0.620). — [presenc.ai compilation](https://presenc.ai/research/best-open-weight-document-retrieval-models-2026) (secondary; vendor-card numbers)
- "Retrieval or Representation?" (Parexel, 2026): keeping BM25 fixed and improving only the transcription and preprocessing step recovers most of the gap to multimodal retrievers on VisR-Bench. "On figure-heavy pages ... when figures lack any textual or semantic description, retrieval degrades sharply, whereas even coarse descriptions recover much of the loss, yielding gains of up to +31.1 Top-5 points." The gains apply to dense text retrievers (SBERT, BGE) as well. A small VLM (Ministral 3B) was used for transcription. — [arXiv 2603.04238](https://arxiv.org/html/2603.04238v1)
- MMDocIR (long-document multimodal retrieval) reports that "visual retrievers significantly outperform their text counterparts." — [MMDocIR (ResearchGate)](https://www.researchgate.net/publication/388067575_MMDocIR_Benchmarking_Multi-Modal_Retrieval_for_Long_Documents) (snippet only)
- Qdrant documents multi-vector (late-interaction) storage for the ColPali family. — [Qdrant ColPali course](https://qdrant.tech/course/multi-vector-search/module-2/colpali-family/)

### Inferences
- Benchmarks that show large visual-retriever wins mostly index raw page OCR. This pipeline instead indexes captions plus mention sentences, which are semantically rich, so the expected marginal gain from ColQwen page retrieval is smaller than ViDoRe gaps suggest. This is consistent with arXiv 2603.04238.
- Cost on a 12 GB GPU: a 3-4.5B ColQwen-class model needs about 7-9 GB in bf16 (colqwen3.5-4.5B about 8.7 GB per the compilation). It cannot share the GPU with gemma4:12b (about 9 GB) at query time without model swapping, which adds latency. Multi-vector storage per page (hundreds to ~1,000 vectors × 128 dims) also grows the Qdrant index by roughly two orders of magnitude versus one dense vector per chunk. These are estimates, not measured.
- Page-image retrieval is worth it mainly if many questions target content that has *no* caption or mention text, such as unreferenced plots, equations in figures, or layout-heavy pages. It is also worth it if an evaluation shows caption-based figure recall is poor.

### Gaps
- No benchmark specific to arXiv figure-level retrieval was found that compares caption+mention text against ColQwen page images.
- No measured latency or VRAM numbers for ColQwen indexing or querying on an RTX 3060 were found.

## Pattern C: index-time VLM-generated figure descriptions (captioning) to improve figure recall

### Takeaway
This is the best-supported option. Adding semantic descriptions of figure content to the text index recovers large retrieval gaps for both BM25 and dense retrievers. A small VLM was enough. The cost is a one-time batch job at index time.

### Cited Findings
- On figure documents there is a "two-stage progression": first gains from better transcription, then "additional improvements from semantic figure descriptions." These help BM25 and dense retrievers (SBERT, BGE). The paper reports up to +31.1 Top-5 points from figure descriptions. The transcription prompt used with Ministral 3B was "Give me a markdown of what you see in the image." — [arXiv 2603.04238](https://arxiv.org/html/2603.04238v1)
- Gemma 4 model card guidance: use lower visual token budgets (70-280) for captioning and higher ones for reading small text. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

### Inferences
- A practical design: at index time, run gemma4:12b (or a smaller model such as Gemma 4 E4B for speed) once per figure. Have it produce a structured description: chart type, axes and units, legend entries/series names, key trends and comparisons, and any printed numbers. Store it as a separate text chunk or append it to the caption chunk. Keep it marked as "model-generated" so it is not cited as author text.
- A higher budget (560-1120) is probably worth it for descriptions because axis labels and legend text are exactly what lexical and semantic queries match. The model card's "low budget for captioning" advice targets natural-image captioning.
- The generated description also gives the answering model a fallback when images are not passed, and helps routing: knowing the chart type and series informs whether the image is needed.
- Risk: VLM descriptions can hallucinate numbers (see the Pattern A error modes). Index them for recall, but at answer time prefer the image plus the author caption over the generated description.

### Gaps
- No throughput figures for captioning arXiv figures with Gemma 4 on an RTX 3060 (seconds per figure) were found.
- No study specific to scientific figures quantifying caption-only vs caption+VLM-description retrieval on arXiv was found. The +31.1 figure comes from VisR-Bench figure pages.

## Multimodal embeddings for figures (EmbeddingGemma 2, jina v4, CLIP/SigLIP) as a second vector

### Takeaway
EmbeddingGemma 2 (Oct 2026, about 740M params, Apache 2.0, built on Gemma 4) embeds text, images and more into one space. It is a plausible small second vector for figure PNGs, but no evidence on scientific-figure retrieval was found. Jina-embeddings-v4 appears in ViDoRe V3 as a strong text-mode retriever. Evidence that CLIP/SigLIP-style image vectors help with scientific charts is weak. The 2026 representation study suggests text descriptions give a better return than raw image embeddings.

### Cited Findings
- EmbeddingGemma 2 was released 6 Oct 2026 by Google DeepMind: an open-weight multimodal embedding model under Apache 2.0, built on Gemma 4, about 740M parameters, covering text, code, images, video and audio in one space. — [MarkTechPost via LinkedIn](https://www.linkedin.com/posts/marktechpost_embeddingmodel-multimodal-gemma-activity-7513403451255619585-0FEy); [Omcircle radar](https://omcircle.ai/radar/ai-models/embeddinggemma-2) (secondary coverage; model card not read)
- In ViDoRe V3, Jina-v4 used as a *text* retriever averaged 50.7 on the Physics/Energy/Finance subset. That beat Qwen3-8B embeddings (47.9) and BM25S (44.4), but trailed the best visual retrievers (about 54.5). — [ViDoRe V3 arXiv 2601.08620](https://arxiv.org/html/2601.08620v1)
- A 2026 survey of MLLM roles in visually rich document retrieval compiles MMEB results for MLLM-based embedders (e.g., LLaVE-7B 70.3 avg) and ColPali ViDoRe results. It shows that MLLM-based embedders outperform CLIP-style dual encoders on document tasks. — [arXiv 2601.03262](https://arxiv.org/html/2601.03262v1) (snippet-level)
- CLIP and SigLIP were among the multimodal baselines in the VisR-Bench comparison. Better text representations let BM25 recover much of the reported gap. — [arXiv 2603.04238](https://arxiv.org/html/2603.04238v1)

### Inferences
- If you add an image vector, use Qdrant named vectors (text vector + image vector on the same figure point). Fuse with RRF and keep the image vector as a low-weight recall booster. Validate it on a local figure-question set first.
- CLIP/SigLIP are trained on natural images and alt-text, so they are unlikely to separate "loss curve of method A vs B" from other line plots. An MLLM-based embedder (EmbeddingGemma 2, jina v4) is a better bet.

### Gaps
- No benchmark numbers for EmbeddingGemma 2 on figure or chart retrieval (SciMMIR, ViDoRe) were retrieved. A search for SciMMIR returned nothing relevant.
- Jina-embeddings-v5 "omni" was not verified. No source was found.

## Table QA: Markdown tables to LLM vs table-specific methods; how to present tables

### Takeaway
For QA over single tables, Markdown is a reasonable, token-efficient default. Evidence across studies conflicts. Markdown wins multi-table QA in TQA-Bench, key-value Markdown wins row lookup in one study, and HTML is more robust for merged or hierarchical headers. For numeric questions, accuracy falls with table size. Offloading computation to code (pandas) is the reliable route to exact arithmetic.

### Cited Findings
- In a single-model study (GPT-4.1-nano, 1,000 records): Markdown-KV 60.7% (52K tokens), XML 56.0%, YAML 54.7%, HTML 53.6%, JSON 52.3%, Markdown table 51.9% (25K tokens), CSV 44.3%. These were lookup questions over large tables, and only one model was tested. — [Improving Agents: 11 formats](https://www.improvingagents.com/blog/best-input-data-format-for-llms/); critique "just one LLM was tested" at [HN](https://news.ycombinator.com/item?id=45458455)
- TQA-Bench (22 LLMs, multi-table QA, 8K-64K context) concludes that "Markdown is the superior format for table serialization ... compared with CSV, JSON, and HTML." — [TQA-Bench arXiv 2411.19504](https://arxiv.org/html/2411.19504) (as quoted in [gist compilation](https://gist.github.com/sabriguenes/90e663262c0f403d9688155795177f30))
- Contrasting results, as compiled: Microsoft's SUC (Table Meets LLM, WSDM 2024) found HTML best (65.43%) for structural tasks. Singha et al. (NeurIPS 2023 TRL) found Markdown worst on transformations. TabVerse (2026) found HTML the most robust text format. — [gist compilation](https://gist.github.com/sabriguenes/90e663262c0f403d9688155795177f30)
- LTEM (EMNLP 2026) is an extended Markdown that handles merged cells and hierarchical headers. Across five LLMs it reaches "accuracy comparable to HTML" with a better accuracy-to-token trade-off. — [LTEM arXiv 2610.29188](https://arxiv.org/html/2610.29188v2)
- Practitioner advice: "If you want 100% accuracy from these kinds of tasks with LLMs ... provide the LLM with the ability to run Python code ... Pandas." — [simonw on HN](https://news.ycombinator.com/item?id=45458455)
- Image vs text for tables: one compiled result is FinQA with Gemini-Pro, image 63.8% vs text 46.0% with CoT. — [gist compilation](https://gist.github.com/sabriguenes/90e663262c0f403d9688155795177f30) (secondary)

### Inferences
- Keep the Markdown chunks, but make each table chunk self-describing. Prepend the table caption ("Table 3: ..."), paper ID and title, and units, and keep the header row with every chunk if large tables are split. arXiv results tables usually have multi-level headers (dataset × metric). Flatten them to "Dataset / Metric" column names, or use HTML for tables whose parser detected merged cells.
- Instruct the 12B model to quote the exact cell, with row and column names, before any comparison. For arithmetic (differences, averages, "how much better"), have it show the computation, or compute deterministically in Python when a question is detected as numeric.
- If the PDF parser's table extraction is unreliable for a given table (merged cells, rotated tables), passing the table crop image as a fallback is reasonable. The evidence for image > text on tables is limited and model-specific.

### Gaps
- No 2025-2026 benchmark of ~12B open models on scientific results tables (e.g., SciGen, SciTabQA, or arXiv-table QA) was retrieved. Small-model numeric table accuracy remains unquantified here.

## Query-time routing: whether to include images, how many, and how to cite figures

### Takeaway
Neither text nor images subsumes the other. A 2025-26 study found 19-25% pairwise disagreement between text-correct and image-correct answers, and a lightweight TF-IDF router beat "always text" on accuracy with less latency than "always image". Route per question: include images only when a retrieved figure chunk is in the top results *and* the question is figure-dependent. Cap images at about 1-3.

### Cited Findings
- "Text, Pixels, or Both?" (OpenReview) compared page images, OCR text, and text+image across commercial endpoints. Findings: image inputs beat text-only on accuracy when documents fit the image budget. Image latency grows with document length while text latency stays stable. Text is consistently cheaper and faster. There is "19-25% pairwise disagreement between text and image correctness". A "lightweight TF-IDF routing method improves accuracy compared to always using text, while reducing latency." — [OpenReview PDF](https://openreview.net/pdf/5cf9039125810df34add3361a7007be67769a011.pdf) (read via summary)
- ViDoRe V3: "hybrid or purely visual contexts enhance answer generation quality." — [ViDoRe V3, ACL 2026](https://aclanthology.org/2026.acl-long.755/)
- Gemma 4 guidance is to place images before text and to choose the token budget per task. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

### Inferences
- Suggested routing rule (inference, to validate locally):
  1. Retrieve text as usual (caption/mention/description chunks are in the same index).
  2. If any figure chunk is in the top-k after reranking **and** the query has figure intent, attach that figure's PNG. Figure intent means explicit "Fig./Figure N", "plot/curve/trend/shown/visualize/diagram/architecture", or the figure chunk is the top-1 or top-2 hit.
  3. For table chunks, send Markdown text only. Attach a table image only if the parse is flagged as low quality.
  4. Cap at 1-2 images by default and 3 at most. Use the 560-1120 budget per image. Each image adds both prefill time and VRAM, and the Pattern A errors grow when the model must compare multiple charts.
- Cite figures with stable IDs from the payload, e.g. `[arXiv:2501.01234, Fig. 3]`, plus a short statement of what the figure shows. Distinguish "stated in the caption/text" from "read from the figure (approximate)". Keep the VLM-generated description out of citations, or label it, since it is model-generated.
- An escalation fallback is cheap. If the text-only answer says the information is "not in context" and a figure chunk was retrieved, re-ask with the image attached.

### Gaps
- Not enough was retrieved on MMDocRAG, M3DocRAG or VisDoM to cite specific findings on the optimal number of images or on interleaved figure citation quality. The searches did not return those papers' results.
- No evidence was found on Gemma 4 12B's multi-image accuracy degradation as image count grows.
