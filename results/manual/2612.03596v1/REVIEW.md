# Manual review: 2612.03596v1

- PDF: `paper.pdf` (24 pages)
- PyMuPDF4LLM output: `pymupdf_output.md`
- Docling output: `docling_output.md`
- Answer key (arXiv HTML): https://arxiv.org/html/2612.03596v1

## Automatic scores (PyMuPDF4LLM)
| completeness | reading order | section P / R | tables found / true | noise per 1k words | seconds |
|---|---|---|---|---|---|
| 0.957 | 0.883 | 0.76 / 0.80 | 30 / 29 | 3.4 | 5.5 |

## Headings the parser invented (11)
- **ENCORE: Private Retrieval Beyond Vector Similarity**
- **Abstract**
- **Figure 3: The ENCORE protocol**
- **6 Evaluation 6.1 Experimental Setup**
- Supplementary Material
- ENCORE: Private Retrieval Beyond Vector Similarity
- **A Security Proof**
- **C Evaluation Detail**
- **Stage 2 (Reranking)** :
- **Figure S1: A private retrieval protocol with ColBERTv2**
- **D Image Credits**

## Real headings the parser missed (9)
- Additional Trust Assumptions
- Different Scenarios
- Database Privacy
- Our Setting
- 6. Evaluation
- 6.1. Experimental Setup
- Appendix A Security Proof
- Appendix C Evaluation Detail
- Appendix D Image Credits

## What to check by hand (score 1-5)
| Check | Where to look | PyMuPDF | Docling |
|---|---|---|---|
| Tables: rows and columns intact, numbers in the right cells | pick 3 tables in the PDF, find them in the output | | |
| Display equations readable | search the output for `picture text` | | |
| Inline math readable | any paragraph in the method section | | |
| Reading order on two-column pages | a page where a figure or table splits the columns | | |
| Junk: page headers, footers, page numbers | search for repeated lines | | |
| Overall: would you quote this as evidence? | skim 2 pages | | |