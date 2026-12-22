"""Docling (IBM): a layout model finds blocks and reading order, a table model
rebuilds table structure, and the result is a structured document.

Two variants:
  docling       layout + tables only. Equations and pictures become placeholders.
  docling_rich  also converts equations to LaTeX (formula enrichment) and saves every
                picture as a PNG crop linked to its caption (for multimodal answers).

Where the text comes from, per page:
  tier 1  text layer      every normal page (OCR off: arXiv PDFs carry real text)
  tier 2  Tesseract OCR   only pages flagged by page_quality.py (no text layer, or
                          garbled glyphs); the whole page is re-read from pixels
  tier 3  vision LLM      flagged pages where OCR still finds under 100 characters:
                          gemma4:12b transcribes the page image
Where that text goes: if Docling's layout model found a picture on a flagged page,
it is a figure page (the readable content lives in the image), so the text is
attached to that figure (Figure.page_text) and kept OUT of the body. A flagged page
with no picture (a genuinely scanned text page, which the layout model sees as text
regions) gets its text in the body at that page's position.
Picture area is deliberately not used: full-page figures often fill only the top
of the page and leave the rest blank.
Normal figures are never OCR'd; they stay as image crops + captions.
Docling uses the GPU automatically when PyTorch can see one.
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import requests

from arxiv_rag import FIGURES_DIR, PROJECT_ROOT

from .base import Figure, ParsedDoc, Table, gpu_peak_tracker, markdown_sections, split_references
from .page_quality import flag_pages, render_page_png

IMAGE_PLACEHOLDER = "<!-- image -->"
OCR_MIN_CHARS = 100  # OCR output shorter than this falls through to the vision LLM
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
VISION_MODEL = os.environ.get("VISION_MODEL", "gemma4:12b")
VISION_PROMPT = (
    "Transcribe all text visible on this page of a scientific paper into Markdown. "
    "Keep headings, lists and table rows. Write equations as LaTeX between $$ signs. "
    "Do not describe pictures or add commentary; output only the text that appears on the page. "
    "If the page contains no text, output nothing."
)


class DoclingParser:
    def __init__(self, rich: bool = False) -> None:
        self.rich = rich
        self.name = "docling_rich" if rich else "docling"
        self._converter = None  # models load once, on first use
        self._ocr_converter = None  # only built if a flagged page shows up
        self._figure_text: dict[int, str] = {}  # picture index -> text read from its page

    def _get_converter(self):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions()
            options.do_ocr = False
            options.do_table_structure = True
            if self.rich:
                options.do_formula_enrichment = True  # equation images -> LaTeX
                options.generate_picture_images = True  # keep a crop of every picture
                options.images_scale = 2.0  # ~144 dpi crops, readable for a vision model
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
            # Load the models now, so the first paper's timing doesn't include
            # one-off model loading.
            self._converter.initialize_pipeline(InputFormat.PDF)
        return self._converter

    def _get_ocr_converter(self):
        """Tier 2: same pipeline, but OCR the whole page with Tesseract (already installed)."""
        if self._ocr_converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions()
            options.do_ocr = True
            options.ocr_options = TesseractCliOcrOptions(lang=["eng"], force_full_page_ocr=True)
            options.do_table_structure = True
            self._ocr_converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
        return self._ocr_converter

    def parse(self, pdf_path: Path, paper_id: str) -> ParsedDoc:
        doc = ParsedDoc(paper_id=paper_id, parser=self.name)
        converter = self._get_converter()
        reset_gpu, read_gpu = gpu_peak_tracker()
        reset_gpu()
        start = time.perf_counter()
        try:
            result = converter.convert(str(pdf_path))
            ddoc = result.document
            doc.pages = len(ddoc.pages)
            self._figure_text = {}
            flagged = flag_pages(pdf_path)
            if flagged:
                markdown = self._markdown_with_fallback(pdf_path, ddoc, flagged, doc)
            else:
                markdown = ddoc.export_to_markdown()
            if self.rich:
                doc.figures = self._save_figures(ddoc, paper_id)
                markdown = self._link_figures(markdown, doc.figures)
            body, refs = split_references(markdown)
            doc.markdown = body
            doc.references = refs
            doc.sections = markdown_sections(body)
            doc.tables = [
                Table(caption=t.caption_text(ddoc) or "", content=t.export_to_markdown(doc=ddoc))
                for t in ddoc.tables
            ]
            doc.title = doc.sections[0].heading if doc.sections else None
        except Exception as exc:
            doc.errors.append(f"{type(exc).__name__}: {exc}")
        doc.seconds = time.perf_counter() - start
        doc.peak_gpu_mb = read_gpu()
        return doc

    # --- OCR fallback ---------------------------------------------------------

    def _markdown_with_fallback(self, pdf_path: Path, ddoc, flagged: dict[int, str], doc: ParsedDoc) -> str:
        """Rebuild the Markdown page by page, swapping in OCR (or vision-LLM) text for
        flagged pages so it lands exactly where that page sits in the paper."""
        # picture index (0-based, Docling order) and its area, grouped by page
        pictures_on_page: dict[int, list[tuple[int, float]]] = {}
        for idx, pic in enumerate(ddoc.pictures):
            if pic.prov:
                bbox = pic.prov[0].bbox
                area = abs((bbox.r - bbox.l) * (bbox.t - bbox.b))
                pictures_on_page.setdefault(pic.prov[0].page_no, []).append((idx, area))

        parts: list[str] = []
        for page_no in range(1, doc.pages + 1):
            if page_no not in flagged:
                parts.append(ddoc.export_to_markdown(page_no=page_no))
                continue
            text, source = self._ocr_page(pdf_path, page_no), "ocr"
            if len(text.strip()) < OCR_MIN_CHARS:
                vision = self._vision_page(pdf_path, page_no, doc)
                if len(vision.strip()) > len(text.strip()):
                    text, source = vision, "vision_llm"

            pics = pictures_on_page.get(page_no, [])
            # Keep one placeholder per picture on this page so figure links stay aligned,
            # plus whatever real text layer the page had (often just "Fig 4.").
            original = ddoc.export_to_markdown(page_no=page_no)
            if pics:
                # A figure page: attach the text to its largest picture, keep the body clean.
                largest = max(pics, key=lambda p: p[1])[0]
                self._figure_text[largest] = text.strip()
                doc.page_sources[str(page_no)] = f"{source}->figure"
                parts.append(original)
            else:
                doc.page_sources[str(page_no)] = source
                placeholders = "\n\n".join([IMAGE_PLACEHOLDER] * len(pics))
                parts.append("\n\n".join(p for p in (placeholders, text.strip()) if p))
        return "\n\n".join(p for p in parts if p.strip())

    def _ocr_page(self, pdf_path: Path, page_no: int) -> str:
        """Tier 2: Tesseract OCR of one page through Docling."""
        result = self._get_ocr_converter().convert(str(pdf_path), page_range=(page_no, page_no))
        return result.document.export_to_markdown().replace(IMAGE_PLACEHOLDER, "")

    @staticmethod
    def _vision_page(pdf_path: Path, page_no: int, doc: ParsedDoc) -> str:
        """Tier 3: ask the local vision LLM to transcribe the rendered page."""
        try:
            image_b64 = base64.b64encode(render_page_png(pdf_path, page_no)).decode()
            resp = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": VISION_MODEL,
                    "prompt": VISION_PROMPT,
                    "images": [image_b64],
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=600,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except requests.RequestException as exc:
            doc.errors.append(f"vision fallback failed on page {page_no}: {exc}")
            return ""

    # --- Figures --------------------------------------------------------------

    def _save_figures(self, ddoc, paper_id: str) -> list[Figure]:
        out_dir = FIGURES_DIR / paper_id
        out_dir.mkdir(parents=True, exist_ok=True)
        figures: list[Figure] = []
        for i, pic in enumerate(ddoc.pictures, start=1):
            image = pic.get_image(ddoc)
            path = None
            if image is not None:
                file = out_dir / f"fig{i:02d}.png"
                image.save(file)
                path = str(file.relative_to(PROJECT_ROOT))
            page = pic.prov[0].page_no if pic.prov else None
            figures.append(
                Figure(
                    caption=pic.caption_text(ddoc) or "",
                    image_path=path,
                    page=page,
                    page_text=self._figure_text.get(i - 1),
                )
            )
        return figures

    @staticmethod
    def _link_figures(markdown: str, figures: list[Figure]) -> str:
        """Replace each '<!-- image -->' placeholder, in order, with a Markdown image link."""
        parts = markdown.split(IMAGE_PLACEHOLDER)
        out = [parts[0]]
        for i, rest in enumerate(parts[1:]):
            fig = figures[i] if i < len(figures) else None
            link = f"![figure {i + 1}]({fig.image_path})" if fig and fig.image_path else IMAGE_PLACEHOLDER
            out.append(link + rest)
        return "".join(out)
