"""arxiv-rag: a hands-on RAG project over arXiv papers."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdfs"
METADATA_PATH = RAW_DIR / "metadata.jsonl"
REFERENCE_DIR = DATA_DIR / "reference"
PARSED_DIR = DATA_DIR / "parsed"
FIGURES_DIR = DATA_DIR / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    print("arxiv-rag: see README.md for the available scripts.")
