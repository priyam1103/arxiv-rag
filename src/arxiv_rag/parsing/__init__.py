"""PDF parsers that all return the same ParsedDoc structure."""

from .base import Figure, ParsedDoc, Parser, Section, Table

PARSER_NAMES = ("pymupdf", "docling", "docling_rich", "grobid")


def get_parser(name: str) -> Parser:
    """Build a parser by name. Imports are lazy so each parser's heavy dependencies
    are only needed when that parser is used."""
    if name == "pymupdf":
        from .pymupdf_parser import PyMuPDFParser

        return PyMuPDFParser()
    if name in ("docling", "docling_rich"):
        from .docling_parser import DoclingParser

        return DoclingParser(rich=name == "docling_rich")
    if name == "grobid":
        from .grobid_parser import GrobidParser

        return GrobidParser()
    raise ValueError(f"unknown parser {name!r}; choose from {PARSER_NAMES}")


__all__ = ["PARSER_NAMES", "Figure", "ParsedDoc", "Parser", "Section", "Table", "get_parser"]
