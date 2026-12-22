"""GROBID: a service trained specifically on scientific papers. It returns TEI XML
with the header (title, authors, abstract), body divisions, figures/tables and a
fully structured bibliography.

Start it with `docker compose up -d grobid` (see docker-compose.yml).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests
from lxml import etree

from .base import ParsedDoc, Section, Table

TEI = {"tei": "http://www.tei-c.org/ns/1.0"}
GROBID_URL = os.environ.get("GROBID_URL", "http://localhost:8070")


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


class GrobidParser:
    name = "grobid"

    def __init__(self, url: str = GROBID_URL, timeout: int = 300) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def is_alive(self) -> bool:
        try:
            return requests.get(f"{self.url}/api/isalive", timeout=5).ok
        except requests.RequestException:
            return False

    def parse(self, pdf_path: Path, paper_id: str) -> ParsedDoc:
        doc = ParsedDoc(paper_id=paper_id, parser=self.name)
        start = time.perf_counter()
        try:
            with pdf_path.open("rb") as f:
                resp = requests.post(
                    f"{self.url}/api/processFulltextDocument",
                    files={"input": f},
                    data={"consolidateHeader": "0", "consolidateCitations": "0", "segmentSentences": "0"},
                    timeout=self.timeout,
                )
            resp.raise_for_status()
            self._fill_from_tei(doc, resp.content)
        except Exception as exc:
            doc.errors.append(f"{type(exc).__name__}: {exc}")
        doc.seconds = time.perf_counter() - start
        return doc

    def _fill_from_tei(self, doc: ParsedDoc, tei_xml: bytes) -> None:
        root = etree.fromstring(tei_xml)
        doc.title = _text(root.find(".//tei:titleStmt/tei:title", TEI)) or None
        doc.abstract = _text(root.find(".//tei:profileDesc/tei:abstract", TEI)) or None

        surfaces = root.findall(".//tei:facsimile/tei:surface", TEI)
        doc.pages = len(surfaces) or None

        md: list[str] = []
        if doc.title:
            md.append(f"# {doc.title}\n")
        if doc.abstract:
            md.append(f"## Abstract\n\n{doc.abstract}\n")
            doc.sections.append(Section(heading="Abstract", level=1, text=doc.abstract))

        body = root.find(".//tei:text/tei:body", TEI)
        back = root.find(".//tei:text/tei:back", TEI)
        for container in (body, back):
            if container is None:
                continue
            for div in container.iter(f"{{{TEI['tei']}}}div"):
                if div.get("type") in {"references", "annex"} and div.find("tei:listBibl", TEI) is not None:
                    continue
                head = div.find("tei:head", TEI)
                heading = _text(head)
                if head is not None and head.get("n"):
                    heading = f"{head.get('n')} {heading}"
                level = (head.get("n", "").count(".") + 1) if head is not None and head.get("n") else 1
                paras = [_text(p) for p in div.findall("tei:p", TEI) + div.findall("tei:formula", TEI)]
                text = "\n\n".join(p for p in paras if p)
                if not heading and not text:
                    continue
                doc.sections.append(Section(heading=heading or "(untitled)", level=level, text=text))
                md.append(f"{'#' * min(level + 1, 6)} {heading}\n\n{text}\n" if heading else f"{text}\n")

        for fig in root.iter(f"{{{TEI['tei']}}}figure"):
            if fig.get("type") != "table":
                continue
            caption = " ".join(x for x in (_text(fig.find("tei:head", TEI)), _text(fig.find("tei:figDesc", TEI))) if x)
            rows = [
                " | ".join(_text(c) for c in row.findall("tei:cell", TEI))
                for row in fig.findall(".//tei:row", TEI)
            ]
            doc.tables.append(Table(caption=caption, content="\n".join(f"| {r} |" for r in rows)))

        doc.references = [_text(b) for b in root.findall(".//tei:listBibl/tei:biblStruct", TEI)]
        doc.markdown = "\n".join(md)
