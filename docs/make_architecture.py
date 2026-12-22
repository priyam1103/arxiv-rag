"""Draw docs/architecture.svg: the system architecture shown at the top of the README.

    uv run python docs/make_architecture.py

Plain SVG on a white background (renders on GitHub, crisp at any zoom). The layout matches the
"arXiv RAG: system architecture" diagram on the project whiteboard: coordinates below are the
whiteboard's, shifted by OFFSET.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

OUT = Path(__file__).with_name("architecture.svg")
OFFSET = (80, 2300)
W, H = 2400, 1830
FONT = "Helvetica, Arial, sans-serif"

# layer colours: (section fill, block fill, block stroke)
LAYERS = {
    "gray": ("#F5F6F8", "#E4E7EB", "#9AA3AE"),
    "orange": ("#FFF6E0", "#FFD27A", "#D19A1E"),
    "blue": ("#EAF3FE", "#A9D0F7", "#3E86D6"),
    "purple": ("#F1ECF8", "#D9CBEE", "#8F73C2"),
    "pink": ("#FDF0F1", "#F7D3D6", "#D9707A"),
}
INK = "#16181D"
RED = "#D93B3B"

svg: list[str] = []


def xy(x: float, y: float) -> tuple[float, float]:
    return x + OFFSET[0], y + OFFSET[1]


def text(x, y, s, size=14, weight="normal", anchor="start", color=INK, style="normal"):
    X, Y = xy(x, y)
    svg.append(f'<text x="{X:.0f}" y="{Y:.0f}" font-size="{size}" font-weight="{weight}" font-style="{style}" '
               f'text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')


def wrap(s: str, width: float, size: float) -> list[str]:
    max_chars = max(8, int(width / (size * 0.54)))
    lines: list[str] = []
    for para in s.split("\n"):
        line = ""
        for word in para.split():
            if line and len(line) + 1 + len(word) > max_chars:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines.append(line)
    return lines


def section(x, y, w, h, title, layer, footer=None, footer_x=None):
    fill, _, stroke = LAYERS[layer]
    X, Y = xy(x, y)
    svg.append(f'<rect x="{X}" y="{Y}" width="{w}" height="{h}" rx="22" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="2" stroke-dasharray="7 5"/>')
    text(x + 24, y + 32, title, size=20, weight="bold")
    if footer:
        text(footer_x if footer_x is not None else x + 18, y + h - 16, footer, size=13, style="italic", color="#59606B")


def block(x, y, w, h, title, body="", layer="blue", dashed=False, kind="rect"):
    _, fill, stroke = LAYERS[layer]
    X, Y = xy(x, y)
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    if kind == "db":
        ry = 14
        svg.append(f'<path d="M{X},{Y + ry} v{h - 2 * ry} a{w / 2},{ry} 0 0 0 {w},0 v-{h - 2 * ry}" fill="{fill}" '
                   f'stroke="{stroke}" stroke-width="2"/>')
        svg.append(f'<ellipse cx="{X + w / 2}" cy="{Y + ry}" rx="{w / 2}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        top = y + 2 * ry + 4
    else:
        svg.append(f'<rect x="{X}" y="{Y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="2"{dash} filter="url(#shadow)"/>')
        top = y
    lines = [(title, True)] + [(ln, False) for ln in wrap(body, w - 16, 12.5)] if body else [(title, True)]
    tlines = [(ln, True) for ln in wrap(title, w - 16, 14)]
    blines = [(ln, False) for ln in wrap(body, w - 16, 12.5)] if body else []
    lines = tlines + blines
    line_h = 17
    total = len(lines) * line_h
    cy = top + (y + h - top) / 2 - total / 2 + 13
    for i, (ln, bold) in enumerate(lines):
        text(x + w / 2, cy + i * line_h, ln, size=14 if bold else 12.5, weight="bold" if bold else "normal", anchor="middle")


def arrow(points, color=INK, dashed=False, label=None, label_at=None):
    pts = " ".join(f"{xy(px, py)[0]:.0f},{xy(px, py)[1]:.0f}" for px, py in points)
    dash = ' stroke-dasharray="8 6"' if dashed else ""
    marker = "headred" if color == RED else "head"
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"{dash} '
               f'marker-end="url(#{marker})" stroke-linejoin="round"/>')
    if label:
        lx, ly = label_at
        X, Y = xy(lx, ly)
        est = len(label) * 6.6 + 12
        svg.append(f'<rect x="{X - est / 2:.0f}" y="{Y - 14:.0f}" width="{est:.0f}" height="20" rx="4" fill="#FFFFFF" opacity="0.92"/>')
        text(lx, ly + 1, label, size=12.5, anchor="middle", color=color, style="italic")


def step(x, y, n):
    X, Y = xy(x + 20, y + 20)
    svg.append(f'<circle cx="{X}" cy="{Y}" r="18" fill="{INK}"/>')
    svg.append(f'<text x="{X}" y="{Y + 5}" font-size="15" font-weight="bold" text-anchor="middle" fill="#FFFFFF">{n}</text>')


# --- Header ------------------------------------------------------------------------------------
X, Y = xy(-40, -2262)
svg.append(f'<rect x="{X}" y="{Y}" width="980" height="78" fill="#FFF6E0" stroke="#D19A1E" stroke-width="2"/>')
text(-24, -2203, "arXiv RAG: system architecture", size=50, weight="bold")
X, Y = xy(-40, -2176)
svg.append(f'<rect x="{X}" y="{Y}" width="1200" height="46" fill="#FDF0F1" stroke="#D9707A" stroke-width="2"/>')
text(-24, -2143, "Local RAG over arXiv cs.CL + cs.IR papers and your own PDFs · one 12 GB GPU · no paid APIs", size=22, weight="bold")

section(1660, -2262, 600, 190, "Legend", "gray")
arrow([(1690, -2190), (1780, -2190)])
text(1798, -2185, "Main flow", size=15)
arrow([(1690, -2152), (1780, -2152)], dashed=True)
text(1798, -2147, "Side flow: reads, writes, fallback", size=15)
arrow([(1690, -2114), (1780, -2114)], color=RED)
text(1798, -2109, "Future enhancement (not built)", size=15)
step(2090, -2222, 1)
text(2142, -2197, "Step number", size=15)

# --- Row 1: sources, ingestion, storage ----------------------------------------------------------
section(-40, -1960, 300, 340, "Data sources", "gray")
block(0, -1915, 220, 100, "arXiv API", "cs.CL + cs.IR papers: metadata + PDF", "gray")
block(0, -1791, 220, 100, "Your PDFs", "from the Upload page", "gray")

section(320, -1960, 1280, 340, "Ingestion pipeline (batch scripts + upload jobs)", "orange",
        footer="Docling · LangChain splitters · Ollama · FastEmbed · Redis + RQ")
block(360, -1890, 200, 110, "Fetch / upload", "arXiv API, or a Redis + RQ upload job", "orange")
block(624, -1890, 200, 110, "Parse", "Docling rich: layout, tables, LaTeX, figure PNGs", "orange")
block(888, -1890, 200, 110, "Chunk", "S3 structure-aware, ≤ 512 tokens, table + figure chunks", "orange")
block(1152, -1890, 200, 110, "Embed", "qwen3-embedding:4b (2,560-d) + BM25 sparse", "orange")
block(1416, -1890, 160, 110, "Upsert", "into Qdrant; index version +1", "orange")
block(624, -1740, 200, 64, "OCR fallback", "flagged pages: Tesseract → gemma4 vision", "gray", dashed=True)

section(1660, -1960, 600, 340, "Storage (Docker)", "gray", footer="qdrant 1.21 · postgres 18 · redis 8", footer_x=1990)
block(1690, -1915, 170, 170, "Qdrant", "chunks: dense + BM25 vectors, payload filters", "gray", kind="db")
block(1876, -1915, 170, 170, "Postgres", "chats, traces, settings, upload jobs", "gray", kind="db")
block(2062, -1915, 170, 170, "Redis", "answer cache, upload queue, index version", "gray", kind="db")

# --- Row 2: client, query pipeline, generation ---------------------------------------------------
section(-40, -1500, 300, 560, "Client (Streamlit)", "gray")
block(0, -1440, 220, 100, "User question", "in a chat (follow-ups too)", "gray")
block(0, -1300, 220, 130, "Pages", "Chat · Traces · Settings · Test set · Eval · Upload (also a CLI)", "gray")
block(0, -1130, 220, 110, "Answer + sources", "streamed, figures inline, ⚡ note if cached", "gray")

section(320, -1500, 1280, 560, "Query pipeline (LangGraph, Postgres checkpointer)", "blue",
        footer="LangGraph · Qdrant · Qwen3-Reranker (transformers) · Redis", footer_x=1122)
block(360, -1440, 190, 100, "Understand", "hints; rewrite follow-ups", "blue")
block(614, -1440, 190, 100, "Cache tier 1", "same question: hit in 0.01 s", "blue")
block(868, -1440, 190, 100, "Hybrid search", "dense + BM25 (+ paper, figure lists)", "blue")
block(1122, -1440, 190, 100, "Fusion", "RRF k = 60 in Python (or score)", "blue")
block(1376, -1440, 190, 100, "Rerank", "Qwen3-Reranker-0.6B, top 20, GPU", "blue")
block(360, -1220, 190, 100, "Build context", "8 chunks / 5k tokens, per-paper cap", "blue")
block(614, -1220, 190, 100, "Evidence gate", "best rerank score ≥ 0.5?", "blue")
block(868, -1220, 190, 100, "Cache tier 2", "same question + sources: 1.2 s", "blue")
block(614, -1056, 190, 60, "Not in the papers", "no LLM call", "gray")

section(1660, -1500, 600, 560, "Answer generation (Ollama)", "blue")
block(1700, -1440, 230, 100, "Answer prompt", "from the Settings page (versioned)", "blue")
block(1994, -1440, 230, 100, "gemma4:12b", "temp 0.2, 8k context, streamed", "blue")
block(1994, -1220, 230, 100, "Check citations", "drop invalid [n]; store in cache", "blue")
block(1700, -1220, 230, 100, "Answer with sources", "numbered [n] citations + figures", "blue")

# --- Row 3: observability, future --------------------------------------------------------------
section(-40, -820, 1640, 310, "Observability & evaluation", "purple",
        footer="Postgres · Streamlit pages · scripts/eval_agent.py, eval_compare.py · evals run with the answer cache off")
block(0, -750, 230, 110, "Health checks", "check_system (41), check_cache (12)", "purple")
block(340, -750, 230, 110, "Traces", "every step of every question", "purple")
block(630, -750, 230, 110, "Settings versions", "every change saved; traces record which", "purple")
block(920, -750, 230, 110, "Eval through the agent", "same graph; retrieval + full mode", "purple")
block(1210, -750, 230, 110, "Eval dashboard", "recall, precision, hit, MRR for 5 setups", "purple")

section(1660, -820, 600, 310, "Future enhancements (not built)", "pink")
block(1700, -750, 250, 90, "Similar-question cache", "same sources + close embedding", "pink", dashed=True)
block(1984, -750, 250, 90, "Citation entailment check", "does source [n] support the sentence?", "pink", dashed=True)
block(1700, -620, 250, 90, "Paraphrased test set", "fair dense vs BM25 comparison", "pink", dashed=True)
block(1984, -620, 250, 90, "Per-user uploads", "private collections per user", "pink", dashed=True)

# --- Arrows ------------------------------------------------------------------------------------
arrow([(220, -1865), (290, -1865), (290, -1835), (360, -1835)])
arrow([(220, -1741), (290, -1741), (290, -1835), (356, -1835)])
for a, b in [(560, 624), (824, 888), (1088, 1152), (1352, 1416), (1576, 1690)]:
    arrow([(a, -1835), (b, -1835)])
arrow([(724, -1780), (724, -1740)], dashed=True)
arrow([(220, -1390), (360, -1390)])
for a, b in [(550, 614), (804, 868), (1058, 1122), (1312, 1376)]:
    arrow([(a, -1390), (b, -1390)])
arrow([(1471, -1340), (1471, -1280), (455, -1280), (455, -1220)])
arrow([(550, -1170), (614, -1170)])
arrow([(804, -1170), (868, -1170)])
arrow([(709, -1120), (709, -1056)])
arrow([(1058, -1170), (1630, -1170), (1630, -1390), (1700, -1390)], label="on a miss: question + sources", label_at=(1340, -1178))
arrow([(1930, -1390), (1994, -1390)])
arrow([(2109, -1340), (2109, -1220)])
arrow([(1994, -1170), (1930, -1170)])
arrow([(1815, -1120), (1815, -900), (110, -900), (110, -1020)],
      label="answer + sources (cache hits return here too)", label_at=(1180, -908))
arrow([(963, -1440), (963, -1560), (1775, -1560), (1775, -1745)], dashed=True, label="reads chunks", label_at=(1370, -1568))
arrow([(455, -1120), (455, -750)], dashed=True, label="every step writes its trace", label_at=(560, -836))
arrow([(1700, -705), (1630, -705), (1630, -870), (963, -870), (963, -1120)], color=RED)
arrow([(2109, -750), (2109, -1120)], color=RED)

# --- Steps ---------------------------------------------------------------------------------------
for x, y, n in [(268, -1960, 1), (800, -1800, 2), (1612, -1915, 3), (276, -1452, 4), (780, -1360, 5),
                (1034, -1360, 6), (1542, -1360, 7), (1034, -1140, 8), (2200, -1360, 9), (150, -1010, 10),
                (470, -1010, 11), (1926, -686, 12)]:
    step(x, y, n)

head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">'
        '<defs>'
        f'<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
        f'<marker id="headred" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker>'
        '<filter id="shadow" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="1.5" dy="2" stdDeviation="1.2" flood-opacity="0.18"/></filter>'
        '</defs>'
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
OUT.write_text(head + "\n".join(svg) + "</svg>\n")
print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
