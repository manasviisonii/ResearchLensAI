"""Reliable *text-based* PDF ingestion, with page provenance.

Version 0.1 deliberately does not perform OCR, LLM extraction or research-gap
inference. The only inferred data are conservative metadata / heading heuristics.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pymupdf

from src.config import CHUNK_OVERLAP, CHUNK_WORDS, MAX_PAGES, MAX_PDF_MB


class PDFProcessingError(ValueError):
    """Known, user-facing ingestion failure."""


SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (label, re.compile(rf"^(?:\d{{1,2}}(?:\.\d{{1,2}}){{0,2}}[.)]?\s+)?{pattern}\s*:?[.\s]*$", re.I))
    for label, pattern in [
        ("Abstract", "abstract"),
        ("Introduction", "introduction"),
        ("Related Work", "(?:related work|literature review|background)"),
        ("Methodology", "(?:methodology|methods?|proposed approach|materials and methods)"),
        ("Experiments", "(?:experiments?|experimental setup|evaluation)"),
        ("Results", "(?:results?|findings|results and discussion)"),
        ("Discussion", "discussion"),
        ("Limitations", "(?:limitations?|threats to validity)"),
        ("Conclusion", "(?:conclusions?|conclusion and future work)"),
        ("References", "(?:references|bibliography)"),
    ]
]


def layout_aware_page_text(page: pymupdf.Page) -> str:
    """Extract paper text in reading order, including common two-column pages.

    PyMuPDF sort=True can interleave left/right column *lines* when their
    vertical coordinates are similar. Here we order text blocks by column,
    preserving full-width titles/section elements in approximate page order.
    We keep original page numbers; no OCR and no claim verification occur.
    """
    blocks = []
    for block in page.get_text("blocks", sort=False):
        if len(block) < 7 or block[6] != 0:
            continue
        x0, y0, x1, y1, value = block[:5]
        text = normalize_page_text(str(value))
        if text:
            blocks.append((float(x0), float(y0), float(x1), float(y1), text))
    if not blocks:
        return normalize_page_text(page.get_text("text", sort=False))

    left_edge = float(page.rect.x0)
    page_width = float(page.rect.width)
    mid = left_edge + page_width / 2
    gutter = max(12.0, page_width * 0.035)
    left = [b for b in blocks if b[2] <= mid + gutter]
    right = [b for b in blocks if b[0] >= mid - gutter]
    # A single right-side side note must not make a one-column page look
    # two-column. Require meaningful text in BOTH sides.
    if (sum(len(b[4]) for b in left) < 110 or
            sum(len(b[4]) for b in right) < 110):
        return normalize_page_text("\n".join(b[4] for b in sorted(blocks, key=lambda b: (b[1], b[0]))))

    spanning = [b for b in blocks if b[0] < mid - gutter and b[2] > mid + gutter]
    # Sort full-width blocks as anchors. In the region between two anchors,
    # read the left column top-to-bottom, then the right column top-to-bottom.
    # Blocks whose edges straddle the gutter only slightly use their centers.
    anchors = sorted(spanning, key=lambda b: (b[1], b[0]))
    ordinary = [b for b in blocks if b not in spanning]
    out = []
    prev_end = float('-inf')
    for anchor in anchors + [None]:
        upper = anchor[1] if anchor is not None else float('inf')
        batch = [b for b in ordinary if prev_end <= (b[1] + b[3]) / 2 < upper]
        for side in (0, 1):
            col = [b for b in batch if (0 if (b[0] + b[2]) / 2 < mid else 1) == side]
            out.extend(b[4] for b in sorted(col, key=lambda b: (b[1], b[0])))
        if anchor is not None:
            out.append(anchor[4])
            prev_end = max(prev_end, anchor[3])
    # Some PDFs place text blocks behind spanning figure captions. Fall back
    # to original block order if the geometry pass loses substantial content.
    extracted = "\n".join(out)
    original_chars = sum(len(b[4]) for b in blocks)
    if len(extracted) < original_chars * 0.85:
        extracted = "\n".join(b[4] for b in blocks)
    return normalize_page_text(extracted)


def normalize_page_text(text: str) -> str:
    """Clean whitespace without destroying paragraph/page evidence."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def guess_title(first_page_text: str, pdf_title: str | None, filename: str) -> str:
    """Use metadata if credible; otherwise pick an early substantial text line."""
    if pdf_title:
        clean = " ".join(pdf_title.split())
        if (
            12 <= len(clean) <= 180
            and clean.lower() not in {"untitled", "unknown", "microsoft word", "document"}
            and not clean.lower().startswith(("microsoft word -", "latex", "arxiv"))
        ):
            return clean
    for line in first_page_text.splitlines()[:18]:
        value = " ".join(line.strip().split())
        lower = value.lower()
        if (
            18 <= len(value) <= 170
            and len(value.split()) >= 4
            and not lower.startswith(("arxiv", "http", "doi", "preprint", "published", "abstract", "www."))
            and not re.search(r"@|\b\d{4}-\d{2}-\d{2}\b", value)
        ):
            return value
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "Untitled paper"


def identify_headings(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    headings = []
    for page in pages:
        for line in page["text"].splitlines():
            compact = " ".join(line.strip().split())
            if not compact or len(compact) > 70:
                continue
            for label, pattern in SECTION_PATTERNS:
                if pattern.fullmatch(compact):
                    headings.append({"heading": label, "page": page["page"]})
                    break
    return headings


def extract_abstract(pages: list[dict[str, Any]]) -> str | None:
    """Best-effort abstract from the first 2 pages, never synthesized."""
    lines = "\n".join(page["text"] for page in pages[:2]).splitlines()
    found = False
    selected: list[str] = []
    for line in lines:
        clean = line.strip()
        if not found:
            if re.fullmatch(r"(?:\d[.)]?\s*)?abstract\s*:?", clean, re.I):
                found = True
            elif re.match(r"^abstract\s*[-:—]\s*\S", clean, re.I):
                found = True
                selected.append(re.sub(r"^abstract\s*[-:—]\s*", "", clean, flags=re.I))
            continue
        if any(p.fullmatch(clean) for label, p in SECTION_PATTERNS if label != "Abstract"):
            break
        if clean:
            selected.append(clean)
        if len(" ".join(selected)) >= 2200:
            break
    return " ".join(selected).strip()[:2200] or None


def chunk_pages(pages: list[dict[str, Any]], size: int = CHUNK_WORDS,
                overlap: int = CHUNK_OVERLAP) -> list[dict[str, Any]]:
    """Word-based chunks (NOT tokenizer-based tokens), bounded by page."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Requires 0 <= overlap < size")
    chunks: list[dict[str, Any]] = []
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunks.append({
                "page": page["page"],
                "chunk_number": len(chunks) + 1,
                "word_start": start,
                "word_end": end,
                "text": " ".join(words[start:end]),
            })
            if end == len(words):
                break
            start = end - overlap
    return chunks


def parse_pdf(pdf_bytes: bytes, filename: str) -> dict[str, Any]:
    if len(pdf_bytes) > MAX_PDF_MB * 1024 * 1024:
        raise PDFProcessingError(f"PDF exceeds {MAX_PDF_MB} MB limit: {filename}")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise PDFProcessingError(f"Not a valid PDF file: {filename}")
    if not pdf_bytes:
        raise PDFProcessingError("The uploaded PDF is empty.")
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.is_encrypted and document.needs_pass:
                raise PDFProcessingError(f"Password-protected PDF is not supported: {filename}")
            if document.page_count > MAX_PAGES:
                raise PDFProcessingError(f"PDF has more than {MAX_PAGES} pages: {filename}")
            if document.page_count == 0:
                raise PDFProcessingError(f"PDF has no pages: {filename}")
            metadata = document.metadata or {}
            pages = [
                {"page": i + 1, "text": layout_aware_page_text(page)}
                for i, page in enumerate(document)
            ]
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(f"Unable to read {filename}. The PDF may be damaged.") from exc

    warnings = []
    empty_count = sum(not page["text"] for page in pages)
    if empty_count:
        warnings.append(
            f"{empty_count} page(s) returned no selectable text. Scanned pages require OCR (not included in v0.1)."
        )
    word_count = sum(len(page["text"].split()) for page in pages)
    if word_count < 25:
        warnings.append("Very little selectable text was found; this PDF may be a scan or an image-only document.")
    pdf_title = (metadata.get("title") or "").strip()
    authors = (metadata.get("author") or "").strip()
    # Metadata field 'creationDate' is NOT publication year. Never infer it as such.
    result = {
        "id": hashlib.sha256(pdf_bytes).hexdigest(),
        "filename": Path(filename).name,
        "title": guess_title(pages[0]["text"], pdf_title, filename),
        "authors": authors if 2 <= len(authors) <= 250 else None,
        "year": None,
        "page_count": len(pages),
        "word_count": word_count,
        "abstract": extract_abstract(pages),
        "headings": identify_headings(pages),
        "pages": pages,
        "chunks": chunk_pages(pages),
        "warnings": warnings,
    }
    return result
