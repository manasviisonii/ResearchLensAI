import pymupdf
import pytest

from src.ingestion.pdf_reader import (
    PDFProcessingError,
    chunk_pages,
    extract_abstract,
    identify_headings,
    normalize_page_text,
    parse_pdf,
)


def make_pdf(text_lines):
    doc = pymupdf.open()
    p = doc.new_page()
    y = 65
    for line in text_lines:
        p.insert_text((72, y), line, fontsize=11)
        y += 21
    content = doc.tobytes()
    doc.close()
    return content


def test_pdf_extraction_and_page_provenance():
    data = make_pdf([
        "An Example Study of Retrieval and Research Evidence",
        "Abstract",
        "This is a controlled example of document retrieval and sources.",
        "1 Introduction",
        "Here we study the relationship between a question and evidence.",
        "2 Methodology",
        "We extract PDF text and preserve each source page.",
        "3 Limitations",
        "This toy document contains no experimental findings.",
    ])
    result = parse_pdf(data, "test.pdf")
    assert result["page_count"] == 1
    assert result["pages"][0]["page"] == 1
    assert "controlled example" in result["pages"][0]["text"]
    assert result["chunks"][0]["page"] == 1
    assert any(h["heading"] == "Methodology" for h in result["headings"])
    assert result["abstract"] and "controlled example" in result["abstract"]
    assert len(result["id"]) == 64
    assert result["year"] is None


def test_fails_on_non_pdf_or_corrupt_pdf():
    with pytest.raises(PDFProcessingError):
        parse_pdf(b"Not a PDF", "wrong.pdf")
    with pytest.raises(PDFProcessingError):
        parse_pdf(b"%PDF-1.7 this is broken", "broken.pdf")


def test_chunk_overlap_and_no_cross_page_chunks():
    pages = [{"page": 1, "text": "one two three four five six seven eight"},
             {"page": 2, "text": "red blue green yellow"}]
    chunks = chunk_pages(pages, size=5, overlap=2)
    assert [x["page"] for x in chunks] == [1, 1, 2]
    assert chunks[0]["word_start"] == 0
    assert chunks[1]["word_start"] == 3
    assert chunks[1]["text"].startswith("four five")
    with pytest.raises(ValueError):
        chunk_pages(pages, size=5, overlap=5)


def test_identify_heading_and_abstract_heuristic():
    pages = [{"page": 1, "text": "Title\nAbstract\nSample abstract.\n1 Introduction\nRest."}]
    assert extract_abstract(pages) == "Sample abstract."
    assert [i["heading"] for i in identify_headings(pages)] == ["Abstract", "Introduction"]


def test_normalization():
    assert normalize_page_text("A   B\n\n\nC\x00") == "A B\n\nC"
