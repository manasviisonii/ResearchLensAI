"""Regression tests for two-column scientific PDFs and non-destructive repair."""
import pymupdf
import pytest

from src.ingestion.pdf_reader import parse_pdf
from src.database import storage


def make_columns():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((95, 45), "A Study of Reading Orders in Scientific Articles", fontsize=17)
    page.insert_text((55, 110), "Abstract", fontsize=11)
    page.insert_textbox(
        (55, 125, 279, 340),
        "This abstract discusses source evidence and retrieval for paper analysis. " * 3,
        fontsize=10, lineheight=1.2,
    )
    page.insert_text((55, 345), "1 Introduction", fontsize=11)
    page.insert_textbox(
        (55, 365, 279, 720),
        "LEFTCOLUMN The first paragraph covers indexing text, citations, and research analysis. " * 6,
        fontsize=10,
    )
    page.insert_text((315, 110), "2 Methodology", fontsize=11)
    page.insert_textbox(
        (315, 130, 547, 620),
        "RIGHTCOLUMN We explain evaluation of two-column evidence without mixing unrelated sentences. " * 7,
        fontsize=10,
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_two_columns_read_in_sequence_and_preserve_abstract():
    pdf = make_columns()
    p = parse_pdf(pdf, "layout.pdf")
    text = p["pages"][0]["text"]
    assert text.index("LEFTCOLUMN") < text.index("RIGHTCOLUMN")
    assert text.index("1 Introduction") < text.index("2 Methodology")
    assert any(h["heading"] == "Methodology" for h in p["headings"])
    assert p["abstract"] is not None
    assert "source evidence" in p["abstract"]


def test_repair_preserves_verified_metadata_and_original_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()
    pdf = make_columns()
    original = parse_pdf(pdf, "layout.pdf")
    assert storage.add_paper(original, pdf)
    storage.update_metadata(original["id"], "Verified Article Title", "Author Alpha", 2026)
    before_id = original["id"]
    result = storage.repair_saved_paper(before_id)
    after = storage.get_paper(before_id)
    assert after["title"] == "Verified Article Title"
    assert after["authors"] == "Author Alpha"
    assert after["year"] == 2026
    assert result["headings"] >= 2
    assert storage.get_chunks(before_id)
    assert storage.get_pages(before_id)[0]["text"].index("LEFTCOLUMN") < storage.get_pages(before_id)[0]["text"].index("RIGHTCOLUMN")
    assert (storage.UPLOAD_DIR / f"{before_id}.pdf").read_bytes() == pdf


def test_repair_refuses_missing_original_without_modifying_database(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()
    pdf = make_columns()
    original = parse_pdf(pdf, "layout.pdf")
    storage.add_paper(original, pdf)
    (storage.UPLOAD_DIR / f"{original['id']}.pdf").unlink()
    before = storage.get_pages(original["id"])
    with pytest.raises(FileNotFoundError):
        storage.repair_saved_paper(original["id"])
    assert storage.get_pages(original["id"]) == before
