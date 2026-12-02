from pathlib import Path
import pymupdf
import pytest
from src.database import storage
from src.ingestion.pdf_reader import parse_pdf


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    # config.ensure_data_dirs creates project's data/uploads; create the isolated test directory too.
    (tmp_path / "uploads").mkdir()
    storage.init_db()


def pdf_bytes():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Abstract", fontsize=12)
    page.insert_text((72, 94), "Paper evidence retrieval and evaluation methodology", fontsize=12)
    result = document.tobytes()
    document.close()
    return result


def test_add_duplicate_export_search_update_delete(isolated_store):
    content = pdf_bytes()
    p = parse_pdf(content, "injected/evil.pdf")
    assert storage.add_paper(p, content) is True
    assert storage.add_paper(p, content) is False
    assert len(storage.list_papers()) == 1
    assert storage.library_stats()["pages"] == 1
    assert storage.library_stats()["chunks"] > 0
    assert storage.search_chunks("retrieval")
    assert storage.search_chunks("RETRIEVAL")
    assert not storage.search_chunks("totally-nonexistent")
    assert not storage.search_chunks("%")  # wildcard is properly escaped
    storage.update_metadata(p["id"], "Checked Paper", "Example Author", 2025)
    assert storage.get_paper(p["id"])["title"] == "Checked Paper"
    assert storage.export_paper(p["id"])["pages"][0]["page_number"] == 1
    assert (storage.UPLOAD_DIR / f"{p['id']}.pdf").exists()
    storage.delete_paper(p["id"])
    assert storage.list_papers() == []
    assert not (storage.UPLOAD_DIR / f"{p['id']}.pdf").exists()
