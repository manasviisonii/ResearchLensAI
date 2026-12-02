"""SQLite repository with page-level provenance and collision-safe PDF storage."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from src.config import DB_PATH, UPLOAD_DIR, ensure_data_dirs


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    ensure_data_dirs()
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    with connect() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS papers (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                title TEXT NOT NULL,
                authors TEXT,
                year INTEGER,
                abstract TEXT,
                page_count INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                headings_json TEXT NOT NULL,
                warnings_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pages (
                paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                page_number INTEGER NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (paper_id, page_number)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                chunk_number INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                word_start INTEGER NOT NULL,
                word_end INTEGER NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (paper_id, chunk_number)
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks (paper_id);
        """)


def has_paper(paper_id: str) -> bool:
    with connect() as db:
        return db.execute("SELECT 1 FROM papers WHERE id = ?", (paper_id,)).fetchone() is not None


def add_paper(paper: dict[str, Any], pdf_bytes: bytes) -> bool:
    """Return False if content SHA-256 already exists, True for a new paper."""
    init_db()
    pdf_path = UPLOAD_DIR / f"{paper['id']}.pdf"
    with connect() as db:
        existing = db.execute("SELECT 1 FROM papers WHERE id = ?", (paper["id"],)).fetchone()
        if existing:
            return False
        db.execute("""
            INSERT INTO papers (id, filename, title, authors, year, abstract, page_count,
                                word_count, headings_json, warnings_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            paper["id"], paper["filename"], paper["title"], paper["authors"], paper["year"],
            paper["abstract"], paper["page_count"], paper["word_count"],
            json.dumps(paper["headings"], ensure_ascii=False),
            json.dumps(paper["warnings"], ensure_ascii=False),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ))
        db.executemany("INSERT INTO pages (paper_id, page_number, text) VALUES (?, ?, ?)", [
            (paper["id"], p["page"], p["text"]) for p in paper["pages"]
        ])
        db.executemany("""
            INSERT INTO chunks (paper_id, chunk_number, page_number, word_start, word_end, text)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            (paper["id"], c["chunk_number"], c["page"], c["word_start"], c["word_end"], c["text"])
            for c in paper["chunks"]
        ])
        # Store by content ID, never by untrusted original filename.
        pdf_path.write_bytes(pdf_bytes)
    return True


def repair_saved_paper(paper_id: str) -> dict[str, Any]:
    """Re-extract stored PDF pages/chunks atomically, preserving reviewed metadata.

    Existing paper ID, title, authors, year and saved PDF are retained.
    Semantic indexes and graph artifacts intentionally become stale when
    content changes; rebuild them from the app afterward.
    """
    from src.ingestion.pdf_reader import parse_pdf

    init_db()
    path = UPLOAD_DIR / f"{paper_id}.pdf"
    if not path.is_file():
        raise FileNotFoundError("Original PDF is missing from the local uploads folder")
    existing = get_paper(paper_id)
    if not existing:
        raise ValueError("Paper not found in library")
    content = path.read_bytes()
    repaired = parse_pdf(content, existing["filename"])
    if repaired["id"] != paper_id:
        raise ValueError("Stored PDF hash does not match the selected paper")
    with connect() as db:
        db.execute("""
            UPDATE papers SET abstract=?, page_count=?, word_count=?,
                              headings_json=?, warnings_json=? WHERE id=?
        """, (
            repaired["abstract"], repaired["page_count"], repaired["word_count"],
            json.dumps(repaired["headings"], ensure_ascii=False),
            json.dumps(repaired["warnings"], ensure_ascii=False), paper_id,
        ))
        db.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
        db.execute("DELETE FROM pages WHERE paper_id=?", (paper_id,))
        db.executemany("INSERT INTO pages (paper_id, page_number, text) VALUES (?, ?, ?)", [
            (paper_id, p["page"], p["text"]) for p in repaired["pages"]
        ])
        db.executemany("""
            INSERT INTO chunks (paper_id, chunk_number, page_number, word_start, word_end, text)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            (paper_id, c["chunk_number"], c["page"], c["word_start"], c["word_end"], c["text"])
            for c in repaired["chunks"]
        ])
    return {"id": paper_id, "pages": repaired["page_count"],
            "chunks": len(repaired["chunks"]), "headings": len(repaired["headings"]),
            "abstract_found": bool(repaired["abstract"]), "warnings": repaired["warnings"]}


def list_papers() -> list[dict[str, Any]]:
    init_db()
    with connect() as db:
        records = db.execute("""
            SELECT id, filename, title, authors, year, page_count, word_count, created_at
            FROM papers ORDER BY created_at DESC, title ASC
        """).fetchall()
        return [dict(r) for r in records]


def get_paper(paper_id: str) -> dict[str, Any] | None:
    with connect() as db:
        r = db.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        if not r:
            return None
        item = dict(r)
        item["headings"] = json.loads(item.pop("headings_json"))
        item["warnings"] = json.loads(item.pop("warnings_json"))
        return item


def get_pages(paper_id: str) -> list[dict[str, Any]]:
    with connect() as db:
        return [dict(r) for r in db.execute(
            "SELECT page_number, text FROM pages WHERE paper_id = ? ORDER BY page_number", (paper_id,)
        ).fetchall()]


def get_chunks(paper_id: str) -> list[dict[str, Any]]:
    with connect() as db:
        return [dict(r) for r in db.execute(
            "SELECT chunk_number, page_number, word_start, word_end, text FROM chunks WHERE paper_id = ? ORDER BY chunk_number",
            (paper_id,),
        ).fetchall()]



def get_all_searchable_chunks() -> list[dict[str, Any]]:
    """Return all text chunks with current paper titles for semantic retrieval."""
    with connect() as db:
        return [dict(r) for r in db.execute("""
            SELECT c.paper_id, c.chunk_number, c.page_number, c.word_start,
                   c.word_end, c.text, p.title, p.filename
            FROM chunks AS c INNER JOIN papers AS p ON p.id = c.paper_id
            WHERE LENGTH(TRIM(c.text)) > 0
            ORDER BY c.paper_id ASC, c.chunk_number ASC
        """).fetchall()]


def update_metadata(paper_id: str, title: str, authors: str | None, year: int | None) -> None:
    title = title.strip()
    if not title:
        raise ValueError("Title cannot be empty")
    if year is not None and not (1800 <= year <= 2100):
        raise ValueError("Year should be between 1800 and 2100")
    with connect() as db:
        db.execute("UPDATE papers SET title = ?, authors = ?, year = ? WHERE id = ?", (
            title, authors.strip() if authors and authors.strip() else None, year, paper_id,
        ))


def search_chunks(query: str, limit: int = 35) -> list[dict[str, Any]]:
    """Simple literal keyword search; semantic retrieval arrives in v0.2."""
    term = query.strip()
    if not term:
        return []
    # Escaping for LIKE ensures % and _ are literal rather than wildcard controls.
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    with connect() as db:
        results = db.execute("""
            SELECT p.title, c.paper_id, c.page_number, c.chunk_number, c.text
            FROM chunks c JOIN papers p ON p.id = c.paper_id
            WHERE c.text LIKE ? ESCAPE '\\'
            ORDER BY p.title ASC, c.page_number ASC
            LIMIT ?
        """, (f"%{escaped}%", limit)).fetchall()
        return [dict(r) for r in results]


def delete_paper(paper_id: str) -> None:
    with connect() as db:
        db.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
    (UPLOAD_DIR / f"{paper_id}.pdf").unlink(missing_ok=True)


def export_paper(paper_id: str) -> dict[str, Any] | None:
    paper = get_paper(paper_id)
    if not paper:
        return None
    paper["pages"] = get_pages(paper_id)
    paper["chunks"] = get_chunks(paper_id)
    return paper


def library_stats() -> dict[str, int]:
    with connect() as db:
        r = db.execute("SELECT COUNT(*) AS papers, COALESCE(SUM(page_count), 0) AS pages, COALESCE(SUM(word_count), 0) AS words FROM papers").fetchone()
        chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {**dict(r), "chunks": chunks}
