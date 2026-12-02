"""Centralized paths and app limits."""
from __future__ import annotations
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RESEARCHLENS_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "researchlens.db"
MAX_PDF_MB = 25
MAX_PAGES = 300
CHUNK_WORDS = 280
CHUNK_OVERLAP = 50


def ensure_data_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
