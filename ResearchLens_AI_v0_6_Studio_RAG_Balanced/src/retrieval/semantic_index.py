"""Local Sentence-BERT + FAISS semantic index with source-level provenance.

All heavy model/index imports are intentionally lazy. The v0.1 application remains
usable without optional AI dependencies installed. This module never uses pickle.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from src.config import DATA_DIR

VECTOR_DIR = DATA_DIR / "vectorstore"
FAISS_FILE = VECTOR_DIR / "chunks.index"
MANIFEST_FILE = VECTOR_DIR / "manifest.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FORMAT_VERSION = 2


class Embedder(Protocol):
    def encode(self, texts: list[str] | str, **kwargs: Any) -> Any: ...


class SemanticIndexError(Exception):
    """User-fixable index build/load error."""


def corpus_signature(chunks: list[dict[str, Any]]) -> str:
    """Fingerprint searchable text and stable IDs, but not editable titles."""
    digest = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: (c["paper_id"], int(c["chunk_number"]))):
        record = [c["paper_id"], int(c["chunk_number"]), c["text"]]
        digest.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def get_manifest() -> dict[str, Any] | None:
    if not FAISS_FILE.exists() or not MANIFEST_FILE.exists():
        return None
    try:
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("version") != INDEX_FORMAT_VERSION:
            return None
        return manifest
    except (OSError, json.JSONDecodeError):
        return None


def index_is_current(chunks: list[dict[str, Any]], manifest: dict[str, Any] | None = None) -> bool:
    manifest = get_manifest() if manifest is None else manifest
    return bool(
        manifest
        and manifest.get("model_name") == MODEL_NAME
        and manifest.get("chunk_count") == len(chunks)
        and manifest.get("signature") == corpus_signature(chunks)
        and FAISS_FILE.exists()
    )


def _coerce_vectors(value: Any, expected_rows: int) -> np.ndarray:
    vectors = np.asarray(value, dtype=np.float32)
    if vectors.ndim == 1 and expected_rows == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2 or vectors.shape[0] != expected_rows or vectors.shape[1] < 1:
        raise SemanticIndexError("The embedding model returned an unexpected vector shape.")
    if not np.isfinite(vectors).all():
        raise SemanticIndexError("Embedding vectors contain invalid numeric values.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-10):
        raise SemanticIndexError("Embedding model returned an all-zero vector.")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def build_index(
    chunks: list[dict[str, Any]],
    model: Embedder,
    *,
    batch_size: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Build a persisted FAISS cosine-similarity index from current paper chunks.

    Writing temp artifacts and swapping manifest last avoids marking a partially
    written index as fresh when interrupted. Run with no concurrent builders.
    """
    if not chunks:
        raise SemanticIndexError("Upload at least one searchable PDF before building the index.")
    if not 1 <= batch_size <= 128:
        raise ValueError("batch_size must be between 1 and 128")
    try:
        import faiss
    except ImportError as exc:
        raise SemanticIndexError("FAISS is missing. Install requirements-ai.txt.") from exc

    ordered = sorted(chunks, key=lambda c: (c["paper_id"], int(c["chunk_number"])))
    texts = [str(c["text"]) for c in ordered]
    portions = []
    for start in range(0, len(texts), batch_size):
        part = texts[start : start + batch_size]
        batch = model.encode(
            part, batch_size=min(len(part), batch_size),
            show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True,
        )
        portions.append(_coerce_vectors(batch, len(part)))
        if progress:
            progress(min(start + len(part), len(texts)), len(texts))
    matrix = np.concatenate(portions, axis=0)
    dimension = int(matrix.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(matrix)
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    tmp_index = VECTOR_DIR / "chunks.index.partial"
    tmp_manifest = VECTOR_DIR / "manifest.json.partial"
    manifest: dict[str, Any] = {
        "version": INDEX_FORMAT_VERSION,
        "model_name": MODEL_NAME,
        "signature": corpus_signature(ordered),
        "chunk_count": len(ordered),
        "embedding_dimensions": dimension,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": [
            {"paper_id": c["paper_id"], "chunk_number": int(c["chunk_number"])}
            for c in ordered
        ],
    }
    try:
        faiss.write_index(index, str(tmp_index))
        tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_index, FAISS_FILE)
        os.replace(tmp_manifest, MANIFEST_FILE)
    finally:
        tmp_index.unlink(missing_ok=True)
        tmp_manifest.unlink(missing_ok=True)
    return manifest


def semantic_search(
    query: str,
    chunks: list[dict[str, Any]],
    model: Embedder,
    *,
    top_k: int = 5,
    balance_across_papers: bool = False,
) -> list[dict[str, Any]]:
    """Return ranked source chunks; optionally diversify coverage across papers.

    Balanced mode searches the WHOLE indexed corpus, then uses round-robin
    selection across papers ranked by their best matching passage. It does not
    improve factual truth or guarantee each paper contains relevant evidence.
    """
    query = query.strip()
    if not query:
        return []
    if len(query) > 2000:
        raise SemanticIndexError("Shorten your question to 2,000 characters or fewer.")
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be 1..20")

    manifest = get_manifest()
    if not index_is_current(chunks, manifest):
        raise SemanticIndexError("The index is absent or out of date. Click Build / Rebuild index.")
    try:
        import faiss
    except ImportError as exc:
        raise SemanticIndexError("FAISS is missing. Install requirements-ai.txt.") from exc

    indexed_by_key = {
        (c["paper_id"], int(c["chunk_number"])): c for c in chunks
    }
    if len(indexed_by_key) != len(chunks):
        raise SemanticIndexError("Duplicate chunk keys found in paper storage.")
    index = faiss.read_index(str(FAISS_FILE))
    if index.ntotal != len(manifest["rows"]) or index.d != int(manifest["embedding_dimensions"]):
        raise SemanticIndexError("Index file is inconsistent. Click Rebuild index.")
    query_vector = _coerce_vectors(model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    ), 1)
    if query_vector.shape[1] != index.d:
        raise SemanticIndexError("Embedding dimension changed. Click Rebuild index.")
    scores, ids = index.search(
        query_vector, index.ntotal if balance_across_papers else min(top_k, index.ntotal)
    )
    results: list[dict[str, Any]] = []
    for similarity, index_id in zip(scores[0], ids[0]):
        if int(index_id) < 0:
            continue
        row = manifest["rows"][int(index_id)]
        chunk = indexed_by_key.get((row["paper_id"], int(row["chunk_number"])))
        if chunk is None:
            raise SemanticIndexError("A source chunk was deleted. Click Rebuild index.")
        results.append({**chunk, "similarity": float(similarity)})
    if not balance_across_papers:
        return results

    # At most one passage per paper per round. A paper cannot monopolize the
    # context simply because its passages all rank highest globally.
    by_paper: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        by_paper.setdefault(str(result["paper_id"]), []).append(result)
    paper_order = sorted(by_paper, key=lambda pid: -by_paper[pid][0]["similarity"])
    diversified: list[dict[str, Any]] = []
    round_number = 0
    while len(diversified) < top_k:
        added = False
        for pid in paper_order:
            if len(by_paper[pid]) > round_number:
                diversified.append(by_paper[pid][round_number])
                added = True
                if len(diversified) >= top_k:
                    break
        if not added:
            break
        round_number += 1
    return diversified
