"""Fast tests using deterministic fake embeddings and FAISS API.

These validate local persistence, index staleness, retrieval mapping, page citations,
and guardrails. Actual model accuracy must be evaluated separately on real papers.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.retrieval import semantic_index as semantic


class FakeEmbedder:
    """Predictable test doubles, not an NLP/ML model."""
    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for t in texts:
            t = t.lower()
            rows.append([
                1.0 if any(w in t for w in ["answers", "unsupported", "retrieval", "citations", "hallucination"]) else 0.0,
                1.0 if any(w in t for w in ["images", "camera", "vision"]) else 0.0,
                0.2,
            ])
        return np.array(rows, dtype=np.float32)


class FakeFlatIP:
    def __init__(self, d):
        self.d = d
        self.matrix = np.empty((0, d), dtype=np.float32)

    @property
    def ntotal(self):
        return len(self.matrix)

    def add(self, matrix):
        assert matrix.dtype == np.float32
        self.matrix = np.vstack([self.matrix, matrix])

    def search(self, queries, k):
        similarities = queries @ self.matrix.T
        top = np.argsort(-similarities, axis=1)[:, :k]
        scores = np.take_along_axis(similarities, top, axis=1)
        return scores, top.astype(np.int64)


def fake_write(index, filename):
    with Path(filename).open("wb") as handle:
        np.save(handle, index.matrix)


def fake_read(filename):
    with Path(filename).open("rb") as handle:
        m = np.load(handle, allow_pickle=False)
    index = FakeFlatIP(m.shape[1])
    index.add(m)
    return index


@pytest.fixture
def fake_index(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic, "VECTOR_DIR", tmp_path)
    monkeypatch.setattr(semantic, "FAISS_FILE", tmp_path / "index")
    monkeypatch.setattr(semantic, "MANIFEST_FILE", tmp_path / "manifest.json")
    monkeypatch.setitem(sys.modules, "faiss", types.SimpleNamespace(
        IndexFlatIP=FakeFlatIP,
        read_index=fake_read,
        write_index=fake_write,
    ))


def sample_chunks():
    return [
        {"paper_id": "paper-z", "chunk_number": 0, "page_number": 3,
         "title": "Evidence Paper", "filename": "evidence.pdf",
         "text": "Retrieval uses citations to prevent unsupported answers."},
        {"paper_id": "paper-a", "chunk_number": 0, "page_number": 8,
         "title": "Camera Paper", "filename": "camera.pdf",
         "text": "A camera identifies objects using images and vision."},
    ]


def test_fingerprint_ignores_titles_but_not_text():
    chunks = sample_chunks()
    first = semantic.corpus_signature(chunks)
    assert first == semantic.corpus_signature(list(reversed(chunks)))
    chunks[0]["title"] = "Manually corrected title"
    assert semantic.corpus_signature(chunks) == first
    chunks[0]["text"] += " More evidence."
    assert semantic.corpus_signature(chunks) != first


def test_build_search_sources_staleness_and_rebuild(fake_index):
    chunks = sample_chunks()
    progress = []
    manifest = semantic.build_index(chunks, FakeEmbedder(), batch_size=1,
                                    progress=lambda done, total: progress.append((done, total)))
    assert manifest["chunk_count"] == 2
    assert progress == [(1, 2), (2, 2)]
    assert semantic.index_is_current(chunks)
    results = semantic.semantic_search("How are unsupported answers prevented?", chunks, FakeEmbedder(), top_k=2)
    assert results[0]["title"] == "Evidence Paper"
    assert results[0]["page_number"] == 3
    assert results[0]["filename"] == "evidence.pdf"
    assert 0 <= results[0]["similarity"] <= 1
    reduced = chunks[:1]
    assert not semantic.index_is_current(reduced)
    with pytest.raises(semantic.SemanticIndexError, match="out of date"):
        semantic.semantic_search("retrieval", reduced, FakeEmbedder())
    semantic.build_index(reduced, FakeEmbedder())
    assert semantic.index_is_current(reduced)


def test_cannot_search_without_index(fake_index):
    with pytest.raises(semantic.SemanticIndexError, match="absent or out of date"):
        semantic.semantic_search("retrieval", sample_chunks(), FakeEmbedder())


def test_bad_query_and_empty_index(fake_index):
    with pytest.raises(semantic.SemanticIndexError, match="Upload"):
        semantic.build_index([], FakeEmbedder())
    assert semantic.semantic_search("", sample_chunks(), FakeEmbedder()) == []
    with pytest.raises(semantic.SemanticIndexError, match="2,000"):
        semantic.semantic_search("a" * 2001, sample_chunks(), FakeEmbedder())
