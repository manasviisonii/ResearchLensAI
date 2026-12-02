"""Regression tests for cross-paper evidence balance without Ollama or model downloads."""
import json
import pytest
from src.retrieval import semantic_index as sem
from src.assistant import rag_engine as rag
from tests.test_semantic_search import fake_index, FakeEmbedder  # noqa: F401


def test_balanced_retrieval_does_not_let_one_paper_dominate(fake_index):
    chunks = [
        {"paper_id": "a", "chunk_number": i, "page_number": i + 1,
         "title": "A", "filename": "a.pdf", "text": "retrieval evidence and factual grounding"}
        for i in range(6)
    ] + [
        {"paper_id": "b", "chunk_number": 0, "page_number": 1,
         "title": "B", "filename": "b.pdf", "text": "retrieval grounding and critique"},
        {"paper_id": "c", "chunk_number": 0, "page_number": 1,
         "title": "C", "filename": "c.pdf", "text": "retrieval search corrective approach"},
    ]
    sem.build_index(chunks, FakeEmbedder())
    balanced = sem.semantic_search("retrieval evidence", chunks, FakeEmbedder(),
                                   top_k=6, balance_across_papers=True)
    assert len(balanced) == 6
    assert {x["paper_id"] for x in balanced[:3]} == {"a", "b", "c"}
    assert sum(x["paper_id"] == "a" for x in balanced) <= 4
    assert all("similarity" in x for x in balanced)


def test_old_global_retrieval_still_supported(fake_index):
    chunks = [
        {"paper_id": "a", "chunk_number": 0, "page_number": 1,
         "title": "A", "filename": "a.pdf", "text": "retrieval knowledge"},
        {"paper_id": "b", "chunk_number": 0, "page_number": 1,
         "title": "B", "filename": "b.pdf", "text": "unrelated images"},
    ]
    sem.build_index(chunks, FakeEmbedder())
    assert len(sem.semantic_search("retrieval knowledge", chunks, FakeEmbedder(), top_k=1)) == 1


def test_comparison_prompt_and_missing_citation_warning(monkeypatch):
    evidence = rag.make_evidence([
        {"paper_id": "a", "chunk_number": 0, "page_number": 1,
         "title": "A", "filename": "a.pdf", "text": "retrieval method", "similarity": .6},
        {"paper_id": "b", "chunk_number": 0, "page_number": 1,
         "title": "B", "filename": "b.pdf", "text": "critic model", "similarity": .5},
    ], max_sources=2)
    seen = {}
    def fake_chat(path, payload, **kwargs):
        seen['prompt'] = payload['messages'][1]['content']
        return {"message": {"content": json.dumps({
            "answer_points": [{"claim": "One claim", "evidence_ids": ["E1"]}],
            "insufficient_evidence": False, "reason": ""})}}
    monkeypatch.setattr(rag, '_fetch_json', fake_chat)
    answer = rag.answer_from_evidence("Compare A and B", evidence, comparison_mode=True)
    assert "COMPARISON MODE" in seen['prompt']
    assert "B" in answer['coverage_warning']
    assert answer['answer_points'][0]['claim'] == "One claim"


def test_evidence_limit_extended_to_nine():
    items = [
        {"paper_id": f"p{i}", "chunk_number": 0, "page_number": 1,
         "title": f"Paper {i}", "filename": "x.pdf", "text": "Evidence", "similarity": .4}
        for i in range(9)
    ]
    assert len(rag.make_evidence(items, max_sources=9)) == 9
