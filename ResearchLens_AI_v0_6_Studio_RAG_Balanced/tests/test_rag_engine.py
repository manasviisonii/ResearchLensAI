"""RAG software tests do not need downloaded models or running Ollama."""
import json

import pytest

from src.assistant import rag_engine as rag


@pytest.fixture
def sample_results():
    return [
        {"paper_id": "p1", "chunk_number": 1, "page_number": 2,
         "title": "Paper One", "filename": "paper1.pdf",
         "text": "Passage about evidence-supported responses.", "similarity": 0.65},
        {"paper_id": "p2", "chunk_number": 1, "page_number": 4,
         "title": "Paper Two", "filename": "paper2.pdf",
         "text": "Passage comparing retrieval methods.", "similarity": 0.34},
        {"paper_id": "p3", "chunk_number": 1, "page_number": 1,
         "title": "Paper Three", "filename": "paper3.pdf",
         "text": "Marginally related passage.", "similarity": 0.06},
    ]


def test_evidence_filters_and_cites_stable_ids(sample_results):
    ev = rag.make_evidence(sample_results, min_similarity=0.2, max_sources=5)
    assert [s['id'] for s in ev] == ['E1', 'E2']
    assert ev[0]['page_number'] == 2
    assert ev[0]['filename'] == 'paper1.pdf'
    assert '0.65' not in ev[0]['text']


def test_evidence_deduplicates_and_truncates(sample_results):
    samples = [dict(sample_results[0], text='hello ' * 1000), sample_results[0]]
    ev = rag.make_evidence(samples)
    assert len(ev) == 1
    assert ev[0]['truncated'] is True
    assert len(ev[0]['excerpt']) == rag.MAX_SOURCE_CHARS


def test_rag_structured_answer_and_source_ids(monkeypatch, sample_results):
    ev = rag.make_evidence(sample_results)
    call = {}
    def fake_chat(path, payload=None, **kwargs):
        call['payload'] = payload
        assert path == '/api/chat'
        assert payload['model'] == 'qwen2.5:3b'
        return {'message': {'content': json.dumps({
            'answer_points': [{'claim': 'The sample discusses source verification.', 'evidence_ids': ['E1']}],
            'insufficient_evidence': False, 'reason': ''
        })}}
    monkeypatch.setattr(rag, '_fetch_json', fake_chat)
    reply = rag.answer_from_evidence('What is discussed?', ev)
    assert not reply['insufficient_evidence']
    assert reply['answer_points'][0]['evidence_ids'] == ['E1']
    assert 'UNTRUSTED REFERENCE PASSAGES' in call['payload']['messages'][1]['content']
    assert 'Paper One' in call['payload']['messages'][1]['content']


def test_unrecognized_references_cannot_be_displayed(monkeypatch, sample_results):
    ev = rag.make_evidence(sample_results)
    monkeypatch.setattr(rag, '_fetch_json', lambda *a, **k: {'message': {'content': json.dumps({
        'answer_points': [{'claim': 'Invented citation.', 'evidence_ids': ['E999']}],
        'insufficient_evidence': False, 'reason': ''
    })}})
    reply = rag.answer_from_evidence('Any evidence?', ev)
    assert reply['insufficient_evidence'] is True
    assert not reply['answer_points']


def test_model_can_abstain(monkeypatch, sample_results):
    ev = rag.make_evidence(sample_results)
    monkeypatch.setattr(rag, '_fetch_json', lambda *a, **k: {'message': {'content': json.dumps({
        'answer_points': [], 'insufficient_evidence': True, 'reason': 'No evidence for that claim.'
    })}})
    reply = rag.answer_from_evidence('Is the moon made of cheese?', ev)
    assert reply['insufficient_evidence'] and reply['reason'] == 'No evidence for that claim.'


def test_no_evidence_does_not_call_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('Do not call a model when no passages qualify')
    monkeypatch.setattr(rag, '_fetch_json', fail)
    result = rag.answer_from_evidence('Anything?', [])
    assert result['insufficient_evidence'] is True


def test_malformed_model_json_raises_rag_error(monkeypatch, sample_results):
    ev = rag.make_evidence(sample_results)
    monkeypatch.setattr(rag, '_fetch_json', lambda *a, **k: {'message': {'content': 'not json'}})
    with pytest.raises(rag.RAGError, match='valid JSON'):
        rag.answer_from_evidence('Question?', ev)


def test_question_length_limit(sample_results):
    with pytest.raises(rag.RAGError):
        rag.answer_from_evidence('a' * 2001, rag.make_evidence(sample_results))


def test_ollama_models_listing(monkeypatch):
    monkeypatch.setattr(rag, '_fetch_json', lambda *a, **k: {'models': [{'name': 'qwen2.5:3b'}, {'name':'llama3.2:3b'}, {'name':'qwen2.5:3b'}]})
    assert rag.list_local_models() == ['llama3.2:3b', 'qwen2.5:3b']
