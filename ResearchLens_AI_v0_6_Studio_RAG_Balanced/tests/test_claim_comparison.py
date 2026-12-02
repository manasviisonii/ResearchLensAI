"""No cloud or Ollama access needed. Regression tests for scientific caution and provenance."""
import copy
import json
from pathlib import Path

import pytest
from src.analysis import claim_comparison as cc
from src.graph.graph_builder import build_graph
from src.ingestion.pdf_reader import parse_pdf


def demo_data():
    docs = [
        ('paper-a', 'Toy Study A', 'demo_03_toy_positive.pdf',
         'This fictional experiment reports Method Alpha improves accuracy by 10 points over Baseline B on Dataset Z under Setup S.'),
        ('paper-b', 'Toy Study B', 'demo_04_toy_negative.pdf',
         'This fictional experiment reports Method Alpha reduces accuracy by 10 points over Baseline B on Dataset Z under Setup S.'),
    ]
    papers, chunks = [], []
    for pid,title,filename,text in docs:
        papers.append({'id': pid, 'title': title, 'filename':filename, 'year':2026})
        chunks.append({'paper_id':pid, 'page_number':5, 'chunk_number':1, 'text':text,
                       'title':title,'filename':filename})
    return papers,chunks


def pairs_fixture():
    papers,chunks=demo_data()
    graph=build_graph(chunks,papers)
    claims=cc.claims_from_graph(graph,papers)
    return cc.candidate_pairs(claims), graph, papers


def mock_payload(assessment='potential_conflict'):
    return {'message':{'content':json.dumps({
        'assessment':assessment,
        'summary':'Fictional sentences use opposing directions.',
        'comparability':'The same toy dataset, setup and metric are mentioned.',
        'reasoning':'One says improves and the other says reduces.',
        'missing_context':'No actual experiment exists.',
    })}}


def test_extracts_literal_sentences_and_original_sources():
    pair,graph,papers=pairs_fixture()
    assert pair
    assert pair[0]['left']['paper_id'] != pair[0]['right']['paper_id']
    for source in (pair[0]['left'],pair[0]['right']):
        assert source['page_number']==5
        assert source['chunk_number']==1
        assert source['synthetic_demo']
        assert 'fictional experiment reports' in source['text']


def test_paired_only_across_papers_and_stable_identifier():
    pairs,graph,papers=pairs_fixture()
    assert len(pairs)==1
    original = pairs[0]
    assert cc.pair_id(original['right'],original['left'])==original['id']
    assert cc.candidate_pairs([original['left']])==[]
    with pytest.raises(ValueError): cc.candidate_pairs([original['left']],min_shared_terms=0)
    with pytest.raises(ValueError): cc.candidate_pairs([original['left']],max_pairs=501)


def test_ollama_json_is_structured_and_uses_explicit_source_quotes(monkeypatch):
    pair,graph,papers=pairs_fixture()
    captured={}
    def fake(path,payload,timeout):
        captured['payload']=payload
        return mock_payload()
    monkeypatch.setattr(cc,'_fetch_json',fake)
    result=cc.analyze_pair(pair[0], 'qwen2.5:3b')
    assert result['assessment']=='potential_conflict'
    assert result['human_status']=='not_reviewed'
    assert result['source_a']['page_number']==5
    assert result['source_a']['text']==pair[0]['left']['text']
    assert result['source_b']['text']==pair[0]['right']['text']
    assert result['synthetic_demo']
    assert captured['payload']['messages'][0]['role']=='system'
    assert 'UNTRUSTED' in captured['payload']['messages'][0]['content']
    assert captured['payload']['options']['temperature']==0


def test_unknown_and_invalid_model_output_cannot_be_saved_as_label():
    pair,_,_=pairs_fixture()
    with pytest.raises(cc.RAGError):
        cc.validate_assessment({'assessment':'scientifically_proven','summary':'yes','reasoning':'yes'},pair[0], 'model')
    with pytest.raises(cc.RAGError):
        cc.validate_assessment({'assessment':'compatible','summary':'','reasoning':'yes'},pair[0], 'model')


def test_save_load_and_corpus_invalidation(tmp_path):
    pairs,graph,_=pairs_fixture()
    raw={
        'assessment':'uncertain','summary':'Source details are not enough',
        'comparability':'Unknown', 'reasoning':'Experimental conditions need inspection',
        'missing_context':'Method settings'
    }
    review=cc.validate_assessment(raw,pairs[0],'model')
    path=tmp_path/'reviews.json'
    cc.save_review(review,graph['signature'],path)
    assert cc.current_reviews(graph['signature'],path)[pairs[0]['id']]['assessment']=='uncertain'
    assert cc.current_reviews('changed-signature',path)=={}
    with pytest.raises(ValueError):
        cc.save_review(dict(review,human_status='proven_by_AI'),graph['signature'],path)
    cc.save_review(dict(review,human_status='needs_more_evidence'),graph['signature'],path)
    assert cc.current_reviews(graph['signature'],path)[pairs[0]['id']]['human_status']=='needs_more_evidence'
    cc.save_review(review, 'new-sig', path)
    assert cc.current_reviews(graph['signature'],path)=={}
    assert len(cc.current_reviews('new-sig',path)) == 1


def test_demo_pdfs_are_valid_with_opposed_toy_claims():
    root=Path(__file__).resolve().parents[1]
    papers=[]; chunks=[]
    for i,filename in enumerate(('demo_03_toy_positive.pdf','demo_04_toy_negative.pdf')):
        data=(root/'demo'/'papers'/filename).read_bytes()
        doc=parse_pdf(data,filename)
        assert doc['page_count']==1
        assert 'FICTIONAL SOFTWARE DEMO' in doc['pages'][0]['text']
        paper_id=f'demo{i}'
        papers.append({'id':paper_id,'title':doc['title'],'filename':filename,'year':2026})
        chunks.extend({'paper_id':paper_id,'page_number':c['page'],'chunk_number':c['chunk_number'],
                       'text':c['text']} for c in doc['chunks'])
    graph=build_graph(chunks,papers)
    claims=cc.claims_from_graph(graph,papers)
    pairs=cc.candidate_pairs(claims)
    assert any('improves accuracy' in p['left']['text']+p['right']['text']
               and 'reduces accuracy' in p['left']['text']+p['right']['text'] for p in pairs)
    assert all('NOT SCIENTIFIC EVIDENCE' not in c['text'] for c in claims)


def test_json_code_fence_and_trailing_text_accepted(monkeypatch):
    pairs, _, _ = pairs_fixture()
    payload = json.dumps({
        'assessment': 'potential_conflict',
        'summary': 'These toy claims disagree on direction.',
        'comparability': 'Same synthetic setup.',
        'reasoning': 'Opposite effects are stated.',
        'missing_context': 'No real experiment.',
    })
    monkeypatch.setattr(cc, '_fetch_json', lambda *args, **kwargs: {
        'message': {'content': 'Here is my assessment:\n```json\n' + payload + '\n```'},
    })
    assert cc.analyze_pair(pairs[0])['assessment'] == 'potential_conflict'


def test_first_malformed_response_uses_json_retry(monkeypatch):
    pairs, _, _ = pairs_fixture()
    calls = []
    def fake(path, payload, timeout):
        calls.append(payload)
        if len(calls) == 1:
            return {'message': {'content': '{"assessment": "potential_conflict", "summary":'}}
        return mock_payload()
    monkeypatch.setattr(cc, '_fetch_json', fake)
    result = cc.analyze_pair(pairs[0])
    assert result['assessment'] == 'potential_conflict'
    assert len(calls) == 2
    assert calls[0]['format'] == cc.SCHEMA
    assert calls[1]['format'] == 'json'
    assert calls[1]['options']['num_predict'] > calls[0]['options']['num_predict']


def test_invalid_assessment_retried_and_not_accepted(monkeypatch):
    pairs, _, _ = pairs_fixture()
    calls = []
    def fake(path, payload, timeout):
        calls.append(payload)
        if len(calls) == 1:
            return mock_payload('scientifically_proven')
        return mock_payload('uncertain')
    monkeypatch.setattr(cc, '_fetch_json', fake)
    assert cc.analyze_pair(pairs[0])['assessment'] == 'uncertain'
    assert len(calls) == 2


def test_repeated_malformed_response_never_saves_fabricated_result(monkeypatch):
    pairs, _, _ = pairs_fixture()
    calls = []
    def fake(path, payload, timeout):
        calls.append(1)
        return {'message': {'content': '```json {"assessment":'}}
    monkeypatch.setattr(cc, '_fetch_json', fake)
    with pytest.raises(cc.RAGError, match='after two attempts'):
        cc.analyze_pair(pairs[0])
    assert len(calls) == 2


def test_transport_error_propagates_without_retries(monkeypatch):
    pairs, _, _ = pairs_fixture()
    calls = []
    def fake(path, payload, timeout):
        calls.append(1)
        raise cc.RAGError('Cannot connect to Ollama')
    monkeypatch.setattr(cc, '_fetch_json', fake)
    with pytest.raises(cc.RAGError, match='Cannot connect'):
        cc.analyze_pair(pairs[0])
    assert len(calls) == 1
