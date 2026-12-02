"""Graph software tests: fabricated test documents, no model downloads necessary."""
import json
from pathlib import Path

import pytest

from src.graph import graph_builder as gb


def fixture_data():
    p1 = {'id':'paper1', 'title':'Study One', 'filename':'study_one.pdf', 'year':2024}
    p2 = {'id':'paper2', 'title':'Study Two', 'filename':'study_two.pdf', 'year':2025}
    c1 = {'paper_id':'paper1', 'page_number':3, 'chunk_number':1,
          'text':('This study describes semantic retrieval in an NLP system. '
                  'Sentence-BERT can produce embeddings for scientific passages. '
                  'The system evaluates retrieved evidence using SQuAD and recall.'),
          'title':'Study One', 'filename':'study_one.pdf'}
    c2 = {'paper_id':'paper2', 'page_number':5, 'chunk_number':2,
          'text':('Semantic retrieval can retrieve relevant data from a set of papers. '
                  'A separate approach considers sentence embeddings and citation accuracy.'),
          'title':'Study Two', 'filename':'study_two.pdf'}
    return [p1,p2], [c1,c2]


def test_paper_method_dataset_metric_and_concept_nodes():
    papers, chunks = fixture_data()
    graph = gb.build_graph(chunks,papers)
    items = {(n['kind'],n['label']) for n in graph['nodes']}
    assert ('Paper','Study One') in items
    assert ('Paper','Study Two') in items
    assert ('Method','Sentence-BERT') in items
    assert ('Method','semantic retrieval') in items
    assert ('Dataset','SQuAD') in items
    assert ('Metric','recall') in items
    assert graph['stats']['papers'] == 2
    assert graph['stats']['edges'] > 0


def test_no_substring_misclassification_from_sentence_bert():
    papers, chunks = fixture_data()
    graph = gb.build_graph(chunks, papers)
    # Don't count 'BERT' as a distinct mention inside 'Sentence-BERT' only.
    assert not any(n['kind']=='Method' and n['label']=='BERT' for n in graph['nodes'])


def test_exact_page_and_original_excerpt_are_provenance():
    papers, chunks = fixture_data()
    graph = gb.build_graph(chunks,papers)
    edge = next(e for e in graph['edges'] if e['relation']=='MENTIONS'
                and any(n['id']==e['target'] and n['label']=='SQuAD' for n in graph['nodes']))
    ev = edge['evidence'][0]
    assert ev['paper_id'] == 'paper1'
    assert ev['page_number'] == 3
    assert ev['chunk_number'] == 1
    assert 'SQuAD' in ev['quote']
    assert edge['relation']=='MENTIONS'


def test_candidate_claims_are_unverified_literal_sentences():
    papers, chunks = fixture_data()
    graph=gb.build_graph(chunks,papers)
    claims=[n for n in graph['nodes'] if n['kind']=='Candidate claim']
    assert claims
    assert all(n['status']=='UNVERIFIED' for n in claims)
    for n in claims:
        ev=gb.evidence_for_node(graph,n['id'])
        assert ev and ev[0]['quote']==n['full_text']
        assert ev[0]['quote'] in next(x['text'] for x in chunks if x['paper_id']==n['paper_id'])


def test_graph_guided_retrieval_returns_original_chunks():
    papers,chunks=fixture_data()
    graph=gb.build_graph(chunks,papers)
    target=next(n['id'] for n in graph['nodes'] if n['label']=='semantic retrieval')
    results=gb.graph_retrieve(graph,chunks,target)
    assert {r['paper_id'] for r in results}=={'paper1','paper2'}
    assert len(gb.related_papers(graph,target)) == 2


def test_custom_terms_are_literal_no_invention():
    papers,chunks=fixture_data()
    graph=gb.build_graph(chunks,papers,extra_terms='citation accuracy, never-seen scientific jargon')
    assert any(n['label']=='citation accuracy' and n['kind']=='Concept' for n in graph['nodes'])
    assert not any(n['label']=='never-seen scientific jargon' for n in graph['nodes'])
    assert graph['extra_terms']==['citation accuracy','never-seen scientific jargon']


def test_no_claims_mode():
    papers,chunks=fixture_data()
    graph=gb.build_graph(chunks,papers,include_claims=False)
    assert graph['stats']['candidate_claims']==0


def test_graph_save_load_and_stale_signatures(tmp_path):
    papers,chunks=fixture_data()
    graph=gb.build_graph(chunks,papers)
    path=tmp_path/'graph.json'
    gb.save_graph(graph,path)
    loaded=gb.load_graph(path)
    assert loaded['stats'] == graph['stats']
    assert gb.graph_is_current(loaded,chunks,papers)
    changed_papers=[dict(p) for p in papers]
    changed_papers[0]['title']='Edited paper title'
    assert not gb.graph_is_current(loaded,chunks,changed_papers)
    changed_chunks=[dict(c) for c in chunks]
    changed_chunks[0]['text']+=' New text.'
    assert not gb.graph_is_current(loaded,changed_chunks,papers)


def test_invalid_custom_and_claim_limits():
    papers,chunks=fixture_data()
    with pytest.raises(ValueError):
        gb.build_graph(chunks,papers,max_claims_per_paper=101)
    graph=gb.build_graph(chunks,papers,extra_terms='  , , ; ; x, aaaaa')
    assert graph['extra_terms']==['aaaaa']
    with pytest.raises(ValueError):
        gb.graph_retrieve(graph,chunks,'anything',max_results=0)


def test_missing_corrupt_json_returns_none(tmp_path):
    path=tmp_path/'graph.json'
    assert gb.load_graph(path) is None
    path.write_text('{not json',encoding='utf-8')
    assert gb.load_graph(path) is None


def test_demo_papers_are_flagged_without_inventing_studies():
    papers,chunks=fixture_data()
    graph=gb.build_graph(chunks,papers)
    assert not any(n.get('synthetic_demo') for n in graph['nodes'])
    papers[0]['filename']='demo_01.pdf'
    graph=gb.build_graph(chunks,papers)
    assert any(n.get('synthetic_demo') for n in graph['nodes'])
