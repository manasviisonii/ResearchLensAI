"""No Ollama or external models required for reproducible v0.6 tests."""
import copy
from pathlib import Path

from src.graph.graph_builder import build_graph
from src.analysis.research_gaps import (
    extract_limitations, generate_gap_candidates, save_gap_candidates,
    load_gap_candidates, is_current,
)
from src.analysis.claim_comparison import (
    explicit_shared_context, validate_assessment, model_consistency_flags,
)


def fixture():
    papers = [
        {'id':'p1','title':'Demo Paper A','filename':'demo_01.pdf'},
        {'id':'p2','title':'Demo Paper B','filename':'demo_02.pdf'},
    ]
    chunks = [
        {'paper_id':'p1','page_number':2,'chunk_number':1,
         'text':'Our study has a limitation: the evaluation was limited to a small sample of questions. '
                'Sentence-BERT retrieves relevant evidence from an annotated dataset.'},
        {'paper_id':'p2','page_number':4,'chunk_number':1,
         'text':'The current analysis has limitations because the dataset is small and lacks external validation. '
                'The system performs keyword retrieval and human annotation.'},
    ]
    return papers,chunks,build_graph(chunks,papers)


def test_limits_have_real_source_page_and_demo_flag():
    papers,chunks,_=fixture()
    limits=extract_limitations(chunks,papers)
    assert len(limits)==2
    assert sorted(x['page_number'] for x in limits)==[2,4]
    assert all(x['synthetic_demo'] for x in limits)
    assert all(x['quote'] in next(c['text'] for c in chunks if c['paper_id']==x['paper_id']) for x in limits)


def test_radar_shows_reviewer_questions_not_verified_gap():
    papers,chunks,graph=fixture()
    report=generate_gap_candidates(graph,chunks,papers,30)
    assert report['synthetic_papers']==2
    assert report['limitations_extracted']==2
    assert report['candidates']
    assert all('verified' not in c['kind'].lower() or 'not a verified' in c['kind'].lower()
               for c in report['candidates'])
    assert all(c['review_status']=='not_reviewed' for c in report['candidates'])
    assert all(c['evidence'] for c in report['candidates'])
    assert any(c['kind'].startswith('Uneven topic') for c in report['candidates'])


def test_gap_cache_signature_changes_and_roundtrip(tmp_path):
    papers,chunks,graph=fixture()
    report=generate_gap_candidates(graph,chunks,papers)
    p=tmp_path/'radar.json'
    save_gap_candidates(report,p)
    assert load_gap_candidates(p)==report
    assert is_current(load_gap_candidates(p),graph,chunks,papers)
    revised=copy.deepcopy(chunks)
    revised[0]['text']+=' Added new test sentence.'
    assert not is_current(load_gap_candidates(p),graph,revised,papers)


def test_no_gap_from_empty_corpus_or_unanchored_graph():
    papers,chunks,graph=fixture()
    assert extract_limitations([],papers)==[]
    assert generate_gap_candidates(graph,[],papers)['candidates'] == []


def test_explicit_matching_context_detects_ollama_reasoning_inconsistency():
    a='Method Alpha reduces accuracy by 10 points versus Baseline B on Dataset Z under Setup S.'
    b='Method Alpha improves accuracy by 10 points versus Baseline B on Dataset Z under Setup S.'
    shared=explicit_shared_context(a,b)
    assert shared=={'dataset':'Z','baseline':'B','setup':'S','metric':'accuracy'}
    flags=model_consistency_flags('potential_conflict','not_comparable',
        'Different claims about accuracy change, no shared setup, dataset or metric.',shared)
    assert len(flags)==2


def test_model_classification_preserved_but_flagged():
    a='Method Alpha reduces accuracy by 10 points versus Baseline B on Dataset Z under Setup S.'
    b='Method Alpha improves accuracy by 10 points versus Baseline B on Dataset Z under Setup S.'
    p={'id':'demo-pair',
       'left':{'paper_id':'a','title':'Paper A','filename':'demo_a.pdf','page_number':1,'chunk_number':1,'text':a,'synthetic_demo':True},
       'right':{'paper_id':'b','title':'Paper B','filename':'demo_b.pdf','page_number':1,'chunk_number':1,'text':b,'synthetic_demo':True}}
    r=validate_assessment({'assessment':'potential_conflict','summary':'Potential toy discrepancy',
        'comparability':'not_comparable','reasoning':'no shared setup, dataset or metric',
        'missing_context':'Unknown'},p,'qwen2.5:3b')
    assert r['assessment']=='potential_conflict'
    assert r['quality_flags']
    assert r['explicit_shared_context']['baseline']=='B'
