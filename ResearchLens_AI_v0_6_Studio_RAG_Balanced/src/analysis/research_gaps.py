"""Research Gap Radar v0.6: inspectable, corpus-limited *candidate* ideas.

Only source-anchored observation, never a statement of global research novelty.
Uses simple text cues and graph coverage; NOT literature completeness or LLM proof.
The bundled demo PDFs are fictional and must not be used as scientific findings.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DATA_DIR

GAP_VERSION = 1
GAP_FILE = DATA_DIR / 'gap_radar' / 'gap_candidates.json'
CUES = re.compile(
    r'\b(?:limitation|limitations|limited|challenge|challenges|future work|'
    r'future research|not evaluated|not tested|has not been|have not been|'
    r'lacks?|insufficient|remains unclear|underexplored|small sample|'
    r'poor generalization|only evaluated|not investigated)\b', re.I)
NEGATING_CONTEXT = re.compile(r'\b(?:no limitations|without limitations)\b', re.I)
SPLIT_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')
KEYWORDS = re.compile(r'[A-Za-z][A-Za-z0-9-]{2,}')
STOPWORDS = set("""the and for with from into that this these those then than where were which while what when also over under about into across has have had their our your does not now through within after before between above below would could should some many only work future results study paper papers limitation limitations research method model dataset data system systems experiments experiment findings claimed reported paper studies retrieval evidence analysis limitations experimental synthetic fictional demonstration researchlens source sources authors provided shown shows results use using used few more most such an are was be been being because did can out how why still further need needs requires required other report study""".split())


def source_is_demo(paper: dict) -> bool:
    return bool('demo_' in str(paper.get('filename', '')).casefold() or
                'synthetic' in str(paper.get('title', '')).casefold() or
                'toy benchmark' in str(paper.get('title', '')).casefold())


def signature(graph: dict, chunks: list[dict], papers: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(f'{GAP_VERSION}|' .encode())
    h.update(str(graph.get('signature', '')).encode())
    for p in sorted(papers, key=lambda p: p['id']):
        h.update(json.dumps([p['id'], p['title'], p.get('filename')], ensure_ascii=False).encode())
    for c in sorted(chunks, key=lambda c:(c['paper_id'], c['chunk_number'])):
        h.update(json.dumps([c['paper_id'], c['chunk_number'], c['page_number'], c['text']], ensure_ascii=False).encode())
    return h.hexdigest()


def split_sentences(text: str) -> list[str]:
    # Keep source text unchanged so evidence can be verified against PDF chunks.
    return [x.strip() for x in SPLIT_SENTENCE.split(text.replace('\n', ' ')) if 45 <= len(x.strip()) <= 650]


def _tokens(text: str) -> set[str]:
    return {t.casefold() for t in KEYWORDS.findall(text)
            if t.casefold() not in STOPWORDS and len(t) >= 4}


def extract_limitations(chunks: list[dict], papers: list[dict]) -> list[dict]:
    """Extract explicitly cued candidate limitation passages with original pages."""
    lookup = {p['id']:p for p in papers}
    result, seen = [], set()
    for chunk in chunks:
        paper = lookup.get(chunk['paper_id'])
        if paper is None:
            continue
        for sentence in split_sentences(str(chunk['text'])):
            if not CUES.search(sentence) or NEGATING_CONTEXT.search(sentence):
                continue
            normalized = ' '.join(sentence.casefold().split())
            key = (chunk['paper_id'], normalized)
            if key in seen: continue
            seen.add(key)
            result.append({
                'paper_id':chunk['paper_id'], 'paper_title':paper['title'],
                'filename':paper.get('filename', ''),
                'page_number':int(chunk['page_number']),
                'chunk_number':int(chunk['chunk_number']),
                'quote':sentence, 'synthetic_demo':source_is_demo(paper),
                'terms': sorted(_tokens(sentence)),
            })
    return result


def generate_gap_candidates(graph: dict, chunks: list[dict], papers: list[dict],
                            max_candidates: int = 25) -> dict[str, Any]:
    if not 1 <= max_candidates <= 100:
        raise ValueError('max_candidates must be 1..100')
    if not isinstance(graph, dict) or not graph.get('signature'):
        raise ValueError('Build an evidence-linked research graph first')
    lookup = {p['id']: p for p in papers}
    limitations = extract_limitations(chunks, papers)
    candidates = []
    # 1. Literal limitation excerpts: each candidate includes only the exact
    # supporting sentence, not an invented claim about the broader literature.
    for item in limitations:
        candidates.append({
            'id': 'lim:' + hashlib.sha256((item['paper_id']+'|'+item['quote']).encode()).hexdigest()[:16],
            'kind': 'Stated limitation / open question',
            'title': 'Review this source-stated limitation',
            'observation': 'One uploaded paper contains a limitation or open-question cue. '
                           'Read the supporting passage to decide whether it describes a genuine research limitation.',
            'suggested_question': 'Does this limitation remain relevant when compared with other papers in the uploaded collection?',
            'paper_count': 1,
            'coverage_count': 1,
            'score': 1.0,
            'score_explanation': 'Evidence count: 1 source passage. Not a novelty or accuracy probability.',
            'evidence':[item], 'synthetic_demo':item['synthetic_demo'],
            'review_status':'not_reviewed',
        })
    # 2. Cross-paper coverage differences from explicit MENTIONS edges.
    # A mere absent term is NOT a confirmed gap: frame it as an audit question.
    paper_nodes = {n['id']: n for n in graph.get('nodes', []) if n.get('kind')=='Paper'}
    entity_nodes = {n['id']: n for n in graph.get('nodes', [])
                    if n.get('kind') in {'Method', 'Dataset', 'Concept'}}
    by_entity: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    current_chunk_keys = {(c['paper_id'], int(c['page_number']), int(c['chunk_number']))
                          for c in chunks}
    for edge in graph.get('edges', []):
        if edge.get('relation')!='MENTIONS' or edge.get('source') not in paper_nodes or edge.get('target') not in entity_nodes:
            continue
        pid = paper_nodes[edge['source']]['paper_id']
        if pid not in lookup: continue
        for ev in edge.get('evidence', []):
            if (ev.get('paper_id') == pid and ev.get('quote') and
                    (pid, int(ev['page_number']), int(ev['chunk_number'])) in current_chunk_keys):
                by_entity[edge['target']][pid].append(ev)
    for entity_id, mentions in by_entity.items():
        if len(lookup)<2 or not (1 <= len(mentions)<len(lookup)):
            continue
        node = entity_nodes[entity_id]
        evidence = []
        for pid, examples in sorted(mentions.items()):
            example = examples[0]
            paper=lookup[pid]
            evidence.append({
                'paper_id':pid, 'paper_title':paper['title'], 'filename':paper.get('filename', ''),
                'page_number':int(example['page_number']), 'chunk_number':int(example['chunk_number']),
                'quote':example['quote'], 'synthetic_demo':source_is_demo(paper),
            })
        n=len(evidence)
        candidates.append({
            'id':'cov:'+entity_id,
            'kind':'Uneven topic coverage (not a verified research gap)',
            'title':f'Check coverage of {node["label"]}',
            'observation':f'The term “{node["label"]}” appears in {n} of {len(lookup)} uploaded papers. '
                          'Absence of a dictionary match is not evidence that other papers lack this technique.',
            'suggested_question':f'How do the uploaded papers differ in their discussion of {node["label"]}?',
            'paper_count':n,
            'coverage_count':n,
            'score':round(n / len(lookup), 3),
            'score_explanation':f'Mentioned papers / uploaded papers = {n}/{len(lookup)}. '
                                 'Coverage ratio is NOT a research novelty score.',
            'evidence':evidence, 'synthetic_demo':any(x['synthetic_demo'] for x in evidence),
            'review_status':'not_reviewed',
        })
    # Sort text-evidence limitation candidates first; then mention coverage.
    candidates.sort(key=lambda c:(c['kind']!='Stated limitation / open question', -c['paper_count'], c['title'], c['id']))
    candidates = candidates[:max_candidates]
    synthetic_papers = sum(source_is_demo(p) for p in papers)
    return {
        'version':GAP_VERSION,
        'created_at':datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'signature':signature(graph,chunks,papers),
        'graph_signature':graph['signature'],
        'corpus_papers':len(papers),
        'synthetic_papers':synthetic_papers,
        'mode':'Heuristic limitation cues and graph term coverage (no trained gap classifier)',
        'warning':'These are corpus-limited prompts for human review, not proven research gaps or global novelty claims.',
        'limitations_extracted':len(limitations),
        'candidates':candidates,
    }


def save_gap_candidates(payload: dict, path: Path = GAP_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def load_gap_candidates(path: Path = GAP_FILE) -> dict | None:
    try:
        obj=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(obj,dict) and obj.get('version')==GAP_VERSION and isinstance(obj.get('candidates'),list):
            return obj
    except (OSError,ValueError,TypeError):
        pass
    return None


def is_current(payload: dict | None, graph: dict, chunks: list[dict], papers: list[dict]) -> bool:
    return bool(payload and payload.get('signature')==signature(graph,chunks,papers))
