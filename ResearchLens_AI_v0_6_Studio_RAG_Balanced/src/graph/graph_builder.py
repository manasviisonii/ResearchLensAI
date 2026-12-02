"""Evidence-linked, inspectable research knowledge graph (v0.4).

This is an explainable *heuristic* information extraction prototype, not model-trained
scientific relation extraction. MENTIONS is not USED/EVALUATED/PROVED. Candidate
claims are literal source sentences awaiting review, not verified facts.

Persistent graph uses JSON (no pickle) and is rebuilt when the corpus changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DATA_DIR

GRAPH_DIR = DATA_DIR / 'graphstore'
GRAPH_FILE = GRAPH_DIR / 'research_graph.json'
GRAPH_VERSION = 1

# Domain vocabulary is deliberately modest; users can extend it through the UI.
# Terms only become nodes if their literal words appear in a PDF source chunk.
LEXICON = {
    'Method': [
        'Sentence-BERT', 'SBERT', 'BERT', 'FAISS', 'BM25', 'TF-IDF', 'TextRank',
        'keyword retrieval', 'semantic retrieval', 'dense retrieval',
        'retrieval-augmented generation', 'RAG', 'GraphRAG', 'entity extraction',
        'natural language inference', 'NLI', 'claim verification', 'evidence verification',
        'citation-aware response', 'vector embeddings', 'human annotation',
        'transformer', 'graph neural network', 'cross encoder', 'reranking',
    ],
    'Dataset': [
        'SQuAD', 'Natural Questions', 'MS MARCO', 'HotpotQA', 'FEVER', 'SciFact',
        'PubMedQA', 'BioASQ', 'TriviaQA', 'BEIR', 'MultiHop-RAG', 'Arxiv',
    ],
    'Metric': [
        'precision', 'recall', 'F1 score', 'F1-score', 'accuracy', 'exact match',
        'recall@5', 'MRR', 'mean reciprocal rank', 'citation accuracy',
        'faithfulness', 'cosine similarity',
    ],
    'Concept': [
        'question answering', 'knowledge graph', 'research gap', 'limitations',
        'hallucination', 'factual evidence', 'source provenance', 'source citation',
        'page citation', 'claim', 'retrieval', 'language model', 'embedding',
        'contradiction', 'source tracking', 'document intelligence',
        'multi-column PDF', 'multi-column', 'PDF extraction', 'semantic search',
        'scientific evidence', 'human review', 'cross-domain', 'evaluation',
    ],
}

# These tokens suggest a sentence might express an assertion or limitation.
# The UI clearly marks them as heuristic and UNVERIFIED.
CLAIM_CUES = re.compile(
    r'\b(?:suggests?|proposes?|concludes?|reports?|finds?|found|shows?|indicates?|'
    r'demonstrates?|improves?|reduces?|requires?|supports?|fails?|guarantees?|'
    r'could|should|may|might|can|cannot|include|includes|remain|remains)\b',
    re.IGNORECASE,
)


def _hash(*parts: Any) -> str:
    return hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).hexdigest()[:16]


def _term_pattern(term: str) -> re.Pattern[str]:
    # Anchors avoid matching 'rag' in 'storage' and 'bert' in 'robertson'.
    return re.compile(r'(?<!\w)' + re.escape(term).replace(r'\ ', r'\s+') + r'(?!\w)', re.I)


def _clean_terms(extra_terms: str | list[str] | None) -> list[str]:
    if isinstance(extra_terms, str):
        candidates = extra_terms.replace(';', '\n').replace(',', '\n').splitlines()
    else:
        candidates = extra_terms or []
    out = []
    for term in candidates[:120]:
        term = ' '.join(str(term).strip().split())
        if not (2 <= len(term) <= 65) or not re.search(r'[A-Za-z]', term):
            continue
        if term.casefold() not in {t.casefold() for t in out}:
            out.append(term)
    return out[:60]


def graph_signature(chunks: list[dict], papers: list[dict], extra_terms: str | list[str] | None = None,
                    include_claims: bool = True) -> str:
    """Titles and user vocabulary are included: metadata edits invalidate the graph."""
    h = hashlib.sha256()
    h.update(str(GRAPH_VERSION).encode())
    h.update(json.dumps(_clean_terms(extra_terms), ensure_ascii=False).encode())
    h.update(str(bool(include_claims)).encode())
    for p in sorted(papers, key=lambda x: x['id']):
        h.update(json.dumps([p['id'], p['title'], p.get('filename'), p.get('year')],
                            ensure_ascii=False).encode())
    for c in sorted(chunks, key=lambda x: (x['paper_id'], int(x['chunk_number']))):
        h.update(json.dumps([c['paper_id'], c['chunk_number'], c['page_number'], c['text']],
                            ensure_ascii=False).encode())
    return h.hexdigest()


def _snippet(text: str, start: int, end: int, radius: int = 115) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return ('…' if left else '') + text[left:right].strip() + ('…' if right < len(text) else '')


def _sentences(text: str) -> list[str]:
    # PDF text can have line wraps and numbered headings. This is a *candidate*
    # sentence splitter, not a science-specific parsing algorithm.
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text)
            if 55 <= len(x.strip()) <= 500]


def build_graph(chunks: list[dict], papers: list[dict], *, extra_terms: str | list[str] | None = None,
                include_claims: bool = True, max_claims_per_paper: int = 18) -> dict[str, Any]:
    if max_claims_per_paper < 0 or max_claims_per_paper > 100:
        raise ValueError('max_claims_per_paper must be 0..100')
    vocab = {k: list(v) for k, v in LEXICON.items()}
    vocab['Concept'].extend(_clean_terms(extra_terms))
    terms_by_type = {}
    for kind, terms in vocab.items():
        found = {}
        for t in terms:
            found.setdefault(t.casefold(), t)
        # Longer terms prioritized so 'semantic retrieval' is found before 'retrieval'.
        terms_by_type[kind] = [(t, _term_pattern(t)) for t in sorted(found.values(), key=len, reverse=True)]

    by_id = {p['id']: p for p in papers}
    graph: dict[str, Any] = {
        'version': GRAPH_VERSION,
        'signature': graph_signature(chunks, papers, extra_terms, include_claims),
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'mode': 'Dictionary matching + literal claim candidates (unverified)',
        'extra_terms': _clean_terms(extra_terms),
        'include_claims': bool(include_claims),
        'nodes': [], 'edges': [],
    }
    nodes = {}
    edges = {}
    claims_count = Counter()
    claim_seen = set()

    def add_node(node: dict):
        nodes.setdefault(node['id'], node)

    def link(source: str, target: str, relation: str, ev: dict):
        key = (source, target, relation)
        edge = edges.setdefault(key, {
            'source': source, 'target': target, 'relation': relation, 'evidence': [],
            'mention_count': 0,
        })
        edge['mention_count'] += 1
        # Bounded example source excerpts, retaining first occurrences.
        if len(edge['evidence']) < 6 and not any(
            (a['paper_id'], a['page_number'], a['chunk_number'], a['quote']) ==
            (ev['paper_id'], ev['page_number'], ev['chunk_number'], ev['quote'])
            for a in edge['evidence']
        ):
            edge['evidence'].append(ev)

    for p in papers:
        add_node({
            'id': 'paper:' + p['id'], 'kind': 'Paper', 'label': p['title'],
            'paper_id': p['id'], 'filename': p.get('filename', ''),
            'year': p.get('year'),
            'synthetic_demo': bool('demo_' in p.get('filename', '').lower() or
                                   'synthetic' in p['title'].lower()),
        })

    for chunk in sorted(chunks, key=lambda c: (c['paper_id'], c['chunk_number'])):
        pid = chunk['paper_id']
        if pid not in by_id:
            continue
        text = str(chunk['text'])
        paper_node = 'paper:' + pid
        evidence_base = {
            'paper_id': pid, 'title': by_id[pid]['title'],
            'page_number': int(chunk['page_number']),
            'chunk_number': int(chunk['chunk_number']),
        }
        for kind, entries in terms_by_type.items():
            occupied: list[tuple[int, int]] = []
            for term, pattern in entries:
                # Avoid counting BERT solely because it appears inside Sentence-BERT,
                # or 'retrieval' solely within a longer recognized same-kind term.
                match = next((m for m in pattern.finditer(text)
                              if not any(m.start() < end and m.end() > start
                                         for start, end in occupied)), None)
                if not match:
                    continue
                occupied.append(match.span())
                entity_id = f'entity:{kind.lower()}:{_hash(kind, term.casefold())}'
                add_node({'id': entity_id, 'kind': kind, 'label': term})
                link(paper_node, entity_id, 'MENTIONS', {
                    **evidence_base, 'quote': _snippet(text, match.start(), match.end()),
                })
        if include_claims and claims_count[pid] < max_claims_per_paper:
            for sentence in _sentences(text):
                if claims_count[pid] >= max_claims_per_paper:
                    break
                if not CLAIM_CUES.search(sentence):
                    continue
                # Not every assertion-like sentence is a scientific claim.
                normalized = re.sub(r'\s+', ' ', sentence).casefold()
                key = (pid, normalized)
                if key in claim_seen:
                    continue
                claim_seen.add(key)
                claim_id = 'claim:' + _hash(pid, normalized)
                add_node({
                    'id': claim_id, 'kind': 'Candidate claim', 'label': sentence[:110] + ('…' if len(sentence) > 110 else ''),
                    'full_text': sentence, 'status': 'UNVERIFIED', 'paper_id': pid,
                })
                link(paper_node, claim_id, 'CONTAINS_CANDIDATE_CLAIM', {
                    **evidence_base, 'quote': sentence,
                })
                claims_count[pid] += 1

    graph['nodes'] = sorted(nodes.values(), key=lambda n: (n['kind'], n['label'], n['id']))
    graph['edges'] = sorted(edges.values(), key=lambda e: (e['source'], e['relation'], e['target']))
    graph['stats'] = {
        'papers': sum(n['kind'] == 'Paper' for n in graph['nodes']),
        'entities': sum(n['kind'] in LEXICON for n in graph['nodes']),
        'candidate_claims': sum(n['kind'] == 'Candidate claim' for n in graph['nodes']),
        'edges': len(graph['edges']),
    }
    return graph


def save_graph(graph: dict, path: Path = GRAPH_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    try:
        tmp.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_graph(path: Path = GRAPH_FILE) -> dict | None:
    try:
        graph = json.loads(path.read_text(encoding='utf-8'))
        if (isinstance(graph, dict) and graph.get('version') == GRAPH_VERSION and
                isinstance(graph.get('nodes'), list) and isinstance(graph.get('edges'), list)):
            return graph
    except (OSError, ValueError, TypeError):
        pass
    return None


def graph_is_current(graph: dict | None, chunks: list[dict], papers: list[dict]) -> bool:
    return bool(graph and graph.get('signature') == graph_signature(
        chunks, papers, graph.get('extra_terms'), graph.get('include_claims', True)
    ))


def evidence_for_node(graph: dict, node_id: str) -> list[dict]:
    """Return bounded unique, source-attributed passages linked to a selected node."""
    rows, seen = [], set()
    for edge in graph['edges']:
        if node_id not in (edge['source'], edge['target']):
            continue
        for evidence in edge['evidence']:
            key = (evidence['paper_id'], evidence['page_number'], evidence['chunk_number'], evidence['quote'])
            if key not in seen:
                rows.append(evidence)
                seen.add(key)
    return rows


def related_papers(graph: dict, entity_id: str) -> list[str]:
    """Find papers that directly mention a selected method/dataset/concept."""
    return sorted({e['source'].removeprefix('paper:') for e in graph['edges']
                   if e['target'] == entity_id and e['relation'] == 'MENTIONS' and e['source'].startswith('paper:')})


def graph_retrieve(graph: dict, chunks: list[dict], entity_id: str, max_results: int = 12) -> list[dict]:
    """Graph-assisted *source retrieval* (not a generative GraphRAG implementation)."""
    if not 1 <= max_results <= 40:
        raise ValueError('max_results must be 1..40')
    ids = {(e['paper_id'], e['chunk_number']) for e in evidence_for_node(graph, entity_id)}
    if not ids:
        return []
    by_key = {(c['paper_id'], c['chunk_number']): c for c in chunks}
    out = []
    for key in sorted(ids):
        if key in by_key:
            out.append(by_key[key])
    return out[:max_results]


def graph_display_subset(graph: dict, *, selected_id: str | None = None,
                         view: str = 'Concepts & papers') -> tuple[list[dict], list[dict]]:
    """Select a manageable graph view without modifying the saved evidence graph."""
    choices = {'Concepts & papers', 'Focused neighborhood', 'Candidate claims', 'Complete graph'}
    if view not in choices:
        raise ValueError(f'Unknown graph view: {view}')
    nodes = graph['nodes']
    edges = graph['edges']
    if view == 'Concepts & papers':
        keep = {n['id'] for n in nodes if n['kind'] != 'Candidate claim'}
    elif view == 'Candidate claims':
        keep = {n['id'] for n in nodes if n['kind'] in ('Paper', 'Candidate claim')}
    elif view == 'Focused neighborhood':
        if not selected_id or selected_id not in {n['id'] for n in nodes}:
            raise ValueError('Choose a valid graph node to inspect a focused neighborhood')
        keep = {selected_id}
        for e in edges:
            if selected_id in (e['source'], e['target']):
                keep.update((e['source'], e['target']))
    else:
        keep = {n['id'] for n in nodes}
    visible = [n for n in nodes if n['id'] in keep]
    visible_edges = [e for e in edges if e['source'] in keep and e['target'] in keep]
    return visible, visible_edges


def graph_layout_positions(nodes: list[dict], edges: list[dict]) -> dict[str, tuple[int, int]]:
    """Deterministic spaced positions; no force-layout zoom-out to tiny dots.

    Most useful for 1–2 paper demos; large corpora can use focused neighborhood.
    """
    papers = sorted((n for n in nodes if n['kind'] == 'Paper'), key=lambda n: n['label'])
    entities = sorted((n for n in nodes if n['kind'] != 'Paper'),
                      key=lambda n: (n['kind'], n['label']))
    positions: dict[str, tuple[int, int]] = {}
    if len(papers) == 1:
        positions[papers[0]['id']] = (0, -270)
        for i, n in enumerate(entities):
            positions[n['id']] = ((i % 4) * 245 - 368, -125 + (i // 4) * 100)
    elif len(papers) == 2:
        positions[papers[0]['id']] = (-390, -260)
        positions[papers[1]['id']] = (390, -260)
        linked = {}
        for e in edges:
            if e['source'].startswith('paper:'):
                linked.setdefault(e['target'], set()).add(e['source'])
            if e['target'].startswith('paper:'):
                linked.setdefault(e['source'], set()).add(e['target'])
        shared = [n for n in entities if len(linked.get(n['id'], set())) >= 2]
        private = [n for n in entities if n not in shared]
        for i, n in enumerate(shared):
            positions[n['id']] = (-135 + (i % 2)*270, -175 + (i // 2)*90)
        groups = {p['id']: [] for p in papers}
        no_owner = []
        for n in private:
            owner = next(iter(sorted(linked.get(n['id'], set()))), None)
            (groups[owner] if owner in groups else no_owner).append(n)
        for side, p in enumerate(papers):
            for i, n in enumerate(groups[p['id']]):
                positions[n['id']] = (
                    (-595 + (i % 2)*185) if side == 0 else (410 + (i % 2)*185),
                    -130 + (i // 2)*90,
                )
        for i, n in enumerate(no_owner):
            positions[n['id']] = (-135 + (i % 2)*270, 450 + (i // 2)*90)
    else:
        # More papers: papers on a grid, other nodes arranged below.
        for i, p in enumerate(papers):
            positions[p['id']] = (-420 + (i % 3)*420, -270 + (i // 3)*110)
        base_y = -40 + (len(papers)-1)//3*110
        for i, n in enumerate(entities):
            positions[n['id']] = (-480 + (i % 5)*240, base_y + (i // 5)*100)
    return positions


def graph_html(graph: dict, *, selected_id: str | None = None,
               view: str = 'Concepts & papers', zoom: float = 1.15) -> str:
    """Readable non-physics PyVis network with view filtering and native navigation."""
    try:
        from pyvis.network import Network
    except ImportError as exc:
        raise ImportError('Install requirements-graph.txt to view the interactive graph.') from exc
    import html
    if not (0.7 <= float(zoom) <= 2.5):
        raise ValueError('Graph zoom must be 0.7 to 2.5')
    colors = {
        'Paper': '#3D8FD1', 'Method': '#916AE0', 'Dataset': '#EFAC50',
        'Metric': '#E47E94', 'Concept': '#3BD1AF', 'Candidate claim': '#9CABC4',
    }
    all_nodes, all_edges = graph_display_subset(graph, selected_id=selected_id, view=view)
    if len(all_nodes) > 300:
        raise ValueError('This view has over 300 nodes. Use Focused neighborhood to inspect a smaller area.')
    positions = graph_layout_positions(all_nodes, all_edges)
    net = Network(height='720px', width='100%', bgcolor='#0B1425', font_color='#E4ECF5',
                  directed=True, cdn_resources='in_line', notebook=False)
    for i, n in enumerate(all_nodes):
        if n['kind'] == 'Paper':
            label = n['label'][:28] + ('…' if len(n['label']) > 28 else '')
        elif n['kind'] == 'Candidate claim':
            label = f'Candidate claim {i+1}'
        else:
            label = n['label'][:23] + ('…' if len(n['label']) > 23 else '')
        tooltip = html.escape(n.get('full_text', n['label']))
        tooltip = f'<b>{html.escape(n["kind"])}</b><p>{tooltip}</p>'
        if n.get('status'):
            tooltip += f'<small>{html.escape(n["status"])}</small>'
        x, y = positions[n['id']]
        net.add_node(n['id'], x=x, y=y, physics=False, fixed=False,
                     label=label, title=tooltip, color=colors.get(n['kind'], '#B2BBCB'),
                     size=31 if n['kind'] == 'Paper' else (15 if n['kind'] == 'Candidate claim' else 22),
                     borderWidth=4 if selected_id == n['id'] else 1,
                     shape='dot' if n['kind'] != 'Paper' else 'hexagon')
    for e in all_edges:
        net.add_edge(e['source'], e['target'], title=html.escape(e['relation']),
                     color='#3A4E69', arrows='to', width=1.1)
    net.set_options(json.dumps({
        'physics': {'enabled': False},
        'layout': {'improvedLayout': False},
        'nodes': {'font': {'size': 17, 'face': 'Arial', 'color': '#EDF5FF',
                           'strokeWidth': 3, 'strokeColor': '#0B1425'}},
        'edges': {'smooth': False, 'color': {'color': '#3A4E69', 'highlight': '#8FD5E9'}},
        'interaction': {'navigationButtons': True, 'keyboard': {'enabled': True},
                        'zoomSpeed': 1.0, 'hover': True},
    }))
    doc = net.generate_html(notebook=False)
    doc = doc.replace('</head>', """<style>
html,body {margin:0!important;padding:0!important;background:#0B1425!important;overflow:hidden!important;}
#mynetwork {border:0!important;border-radius:12px!important;}
</style></head>""", 1)
    # Fit the visible subset only, then magnify for readability. Drag and +/- controls remain available.
    script = f"""<script>
window.addEventListener('load', function () {{
  if (typeof network !== 'undefined') {{
    network.fit({{animation:false}});
    var scale = network.getScale();
    var position = network.getViewPosition();
    network.moveTo({{position:position,scale:scale*{zoom:.3f},animation:false}});
  }}
}});
</script>"""
    return doc.replace('</body>', script + '</body>', 1)
