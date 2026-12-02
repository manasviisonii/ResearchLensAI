"""Presentation and filtering tests; do not require PyVis."""

from src.graph.graph_builder import build_graph, graph_display_subset, graph_layout_positions


def sample_graph():
    papers=[{'id':'A','title':'Paper Alpha','filename':'alpha.pdf'},
            {'id':'B','title':'Paper Beta','filename':'beta.pdf'}]
    chunks=[{'paper_id':'A','page_number':1,'chunk_number':1,
             'text':'Semantic retrieval can improve the quality of research question answering.'},
            {'paper_id':'B','page_number':2,'chunk_number':1,
             'text':'Semantic retrieval may improve question answering and source citation.'}]
    return build_graph(chunks,papers)


def test_default_hides_claims_without_modifying_original_graph():
    graph=sample_graph()
    nodes, edges=graph_display_subset(graph)
    assert nodes and edges
    assert all(n['kind']!='Candidate claim' for n in nodes)
    assert any(n['kind']=='Candidate claim' for n in graph['nodes'])
    assert len(nodes)<len(graph['nodes'])


def test_claim_mode_keeps_papers_as_anchors():
    graph=sample_graph()
    nodes,edges=graph_display_subset(graph,view='Candidate claims')
    assert all(n['kind'] in ('Paper','Candidate claim') for n in nodes)
    assert edges and all(e['relation']=='CONTAINS_CANDIDATE_CLAIM' for e in edges)


def test_focused_neighborhood_contains_selected_and_neighbors():
    graph=sample_graph()
    chosen=next(n for n in graph['nodes'] if n['kind']=='Method' and n['label']=='semantic retrieval')
    nodes,edges=graph_display_subset(graph,view='Focused neighborhood',selected_id=chosen['id'])
    assert chosen['id'] in {n['id'] for n in nodes}
    assert len([n for n in nodes if n['kind']=='Paper'])==2
    assert len(edges)==2


def test_spaced_layout_is_deterministic():
    graph=sample_graph()
    nodes,edges=graph_display_subset(graph)
    p1=graph_layout_positions(nodes,edges)
    p2=graph_layout_positions(nodes,edges)
    assert p1==p2
    assert set(p1)=={n['id'] for n in nodes}
    assert len(set(p1.values()))==len(p1)
    assert max(x for x,y in p1.values())-min(x for x,y in p1.values())>=270
