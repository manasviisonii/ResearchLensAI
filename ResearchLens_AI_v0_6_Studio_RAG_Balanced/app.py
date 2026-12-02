"""ResearchLens AI v0.6: same research engine, Studio UI presentation.

Run from the project root: streamlit run app.py
"""
from __future__ import annotations

import json
import importlib.util
from textwrap import dedent
from pathlib import Path

import streamlit as st

from src.config import MAX_PDF_MB, UPLOAD_DIR
from src.analysis.claim_comparison import (
    analyze_pair, candidate_pairs, claims_from_graph, current_reviews,
    save_review, ALLOWED_HUMAN_STATUSES,
)
from src.analysis.research_gaps import (
    generate_gap_candidates, save_gap_candidates, load_gap_candidates,
    is_current as gaps_are_current,
)
from src.graph.graph_builder import (
    build_graph, save_graph, load_graph, graph_is_current, graph_html,
    evidence_for_node, related_papers, graph_retrieve,
)
from src.database.storage import (
    add_paper,
    delete_paper,
    export_paper,
    get_pages,
    get_all_searchable_chunks,
    get_paper,
    init_db,
    library_stats,
    list_papers,
    search_chunks,
    update_metadata,
    repair_saved_paper,
)
from src.ingestion.pdf_reader import PDFProcessingError, parse_pdf
from src.assistant.rag_engine import (
    DEFAULT_MODEL,
    RAGError,
    answer_from_evidence,
    list_local_models,
    make_evidence,
)
from src.retrieval.semantic_index import (
    MODEL_NAME,
    SemanticIndexError,
    corpus_signature,
    build_index,
    get_manifest,
    index_is_current,
    semantic_search,
)

st.set_page_config(
    page_title="ResearchLens AI | Research Workspace",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_db()

# Studio presentation layer only. Backend, schemas, model settings and artifacts remain v0.6.
st.markdown(f"<style>{(Path(__file__).resolve().parent / 'assets' / 'studio.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_introduction() -> None:
    # A simple entry screen; not login, authorization, or a second app.
    st.markdown(dedent('''
    <div class="rl-intro-outer">
      <div class="rl-intro-top">
        <div class="rl-intro-logo"><span class="rl-intro-symbol">R</span>ResearchLens<span style="font-weight:400">AI</span></div>
        <span class="rl-intro-edition">RESEARCH INTELLIGENCE &nbsp; / &nbsp; v0.6</span>
      </div>
    </div>
    '''), unsafe_allow_html=True)
    left, right = st.columns([1.04, .96], gap="large", vertical_alignment="center")
    with left:
        st.markdown(dedent('''
        <div class="rl-intro-eyebrow">A BETTER WAY TO EXPLORE KNOWLEDGE</div>
        <div class="rl-intro-headline">Read beyond<br>the <em>research.</em></div>
        <p class="rl-intro-description">Turn a collection of research papers into a landscape of ideas. Trace evidence, explore connections, question findings, and discover where the literature might lead next.</p>
        '''), unsafe_allow_html=True)
        if st.button("Enter the workspace  →", type="primary", use_container_width=False, key="rl_enter"):
            st.session_state["rl_entered"] = True
            st.rerun()
        st.markdown('<div class="rl-intro-footnote">No account needed. Your PDFs stay on your computer.</div>', unsafe_allow_html=True)
    with right:
        st.markdown(dedent('''
        <div class="rl-intro-art" role="img" aria-label="Abstract knowledge network connecting documents and evidence">
          <svg viewBox="0 0 520 435" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <g fill="none" stroke="#779b82" stroke-opacity=".4" stroke-width="1.35">
              <circle cx="270" cy="216" r="140" stroke-dasharray="4 8"/><circle cx="270" cy="216" r="97" stroke-opacity=".24"/>
              <path d="M130 169 L268 216 L415 113 M268 216 L407 290 L171 349 L130 169 M268 216 L317 64 M268 216 L427 335"/>
              <path d="M130 169 L317 64 L415 113 L427 335" stroke-dasharray="3 7"/>
            </g>
            <g fill="#d6b78d"><circle cx="268" cy="216" r="15"/><circle cx="130" cy="169" r="7"/><circle cx="415" cy="113" r="7"/></g>
            <g fill="#86b8a1"><circle cx="407" cy="290" r="9"/><circle cx="171" cy="349" r="8"/><circle cx="317" cy="64" r="6"/><circle cx="427" cy="335" r="5"/></g>
            <g fill="#e5ece1" opacity=".7"><circle cx="216" cy="121" r="3"/><circle cx="352" cy="184" r="3"/><circle cx="198" cy="272" r="3"/><circle cx="342" cy="353" r="3"/></g>
            <circle cx="268" cy="216" r="27" fill="none" stroke="#d6b78d" stroke-opacity=".65" stroke-width="1"/>
          </svg>
          <div class="rl-intro-card one"><small>01 / INGEST</small> Research papers</div>
          <div class="rl-intro-card two"><small>02 / CONNECT</small> Knowledge graph</div>
          <div class="rl-intro-card three"><small>03 / TRACE</small> Source evidence</div>
          <div class="rl-intro-art-caption">LITERATURE, MADE LEGIBLE.</div>
        </div>
        '''), unsafe_allow_html=True)
    st.markdown('<div class="rl-intro-divider"></div>', unsafe_allow_html=True)
    feats = [
        ("01", "Collect", "Build a traceable library of research PDFs."),
        ("02", "Explore", "Retrieve meaning, not only keywords."),
        ("03", "Connect", "See cross-paper methods and concepts."),
        ("04", "Question", "Inspect potential conflicts and research gaps."),
    ]
    cols = st.columns(4, gap="large")
    for column, (num, title, subtitle) in zip(cols, feats):
        with column:
            st.markdown(
                f'<div class="rl-intro-feature-number">{num}</div><div class="rl-intro-feature-name">{title}</div><div class="rl-intro-feature-copy">{subtitle}</div>',
                unsafe_allow_html=True,
            )


if "rl_entered" not in st.session_state:
    st.session_state["rl_entered"] = False

if not st.session_state["rl_entered"]:
    # Hide the workspace rail only on the introduction screen.
    st.markdown("<style>section[data-testid='stSidebar'], [data-testid='collapsedControl']{display:none!important;} [data-testid='stMainBlockContainer']{max-width:1460px!important;}</style>", unsafe_allow_html=True)
    render_introduction()
    st.stop()

NAVIGATION = (
    "Overview",
    "Upload Papers",
    "Paper Library",
    "Search Text",
    "Semantic Search",
    "Research Assistant",
    "Knowledge Graph",
    "Compare Claims",
    "Research Gap Radar",
    "About & Roadmap",
)
with st.sidebar:
    st.markdown(dedent('''
    <div class="rl-side-brand"><div class="rl-side-mark">R</div>
      <div><div class="rl-side-title">ResearchLens AI</div><div class="rl-side-sub">RESEARCH INTELLIGENCE · v0.6</div></div>
    </div>
    <div class="rl-side-label">YOUR WORKSPACE</div>
    '''), unsafe_allow_html=True)
    page = st.radio("Navigate", NAVIGATION, label_visibility="collapsed", key="rl_page")
    st.markdown('''<div class="rl-side-footer">Designed for evidence-led exploration.<br>Local-first research workspace.<br>No accounts or cloud PDF uploads.</div>''', unsafe_allow_html=True)
    if st.button("← Back to introduction", key="rl_intro_back", use_container_width=True):
        st.session_state["rl_entered"] = False
        st.rerun()


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Load the model once per Streamlit process, not for each search rerun."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device="cpu")


def ai_dependencies_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("faiss", "sentence_transformers"))


def header(kicker: str, title: str, description: str = "") -> None:
    st.markdown(f'<div class="rl-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.markdown(f'<p class="rl-lead">{description}</p>', unsafe_allow_html=True)


def paper_selector(papers: list[dict], key: str) -> str | None:
    if not papers:
        st.info("Your paper library is empty. Go to **Upload Papers** to add PDFs.")
        return None
    options = {p["id"]: f"{p['title']}  ·  {p['id'][:8]}" for p in papers}
    return st.selectbox("Select a research paper", list(options), format_func=lambda v: options[v], key=key)


def navigate_to_page(destination: str) -> None:
    st.session_state["rl_page"] = destination


if page == "Overview":
    st.markdown(dedent('''
    <div class="rl-overview-banner">
      <div class="rl-overview-label">THE RESEARCH ATELIER &nbsp; / &nbsp; HOME</div>
      <div class="rl-overview-title">Your research,<br><em>in focus.</em></div>
      <div class="rl-overview-copy">One space to organize literature, connect discoveries, examine claims, and follow the evidence. Your existing v0.6 research pipeline remains unchanged.</div>
      <span class="rl-step-tag">Document intelligence</span><span class="rl-step-tag">Semantic retrieval</span><span class="rl-step-tag">Knowledge mapping</span>
    </div>
    '''), unsafe_allow_html=True)
    stats = library_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Papers indexed", stats["papers"])
    c2.metric("Pages extracted", stats["pages"])
    c3.metric("Words processed", f"{stats['words']:,}")
    c4.metric("Source chunks", stats["chunks"])
    st.markdown('<div class="rl-shelf-heading">Pick up where you left off</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3, gap="medium")
    with a:
        with st.container(border=True):
            st.markdown("#### 01  /  Build your library")
            st.write("Upload related PDFs and preserve their original pages, metadata, and source locations.")
            st.button("Open paper library  →", key="home_library", use_container_width=True,
                      on_click=navigate_to_page, args=("Paper Library",))
    with b:
        with st.container(border=True):
            st.markdown("#### 02  /  Find the evidence")
            st.write("Explore semantic matches and ask a local RAG assistant questions about your papers.")
            st.button("Explore semantic search  →", key="home_semantic", use_container_width=True,
                      on_click=navigate_to_page, args=("Semantic Search",))
    with c:
        with st.container(border=True):
            st.markdown("#### 03  /  Connect the ideas")
            st.write("Inspect source-linked graph relationships and corpus-limited research opportunities.")
            st.button("Open knowledge graph  →", key="home_graph", use_container_width=True,
                      on_click=navigate_to_page, args=("Knowledge Graph",))
    st.markdown('<div class="rl-shelf-heading">Workspace readiness</div>', unsafe_allow_html=True)
    if not ai_dependencies_available():
        st.warning("Semantic packages are not installed yet. Run `python -m pip install -r requirements-ai.txt` in your project environment.")
    else:
        corpus = get_all_searchable_chunks()
        index_status = "Ready" if index_is_current(corpus) else "Not built or needs rebuild"
        st.info(f"Semantic index: {index_status}. Open Semantic Search to build or search.")
    current_graph = load_graph()
    if graph_is_current(current_graph, get_all_searchable_chunks(), list_papers()):
        st.success("Knowledge graph: ready for the current paper collection.")
    else:
        st.info("Knowledge graph: open Knowledge Graph to build or refresh relationships.")
    st.caption("Research Gap Radar and claim comparison produce preliminary, source-linked review aids—not verified scientific findings. Real-paper evaluation is the next academic milestone.")

elif page == "Upload Papers":
    header("01 / DOCUMENT INGESTION", "Upload research papers",
           "Select multiple PDF files. ResearchLens stores them locally and extracts selectable text with its page number.")
    st.info("For the first test, use the two **fictional demonstration PDFs** included in the `demo/papers/` folder. They are not real scientific evidence.")
    uploads = st.file_uploader(
        "Choose PDF research papers", type=["pdf"], accept_multiple_files=True,
        help=f"Maximum {MAX_PDF_MB} MB per file. Text-based PDFs work best.",
    )
    if uploads:
        st.caption(f"{len(uploads)} file(s) selected. Files are processed only when you press the button below.")
    if st.button("Process selected PDFs", type="primary", disabled=not uploads):
        successes = 0
        duplicates = 0
        failures = 0
        for uploaded in uploads or []:
            try:
                data = uploaded.getvalue()
                with st.spinner(f"Processing {uploaded.name} ..."):
                    paper = parse_pdf(data, uploaded.name)
                    created = add_paper(paper, data)
                if created:
                    successes += 1
                    st.success(f"Added: {paper['title']} — {paper['page_count']} pages, {len(paper['chunks'])} chunks")
                    for w in paper["warnings"]:
                        st.warning(f"{uploaded.name}: {w}")
                else:
                    duplicates += 1
                    st.info(f"Already in library (same file contents): {uploaded.name}")
            except PDFProcessingError as exc:
                failures += 1
                st.error(str(exc))
            except OSError as exc:
                failures += 1
                st.error(f"Could not save {uploaded.name}: {exc}")
            except Exception as exc:
                failures += 1
                st.error(f"Unexpected error processing {uploaded.name}: {type(exc).__name__}. Check the terminal for details.")
                raise  # Preserve traceback while developing; don't hide programming errors.
        st.write(f"**Batch result:** {successes} new, {duplicates} duplicate(s), {failures} failed.")

elif page == "Paper Library":
    header("02 / SOURCE LIBRARY", "Paper Library",
           "Verify extracted metadata and inspect the exact original text that future AI components will use.")
    papers = list_papers()
    if papers:
        st.dataframe(
            [{"Title": p["title"], "Authors": p["authors"] or "—", "Year": p["year"] or "—",
              "Pages": p["page_count"], "Words": p["word_count"], "Paper ID": p["id"][:10]} for p in papers],
            hide_index=True, use_container_width=True,
        )
    chosen = paper_selector(papers, "library_selected")
    if chosen:
        paper = get_paper(chosen)
        if paper:
            t1, t2, t3 = st.tabs(["Inspect", "Edit metadata", "Export / Remove"])
            with t1:
                st.subheader(paper["title"])
                x, y, z = st.columns(3)
                x.metric("Pages", paper["page_count"])
                y.metric("Words", f"{paper['word_count']:,}")
                z.metric("Detected headings", len(paper["headings"]))
                if paper["warnings"]:
                    for warning in paper["warnings"]:
                        st.warning(warning)
                st.markdown("#### Abstract (heuristic extraction)")
                st.write(paper["abstract"] or "Not detected. This may be a layout issue or the PDF may not contain an identifiable abstract.")
                st.markdown("#### Section headings")
                if paper["headings"]:
                    st.dataframe([{"Heading": h["heading"], "Page": h["page"]} for h in paper["headings"]],
                                 hide_index=True, use_container_width=True)
                else:
                    st.caption("No common section heading patterns were recognized.")
                pages = get_pages(chosen)
                pnums = [p["page_number"] for p in pages]
                selected_page = st.selectbox("Inspect extracted text from page", pnums, key=f"page_{chosen}")
                content = next((p["text"] for p in pages if p["page_number"] == selected_page), "")
                st.text_area("Extracted page text (read-only)", content or "No selectable text on this page.",
                             height=380, disabled=True)
                st.caption("Page numbers use 1-based PDF page ordering. Verify multi-column pages against the original PDF.")
                with st.expander("Fix mixed-up PDF columns / refresh extracted text"):
                    st.write("If the left and right columns read across each other or the abstract is missing, "
                             "repair this paper from its original saved PDF. This keeps your verified title, "
                             "authors and year. It replaces extracted pages/chunks only.")
                    if st.button("Repair extracted text for this paper", key=f"repair_{chosen}", type="secondary"):
                        try:
                            with st.spinner("Re-reading PDF in column-aware order..."):
                                summary = repair_saved_paper(chosen)
                            st.success(f"Repaired {summary['pages']} pages / {summary['chunks']} chunks. "
                                       f"Headings found: {summary['headings']}. "
                                       f"Abstract detected: {'yes' if summary['abstract_found'] else 'no'}.")
                            st.warning("Rebuild Semantic Search and Knowledge Graph before running RAG, "
                                       "Compare Claims or Research Gap Radar. Old analysis is not current.")
                        except (FileNotFoundError, ValueError, OSError, PDFProcessingError) as exc:
                            st.error(f"Unable to repair saved PDF: {exc}")
            with t2:
                st.caption("PDF metadata is sometimes incorrect. Enter publication details after checking the original paper.")
                with st.form(f"metadata_{chosen}"):
                    title = st.text_input("Verified paper title", value=paper["title"])
                    authors = st.text_input("Authors", value=paper["authors"] or "")
                    year = st.text_input("Publication year (optional)", value=str(paper["year"] or ""))
                    submit = st.form_submit_button("Save verified metadata", type="primary")
                if submit:
                    try:
                        parsed_year = int(year.strip()) if year.strip() else None
                        update_metadata(chosen, title, authors, parsed_year)
                        st.success("Saved! Select another page and return to see the changes.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(f"Please correct metadata: {exc}")
            with t3:
                st.markdown("#### Download this paper's extracted data")
                exported = export_paper(chosen)
                st.download_button("Download JSON with evidence and pages", data=json.dumps(exported, ensure_ascii=False, indent=2),
                                   file_name=f"researchlens_{chosen[:12]}.json", mime="application/json")
                pdf_path = UPLOAD_DIR / f"{chosen}.pdf"
                if pdf_path.exists():
                    st.download_button("Download the original PDF", data=pdf_path.read_bytes(),
                                       file_name=f"paper_{chosen[:12]}.pdf", mime="application/pdf")
                st.divider()
                with st.expander("Danger zone: Remove paper"):
                    confirm = st.checkbox("I want to remove this paper and its stored text", key=f"confirm_{chosen}")
                    if st.button("Delete paper", type="secondary", disabled=not confirm):
                        delete_paper(chosen)
                        st.success("Paper removed.")
                        st.rerun()

elif page == "Search Text":
    header("03 / LITERAL TEXT SEARCH", "Search your paper collection",
           "Find exact words or phrases with source pages. For meaning-based search use the Semantic Search tab.")
    query = st.text_input("Keyword or exact phrase", placeholder="e.g. retrieval, evaluation, limitations")
    if query.strip():
        results = search_chunks(query)
        st.write(f"**{len(results)} matching chunk(s)** (up to 35 displayed)")
        if not results:
            st.info("No matching text found. Try a shorter keyword or verify the PDFs contain selectable text.")
        for result in results:
            with st.expander(f"{result['title']} — p. {result['page_number']} — chunk {result['chunk_number']}"):
                st.write(result["text"])
                st.caption(f"Source: paper ID {result['paper_id'][:12]}, page {result['page_number']}")
    else:
        st.caption("Enter a keyword. Example: search for 'limitations' after uploading the demo papers.")

elif page == "Semantic Search":
    header("04 / SENTENCE-BERT + FAISS", "Search papers by meaning",
           "Semantic retrieval compares the meaning of your question with paper passages. Results include original text and page citations.")
    chunks = get_all_searchable_chunks()
    if not chunks:
        st.info("No searchable paper chunks yet. Upload PDFs first, then come back to this page.")
    elif not ai_dependencies_available():
        st.warning("Install the optional AI libraries in the SAME active virtual environment:")
        st.code("python -m pip install -r requirements-ai.txt", language="bash")
        st.caption("After installation, stop Streamlit with Control+C and start it again.")
    else:
        manifest = get_manifest()
        ready = index_is_current(chunks, manifest)
        c1, c2, c3 = st.columns(3)
        c1.metric("Available chunks", len(chunks))
        c2.metric("Indexed chunks", manifest.get("chunk_count", 0) if manifest else 0)
        c3.metric("Index status", "Ready" if ready else "Needs build")
        st.caption(f"Embedding model: `{MODEL_NAME}` (384-dimensional sentence embeddings). Runs locally on CPU after downloading the model once.")
        st.info("The first index build will download a pretrained model from Hugging Face if it is not cached. Internet access is needed for that download only.")

        if not ready:
            st.warning("Your local FAISS index does not yet match this paper collection. Build or rebuild it before searching.")
        if st.button("Build / Rebuild semantic index", type="primary"):
            progress_box = st.progress(0, text="Preparing embedding model...")
            try:
                with st.spinner("Loading Sentence-BERT and encoding paper chunks..."):
                    model = load_embedding_model()
                    manifest = build_index(
                        chunks, model,
                        progress=lambda done, total: progress_box.progress(
                            done / total, text=f"Embedding {done} / {total} source chunks"
                        ),
                    )
                st.success(f"Built semantic index with {manifest['chunk_count']} source chunks.")
                st.rerun()
            except (SemanticIndexError, ImportError, OSError, RuntimeError, ValueError) as exc:
                st.error(f"Index build failed: {exc}")
                st.caption("Confirm you installed requirements-ai.txt and have internet for the initial model download. Your original PDFs and database are unchanged.")

        st.divider()
        with st.form("semantic_search_form"):
            question = st.text_input(
                "Ask a research question or describe a concept",
                placeholder="e.g. How do authors reduce unsupported answers?",
                max_chars=2000,
            )
            k = st.slider("Number of evidence chunks", min_value=1, max_value=min(10, len(chunks)), value=min(5, len(chunks)))
            submitted = st.form_submit_button("Find semantic evidence", type="primary", disabled=not ready)
        if submitted:
            if not question.strip():
                st.warning("Enter a question or a research concept first.")
            else:
                try:
                    with st.spinner("Encoding the question and searching FAISS..."):
                        model = load_embedding_model()
                        results = semantic_search(question, chunks, model, top_k=k)
                    st.markdown("### Ranked evidence passages")
                    st.caption("Scores measure embedding similarity, not truthfulness, factual confidence, or the quality of a research paper.")
                    for position, result in enumerate(results, start=1):
                        with st.expander(
                            f"{position}. {result['title']} — PDF page {result['page_number']} · cosine similarity {result['similarity']:.3f}",
                            expanded=position == 1,
                        ):
                            st.write(result["text"])
                            st.caption(f"Original source: {result['filename']} · paper ID {result['paper_id'][:12]} · chunk {result['chunk_number']}")
                    st.markdown("### Literal keyword baseline")
                    baseline = search_chunks(question, limit=k)
                    if not baseline:
                        st.info("No exact phrase match. This is a useful case for comparing semantic retrieval with keyword matching.")
                    else:
                        for r in baseline:
                            st.caption(f"{r['title']} — p. {r['page_number']}: {r['text'][:250]}...")
                except (SemanticIndexError, ImportError, OSError, RuntimeError, ValueError) as exc:
                    st.error(f"Semantic search failed: {exc}")
                    st.info("If papers have changed, click Build / Rebuild semantic index.")
        st.caption("This tab retrieves evidence without generating answers. Use Research Assistant for RAG, or the dedicated Claim Comparison and Research Gap Radar views for preliminary analysis.")

elif page == "Research Assistant":
    header("05 / RETRIEVAL-AUGMENTED GENERATION", "Ask your research papers",
           "ResearchLens retrieves relevant passages, then a local Ollama LLM creates a short answer with evidence IDs linked to the original PDF pages.")
    st.info("This is experimental. Citation IDs are checked, but individual AI claims are **not yet automatically verified** for factual entailment. Always inspect the passages before citing any research.")
    chunks = get_all_searchable_chunks()
    if not chunks:
        st.warning("Upload papers before opening the assistant.")
    elif not ai_dependencies_available():
        st.warning("Semantic dependencies are missing. Install `requirements-ai.txt` first.")
    elif not index_is_current(chunks):
        st.warning("Your semantic index is not ready. Open **Semantic Search** and click **Build / Rebuild semantic index** first.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Documents", library_stats()["papers"])
        c2.metric("Indexed passages", len(chunks))
        c3.metric("Retrieval", "Ready")
        models = []
        error_message = None
        try:
            models = list_local_models()
        except RAGError as exc:
            error_message = str(exc)
        if error_message:
            st.warning(error_message)
            st.markdown("Install Ollama from [ollama.com/download](https://ollama.com/download), open the application, and use Terminal to download the suggested local model:")
            st.code("ollama pull qwen2.5:3b", language="bash")
            st.caption("After starting Ollama, refresh this page. Your existing papers and FAISS index are unaffected.")
        elif not models:
            st.warning("Ollama is available, but there are no installed local models. In Terminal, run:")
            st.code("ollama pull qwen2.5:3b", language="bash")
            st.caption("Refresh this page after the model finishes downloading.")
        else:
            st.success(f"Local Ollama connected. Found {len(models)} installed model(s).")
            with st.form("rag_question_form"):
                comparison_mode = st.checkbox(
                    "Balanced evidence across papers (recommended for comparisons)",
                    value=False,
                    help="In comparison mode the retriever reserves sources from different papers "
                         "instead of letting one paper occupy every evidence slot. "
                         "This does not guarantee relevance, accuracy or complete coverage.",
                )
                index = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
                selected_model = st.selectbox("Local language model", models, index=index)
                question = st.text_area(
                    "Ask a research question", height=95, max_chars=2000,
                    placeholder="What techniques are described for reducing unsupported answers?",
                )
                col_a, col_b = st.columns(2)
                with col_a:
                    top_k = st.slider("Evidence passages", 1, min(9, len(chunks)), min(6 if comparison_mode else 4, len(chunks)))
                with col_b:
                    min_score = st.slider("Minimum similarity (retrieval filter)", 0.0, 0.7, 0.20, 0.05,
                                          help="Heuristic cosine-similarity cutoff, not scientific confidence or model accuracy.")
                ask = st.form_submit_button("Generate evidence-grounded answer", type="primary")
            if ask:
                if not question.strip():
                    st.warning("Please type a research question first.")
                else:
                    try:
                        with st.spinner("Finding relevant source passages with Sentence-BERT + FAISS..."):
                            embedder = load_embedding_model()
                            retrieved = semantic_search(
                                question, chunks, embedder, top_k=top_k,
                                balance_across_papers=comparison_mode,
                            )
                            evidence = make_evidence(retrieved, min_similarity=min_score, max_sources=top_k)
                        if not evidence:
                            st.session_state["last_rag"] = {
                                "question": question,
                                "corpus_signature": corpus_signature(chunks),
                                "model": selected_model,
                                "insufficient_evidence": True,
                                "reason": "No evidence met the retrieval cutoff. Adjust the question or cutoff and inspect sources.",
                                "answer_points": [],
                                "evidence": [],
                            }
                        else:
                            with st.spinner(f"Generating answer locally using {selected_model}..."):
                                result = answer_from_evidence(
                                    question, evidence, model=selected_model,
                                    comparison_mode=comparison_mode,
                                )
                            st.session_state["last_rag"] = {
                                "question": question, "corpus_signature": corpus_signature(chunks),
                                "model": selected_model, "comparison_mode": comparison_mode, **result,
                            }
                    except (RAGError, SemanticIndexError, ImportError, OSError, RuntimeError, ValueError) as exc:
                        st.error(f"Research Assistant could not generate an answer: {exc}")
            result = st.session_state.get("last_rag")
            if result and result.get("corpus_signature") != corpus_signature(chunks):
                result = None  # Never display an answer from a changed document collection.
                st.session_state.pop("last_rag", None)
            if result:
                st.divider()
                st.subheader("AI-generated answer — verification required")
                st.caption(f"Question: {result['question']} | Model: {result['model']}")
                if result.get("comparison_mode") and result.get("evidence"):
                    coverage = {}
                    for e in result["evidence"]:
                        coverage[e["paper_id"]] = coverage.get(e["paper_id"], 0) + 1
                    total_papers = len({c["paper_id"] for c in chunks})
                    st.caption(f"Retrieval coverage: {len(coverage)} of {total_papers} papers "
                               f"represented in {len(result['evidence'])} evidence passages. "
                               "Relevance and scientific correctness still require review.")
                    if len(coverage) < total_papers:
                        st.warning("Not every uploaded paper supplied evidence above the selected "
                                   "similarity threshold. Lower the threshold carefully, increase "
                                   "the passage count, or ask narrower paper-specific questions.")
                if result.get("coverage_warning"):
                    st.warning(result["coverage_warning"])
                if result["insufficient_evidence"]:
                    st.warning(f"Insufficient evidence: {result['reason']}")
                else:
                    for p in result["answer_points"]:
                        st.markdown(f"- {p['claim']}  ")
                        st.caption("Supporting retrieved passages: " + ", ".join(f"[{sid}]" for sid in p["evidence_ids"]))
                st.markdown("### Evidence used for this answer")
                for e in result.get("evidence", []):
                    with st.expander(
                        f"[{e['id']}] {e['title']} — PDF page {e['page_number']} · cosine similarity {e['similarity']:.3f}"
                    ):
                        st.write(e["excerpt"])
                        if e["truncated"]:
                            st.caption("Only the first part of this chunk was supplied to the LLM; verify the complete PDF page before citing it.")
                        st.caption(f"Source file: {e['filename']} · paper ID {e['paper_id'][:12]} · chunk {e['chunk_number']}")
                st.download_button("Download answer and evidence JSON", data=json.dumps(result, indent=2, ensure_ascii=False),
                                   file_name="researchlens_rag_answer.json", mime="application/json")
                st.caption("The assistant can cite a retrieved passage that does not truly support its claim. This release checks reference IDs, not scientific truth.")

elif page == "Knowledge Graph":
    header("06 / SOURCED RESEARCH CONNECTIONS", "Explore the research knowledge graph",
           "Connect uploaded papers to explicitly mentioned methods, datasets, metrics, concepts, and candidate claims. "
           "Every extracted relationship includes source PDF/page evidence.")
    st.warning("**Experimental extraction:** MENTIONS does not mean a method was used or a result was proven. "
               "Candidate claims are unverified sentences, not validated scientific findings. "
               "The two included sample PDFs are fictional and must not be cited in academic research.")
    chunks = get_all_searchable_chunks()
    papers = list_papers()
    if not papers or not chunks:
        st.info("Upload research papers first. You can begin with the two bundled fictional demo PDFs.")
    else:
        with st.expander("Graph extraction options", expanded=False):
            st.caption("Default domain vocabulary recognizes frequently used NLP methods and concepts. "
                       "Add any study-specific terms as comma-separated keywords; nodes appear only when that term is present in extracted PDF text.")
            custom_terms = st.text_area("Additional concepts to match (comma/newline separated)",
                                        placeholder="e.g. biomedical question answering, domain adaptation", height=90,
                                        key="graph_custom_terms")
            include_claims = st.checkbox("Extract candidate claim sentences (UNVERIFIED)", value=True)
            st.caption("The graph builder uses transparent dictionary matching and literal sentence detection. "
                       "It does not call Ollama or claim to have trained a scientific entity extraction model.")
        left, right = st.columns([1, 2])
        with left:
            build = st.button("Build / Rebuild knowledge graph", type="primary")
        with right:
            st.caption("Build after adding/deleting papers or changing paper titles. Your PDF library and FAISS index are preserved.")
        if build:
            try:
                with st.spinner("Extracting graph nodes and source-linked relationships..."):
                    generated = build_graph(chunks, papers, extra_terms=custom_terms, include_claims=include_claims)
                    save_graph(generated)
                st.success(f"Graph built: {generated['stats']['papers']} papers, "
                           f"{generated['stats']['entities']} entities, "
                           f"{generated['stats']['candidate_claims']} candidate claims, "
                           f"{generated['stats']['edges']} sourced relationships.")
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(f"Could not build graph: {exc}")
        graph = load_graph()
        if not graph:
            st.info("No graph has been built yet. Click **Build / Rebuild knowledge graph** above.")
        elif not graph_is_current(graph, chunks, papers):
            st.warning("The stored graph is out of date because the papers or metadata changed. "
                       "Click **Build / Rebuild knowledge graph** to use the current library.")
        else:
            stats = graph['stats']
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Papers", stats['papers'])
            m2.metric("Matched entities", stats['entities'])
            m3.metric("Candidate claims", stats['candidate_claims'])
            m4.metric("Graph relations", stats['edges'])
            st.caption(f"Graph extraction: {graph.get('mode', 'heuristic')} · "
                       "Built: {graph.get('created_at', 'unknown')} UTC")
            if any(node.get('synthetic_demo') for node in graph['nodes']):
                st.info("Fictional demo material detected. Use this collection only to test software functionality.")
            st.divider()
            nodes = graph['nodes']
            kinds = ['All', 'Paper', 'Method', 'Dataset', 'Metric', 'Concept', 'Candidate claim']
            kind = st.selectbox("Filter the inspector by node category", kinds, index=2)
            chosen_nodes = [n for n in nodes if kind == 'All' or n['kind'] == kind]
            search = st.text_input("Filter nodes by name", placeholder="e.g. retrieval, paper, citation")
            if search.strip():
                chosen_nodes = [n for n in chosen_nodes if search.lower() in n['label'].lower()]
            options = {n['id']: f"{n['kind']} · {n['label'][:100]}" for n in chosen_nodes}
            selected_id = st.selectbox("Inspect a graph node", list(options), format_func=lambda x: options[x]) if options else None
            if selected_id:
                node = next(n for n in nodes if n['id'] == selected_id)
                st.subheader(f"{node['kind']}: {node['label']}")
                if node['kind'] == 'Candidate claim':
                    st.warning("Unverified candidate sentence. Do not treat it as a confirmed research claim.")
                    st.write(node.get('full_text', node['label']))
                elif node['kind'] in ('Method', 'Dataset', 'Metric', 'Concept'):
                    associated = related_papers(graph, selected_id)
                    name_by_id = {p['id']: p['title'] for p in papers}
                    st.write(f"**Explicit mentions in {len(associated)} paper(s):** " +
                             (', '.join(name_by_id.get(pid, pid[:8]) for pid in associated) or 'None'))
                evidence = evidence_for_node(graph, selected_id)
                st.markdown(f"#### Original supporting passages ({len(evidence)} unique excerpts)")
                if not evidence:
                    st.caption("No linked source excerpts for this node.")
                for i, entry in enumerate(evidence[:20], 1):
                    with st.expander(f"{i}. {entry['title']} — PDF page {entry['page_number']}, "
                                     f"chunk {entry['chunk_number']}", expanded=i == 1):
                        st.write(entry['quote'])
                        st.caption(f"Paper ID: {entry['paper_id'][:16]}")
                if node['kind'] != 'Paper':
                    matching_chunks = graph_retrieve(graph, chunks, selected_id)
                    if matching_chunks:
                        st.markdown(f"**Graph-guided retrieval:** {len(matching_chunks)} linked original text chunk(s)")
                        with st.expander("Read full linked chunks"):
                            for c in matching_chunks:
                                st.caption(f"{c['title']} — PDF p. {c['page_number']} / chunk {c['chunk_number']}")
                                st.write(c['text'])
                                st.divider()
            st.divider()
            st.markdown("### Interactive concept network")
            st.caption("Blue = paper; purple = method; orange = dataset; pink = metric; green = concept; gray = unverified candidate claim. "
                       "Drag nodes or the canvas to pan, use +/- navigation controls to zoom, and hover for details.")
            left, right = st.columns([2, 1])
            with left:
                graph_view = st.selectbox("Network view", ["Concepts & papers", "Focused neighborhood",
                                                           "Candidate claims", "Complete graph"],
                                          help="Start with Concepts & papers to avoid crowding by unverified claims.")
            with right:
                graph_zoom = st.slider("Starting magnification", 0.8, 2.0, 1.15, 0.05)
            try:
                import streamlit.components.v1 as components
                html_content = graph_html(graph, selected_id=selected_id, view=graph_view, zoom=graph_zoom)
                components.html(html_content, height=740, scrolling=False)
            except (ImportError, ValueError, OSError) as exc:
                st.warning(f"Interactive graph not available: {exc}")
                st.code("python -m pip install -r requirements-graph.txt", language="bash")
            st.divider()
            st.markdown("### Cross-paper connections")
            st.caption("These are shared **mentions** of methods, datasets, metrics, and concepts. "
                       "Shared vocabulary is not evidence that the studies agree or obtained comparable results.")
            paper_titles = {p['id']: p['title'] for p in papers}
            shared = []
            for n in nodes:
                if n['kind'] in ('Method', 'Dataset', 'Metric', 'Concept'):
                    linked_ids = related_papers(graph, n['id'])
                    if len(linked_ids) > 1:
                        shared.append({"Shared term": n['label'], "Category": n['kind'],
                                       "Papers": len(linked_ids),
                                       "Titles": ' | '.join(paper_titles.get(pid, pid[:8]) for pid in linked_ids)})
            if shared:
                st.dataframe(sorted(shared, key=lambda x: (-x['Papers'], x['Category'], x['Shared term'])),
                             hide_index=True, use_container_width=True)
            else:
                st.info("No shared dictionary-matched research terms found between papers. "
                        "You can add relevant domain vocabulary in Graph extraction options.")
            st.divider()
            st.markdown("### Download the graph for your project report")
            st.download_button("Download evidence-linked graph JSON",
                               data=json.dumps(graph, ensure_ascii=False, indent=2),
                               file_name="researchlens_knowledge_graph.json", mime="application/json")
            st.caption("The JSON contains node IDs, relation types, and source-page excerpts. "
                       "The graph is built from a local paper collection and is not a validated scientific ontology.")


elif page == "Compare Claims":
    header("07 / PRELIMINARY SCIENTIFIC REASONING", "Compare claims across research papers",
           "Review potentially related assertion-like sentences from different PDFs. ResearchLens ranks topical overlap "
           "and uses your local Ollama model to produce a cautious, evidence-linked comparison.")
    st.warning("**Research prototype, not a scientific fact checker.** The source sentences are automatically extracted, "
               "unverified candidate claims. Similarity is NOT contradiction confidence, and an LLM label is NOT a "
               "verified scientific finding. Inspect full experimental contexts before citing anything.")
    graph = load_graph()
    chunks = get_all_searchable_chunks()
    papers = list_papers()
    if not graph or not graph_is_current(graph, chunks, papers):
        st.info("Build or refresh the graph in **Knowledge Graph** before comparing claims. "
                "Ensure candidate-claim extraction is enabled in graph options.")
    else:
        claims = claims_from_graph(graph, papers)
        if any(c['synthetic_demo'] for c in claims):
            st.info("**Fictional sample PDFs detected.** Assessments involving demonstration texts are for "
                    "software testing only and must never be described as real experimental results.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Candidate sentences", len(claims))
        m2.metric("Papers represented", len({c['paper_id'] for c in claims}))
        with m3:
            st.metric("Saved model assessments", len(current_reviews(graph['signature'])))
        if len({c['paper_id'] for c in claims}) < 2:
            st.warning("At least two papers with candidate sentences are required. "
                       "Upload more research PDFs and rebuild the graph.")
        else:
            with st.expander("How comparisons are selected and classified", expanded=False):
                st.write("We first extract literal assertion-like sentences with source page references. "
                         "Pairs from **different papers** are ranked by overlap of informative terms (a basic screening heuristic). "
                         "Only a selected pair is sent to a **local Ollama model** for a preliminary classification.")
                st.write("Categories: **possible conflict**, **compatible**, **not directly comparable**, and "
                         "**uncertain**. The local model's judgment is not calibrated or externally validated.")
                st.write("Human review status and notes are saved locally with the comparison. "
                         "Any update to the graph/papers hides old assessments until the corpus is reviewed again.")
            min_shared = st.slider("Minimum shared topical terms", 1, 4, 1,
                                   help="A screening threshold, not an accuracy or contradiction probability.")
            pairs = candidate_pairs(claims, min_shared_terms=min_shared, max_pairs=200)
            st.caption(f"{len(pairs)} cross-paper candidate pair(s) meet this topical-overlap filter. "
                       "Pair scores are lexical overlap, not factual certainty.")
            if not pairs:
                st.info("No related pairs found with this filter. Lower the threshold or add more closely related "
                        "papers, then rebuild the graph.")
            else:
                choices = {p['id']: f"Overlap {p['overlap']:.2f} · {p['left']['title'][:36]} / "
                                    f"{p['right']['title'][:36]}" for p in pairs}
                selected_pair_id = st.selectbox("Select a claim pair to inspect", list(choices),
                                               format_func=lambda pid: choices[pid])
                pair = next(p for p in pairs if p['id'] == selected_pair_id)
                st.caption("Shared terms: " + (', '.join(pair['shared_terms']) or 'None'))
                a, b = st.columns(2)
                for col, name, src in [(a, "A", pair['left']), (b, "B", pair['right'])]:
                    with col:
                        with st.container(border=True):
                            st.markdown(f"#### Claim {name} — source sentence")
                            st.write(src['text'])
                            st.caption(f"{src['title']} · PDF page {src['page_number']} "
                                       f"· source chunk {src['chunk_number']}")
                            if src['synthetic_demo']:
                                st.caption("FICTIONAL DEMONSTRATION SOURCE")
                st.info("Read both original passages above. A shared topic does not necessarily mean the "
                        "studies use comparable metrics, baselines, populations, or experimental settings.")
                try:
                    local_models = list_local_models()
                    model_error = None
                except RAGError as exc:
                    local_models = []
                    model_error = str(exc)
                if model_error:
                    st.warning(f"Ollama is not currently available: {model_error}")
                    st.code("ollama pull qwen2.5:3b", language="bash")
                elif not local_models:
                    st.info("No local Ollama models found; install qwen2.5:3b to enable comparison.")
                    st.code("ollama pull qwen2.5:3b", language="bash")
                else:
                    selected_model = st.selectbox("Local model for comparison", local_models,
                                                   index=local_models.index(DEFAULT_MODEL)
                                                   if DEFAULT_MODEL in local_models else 0)
                    if st.button("Analyze selected pair with Ollama", type="primary"):
                        try:
                            with st.spinner("Comparing source sentences locally; checking for missing context..."):
                                analysis = analyze_pair(pair, selected_model)
                                save_review(analysis, graph['signature'])
                            st.success("Saved a preliminary comparison. It still requires manual verification.")
                        except (RAGError, OSError, ValueError, KeyError) as exc:
                            st.error(f"Claim comparison failed: {exc}")
                saved = current_reviews(graph['signature'])
                finding = saved.get(pair['id'])
                if finding:
                    st.divider()
                    labels = {
                        'potential_conflict': 'POTENTIAL CONFLICT — NEEDS REVIEW',
                        'compatible': 'POSSIBLY COMPATIBLE',
                        'not_comparable': 'NOT DIRECTLY COMPARABLE',
                        'uncertain': 'INSUFFICIENT CONTEXT / UNCERTAIN',
                    }
                    st.subheader("Preliminary AI assessment")
                    label = labels.get(finding['assessment'], 'UNVERIFIED')
                    if finding['assessment'] == 'potential_conflict':
                        st.warning(label)
                    else:
                        st.info(label)
                    st.write(finding['summary'])
                    st.markdown("**Comparability:** " + finding['comparability'])
                    st.markdown("**Reasoning:** " + finding['reasoning'])
                    st.markdown("**Missing or uncertain information:** " +
                                (finding['missing_context'] or 'Not specified by the model.'))
                    from src.analysis.claim_comparison import explicit_shared_context, model_consistency_flags
                    explicit = explicit_shared_context(pair['left']['text'], pair['right']['text'])
                    if explicit:
                        st.caption("Literal context mentioned in both original claims: " +
                                   ", ".join(f"{k}={v}" for k, v in explicit.items()) +
                                   ". This alone does not prove comparable experiments.")
                    flags = model_consistency_flags(finding['assessment'],
                                                    finding.get('comparability',''),
                                                    finding.get('reasoning',''), explicit)
                    for flag in flags:
                        st.warning("⚠️ Consistency check: " + flag +
                                   " This AI output must not be cited as a verified conclusion.")
                    st.caption(f"Model: {finding['model']} · {finding['assessed_at']} UTC · "
                               f"Paper pages: A p.{finding['source_a']['page_number']}, "
                               f"B p.{finding['source_b']['page_number']}")
                    st.error("Human verification required. These source sentences do not alone establish "
                             "the full experimental context or a proven scientific contradiction.")
                    with st.form("manual_claim_review_" + pair['id']):
                        human_labels = {
                            'not_reviewed': 'Not reviewed',
                            'confirmed_by_reviewer': 'Reviewer considers this a possible conflict (not scientifically proven)',
                            'rejected_by_reviewer': 'Reviewer rejects the suggested assessment',
                            'needs_more_evidence': 'Needs more full-text evidence',
                        }
                        statuses = list(human_labels)
                        status = st.selectbox("Manual review status", statuses,
                                              index=statuses.index(finding.get('human_status', 'not_reviewed')),
                                              format_func=lambda s: human_labels[s])
                        notes = st.text_area("Review notes / experimental context", max_chars=2000,
                                             value=finding.get('human_notes', ''),
                                             placeholder="e.g. Different datasets or baseline metrics...")
                        if st.form_submit_button("Save reviewer notes"):
                            updated = dict(finding, human_status=status, human_notes=notes.strip())
                            save_review(updated, graph['signature'])
                            st.success("Reviewer notes saved locally.")
                st.divider()
                st.markdown("### Export current comparison findings")
                saved = current_reviews(graph['signature'])
                if saved:
                    rows = [{
                        'Pair ID': r['pair_id'], 'Model assessment': r['assessment'],
                        'Reviewer status': r.get('human_status', 'not_reviewed'),
                        'Paper A': r['source_a']['title'], 'Page A': r['source_a']['page_number'],
                        'Paper B': r['source_b']['title'], 'Page B': r['source_b']['page_number'],
                    } for r in saved.values()]
                    st.dataframe(rows, hide_index=True, use_container_width=True)
                    st.download_button("Download comparisons + evidence JSON",
                                       data=json.dumps({'graph_signature': graph['signature'],
                                                        'disclaimer': 'Preliminary LLM candidate comparisons, not proven findings',
                                                        'results': list(saved.values())}, ensure_ascii=False, indent=2),
                                       file_name='researchlens_claim_comparisons.json', mime='application/json')
                else:
                    st.caption("No model-assisted comparisons saved for the current graph yet.")

elif page == "Research Gap Radar":
    header("08 / CORPUS-LIMITED RESEARCH OPPORTUNITIES", "Research Gap Radar",
           "Inspect explicit limitation passages and differences in topic coverage across uploaded PDFs. "
           "The radar proposes review questions; it does not establish global research novelty.")
    st.warning("**Research-prototype limitation:** A term missing from our extracted text is NOT evidence "
               "that the paper ignores it, and a small uploaded collection cannot establish a worldwide research gap.")
    graph = load_graph()
    papers = list_papers()
    chunks = get_all_searchable_chunks()
    if not graph or not graph_is_current(graph, chunks, papers):
        st.info("Build / Rebuild the knowledge graph from the current papers first, "
                "then return to the Research Gap Radar.")
    else:
        if any(p.get('filename','').startswith('demo_') for p in papers):
            st.error("**Fictional demo PDFs are in this collection.** All findings associated with "
                     "those papers are illustrative software tests, NOT scientific research gaps.")
        st.caption("Method: literal limitation cues + graph-mention coverage; all observations link to "
                   "an original page excerpt. No external knowledge search or novelty verification is performed.")
        max_suggestions = st.slider("Maximum candidates to display", 5, 50, 25, 5)
        if st.button("Analyze uploaded paper collection", type="primary"):
            try:
                with st.spinner("Extracting source-linked limitation and coverage observations..."):
                    payload = generate_gap_candidates(graph, chunks, papers, max_suggestions)
                    save_gap_candidates(payload)
                st.success("Corpus analysis saved. Review every suggested opportunity against its sources.")
            except (ValueError, OSError, KeyError) as exc:
                st.error(f"Gap Radar failed: {exc}")
        gap_data = load_gap_candidates()
        if not gaps_are_current(gap_data, graph, chunks, papers):
            st.info("No current Gap Radar results. Click **Analyze uploaded paper collection** to create them.")
        else:
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Papers", gap_data['corpus_papers'])
            c2.metric("Fictional papers",gap_data['synthetic_papers'])
            c3.metric("Cued limitations",gap_data['limitations_extracted'])
            c4.metric("Review candidates",len(gap_data['candidates']))
            st.caption("Coverage ratios are corpus-specific mention counts, not novelty, probability or accuracy scores.")
            choice = st.radio("Choose review category",
                              ["All", "Stated limitation / open question",
                               "Uneven topic coverage (not a verified research gap)"],
                              horizontal=True)
            selected = [x for x in gap_data['candidates'] if choice == 'All' or x['kind']==choice]
            if not selected:
                st.info("No matching source-anchored observations were found. This does not mean no research gaps exist.")
            for i, item in enumerate(selected,1):
                with st.expander(f"{i}. {item['title']}  ·  {item['kind']}", expanded=i==1):
                    if item['synthetic_demo']:
                        st.warning("FICTIONAL DEMONSTRATION EVIDENCE — not citable as published research.")
                    st.write(item['observation'])
                    st.markdown("**Review question:** " + item['suggested_question'])
                    st.caption(item['score_explanation'])
                    st.markdown("**Original supporting passages**")
                    for j,ev in enumerate(item['evidence'],1):
                        st.markdown(f"**{j}. {ev['paper_title']}** — PDF page {ev['page_number']}, "
                                    f"chunk {ev['chunk_number']}")
                        st.write(ev['quote'])
            st.download_button("Download source-linked Gap Radar JSON",
                               data=json.dumps(gap_data, indent=2, ensure_ascii=False),
                               file_name="researchlens_gap_radar.json", mime="application/json")
            st.info("For real literature research, upload several genuine same-topic papers and critically "
                    "verify every candidate against a broader search of published work.")

else:
    header("09 / IMPLEMENTATION ROADMAP", "About ResearchLens AI",
           "A modular academic NLP project, developed milestone by milestone with reproducible results.")
    phases = [
        ("v0.1  •  Foundation", "PDF upload, metadata, page text, chunking, SQLite, keyword search", "COMPLETE"),
        ("v0.2  •  Semantic retrieval", "Sentence-BERT embeddings, FAISS, relevant-source retrieval", "COMPLETE"),
        ("v0.3  •  RAG assistant", "Local LLM answer generation, retrieval citations and abstention safeguards", "COMPLETE"),
        ("v0.4.1  •  Knowledge graph", "Dictionary-matched entities, unverified candidate claims, source-linked graph, interactive explorer", "COMPLETE"),
        ("v0.5.1  •  Preliminary claim comparison", "Cross-paper candidate pairs, conservative local LLM comparison, human review", "COMPLETE"),
        ("v0.6  •  Research Gap Radar", "Evidence-linked limitation review and topic coverage audit, model consistency guard", "CURRENT"),
        ("v1.0  •  Academic release", "Reports, evaluation baselines, polished presentation and demo", "PLANNED"),
    ]
    for label, detail, status in phases:
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{label}**")
            c2.caption(status)
            st.write(detail)
    st.info("Gap Radar is a source-linked review aid; it cannot establish worldwide scientific novelty or independent scientific conclusions.")
