<div align="center">

# ResearchLens AI

### From research papers to connected, traceable insights.

**A local-first scientific literature intelligence workspace**  
Document understanding · Semantic search · Evidence-grounded RAG · Knowledge graphs · Claim comparison · Research gap screening

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-244C40?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-BB6D50?style=flat-square&logo=streamlit&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence--BERT-384D-244C40?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-BB6D50?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-244C40?style=flat-square)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-6B7381?style=flat-square)

<br>

<img src="docs/screenshots/overview.webp" alt="ResearchLens AI Studio overview, showing its research workspace navigation and introduction dashboard" width="92%" />

<br><br>

**[Features](#-what-it-does)** · **[Architecture](#-system-architecture)** · **[Quick Start](#-quick-start)** · **[Demo](#-try-it-with-research-papers)** · **[Limitations](#-current-scope--limitations)**

</div>

---

## The idea

Working with multiple scientific papers involves more than finding a paragraph. Researchers must track methods, locate evidence, compare approaches, and investigate unresolved limitations—often across different PDF layouts and terminology.

**ResearchLens AI brings those activities into one interface.** Upload a collection of papers, search it by meaning, ask evidence-grounded questions, explore paper–concept connections, and screen candidate claims or limitations for closer reading.

> **Design principle:** Every surfaced passage, graph relationship, and review candidate should be traceable to the original document and PDF page. Traceability helps users verify outputs; it does **not** automatically make an AI-generated statement scientifically correct.

## ✦ What it does

| Capability | What you can do | Under the hood |
| :--- | :--- | :--- |
| **Document intelligence** | Upload PDFs, inspect metadata, abstracts, headings, pages and chunks; repair common two-column reading-order errors | PyMuPDF, preprocessing, SQLite |
| **Literal text search** | Find exact words or phrases with source-page references | Source-indexed text matching |
| **Semantic search** | Retrieve passages related to a question even when the wording differs | `all-MiniLM-L6-v2` + FAISS |
| **Research Assistant** | Generate structured answers linked to retrieved passages | Local Ollama + `qwen2.5:3b` + RAG |
| **Knowledge Graph** | Explore research papers, methods, datasets, metrics, concepts and candidate claims | Dictionary / regex matching, JSON, PyVis |
| **Compare Claims** | Inspect candidate statements from different papers and save a preliminary LLM assessment | Lexical pairing + local Qwen, human-review notes |
| **Research Gap Radar** | Review source-stated limitations and uneven concept coverage within an uploaded corpus | Rule-based cues + graph coverage |
| **Export** | Download papers/analysis, graph evidence, comparisons and radar candidates in JSON | Structured JSON exports |

### A look inside

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/semantic-search.webp" alt="Semantic retrieval showing ranked source passages and similarity scores" /></td>
    <td width="50%"><img src="docs/screenshots/knowledge-graph.webp" alt="Interactive ResearchLens knowledge graph with papers and colored research entities" /></td>
  </tr>
  <tr>
    <td align="center"><b>Meaning-based evidence retrieval</b></td>
    <td align="center"><b>Interactive research concept network</b></td>
  </tr>
</table>

<details>
<summary><strong>Preview: cross-paper claim comparison</strong></summary>
<br>
<img src="docs/screenshots/compare-claims.webp" alt="ResearchLens claim-comparison interface with source-linked statements" width="94%" />
</details>

## ◇ System architecture

```mermaid
flowchart TD
    U[Researcher / Streamlit Studio] --> P[Upload research PDFs]
    P --> X[PyMuPDF extraction + page-order repair]
    X --> C[Clean and chunk text]
    C --> DB[(SQLite + original PDFs)]
    DB --> EM[Sentence-BERT: 384-dimensional embeddings]
    EM --> V[(FAISS vector index)]
    Q[Research question] --> QE[Question embedding]
    QE --> V
    V --> E[Ranked source passages + evidence IDs]
    E --> S[Semantic Search display]
    E --> L[Ollama / Qwen2.5:3b]
    L --> A[Evidence-linked RAG answer]
    DB --> KG[Dictionary + regex entity extraction]
    KG --> G[(Source-linked knowledge graph)]
    G --> PV[PyVis visualization and node inspector]
    G --> CC[Claim candidate comparison]
    CC --> L2[Local Qwen preliminary assessment + human review]
    G --> GR[Research Gap Radar]
    DB --> GR
    GR --> RC[Limitation / coverage review candidates]
```

The **Research Assistant uses the FAISS vector retrieval path**. The Knowledge Graph is a distinct, source-linked exploration and analysis feature; the current application does **not** claim to implement a complete multi-hop or community-summary GraphRAG system.

### How the pipeline works

1. **Ingest** a PDF and preserve its page boundaries and metadata. Detect duplicate uploads using content hashing.
2. **Chunk** page text into passages of up to **280 words**, with **50 overlapping words** between neighboring chunks on the same page.
3. **Index** each chunk using the pretrained **`sentence-transformers/all-MiniLM-L6-v2`** model (**384-dimensional vectors**).
4. **Retrieve** similar passages with FAISS's **`IndexFlatIP`** using normalized embeddings (equivalent to cosine similarity).
5. **Answer** with a locally installed Ollama model, using retrieved excerpts and evidence IDs as context; optionally enable **Balanced evidence across papers** for comparative prompts.
6. **Explore** source-linked concept graphs, candidate claim comparisons and research limitation review cues, independently of the basic RAG retrieval path.

## ⚙️ Technology stack

| Layer | Technology |
| :--- | :--- |
| Core language and orchestration | Python |
| Interface and styling | Streamlit, custom CSS |
| PDF parsing | PyMuPDF |
| Storage and document provenance | SQLite, local PDF files, SHA-256 content identity |
| NLP text rules | Python, regular expressions, domain vocabulary |
| Dense embeddings | Sentence Transformers / `all-MiniLM-L6-v2` |
| Vector indexing and math | FAISS (`IndexFlatIP`), NumPy |
| Generative answers and comparisons | Ollama local REST API, `qwen2.5:3b` |
| Graph extraction and exploration | Python dictionaries/JSON, PyVis |
| Tests | pytest |

## 🚀 Quick start

**Recommended:** Python **3.11 or 3.12**, a Mac (the documented local setup), and [Ollama](https://ollama.com/download). Other platforms may need platform-specific dependency adjustments.

### 1 · Get the code and install dependencies

Download/clone the repository, open a terminal **in the repository folder**, and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ai.txt -r requirements-graph.txt
```

> `requirements-ai.txt` installs the embedding and FAISS dependencies. `requirements-graph.txt` also includes the core Streamlit/PyMuPDF requirements.

### 2 · Start the local language model

Install Ollama, start its desktop application on macOS, and download the model once:

```bash
open -a Ollama
ollama pull qwen2.5:3b
ollama list
```

For a non-macOS system, follow the [Ollama setup instructions](https://ollama.com/download) and ensure its local service is running. The app expects an Ollama server at **`http://127.0.0.1:11434`**.

### 3 · Launch ResearchLens AI

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501**. On first launch, enter the Studio workspace from the introduction screen.

**Need to use an existing paper collection?** Point `RESEARCHLENS_DATA_DIR` at your previous local data directory **before launching the app**. For example:

```bash
export RESEARCHLENS_DATA_DIR="$HOME/researchlens-data"
python -m streamlit run app.py
```

The default storage directory is `./data/` inside the repository. Uploaded research PDFs and indexes are local runtime data—not part of the GitHub-ready source repository.

## 🧪 Try it with research papers

The `demo/papers/` directory contains **fictional PDFs for software testing**. They are **not scientific evidence**. For meaningful literature analysis, upload real text-based papers.

A useful small corpus for exploring different RAG approaches:

- **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** — arXiv:2005.11401
- **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection** — arXiv:2310.11511
- **Corrective Retrieval Augmented Generation** — arXiv:2401.15884

### Suggested walkthrough

1. **Upload Papers** → add research PDFs and process them.
2. **Paper Library** → inspect abstracts, metadata, headings, pages, and original extracted text. Use the reading-order repair feature if a two-column PDF is mixed up.
3. **Semantic Search** → click **Build / Rebuild semantic index**, then try: *“What limitations do traditional RAG systems face?”*
4. **Research Assistant** → start Ollama, choose `qwen2.5:3b`, and ask: *“How does Self-RAG use reflection tokens?”* Enable **Balanced evidence across papers** for a cross-paper comparison.
5. **Knowledge Graph** → build the graph, open **Concepts & papers**, and inspect the **BERT** node and its source passages.
6. **Compare Claims** → inspect a related sentence pair and save reviewer notes after examining its experimental context.
7. **Research Gap Radar** → analyze the collection and inspect limitation excerpts and uneven topic coverage candidates.

> **Important:** If you repair extracted PDF text, add/remove papers, or change the corpus, rebuild the FAISS index and the Knowledge Graph before generating new analyses.

## 📊 Observed prototype behavior

In a **three-paper local demonstration** (not a scientific benchmark), ResearchLens successfully:

| Observation | Demo result |
| :--- | ---: |
| Real research PDFs indexed | **3** |
| Source text chunks initially indexed | **165** |
| Matched research entities in the graph | **27** |
| Extracted *unverified* candidate claims | **54** |
| Evidence-linked graph relationships | **110** |

The PDF repair workflow also recovered an abstract and **9 recognized headings** for the tested Corrective RAG PDF. Balanced retrieval surfaced passages from **3/3** papers in one six-passage retrieval example. These figures describe **functional observations**, not factual accuracy, hallucination rate, or benchmark generalization.

## 🔐 Local-first and evidence-aware

- **No account required.** The application is designed to run locally.
- **No external LLM inference service required.** Answer generation uses the local Ollama API; initial dependency/model downloads may require internet.
- **Source provenance is retained** through paper IDs, PDF page numbers, chunk IDs and evidence references.
- **Citation IDs are checked**, but **factual entailment is not automatically verified**.
- **Research outputs remain provisional** until a researcher inspects the actual source and experimental details.

## ⚠️ Current scope & limitations

| Current behavior | What it does **not** guarantee |
| :--- | :--- |
| Sentence embeddings and cosine similarity | Scientific truth, relevance labels, or calibrated probabilities |
| Citation-linked local RAG | That every answer statement is fully supported by its citation |
| Graph `MENTIONS` edges | That a paper actually *used* or *validated* the mentioned method |
| LLM-assisted claim comparison | A proven contradiction between directly comparable experiments |
| Limitation cues / uneven term coverage | A novel research gap in the full global literature |
| Text-based PDF extraction | Accurate OCR of scanned PDFs or perfect handling of every layout |

**Planned improvements:** multilingual retrieval, stronger scientific entity recognition, scientific table parsing, better citation entailment checks, systematic retrieval/answer evaluation, and multi-hop graph-conditioned reasoning.

## 🗂️ Repository structure

```text
ResearchLens-AI/
├── app.py                       # Streamlit Studio
├── assets/studio.css            # UI theme
├── docs/screenshots/            # README previews
├── src/
│   ├── ingestion/pdf_reader.py  # PDF reading, column repair, chunking
│   ├── database/storage.py      # SQLite and source records
│   ├── retrieval/semantic_index.py  # Sentence-BERT + FAISS
│   ├── assistant/rag_engine.py  # Ollama request + evidence IDs
│   ├── graph/graph_builder.py   # Graph nodes, edges and PyVis views
│   └── analysis/
│       ├── claim_comparison.py  # Candidate pair screening
│       └── research_gaps.py     # Limitation cues, coverage review
├── demo/papers/                # Fictional test PDFs
├── tests/                      # Unit and regression tests
├── requirements.txt
├── requirements-ai.txt
├── requirements-graph.txt
├── requirements-dev.txt
├── START_HERE.md
└── RAG_COMPARISON_GUIDE.md
```

### Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

See [`START_HERE.md`](START_HERE.md) for the original setup notes and [`RAG_COMPARISON_GUIDE.md`](RAG_COMPARISON_GUIDE.md) for cross-paper retrieval details.

## Team

Developed as a **CL-NLP project** at **UPES, School of Computer Science · Data Science specialization**.

**Manasvi Soni** · Manashvi Kentura · Vaishnavi Yadav · Jai Ranpura

---

<div align="center">

*ResearchLens AI is a source-linked literature analysis prototype—not an automated scientific fact checker.*

**Read the papers. Follow the evidence. Connect the research.**

</div>
