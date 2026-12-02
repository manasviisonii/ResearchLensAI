# ResearchLens AI v0.6 — Studio + PDF Repair + Balanced RAG

This is a maintenance refinement of the same v0.6 application; it retains the Studio UI, two-column PDF extraction repair, source-tracked library, FAISS vector index, local Ollama RAG, knowledge graph, potential-contradiction screen and Research Gap Radar.

**Why:** On a real three-paper RAG question, only four global nearest-neighbor passages were retrieved and none came from Self-RAG, so the model mostly described Corrective RAG. The new optional comparison mode diversifies evidence by research paper, while preserving the original behavior for non-comparison questions.

**Changes:** `semantic_search` has an opt-in cross-paper round-robin diversification mode; RAG expands from 6 to 9 possible evidence sources, has a comparative response instruction, and shows source-coverage warnings. No automatic factual correctness checker is claimed.

**Preserved:** All v0.6 module APIs used by previous tests, document metadata, SQLite schema, FAISS manifest format, exported files, Ollama local-only endpoint, concept graph and Radar logic. Existing index can be reused if the documents were not modified.

**Testing:** 58 unit/regression tests passed; the actual Ollama output and browser rendering require verification on the user's Mac. Real research citations should be reviewed against the original PDFs. Run tests with `python -m pip install -r requirements-dev.txt && python -m pytest -q`.

Read `START_HERE.md` for commands and `RAG_COMPARISON_GUIDE.md` for the comparison test.
