# ResearchLens AI v0.6 Studio — Cross-paper RAG comparison refinement

## Why this refinement exists

The original RAG assistant ranked all paper chunks globally. When a cross-paper question had only 4 evidence slots, the best-ranked passages could mostly come from one paper. A successfully generated response therefore did not necessarily compare all named papers.

The new **Balanced evidence across papers** checkbox uses per-paper round-robin selection across the existing FAISS similarity results. The global ranking option remains available. Balance improves *source coverage*, not factual accuracy.

## How to run the cross-paper test

1. Keep the separate **real-papers** data folder active. Confirm your three real research papers are in Paper Library.
2. If you repaired PDF pages, rebuild Semantic Search first. The same FAISS index is compatible with this update.
3. Open **Research Assistant** and check **Balanced evidence across papers (recommended for comparisons)**.
4. Select `qwen2.5:3b`, set **Evidence passages** to **6** (two per paper if all qualify), and use **Minimum similarity** `0.20` initially.
5. Ask: `Compare traditional RAG, Self-RAG, and Corrective RAG. Explain how each method works, its limitations, and how the newer approaches address them. Cite the uploaded research papers.`
6. Check the displayed retrieval-coverage count, paper and page references, and the answer's citations. It should retrieve from each paper provided at least one passage from that paper meets the similarity threshold.
7. If a source is missing or the model overlooks it, use a paper-specific follow-up question. Do **not** treat balanced retrieval as evidence that the LLM correctly understood that paper.

## Interpretation

- A similarity score ranks passage relevance; it is not an accuracy percentage.
- For a meaningful comparison, inspect the cited text and confirm each answer statement is supported. The application checks citation IDs, not factual entailment.
- Do not assume reported benchmark advantages generalize across all datasets or experimental conditions.
- The model may still overfocus on one paper, generate incomplete analysis, or misinterpret tables. The application now warns if answer points fail to cite one of the retrieved papers.
- The existing PDF ingestion, knowledge graph, claim comparison, and Research Gap Radar engines are unchanged.

## If your previous data lived in `data_real/`

See `START_HERE.md` for copy commands. This package does not include the uploaded papers or local Ollama model.
