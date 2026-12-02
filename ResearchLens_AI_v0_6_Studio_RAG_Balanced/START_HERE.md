# ResearchLens AI v0.6 Studio — balanced RAG comparison patch

This is the same Studio theme and academic-PDF repair edition, plus an optional source-balanced RAG retrieval choice. It does not change the FAISS index format, PDF library, knowledge graph or Research Gap Radar.

## Mac installation

1. Stop Streamlit with `Control + C`.
2. Extract `ResearchLens_AI_v0_6_Studio_RAG_Balanced.zip` into Downloads.
3. Run from Terminal:

```bash
cd ~/Downloads/ResearchLens_AI_v0_6_Studio_RAG_Balanced

# Copy your previous local research data (not just sample PDFs).
cp -R ~/Downloads/ResearchLens_AI_v0_6_Studio_PDF_Fix/data/. ./data/
if [ -d ~/Downloads/ResearchLens_AI_v0_6_Studio_PDF_Fix/data_real ]; then
  mkdir -p data_real
  cp -R ~/Downloads/ResearchLens_AI_v0_6_Studio_PDF_Fix/data_real/. ./data_real/
fi

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ai.txt
python -m pip install -r requirements-graph.txt

# Choose your existing real-paper workspace if you used it.
if [ -f "$PWD/data_real/researchlens.db" ]; then
  export RESEARCHLENS_DATA_DIR="$PWD/data_real"
else
  export RESEARCHLENS_DATA_DIR="$PWD/data"
fi

python -m streamlit run app.py
```

In Research Assistant, enable **Balanced evidence across papers** and set **Evidence passages = 6**. The original global retrieval mode remains available by unchecking the box. See `RAG_COMPARISON_GUIDE.md` for the test steps and limitations.

If your old project has a different folder name, adjust the two `cp` source paths above. Keep the old project folder until the new application's Paper Library and vectors are confirmed.
