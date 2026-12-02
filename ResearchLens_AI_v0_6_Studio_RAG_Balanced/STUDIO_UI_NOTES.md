# Design and preservation notes

The studio edition is a visual-only refit of ResearchLens AI v0.6. It is deliberately not named v0.7 or v1.0.

Design direction: modern research editorial. Palette: warm paper, dark evergreen, copper. No external CSS/JS libraries or online fonts required. All decorative network artwork is embedded, and no files are sent over the network by the landing page.

Navigation is the same ten Streamlit views with renamed emoji-free labels. The first screen is an introduction, not a login or registration system. It does not change or gate any persisted research data.

The original src/ tree is copied byte for byte. The changes are confined to the Streamlit presentation (app.py, .streamlit/config.toml, assets/studio.css, and docs).
