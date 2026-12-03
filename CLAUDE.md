# hanuman_rag

RAG over the book "Anjaneya's Command vol 1": ingestion (`src/ingest.py`) →
standalone questions (`src/context.py`) → embeddings (`src/embed.py`) → knowledge
graph → combined retrieval → Streamlit chat. Current status and next steps: `tasks.md`.

## Working preferences

- **Don't check which packages are installed** (no `pip list`, no import probes).
  Write the code against the packages in `requirements.txt` and assume they're there.
- **Don't run install or network commands yourself** (pip install, even `--dry-run`,
  model downloads, API calls). Give the user the exact command to run with the `!`
  prefix, e.g. `! .venv/Scripts/python.exe -m pip install ...`, and read the output
  they paste back.
- Local, offline commands are fine (running our own scripts on local data, `--dry-run`
  modes that make no API calls).
- Use the project's venv: `.venv/Scripts/python.exe`.
- Helper/diagnostic scripts go in `scripts/` (the session scratchpad is blocked).
