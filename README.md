# MemoryStore Indexer Prototype (Free Stack)

Prototype for **Round 2 (AI Workflows & Agentic Retrieval)** for MemoryStore. It ingests short-form video transcripts, extracts structured JSON metadata via the Groq free tier with retry/pacing guards, embeds locally with `sentence-transformers/all-MiniLM-L6-v2`, and serves hybrid semantic + lexical top-3 search through FastAPI.

## Project Structure
- `app.py` — FastAPI server, `/health`, `/ingest`, `/search`, and dark demo UI at `/`
- `pipeline.py` — Groq JSON extraction, retry/backoff, Pydantic normalization, local embeddings, and hybrid search
- `generate_corpus.py` — Generates `corpus_25.json` and `eval_20.json`
- `eval_retrieval.py` — Runs 20-query `Hit@3` evaluation with cold-plus-warm and warm latency metrics
- `sample_transcripts.json` — Initial 3-video smoke-test fixture

## Quickstart (Windows / PowerShell)
1. Create and activate `.venv`, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
