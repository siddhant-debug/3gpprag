# 3GPP RAG Pipeline

A retrieval-augmented generation system for answering natural-language questions about 3GPP specifications.

Combines semantic search (ChromaDB + BM25) over DOCX clause text with structured queries (PostgreSQL) over OpenAPI YAML schemas, streaming answers token-by-token via SSE.

## Quick Start

```bash
# Requires Python 3.13 and a running PostgreSQL instance with a `specdb` database
createdb -U postgres specdb

# Install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env: set LLM_BASE_URL, API_KEY, DB_URL

# Start server
uvicorn api.main:app --reload --port 8000
open http://localhost:8000
```

## Running in Production

Run with a single worker to ensure BM25 index consistency:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Multi-worker deployments are not supported until BM25 is persisted to disk.
Each worker maintains an independent in-memory BM25 index; ingests into one worker
will not propagate to others.
