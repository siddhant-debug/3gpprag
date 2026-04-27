
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Activate virtualenv (always required — Python 3.13)
source .venv/bin/activate

# Run dev server
uvicorn api.main:app --reload --port 8000

# Smoke-test generation layer (no network required)
.venv/bin/python -c "
from generation.assembler import count_tokens, assemble_context, build_prompt
import config
chunks = [{'text': 'a '*100,'spec_id':'29.503','clause_id':str(i),'clause_title':'T','release':'Rel-19'} for i in range(20)]
ctx, included = assemble_context(chunks, None)
assert count_tokens(ctx) <= config.MAX_CONTEXT_TOKENS
print('OK')
"

# Install dependencies
.venv/bin/pip install -r requirements.txt
```

## Architecture

The system answers natural-language questions about 3GPP specs by combining semantic search (ChromaDB) and structured queries (PostgreSQL), then streaming the LLM response via SSE.

### Two data pipelines at ingest time

**DOCX path** → `parsers/docx_parser.py` → `parsers/chunker.py` → `retrieval/embedder.py` → `retrieval/vector_store.py` (ChromaDB + BM25)

**YAML path** → `parsers/yaml_parser.py` → `retrieval/structured_store.py` (PostgreSQL: `apis`, `endpoints`, `data_types`, `attributes`)

ZIP files route internally to both paths via `parsers/zip_handler.py`.

### Query pipeline (ask time)

```
classify_query()  →  QueryRoute (CHROMA | POSTGRES | BOTH)
embed_query()     →  hybrid_search() [cosine + BM25 RRF, if CHROMA/BOTH]
_fetch_structured()              [if POSTGRES/BOTH]
assemble_context()  ≤ MAX_CONTEXT_TOKENS (default 4000)  # Note: actual value controlled by MAX_CONTEXT_TOKENS in .env
build_prompt()
stream_with_retry()  →  SSE tokens
```

`retrieval/classifier.py` is pure keyword matching — zero LLM calls.

### Token budget rules (never violate)

- All token counting uses `generation/assembler.py:count_tokens()` (tiktoken cl100k_base). Do not use word-split estimates anywhere.
- `MAX_CONTEXT_TOKENS = 4000` (default) enforced by `assemble_context()` before every LLM call. # Note: actual value controlled by MAX_CONTEXT_TOKENS in .env
- `LLM_MAX_TOKENS = 800` hard ceiling; context window is 4096 total.
- `MAX_CHUNK_TOKENS = 350` per stored chunk, counted at ingest time.

### ChromaDB collection naming

One collection per 3GPP release: `"Rel-19"` → collection name `"rel19"`. Never mix releases in one collection. BM25 index is rebuilt inside `vector_store.upsert_chunks()` after every upsert — it must never be stale.

### Embedding model

Local Ollama model `nomic-embed-text` (768-dim, no API key, no rate limits). Calls `OLLAMA_BASE_URL/api/embed` via httpx — no Python model load, no warmup delay. Ollama must be running before the server starts. The LLM runs via `LLM_BASE_URL` (OpenAI-compatible endpoint) authenticated by `API_KEY`.

### Streaming contract (`stream_with_retry`)

Yields tuples `(type, payload)`:
- `("__sources__", list[dict])` — emitted first (re-emitted on overflow retry with smaller set)
- `(token_string, [])` — one per LLM token
- `("__error__", [])` — on failure
- `("__done__", [])` — always last; generator never raises

### Database

SQLAlchemy 2.0 async (`mapped_column` syntax). `db/base.py:init_db()` runs `create_all` on startup — no migration tool. `db/schema.sql` is the manual DDL reference. All DB calls must be async (`AsyncSession`); no sync SQLAlchemy anywhere.

### Key invariants

- Never store a chunk with empty `spec_id` or `clause_id`.
- `embed_chunks()` and `embed_query()` must use the identical `EMBED_MODEL` — dimension guard in `embedder.py` will raise `EmbedError` on mismatch.
- `stream=True` on every LLM call — never wait for a full response.
- SSE generator (`ask.py:event_generator`) must catch all exceptions and emit `error` then `done` — never crash silently.
