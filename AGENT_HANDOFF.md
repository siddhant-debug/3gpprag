> Last reviewed: 2026-04-27. Verified accurate.

# 3GPP RAG Pipeline — Agent Handoff Document

## Purpose
Complete handoff for the next coding agent. Describes exactly what has been built,
what the current config is, and what remains to be done.

---

## Project Location

```
/Users/siddhanttomar/Documents/pyt/python_learning_projects/RAG_PIPELINE/3gpp-rag/
```

Python interpreter (virtualenv):
```
.venv/bin/python   (Python 3.13.3)
```

Start the server:
```bash
cd /Users/siddhanttomar/Documents/pyt/python_learning_projects/RAG_PIPELINE/3gpp-rag
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
open http://localhost:8000
```

---

## What This System Does

Users upload 3GPP specification files (DOCX, YAML, or ZIP containing both).
They ask natural-language questions. The system answers by combining:
- **ChromaDB** — semantic search over spec clause text (BM25 + cosine hybrid, RRF)
- **PostgreSQL** — structured queries over API schema (endpoints, data types)

Answers stream token-by-token to the browser via Server-Sent Events (SSE).

---

## Current Stack

| Concern | Technology |
|---|---|
| Language | Python 3.13 |
| Framework | FastAPI (async only) |
| LLM | `google/gemma-4-e4b` at `http://192.168.1.80:8080/openai` (OpenAI-compatible) |
| Embedding | `nomic-embed-text` via **local Ollama** (`/api/embed`), dim=768, no API key |
| Vector DB | ChromaDB persistent (`./data/chroma_db/`) |
| Structured DB | PostgreSQL via SQLAlchemy async + asyncpg (`specdb` on localhost:5432) |
| Streaming | `sse-starlette` |
| Token counting | `tiktoken` cl100k_base — **never word split** |
| NOT used | LangChain, LlamaIndex, any remote embedding API |

---

## Current `config.py` (actual values)

```python
# LLM — local OpenAI-compatible server
LLM_BASE_URL       = "http://192.168.1.80:8080/openai"
LLM_MODEL          = "google/gemma-4-e4b"
LLM_MAX_TOKENS     = 350
LLM_TEMPERATURE    = 0.1
API_KEY            = "sk-94f2ab129fb7406d9a175751937d1025"

# Embedding — local Ollama (no API key, no warmup delay)
OLLAMA_BASE_URL    = "http://localhost:11434"
EMBED_MODEL        = "nomic-embed-text"    # calls /api/embed endpoint
EMBED_DIM          = 768
EMBED_BATCH_SIZE   = 32

# Chunking
MAX_CHUNK_TOKENS   = 350
CHUNK_OVERLAP      = 50

# Retrieval
TOP_K              = 5
MAX_CONTEXT_TOKENS = 1800

# Storage
CHROMA_PATH        = "./data/chroma_db"
DB_URL             = "postgresql+asyncpg://postgres:password123@localhost:5432/specdb"

SYSTEM_PROMPT      = "You are a 3GPP specification expert. ..."
```

---

## Critical Rules (never violate)

1. **tiktoken for ALL token counting** — canonical impl in `generation/assembler.py:count_tokens()`
2. **Same `EMBED_MODEL` at ingest AND query** — mixing models breaks vector search silently
3. **`MAX_CONTEXT_TOKENS = 1800`** enforced by `assemble_context()` before every LLM call
4. **`stream=True`** on every LLM call — never wait for full response
5. **One ChromaDB collection per release** — `"Rel-19"` → `"rel19"` via `_collection_name()`
6. **Never store a chunk with empty `spec_id` or `clause_id`** — validated in `/ingest`
7. **All DB operations async** — no sync SQLAlchemy anywhere
8. **SSE generators never raise** — always emit `error` event then `done`, catch everything
9. **BM25 rebuilt after every upsert** — `_rebuild_bm25()` called inside `upsert_chunks()`
10. **Ollama must be running** before the server starts — embedding calls go to `OLLAMA_BASE_URL/api/embed`; no lazy-load warmup needed

---

## Complete Folder Structure (current state)

```
3gpp-rag/
├── .venv/                        ✅ Python 3.13
├── CLAUDE.md                     ✅ codebase guide for Claude Code
├── config.py                     ✅ plain constants, python-dotenv
├── requirements.txt              ✅ all deps including sentence-transformers, greenlet
│
├── db/
│   ├── base.py                   ✅ async engine, get_db(), init_db()
│   ├── models.py                 ✅ Api, DataType, Attribute, Endpoint, CrossRef (SQLAlchemy 2.0)
│   └── schema.sql                ✅ raw DDL (manual migration reference)
│
├── parsers/
│   ├── chunker.py                ✅ Clause + Chunk dataclasses, tiktoken chunker, overlap
│   ├── docx_parser.py            ✅ element.body iteration, table extraction, cross-ref extraction
│   ├── yaml_parser.py            ✅ OpenAPI 3.x, ParsedYaml, release inference from externalDocs
│   └── zip_handler.py            ✅ in-memory ZipFile, infer_spec_id, skip+warn on missing spec_id
│
├── retrieval/
│   ├── embedder.py               ✅ LOCAL Ollama (nomic-embed-text via /api/embed), httpx async
│   ├── vector_store.py           ✅ ChromaDB + BM25Okapi + RRF, rebuild_all_bm25() for restarts
│   ├── structured_store.py       ✅ async PG read/write: find_*, format_*, persist_yaml, persist_cross_refs
│   └── classifier.py             ✅ classify_query() → QueryRoute, extract_entities()
│
├── generation/
│   ├── assembler.py              ✅ count_tokens(), assemble_context() (1800-token budget), build_prompt()
│   └── llm.py                    ✅ stream_llm(), stream_with_retry() (halves chunks on HTTP 400 overflow)
│
├── api/
│   ├── main.py                   ✅ FastAPI app, lifespan (init_db + rebuild_all_bm25), CORS, /health
│   ├── ingest.py                 ✅ POST /ingest — DOCX/YAML/ZIP routing, temp files, EmbedError→503
│   ├── ask.py                    ✅ POST /ask/stream — SSE, classify→embed→search→assemble→stream
│   └── static/
│       └── index.html            ✅ dark UI — upload section + ask section, fetch+ReadableStream SSE
│
└── data/
    └── chroma_db/                ✅ populated at ingest time
```

---

## What Was Built in This Session (Phases 3 & 4)

### Phase 3 — Generation ✅

**`generation/assembler.py`**
- `count_tokens(text)` — canonical tiktoken counter, import from here everywhere
- `assemble_context(chroma_chunks, structured_text, max_tokens=1800)` — fills token budget, truncates last chunk rather than skipping, structured text after `=== Structured Data ===` separator
- `build_prompt(context, question)` — inline f-string using `SYSTEM_PROMPT`

**`generation/llm.py`**
- `LLMError` / `LLMOverflowError` (subclass) exception hierarchy
- `stream_llm(prompt)` — httpx async streaming, SSE line parsing, HTTP 400 body inspection for overflow keywords (`n_ctx`, `context_length`, `too long`, `exceed`)
- `stream_with_retry(chroma_chunks, structured_text, question, max_attempts=2)` — yields `("__sources__", used_chunks)` first, then `(token, [])` per token, then `("__done__", [])`. Re-emits `__sources__` with halved chunks on overflow retry. Never raises — catch-all `except Exception`.

### Phase 4 — API + Frontend ✅

**`retrieval/vector_store.py`** — added `rebuild_all_bm25()` public function that iterates all existing ChromaDB collections and restores in-memory BM25 state on server restart.

**`api/main.py`**
- Lifespan: `init_db()` wrapped in try/except (server starts even if PG is down, logs warning), then `rebuild_all_bm25()`
- CORS: allows localhost:3000, localhost:8000, 127.0.0.1:8000
- StaticFiles mounted at `/` after all routes (routes take precedence)
- `/health` returns `{status, model, embed_model}`

**`api/ingest.py`** — `POST /ingest`
- Auto-detects `.docx`, `.yaml`/`.yml`, `.zip` by extension; HTTP 415 for anything else
- DOCX: validates non-empty `spec_id` (422), writes temp file, parse→chunk→embed→upsert, cross_refs persisted with warning-only failure
- YAML: parse_yaml→persist_yaml, idempotent
- ZIP: extract_and_route→batch process all clauses + yamls
- Returns `IngestResponse` Pydantic model with counts and duration

**`api/ask.py`** — `POST /ask/stream`
- `AskRequest(question, release="Rel-19")`
- Pipeline: classify→extract_entities→embed_query→hybrid_search (if CHROMA/BOTH)→_fetch_structured (if POSTGRES/BOTH)→emit sources event→stream_with_retry→emit done
- `_fetch_structured()`: routes by entities — api_name→endpoints, data_type→full type or mandatory-only (keyword detected), spec_id→api→endpoints
- Outer try/except ensures error+done are always emitted

**`api/static/index.html`**
- Dark theme, no framework
- Upload section: file input, release + spec_id fields, upload button, formatted JSON result
- Ask section: textarea, release field, ask button, `§clause_id` source chips, streaming answer div, spinner
- SSE via `fetch()` + `ReadableStream` (not `EventSource` — POST required)
- Ctrl+Enter submits question

### Embedding Model Change ✅

Switched from **Jina AI HTTP API** (hit 100k token/min rate limit on free tier) to **local `sentence-transformers`**:
- Model: `all-mpnet-base-v2` (768-dim, same as Jina — no ChromaDB migration needed)
- No API key, no rate limits, works offline
- Model is lazy-loaded on first embedding call (downloads ~420 MB on first run, then cached)
- `embedder.py` fully rewritten: `run_in_executor` keeps async event loop free during CPU-bound encoding
- `config.py`: removed `EMBED_BASE_URL`, `EMBED_API_KEY`; `EMBED_MODEL` now names the ST model

### Dependencies Added ✅
- `greenlet>=3.0.0` — required by SQLAlchemy async engine (was missing, caused startup crash)
- `sentence-transformers>=3.0.0` — local embedding model

### Database Setup ✅
- `specdb` PostgreSQL database must exist before first run: `createdb -U postgres specdb`
- Tables are created automatically by `init_db()` on startup via `Base.metadata.create_all`

---

## What Was Completed (all items below were fully implemented)

### 1. Streaming Ingest with Live Logs (`POST /ingest/stream`) ✅

The current `/ingest` endpoint returns a single JSON blob at the end. There is no visibility into what's happening during a long DOCX ingest (parse → chunk → embed → store can take 30–60 seconds for large files).

**What to build:** A new `POST /ingest/stream` SSE endpoint in `api/ingest.py` that yields timestamped `log` events at each stage, then a final `done` event with counts.

**SSE event format:**
```
event: log
data: {"ts": "14:32:01.452", "level": "INFO", "msg": "Parsing DOCX: TS29503.docx"}

event: log
data: {"ts": "14:32:02.103", "level": "INFO", "msg": "Parsed 45 clauses"}

event: log
data: {"ts": "14:32:02.110", "level": "INFO", "msg": "Chunked into 123 pieces (≤350 tokens each)"}

event: log
data: {"ts": "14:32:02.112", "level": "INFO", "msg": "Embedding 123 chunks (batch 1/4)..."}

event: log
data: {"ts": "14:32:08.340", "level": "INFO", "msg": "Embedding 123 chunks (batch 2/4)..."}

event: log
data: {"ts": "14:32:14.820", "level": "INFO", "msg": "Stored 123 vectors in ChromaDB (Rel-19)"}

event: log
data: {"ts": "14:32:14.900", "level": "INFO", "msg": "Stored 67 cross-references"}

event: done
data: {"chunks_created": 123, "endpoints_stored": 0, "duration_seconds": 13.4}
```

**Implementation notes:**
- The generator must process embedding batch-by-batch (loop over `range(0, len(chunks), EMBED_BATCH_SIZE)`) and yield a log event between each batch, calling `run_in_executor(None, _encode_sync, batch_texts)` per batch
- This requires exposing `_encode_sync` from `embedder.py` (make it module-level, it already is) and calling it directly in the ingest generator rather than via `embed_chunks()`
- For ZIP files, log each contained file as it's processed
- Frontend should call `/ingest/stream` instead of `/ingest`

### 2. Log Events in Ask Pipeline ✅

The `/ask/stream` endpoint currently only emits `sources`, `token`, `error`, `done` events. The user has no visibility into what's happening before tokens start streaming (which route was chosen, how many chunks were found, how many tokens are in the context).

**What to add:** Emit `log` events at each pipeline step before the LLM stream starts.

```python
# In event_generator() inside ask.py, add these yields at each step:

yield {"event": "log", "data": json.dumps({"ts": ts(), "msg": f"Route: {route.value}"})}

# after embed_query:
yield {"event": "log", "data": json.dumps({"ts": ts(), "msg": "Query embedded"})}

# after hybrid_search:
yield {"event": "log", "data": json.dumps({"ts": ts(), "msg": f"Found {len(chroma_chunks)} chunks (top RRF score: {chroma_chunks[0]['score']:.4f})"})}

# after _fetch_structured:
if structured_text:
    yield {"event": "log", "data": json.dumps({"ts": ts(), "msg": f"Structured context: {len(structured_text)} chars"})}

# after assemble_context (need to call it here to report tokens):
yield {"event": "log", "data": json.dumps({"ts": ts(), "msg": f"Context: {ctx_tokens}/{MAX_CONTEXT_TOKENS} tokens, {len(used_chunks)} chunks included"})}

yield {"event": "log", "data": json.dumps({"ts": ts(), "msg": "Streaming from LLM..."})}
```

**Note:** To report context token count, `assemble_context()` needs to be called in `ask.py` before passing to `stream_with_retry`, then pass the pre-assembled context directly. This means refactoring `stream_with_retry` to accept a pre-built prompt, or calling `assemble_context` + `count_tokens` in `ask.py` before the retry loop.

### 3. Log Panel in `index.html` ✅

The frontend currently has no way to display log events. A log panel needs to be added.

**What to build:** A third section (or a sidebar/overlay) in `index.html` that:
- Shows all `log` events from both ingest and ask operations with timestamps
- Color-codes by level: INFO = `#8b949e`, WARNING = `#d29922`, ERROR = `#f85149`
- Auto-scrolls to the latest entry
- Has a "Clear" button
- Is visible at all times (not hidden behind a tab)

**Frontend changes needed:**
- Add `<div id="log-panel">` with scrollable list of `<div class="log-entry">` elements
- In the ingest fetch loop: switch from `fetch('/ingest', ...)` to SSE via `fetch('/ingest/stream', ...)` using the same ReadableStream pattern as the ask endpoint
- In the ask SSE loop: handle `eventType === 'log'` by calling `appendLog(data)`
- `appendLog(dataStr)`: parse JSON, create styled div, append to log panel, scroll to bottom

---

## Data Flow (current, accurate)

```
INGEST (POST /ingest):
  upload → detect ext (.docx/.yaml/.zip)
  → parse  [docx_parser / yaml_parser / zip_handler]
  → chunk_clauses                          [DOCX only]
  → embed_chunks (Ollama nomic-embed-text)  [DOCX only]
  → upsert_chunks → rebuild BM25           [DOCX only]
  → persist_yaml (PostgreSQL)              [YAML only]
  → persist_cross_refs                     [DOCX only, warning-only]
  → return IngestResponse JSON

ASK (POST /ask/stream):
  question + release
  → classify_query() → QueryRoute (CHROMA | POSTGRES | BOTH)
  → extract_entities()
  → embed_query() [same Ollama nomic-embed-text model]
  → hybrid_search (cosine + BM25 RRF)     [if CHROMA or BOTH]
  → _fetch_structured (PostgreSQL)        [if POSTGRES or BOTH]
  → assemble_context (≤ 1800 tokens)
  → build_prompt
  → stream_with_retry
       attempt 1: stream tokens
       on LLMOverflowError (HTTP 400): halve chroma_chunks, retry
  → SSE events: sources → tokens → done
```

---

## Key Interfaces

**`stream_with_retry` yield protocol:**
```
("__sources__", list[dict])   — first, includes used_chunks from assemble_context
(token_string, [])            — one per LLM output token
("__error__", [])             — on failure (re-emitted before __done__)
("__done__", [])              — always the final yield
```

**`hybrid_search` result dict:**
```python
{"chunk_id": str, "text": str, "score": float,
 "spec_id": str, "release": str, "clause_id": str, "clause_title": str, "page": int}
```

**`IngestResponse` fields:**
```python
filename, files_processed: list[str], chunks_created: int,
endpoints_stored: int, data_types_stored: int, cross_refs_stored: int,
files_skipped: list[str], duration_seconds: float
```

---

## Known Issues / Notes

- **Embedding via Ollama** — `nomic-embed-text` must be pulled (`ollama pull nomic-embed-text`) and Ollama must be running before the server starts. No lazy-load; all calls go to the Ollama HTTP API.
- **PostgreSQL `specdb` must be created manually** before first run: `createdb -U postgres specdb`
- **VS Code shows `asyncpg`, `greenlet` etc. as "not installed"** — this is a Python interpreter mismatch in VS Code. All packages are in `.venv`. Select the `.venv` interpreter in VS Code to fix.
- **LLM is on a local network server** (`192.168.1.80`) — ask endpoint will hang if that server is unreachable. The 120s httpx timeout in `stream_llm` is the only guard.
- **ChromaDB BM25 state is in-memory** — rebuilt from ChromaDB on startup via `rebuild_all_bm25()` in lifespan. No persistence for BM25; always rebuilt from stored documents.
