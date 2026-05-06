> Last reviewed: 2026-05-06. Fully updated from audit session.

# 3GPP RAG Pipeline — Agent Handoff Document

---

## 0. Read order for a new agent

1. This file top-to-bottom
2. `SCHEMA_PLAN.md` — target PostgreSQL schema and data-flow diagram
3. `CLAUDE.md` — commands, architecture summary, invariants
4. `db/models.py` — current ORM models (diverge from plan — see Section 5)

Do not touch code until you have read all four.

---

## 1. Project location and startup

```
/Users/siddhanttomar/Documents/pyt/python_learning_projects/RAG_PIPELINE/3gpp-rag/
.venv/bin/python  (Python 3.13)
```

```bash
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

Prerequisites before starting:
- Ollama running with `nomic-embed-text` pulled (`ollama pull nomic-embed-text`)
- PostgreSQL running, database `specdb` exists
- LLM server reachable at `192.168.1.80:8080` (local network)

---

## 2. What this system does

Answers natural-language questions about 3GPP specifications by combining:
- **ChromaDB** — vector + BM25 hybrid search over DOCX clause text
- **PostgreSQL** — structured storage of API schemas (endpoints, data types, attributes)
- **NetworkX** — in-memory knowledge graph linking specs → clauses → endpoints → types

Answers stream token-by-token via SSE.

---

## 3. Stack

| Concern | Technology |
|---|---|
| Language | Python 3.13 |
| Framework | FastAPI (async only) |
| LLM | `google/gemma-4-e4b` at `http://192.168.1.80:8080/openai` (OpenAI-compatible) |
| Embedding | `nomic-embed-text` via local Ollama (`/api/embed`), dim=768 |
| Vector DB | ChromaDB persistent (`./data/chroma_db/`) |
| Structured DB | PostgreSQL via SQLAlchemy 2.0 async + asyncpg (`specdb` on localhost:5432) |
| Streaming | `sse-starlette` |
| Token counting | `tiktoken` cl100k_base — **never word split** |

Config lives in `.env` (loaded via `python-dotenv`). Key values:
```
DB_URL=postgresql+asyncpg://postgres:password123@localhost:5432/specdb
OLLAMA_BASE_URL=http://localhost:11434
EMBED_MODEL=nomic-embed-text
MAX_CONTEXT_TOKENS=4000
LLM_MAX_TOKENS=350
MAX_CHUNK_TOKENS=350
```

---

## 4. What a real 3GPP bundle looks like

**Critical finding from 2026-05-06 session:** spec `29.503` was provided as a folder with:

```
29503-j60.docx                  ← ONE DOCX (prose spec — clauses, procedures)
TS29503_Nudm_EE.yaml            ← 3 endpoints,  41 schemas
TS29503_Nudm_MT.yaml            ← 2 endpoints,   4 schemas
TS29503_Nudm_NIDDAU.yaml        ← 1 endpoint,    6 schemas
TS29503_Nudm_PP.yaml            ← 13 endpoints,  36 schemas
TS29503_Nudm_RSDS.yaml          ← 1 endpoint,    1 schema
TS29503_Nudm_SDM.yaml           ← 40 endpoints, 165 schemas
TS29503_Nudm_SSAU.yaml          ← 2 endpoints,   8 schemas
TS29503_Nudm_UEAU.yaml          ← 7 endpoints,  41 schemas
TS29503_Nudm_UECM.yaml          ← 34 endpoints,  47 schemas
TS29503_Nudm_UEID.yaml          ← 1 endpoint,    2 schemas
```

**One spec = 1 DOCX + 10 YAMLs = 104 endpoints, 351 schemas.**

Implications that affect the schema design:
- `data_types` must be keyed at **spec level** (`spec_id`), not API level (`api_id`) — the same type (e.g. `Supi`) can appear across multiple YAMLs within one spec and must not be duplicated
- `UNIQUE(spec_id, type_name)` on `data_types` is mandatory for idempotent re-ingest
- `endpoint_types` join table links endpoints to types with a role — this requires parsing `requestBody` and `responses` from each YAML operation, which the parser does NOT currently do

External specs cross-referenced by `$ref` from these YAMLs (not ingested, will remain `resolved=False`):
`29.122, 29.509, 29.510, 29.514, 29.518, 29.519, 29.520, 29.562, 29.571, 29.572`

---

## 5. Schema gap — plan vs. live DB (validated 2026-05-06)

### Tables that exist in live DB
```
apis, attributes, cross_refs, data_types, endpoints
```

### Tables MISSING (must be created)
```
specs         ← root anchor; everything else FKs to spec_id
clauses       ← DOCX sections; currently only in ChromaDB metadata
endpoint_types ← M:N join between endpoints and data_types with role
```

`attributes` must be renamed to `type_attributes` with column renames (see below).

### Column gaps (DB-confirmed)

**`apis`**
| Plan | Live | Action |
|------|------|--------|
| `base_url` | `base_path` | rename |
| `yaml_version` | `api_version` | rename |
| `source_yaml TEXT` | missing | add column |
| `spec_id REFERENCES specs` | `spec_id TEXT` (no FK) | add FK after specs created |
| — | `release` (extra, not in plan) | keep — useful for filtering |

**`endpoints`**
| Plan | Live | Action |
|------|------|--------|
| `http_method TEXT NOT NULL` | `method TEXT NOT NULL` | rename |
| `operation_id TEXT NOT NULL` | `operation_id TEXT NULL` | tighten to NOT NULL |
| `ON DELETE CASCADE` on api_id | missing | add |

**`data_types`**
| Plan | Live | Action |
|------|------|--------|
| `spec_id REFERENCES specs` | `api_id REFERENCES apis` | change FK — critical |
| `UNIQUE(spec_id, type_name)` | no unique constraint | add — prevents duplicates |
| `defined_in_yaml TEXT` | missing | add column |
| — | `release` (extra) | keep |

**`attributes` → rename to `type_attributes`**
| Plan column | Live column | Action |
|-------------|-------------|--------|
| `attr_name` | `field_name` | rename |
| `attr_type` | `field_type` | rename |
| `required` | `is_mandatory` | rename |
| — | `ref_spec` (extra) | keep — tracks cross-spec refs, useful for graph |
| — | `ref_type` (extra) | keep |
| `ON DELETE CASCADE` on data_type_id | missing | add |

**`cross_refs`**
| Plan | Live | Action |
|------|------|--------|
| `source_spec_id REFERENCES specs` | plain TEXT (no FK) | add FK after specs created |
| `INDEX ON cross_refs(resolved)` | missing | add — every resolve sweep does full scan |
| `resolved NOT NULL DEFAULT FALSE` | NOT NULL but no DB-level default | add DB default |

### Indexes missing from live DB
- `cross_refs(resolved)` — add
- `data_types(spec_id)` — exists as `ix_data_types_api_id` on wrong column; recreate

---

## 6. Target schema (from SCHEMA_PLAN.md — source of truth)

```sql
CREATE TABLE specs (
    spec_id     TEXT PRIMARY KEY,       -- '29.503' dot-separated always
    release     TEXT NOT NULL,
    version     TEXT,
    title       TEXT,
    series      TEXT,                   -- '29'
    source_docx TEXT
);

CREATE TABLE clauses (
    id               SERIAL PRIMARY KEY,
    spec_id          TEXT NOT NULL REFERENCES specs(spec_id),
    clause_id        TEXT NOT NULL,
    clause_title     TEXT,
    parent_clause_id TEXT,              -- self-ref, no FK enforced
    page             INTEGER,
    UNIQUE (spec_id, clause_id)
);
CREATE INDEX ON clauses(spec_id);

CREATE TABLE apis (
    id           SERIAL PRIMARY KEY,
    spec_id      TEXT NOT NULL REFERENCES specs(spec_id),
    api_name     TEXT NOT NULL,
    base_url     TEXT,
    yaml_version TEXT,
    source_yaml  TEXT
);
CREATE INDEX ON apis(spec_id);

CREATE TABLE endpoints (
    id           SERIAL PRIMARY KEY,
    api_id       INTEGER NOT NULL REFERENCES apis(id) ON DELETE CASCADE,
    operation_id TEXT NOT NULL,
    http_method  TEXT NOT NULL,
    path         TEXT NOT NULL,
    summary      TEXT,
    clause_ref   TEXT
);
CREATE INDEX ON endpoints(api_id);

CREATE TABLE data_types (
    id              SERIAL PRIMARY KEY,
    spec_id         TEXT NOT NULL REFERENCES specs(spec_id),  -- NOT api_id
    type_name       TEXT NOT NULL,
    description     TEXT,
    defined_in_yaml TEXT,
    UNIQUE (spec_id, type_name)
);
CREATE INDEX ON data_types(spec_id);

CREATE TABLE type_attributes (          -- was 'attributes'
    id            SERIAL PRIMARY KEY,
    data_type_id  INTEGER NOT NULL REFERENCES data_types(id) ON DELETE CASCADE,
    attr_name     TEXT NOT NULL,
    attr_type     TEXT,
    required      BOOLEAN NOT NULL DEFAULT FALSE,
    description   TEXT,
    ref_spec      TEXT,                 -- keep: cross-spec ref tracking
    ref_type      TEXT
);
CREATE INDEX ON type_attributes(data_type_id);

CREATE TABLE endpoint_types (           -- NEW
    id           SERIAL PRIMARY KEY,
    endpoint_id  INTEGER NOT NULL REFERENCES endpoints(id) ON DELETE CASCADE,
    data_type_id INTEGER NOT NULL REFERENCES data_types(id) ON DELETE CASCADE,
    role         TEXT NOT NULL CHECK (role IN ('request', 'response', 'parameter')),
    UNIQUE (endpoint_id, data_type_id, role)
);
CREATE INDEX ON endpoint_types(endpoint_id);
CREATE INDEX ON endpoint_types(data_type_id);

CREATE TABLE cross_refs (
    id               SERIAL PRIMARY KEY,
    source_spec_id   TEXT NOT NULL REFERENCES specs(spec_id),
    source_clause_id TEXT,
    target_spec_id   TEXT NOT NULL,     -- plain TEXT, no FK
    target_clause_id TEXT,
    context_snippet  TEXT,
    resolved         BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX ON cross_refs(source_spec_id);
CREATE INDEX ON cross_refs(resolved);
```

---

## 7. Code fixes applied in 2026-05-06 session

All applied to branch `feat/env-to-dotenv`. Do NOT re-apply.

| File | Fix |
|------|-----|
| `parsers/yaml_parser.py:70` | Added `hint_filename` param; uses `source_name = hint_filename or path.name` for spec_id inference — fixes corrupted `spec_id='tmprea85ess'` bug |
| `parsers/zip_handler.py:126` | Passes `hint_filename=basename` to `parse_yaml()` |
| `api/ingest.py:195` | `_ingest_yaml_bytes` passes `hint_filename=filename` |
| `api/ingest.py:425` | `_stream_yaml` passes `hint_filename=filename` |
| `retrieval/graph_retriever.py:183` | Removed errant `break` in dtype clause expansion — was fetching only 1 clause per dtype |
| `retrieval/vector_store.py:138` | Added `"parent_id": chunk.parent_id or ""` to ChromaDB metadata dict |
| `retrieval/structured_store.py` | Added `resolve_cross_refs(session)` — marks `resolved=True` for cross_refs whose `target_spec_id` is known; called at end of all three ingest paths |

**DB state after this session:** All tables TRUNCATED (`TRUNCATE ... RESTART IDENTITY CASCADE` run in psql). Row counts: all zero. DB is clean and ready for re-ingest after schema migration.

---

## 8. What must be built next (ordered — do not skip steps)

### Step 1 — Schema migration (DB is empty, no data migration needed)

**`db/models.py`** — replace the entire file:
- Add `Spec` ORM model
- Add `DBClause` ORM model (avoid name clash with `parsers/chunker.py:Clause` dataclass)
- Rename `Attribute` → `TypeAttribute` with column renames
- Change `DataType.api_id` FK → `DataType.spec_id` FK to `Spec`
- Rename `Endpoint.method` → `http_method`; make `operation_id` NOT NULL
- Add `EndpointType` ORM model
- Fix `Api` column names, add `source_yaml`
- Add `INDEX ON cross_refs(resolved)`

**`db/schema.sql`** — rewrite to match target schema above. This is manual DDL reference — keep in sync with `models.py`.

Drop existing tables in psql before restart (or add `drop_all` temporarily):
```sql
DROP TABLE IF EXISTS attributes, endpoints, data_types, apis, cross_refs CASCADE;
```
Then let `init_db()` (`create_all`) recreate from updated models.

---

### Step 2 — Parser changes (`parsers/yaml_parser.py`)

1. Add `EndpointTypeRow` dataclass:
```python
@dataclass
class EndpointTypeRow:
    operation_id: str
    data_type_name: str   # local name, e.g. 'RoutingInfoSmRequest'
    role: str             # 'request' | 'response' | 'parameter'
```

2. Add `endpoint_types: list[EndpointTypeRow]` to `ParsedYaml`

3. Add `source_yaml: str = ""` field to `ParsedYaml`; set it from `hint_filename` in `parse_yaml()`

4. In `_parse_paths()`, for each operation:
   - `requestBody.content.*.schema.$ref` → role=`'request'`
   - `responses.*.content.*.schema.$ref` → role=`'response'`
   - Extract type name: last segment of `$ref` after `/`
   - Only include refs starting with `#/components/schemas/` (local only — skip `../TS*.yaml#/...`)
   - Skip responses with no content body (e.g. 204 No Content)

---

### Step 3 — Structured store changes (`retrieval/structured_store.py`)

1. **Add `persist_spec(spec_id, release, version, title, source_docx, session)`**  
   Upsert into `specs` table. Use `INSERT ... ON CONFLICT (spec_id) DO UPDATE SET release=...` so re-ingest is safe.

2. **Add `persist_clauses(clauses: list[Clause], session)`**  
   Bulk insert into `clauses` table. Use `INSERT ... ON CONFLICT (spec_id, clause_id) DO NOTHING`.  
   `Clause` is the dataclass from `parsers/chunker.py` — it already has `spec_id, clause_id, clause_title, parent_id, page`.

3. **Update `persist_yaml(parsed: ParsedYaml, session)`**  
   - Upsert `specs` row first (YAML ingest may happen before DOCX)
   - Insert `apis` row with `source_yaml=parsed.source_yaml`, `base_url=parsed.base_path`, `yaml_version=parsed.version`
   - Insert `data_types` keyed by `spec_id` with `ON CONFLICT (spec_id, type_name) DO NOTHING`
   - Insert `type_attributes` (renamed from attributes) for each type
   - Insert `endpoints` with `http_method` column
   - Resolve `EndpointTypeRow.data_type_name` → `data_types.id` then insert `endpoint_types`

4. **Update `resolve_cross_refs(session)`**  
   Currently queries `Api.spec_id` — change to query `Spec.spec_id` from `specs` table. Specs ingested via DOCX only (no YAML) would otherwise be missed.

---

### Step 4 — Ingest route changes (`api/ingest.py`)

DOCX path (`_ingest_docx_bytes` and `_stream_docx`):
- After `parse_docx()`: call `persist_spec(spec_id, release, version, source_docx=filename, session=db)`
- After `chunk_clauses()`: call `persist_clauses(clauses, db)`

YAML and ZIP paths: `persist_yaml()` handles spec upsert internally — no extra calls needed.

---

### Step 5 — Graph builder (`graph/graph_builder.py`)

After `endpoint_types` data exists in PG, add to `add_entity_graph()`:
- `HAS_REQUEST_TYPE` edges: endpoint node → data_type node (where role='request')
- `HAS_RESPONSE_TYPE` edges: endpoint node → data_type node (where role='response')
- Reverse `DESCRIBES` edges: clause node → endpoint node (from `endpoints.clause_ref` → `clauses.clause_id`)

---

## 9. Validation queries (run after each step via MCP postgres tool)

**After Step 1 (schema migration):**
```sql
SELECT table_name FROM information_schema.tables
WHERE table_schema='public' ORDER BY 1;
-- Must include: specs, clauses, apis, endpoints, data_types,
--               type_attributes, endpoint_types, cross_refs
```

**After ingesting the DOCX:**
```sql
SELECT * FROM specs;
-- Must show: spec_id='29.503', release='Rel-19'

SELECT COUNT(*) FROM clauses WHERE spec_id='29.503';
-- Must be > 0, should match clause count logged during ingest
```

**After ingesting one YAML (e.g. TS29503_Nudm_UECM.yaml):**
```sql
SELECT spec_id, api_name, source_yaml FROM apis;
-- spec_id must be '29.503', NOT a temp filename

SELECT COUNT(*) FROM data_types WHERE spec_id='29.503';
-- 47 for Nudm_UECM

SELECT COUNT(*) FROM endpoint_types;
-- Must be > 0 once endpoint_types parsing is implemented
```

**After ingesting all 10 YAMLs:**
```sql
SELECT api_name, COUNT(e.id) AS endpoints
FROM apis a JOIN endpoints e ON e.api_id = a.id
GROUP BY api_name ORDER BY endpoints DESC;
-- Expected: Nudm_SDM=40, Nudm_UECM=34, Nudm_PP=13, Nudm_UEAU=7,
--           Nudm_EE=3, Nudm_SSAU=2, Nudm_MT=2, Nudm_RSDS=1,
--           Nudm_NIDDAU=1, Nudm_UEID=1

SELECT COUNT(*) FROM data_types WHERE spec_id='29.503';
-- Less than 351 because UNIQUE constraint deduplicates shared types

SELECT COUNT(*) FROM cross_refs WHERE resolved=TRUE;
-- Must be > 0 after resolve_cross_refs() runs
```

---

## 10. Files to touch

```
db/models.py                     ← Step 1
db/schema.sql                    ← Step 1 (keep in sync with models)
parsers/yaml_parser.py           ← Step 2
retrieval/structured_store.py    ← Step 3
api/ingest.py                    ← Step 4
graph/graph_builder.py           ← Step 5 (do last)
```

## Files to NOT touch

```
parsers/chunker.py        ← Chunk/Clause dataclasses correct
parsers/docx_parser.py    ← correct
parsers/zip_handler.py    ← hint_filename fix already applied
retrieval/vector_store.py ← parent_id fix applied, correct
retrieval/embedder.py     ← correct
retrieval/classifier.py   ← separate concern
generation/assembler.py   ← correct
generation/llm.py         ← correct
```

---

## 11. Invariants — never violate

1. `spec_id` format is always `'29.503'` (two digits, dot, three digits). Never a temp filename, never `'29503'`.
2. `hint_filename` must always be passed to `parse_yaml()` when reading from a tempfile.
3. `UNIQUE(spec_id, type_name)` on `data_types` — same type from same spec across multiple YAMLs must deduplicate.
4. `data_types` is keyed at spec level, not API level — a type defined in `Nudm_UECM.yaml` is the same entity as the same type referenced in `Nudm_SDM.yaml`.
5. `cross_refs.target_spec_id` is plain TEXT — no FK. External specs (29.571 etc.) are referenced but not ingested; leave them `resolved=False`.
6. `resolved` is set by a sweep after ingest (`resolve_cross_refs()`), never during parse time.
7. Chunks are retrieval artifacts only — they live in ChromaDB, never in PostgreSQL.
8. All token counting uses `tiktoken cl100k_base` via `generation/assembler.py:count_tokens()`.
9. All DB calls must be async (`AsyncSession`). No sync SQLAlchemy anywhere.
10. `stream=True` on every LLM call — never wait for a full response.
