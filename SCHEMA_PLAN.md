# 3GPP RAG — Schema & Data Flow Plan

This document is the **source of truth** for what we ingest, what we store, and where.
Read this before touching any schema, model, or ingest code.

---

## What a 3GPP zip contains

A single zip (e.g. `TS29503_Nudm_UECM.zip`) contains:

| File | Format | Purpose |
|------|--------|---------|
| `TS29503.docx` | Word document | Human-readable prose spec — clauses, procedures, tables |
| `TS29503_Nudm_UECM.yaml` | OpenAPI 3.0 YAML | Machine-readable API definition — endpoints, schemas, types |
| `TS29571_CommonData.yaml` | OpenAPI 3.0 YAML | Shared type library referenced via `$ref` by all 29.5xx specs |

The DOCX and YAML are **not** duplicates. They answer different questions:
- DOCX answers: *why* does this endpoint exist? What are the procedures and constraints?
- YAML answers: *what* exactly are the fields, methods, required attributes, and response schemas?

---

## Domain entities (plain English, no SQL)

### From the DOCX

| Entity | One-sentence definition |
|--------|------------------------|
| `Spec` | A 3GPP Technical Specification identified by a 5-digit number (e.g. 29503), a release (Rel-19), and a version string (V17.2.0). |
| `Clause` | A numbered section of a spec (e.g. `4.2.1`) with a title and body text. Clauses nest — `4.2` is the parent of `4.2.1`. |
| `CrossRef` | A citation inside a clause pointing to another spec+clause that may not yet be ingested. Stores the intent; resolved asynchronously. |
| `Chunk` | A retrieval artifact — a fragment of clause text sized for the vector store. Not a domain entity; exists only for embedding. |

### From the YAML

| Entity | One-sentence definition |
|--------|------------------------|
| `Api` | A named service exposed by a spec (e.g. `Nudm_UECM`), with a base URL and API version. One spec usually has one API, but may have more. |
| `Endpoint` | An (HTTP method + path + operationId) triple belonging to an API (e.g. `PUT /ue-context-management/... → RegisterUeContext`). |
| `DataType` | A schema definition in `components/schemas` — a named structured type with a description (e.g. `Amf3GppAccessRegistration`). |
| `TypeAttribute` | A single field of a DataType — name, type string, required flag, and description. |
| `EndpointType` | Join between Endpoint and DataType capturing whether the type is used as request body, response body, or path/query parameter. |

### Linking DOCX ↔ YAML

| Fact | Where it lives |
|------|---------------|
| Endpoint is described in clause X | `endpoints.clause_ref` (text) → `clauses.clause_id` (FK once clauses table exists) |
| DataType is explained in clause X | prose in DOCX clause; type definition in YAML |
| Spec A references Spec B | `cross_refs` table with `resolved` flag |

---

## Cardinality decisions

| Relationship | Cardinality | Decision |
|---|---|---|
| Spec → Clause | 1:N | FK `clauses.spec_id → specs.spec_id`. UNIQUE(spec_id, clause_id). |
| Clause → Clause | self-ref 1:N | `clauses.parent_clause_id` nullable FK to own table. |
| Spec → Api | 1:N (usually 1) | Separate `apis` table with FK to spec. Never collapse. |
| Api → Endpoint | 1:N | FK `endpoints.api_id → apis.id`. |
| Spec → DataType | 1:N | FK `data_types.spec_id → specs.spec_id`. |
| DataType → TypeAttribute | 1:N | FK `type_attributes.data_type_id → data_types.id`. |
| Endpoint ↔ DataType | M:N + role | Join table `endpoint_types(endpoint_id, data_type_id, role)`. Role CHECK IN ('request','response','parameter'). |
| Spec → CrossRef | 1:N | FK on source; NO FK on target (target may not exist yet). |

---

## Target schema (PostgreSQL)

```sql
-- Root entity: the spec itself
CREATE TABLE specs (
    spec_id     TEXT PRIMARY KEY,          -- e.g. '29.503'
    release     TEXT NOT NULL,             -- e.g. 'Rel-19'
    version     TEXT,                      -- e.g. 'V17.2.0'
    title       TEXT,
    series      TEXT,                      -- e.g. '29'
    source_docx TEXT                       -- original filename
);

-- DOCX: numbered sections
CREATE TABLE clauses (
    id               SERIAL PRIMARY KEY,
    spec_id          TEXT NOT NULL REFERENCES specs(spec_id),
    clause_id        TEXT NOT NULL,        -- e.g. '4.2.1'
    clause_title     TEXT,
    parent_clause_id TEXT,                 -- e.g. '4.2' — self-ref, no FK enforced
    page             INTEGER,
    UNIQUE (spec_id, clause_id)
);
CREATE INDEX ON clauses(spec_id);

-- YAML: named service / API
CREATE TABLE apis (
    id           SERIAL PRIMARY KEY,
    spec_id      TEXT NOT NULL REFERENCES specs(spec_id),
    api_name     TEXT NOT NULL,            -- e.g. 'Nudm_UECM'
    base_url     TEXT,
    yaml_version TEXT,
    source_yaml  TEXT                      -- original filename
);
CREATE INDEX ON apis(spec_id);

-- YAML: individual HTTP operations
CREATE TABLE endpoints (
    id           SERIAL PRIMARY KEY,
    api_id       INTEGER NOT NULL REFERENCES apis(id) ON DELETE CASCADE,
    operation_id TEXT NOT NULL,            -- e.g. 'RegisterUeContext'
    http_method  TEXT NOT NULL,            -- GET/PUT/POST/DELETE/PATCH
    path         TEXT NOT NULL,
    summary      TEXT,
    clause_ref   TEXT                      -- raw clause reference, e.g. '5.3.2'
);
CREATE INDEX ON endpoints(api_id);

-- YAML: components/schemas entries
CREATE TABLE data_types (
    id             SERIAL PRIMARY KEY,
    spec_id        TEXT NOT NULL REFERENCES specs(spec_id),
    type_name      TEXT NOT NULL,          -- e.g. 'Amf3GppAccessRegistration'
    description    TEXT,
    defined_in_yaml TEXT,
    UNIQUE (spec_id, type_name)
);
CREATE INDEX ON data_types(spec_id);

-- YAML: fields inside each schema
CREATE TABLE type_attributes (
    id            SERIAL PRIMARY KEY,
    data_type_id  INTEGER NOT NULL REFERENCES data_types(id) ON DELETE CASCADE,
    attr_name     TEXT NOT NULL,
    attr_type     TEXT,                    -- e.g. 'string', '$ref:Supi'
    required      BOOLEAN NOT NULL DEFAULT FALSE,
    description   TEXT
);
CREATE INDEX ON type_attributes(data_type_id);

-- Join: which types does each endpoint use, and in what role
CREATE TABLE endpoint_types (
    id           SERIAL PRIMARY KEY,
    endpoint_id  INTEGER NOT NULL REFERENCES endpoints(id) ON DELETE CASCADE,
    data_type_id INTEGER NOT NULL REFERENCES data_types(id) ON DELETE CASCADE,
    role         TEXT NOT NULL CHECK (role IN ('request', 'response', 'parameter')),
    UNIQUE (endpoint_id, data_type_id, role)
);
CREATE INDEX ON endpoint_types(endpoint_id);
CREATE INDEX ON endpoint_types(data_type_id);

-- Cross-spec citations: NO FK on target (target may not be ingested yet)
CREATE TABLE cross_refs (
    id               SERIAL PRIMARY KEY,
    source_spec_id   TEXT NOT NULL REFERENCES specs(spec_id),
    source_clause_id TEXT,
    target_spec_id   TEXT NOT NULL,        -- intentionally plain TEXT, not FK
    target_clause_id TEXT,
    context_snippet  TEXT,                 -- the sentence that contained the citation
    resolved         BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX ON cross_refs(source_spec_id);
CREATE INDEX ON cross_refs(resolved);
```

---

## Three-store data flow

```
ZIP bundle
    │
    ├── DOCX ──► parse_docx()
    │                │
    │                ├── specs row (spec_id, release, version, title)
    │                ├── clauses rows (one per section)
    │                ├── cross_refs rows (resolved=False)
    │                └── Clause objects ──► chunk_clauses()
    │                                            │
    │                                            ├── ChromaDB (text + metadata)
    │                                            │   metadata: spec_id, clause_id,
    │                                            │             clause_title, release,
    │                                            │             parent_id, chunk_index
    │                                            └── (chunks are NOT stored in PG)
    │
    └── YAML ──► parse_yaml(hint_filename=original_name)
                     │
                     ├── apis row
                     ├── endpoints rows
                     ├── data_types rows
                     ├── type_attributes rows
                     └── endpoint_types rows
                     
After all files in ZIP are persisted:
    └── resolve_cross_refs()  — UPDATE cross_refs SET resolved=TRUE
                                WHERE target_spec_id IN (SELECT spec_id FROM specs)

NetworkX graph is built from PG data:
    spec node → clause nodes → endpoint nodes → data_type nodes
    edges: HAS_CLAUSE, DESCRIBED_IN, HAS_REQUEST_TYPE, HAS_RESPONSE_TYPE,
           CITES (cross_refs), reverse DESCRIBES
```

---

## What lives where — quick reference

| Data | Store | Why |
|------|-------|-----|
| Clause text (chunks) | ChromaDB | Vector similarity search |
| Spec/clause/endpoint/type structure | PostgreSQL | Exact lookup, FK integrity, structured queries |
| Entity relationships | NetworkX (in-memory) | Graph traversal for context expansion |
| `parent_id` | ChromaDB metadata AND clauses.parent_clause_id | Fast traversal from either store |
| `spec_id` | ALL THREE stores — must be identical | This is the shared key. If it diverges, everything breaks. |

---

## Critical invariants (things that must always be true)

1. `spec_id` format is always `'29.503'` (dot-separated) — never a temp filename, never `'29503'`.
2. `UNIQUE(spec_id, clause_id)` — re-ingesting the same spec is safe (upsert, not duplicate).
3. `UNIQUE(spec_id, type_name)` — same data type from same spec is never duplicated.
4. `cross_refs.target_spec_id` is a plain TEXT column — no FK constraint — target may not exist yet.
5. Chunks are retrieval artifacts only — they are NOT stored in PostgreSQL.
6. `resolved` is set by a sweep AFTER ingest, never during parse time.
