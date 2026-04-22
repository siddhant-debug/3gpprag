CREATE TABLE IF NOT EXISTS apis (
    id          SERIAL PRIMARY KEY,
    spec_id     TEXT NOT NULL,
    release     TEXT NOT NULL,
    api_name    TEXT NOT NULL,
    api_version TEXT,
    base_path   TEXT
);

CREATE TABLE IF NOT EXISTS data_types (
    id          SERIAL PRIMARY KEY,
    api_id      INTEGER NOT NULL REFERENCES apis(id),
    type_name   TEXT NOT NULL,
    spec_id     TEXT NOT NULL,
    release     TEXT NOT NULL,
    description TEXT
);

CREATE TABLE IF NOT EXISTS attributes (
    id              SERIAL PRIMARY KEY,
    data_type_id    INTEGER NOT NULL REFERENCES data_types(id),
    field_name      TEXT NOT NULL,
    is_mandatory    BOOLEAN NOT NULL DEFAULT FALSE,
    field_type      TEXT,
    ref_spec        TEXT,
    ref_type        TEXT,
    description     TEXT
);

CREATE TABLE IF NOT EXISTS endpoints (
    id              SERIAL PRIMARY KEY,
    api_id          INTEGER NOT NULL REFERENCES apis(id),
    path            TEXT NOT NULL,
    method          TEXT NOT NULL,
    operation_id    TEXT,
    summary         TEXT,
    clause_ref      TEXT
);

CREATE TABLE IF NOT EXISTS cross_refs (
    id                  SERIAL PRIMARY KEY,
    source_spec_id      TEXT NOT NULL,
    source_clause_id    TEXT,
    target_spec_id      TEXT NOT NULL,
    target_clause_id    TEXT,
    context_snippet     TEXT,
    resolved            BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_apis_spec   ON apis(spec_id);
CREATE INDEX IF NOT EXISTS idx_dt_api      ON data_types(api_id);
CREATE INDEX IF NOT EXISTS idx_ep_api      ON endpoints(api_id);
CREATE INDEX IF NOT EXISTS idx_xref_source ON cross_refs(source_spec_id);
