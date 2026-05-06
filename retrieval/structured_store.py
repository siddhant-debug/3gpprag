"""PostgreSQL async read/write helpers.

All functions require an AsyncSession from db.base.get_db().
Used by the /ask pipeline to query structured API schema data,
and by /ingest to persist YAML-parsed content.
"""
from __future__ import annotations

import logging

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from db.models import Api, Attribute, CrossRef, DataType, Endpoint
from parsers.yaml_parser import ParsedYaml

logger = logging.getLogger(__name__)


# ── Read helpers ──────────────────────────────────────────────────────────────

async def find_api_by_name(api_name: str, session: AsyncSession) -> dict | None:
    """Look up an API row by (case-insensitive) api_name."""
    stmt = select(Api).where(Api.api_name.ilike(f"%{api_name}%")).limit(1)
    row  = (await session.execute(stmt)).scalars().first()
    if not row:
        return None
    return {
        "id":          row.id,
        "spec_id":     row.spec_id,
        "release":     row.release,
        "api_name":    row.api_name,
        "api_version": row.api_version,
        "base_path":   row.base_path,
    }


async def find_api_by_spec(spec_id: str, session: AsyncSession) -> dict | None:
    """Look up an API row by spec_id (e.g. '29.503')."""
    stmt = select(Api).where(Api.spec_id == spec_id).limit(1)
    row  = (await session.execute(stmt)).scalars().first()
    if not row:
        return None
    return {
        "id":          row.id,
        "spec_id":     row.spec_id,
        "release":     row.release,
        "api_name":    row.api_name,
        "api_version": row.api_version,
        "base_path":   row.base_path,
    }


async def find_endpoints(
    api_name: str | None = None,
    path_fragment: str | None = None,
    method: str | None = None,
    *,
    session: AsyncSession,
) -> list[dict]:
    """Query endpoints. At least one of api_name / path_fragment must be given."""
    stmt = (
        select(Endpoint, Api.api_name, Api.spec_id)
        .join(Api, Endpoint.api_id == Api.id)
    )
    if api_name:
        stmt = stmt.where(Api.api_name.ilike(f"%{api_name}%"))
    if path_fragment:
        stmt = stmt.where(Endpoint.path.ilike(f"%{path_fragment}%"))
    if method:
        stmt = stmt.where(Endpoint.method == method.upper())

    rows = (await session.execute(stmt)).all()
    return [
        {
            "path":         ep.path,
            "method":       ep.method,
            "operation_id": ep.operation_id,
            "summary":      ep.summary,
            "clause_ref":   ep.clause_ref,
            "api_name":     api_name_val,
            "spec_id":      spec_id_val,
        }
        for ep, api_name_val, spec_id_val in rows
    ]


async def find_data_type(type_name: str, session: AsyncSession) -> dict | None:
    """Return a data type with all its attributes (joined)."""
    stmt = (
        select(DataType)
        .where(DataType.type_name.ilike(f"%{type_name}%"))
        .options(selectinload(DataType.attributes))
        .limit(1)
    )
    dt = (await session.execute(stmt)).scalars().first()
    if not dt:
        return None
    return {
        "type_name":   dt.type_name,
        "spec_id":     dt.spec_id,
        "release":     dt.release,
        "description": dt.description,
        "attributes": [
            {
                "field_name":   a.field_name,
                "is_mandatory": a.is_mandatory,
                "field_type":   a.field_type,
                "ref_spec":     a.ref_spec,
                "ref_type":     a.ref_type,
                "description":  a.description,
            }
            for a in dt.attributes
        ],
    }


async def find_mandatory_fields(type_name: str, session: AsyncSession) -> list[dict]:
    """Return only mandatory attributes for a data type."""
    stmt = (
        select(Attribute, DataType.type_name)
        .join(DataType, Attribute.data_type_id == DataType.id)
        .where(DataType.type_name.ilike(f"%{type_name}%"))
        .where(Attribute.is_mandatory.is_(True))
    )
    rows = (await session.execute(stmt)).all()
    return [
        {
            "field_name":  a.field_name,
            "field_type":  a.field_type,
            "ref_type":    a.ref_type,
            "description": a.description,
            "type_name":   tn,
        }
        for a, tn in rows
    ]


# ── Formatting helpers (for assembler context) ────────────────────────────────

def format_endpoints_for_context(endpoints: list[dict]) -> str:
    """Format endpoint rows as readable text for LLM context."""
    if not endpoints:
        return ""
    lines = [f"Endpoints ({endpoints[0].get('api_name', '')}):"]
    for ep in endpoints:
        summary = f" — {ep['summary']}" if ep.get("summary") else ""
        lines.append(f"  {ep['method']} {ep['path']}{summary}")
    return "\n".join(lines)


def format_datatype_for_context(dt: dict) -> str:
    """Format a data type + attributes as readable text for LLM context."""
    if not dt:
        return ""
    lines = [f"DataType: {dt['type_name']} (spec {dt.get('spec_id', '')})"]
    if dt.get("description"):
        lines.append(f"  {dt['description']}")
    for a in dt.get("attributes", []):
        mandatory = " [MANDATORY]" if a["is_mandatory"] else ""
        ftype     = f" ({a['field_type']})" if a.get("field_type") else ""
        ref       = f" → {a['ref_type']}" if a.get("ref_type") else ""
        lines.append(f"  • {a['field_name']}{ftype}{ref}{mandatory}")
    return "\n".join(lines)


def format_mandatory_for_context(fields: list[dict], type_name: str) -> str:
    """Format mandatory fields list for LLM context."""
    if not fields:
        return f"No mandatory fields found for {type_name}."
    lines = [f"Mandatory fields of {fields[0].get('type_name', type_name)}:"]
    for f in fields:
        ftype = f" ({f['field_type']})" if f.get("field_type") else ""
        lines.append(f"  • {f['field_name']}{ftype}")
    return "\n".join(lines)


# ── Write helpers ─────────────────────────────────────────────────────────────

async def persist_yaml(parsed: ParsedYaml, session: AsyncSession) -> dict:
    """Insert an API with its data types, attributes, and endpoints.

    Uses INSERT ... returning and checks for existing spec_id to be idempotent.
    Returns counts of rows inserted.
    """
    # Check for existing API (same spec_id + api_name + release)
    existing = (await session.execute(
        select(Api).where(
            Api.spec_id  == parsed.spec_id,
            Api.api_name == parsed.api_name,
            Api.release  == parsed.release,
        ).limit(1)
    )).scalars().first()

    if existing:
        logger.info(
            "persist_yaml: api %r (%s %s) already exists — skipping",
            parsed.api_name, parsed.spec_id, parsed.release,
        )
        return {"api_id": existing.id, "data_types": 0, "endpoints": 0, "skipped": True}

    api_row = Api(
        spec_id     = parsed.spec_id,
        release     = parsed.release,
        api_name    = parsed.api_name,
        api_version = parsed.version,
        base_path   = parsed.base_path,
    )
    session.add(api_row)
    await session.flush()   # get api_row.id

    dt_count = 0
    for dt in parsed.data_types:
        dt_row = DataType(
            api_id      = api_row.id,
            type_name   = dt.type_name,
            spec_id     = dt.spec_id,
            release     = dt.release,
            description = dt.description,
        )
        session.add(dt_row)
        dt_count += 1

    await session.flush()   # get dt_row IDs

    # Re-query to get IDs for attribute insertion
    dt_rows = (await session.execute(
        select(DataType).where(DataType.api_id == api_row.id)
    )).scalars().all()

    dt_by_name = {r.type_name: r for r in dt_rows}
    for dt in parsed.data_types:
        dt_row = dt_by_name.get(dt.type_name)
        if not dt_row:
            continue
        for attr in dt.attributes:
            session.add(Attribute(
                data_type_id = dt_row.id,
                field_name   = attr.field_name,
                is_mandatory = attr.is_mandatory,
                field_type   = attr.field_type,
                ref_spec     = attr.ref_spec,
                ref_type     = attr.ref_type,
                description  = attr.description,
            ))

    ep_count = 0
    for ep in parsed.endpoints:
        session.add(Endpoint(
            api_id       = api_row.id,
            path         = ep.path,
            method       = ep.method,
            operation_id = ep.operation_id,
            summary      = ep.summary,
            clause_ref   = ep.clause_ref,
        ))
        ep_count += 1

    await session.commit()
    logger.info(
        "persist_yaml: api_id=%d | %d data_types | %d endpoints",
        api_row.id, dt_count, ep_count,
    )
    return {"api_id": api_row.id, "data_types": dt_count, "endpoints": ep_count, "skipped": False}


async def resolve_cross_refs(session: AsyncSession) -> int:
    """Mark cross_refs resolved=True where target_spec_id is a known ingested spec.

    A spec is "known" if it appears in the apis table (YAML path) or ChromaDB (DOCX path).
    Returns the number of rows updated.
    """
    from retrieval.vector_store import get_all_chroma_meta

    known_specs: set[str] = set()

    # Specs ingested via YAML path (PostgreSQL)
    pg_specs = (await session.execute(select(Api.spec_id).distinct())).scalars().all()
    known_specs.update(pg_specs)

    # Specs ingested via DOCX path (ChromaDB)
    for row in get_all_chroma_meta():
        sid = row.get("spec_id")
        if sid:
            known_specs.add(sid)

    if not known_specs:
        return 0

    stmt = (
        update(CrossRef)
        .where(CrossRef.target_spec_id.in_(list(known_specs)))
        .where(CrossRef.resolved.is_(False))
        .values(resolved=True)
    )
    result = await session.execute(stmt)
    await session.commit()
    n = result.rowcount
    logger.info("resolve_cross_refs: marked %d rows resolved (known specs: %s)", n, sorted(known_specs))
    return n


async def persist_cross_refs(refs: list[dict], session: AsyncSession) -> int:
    """Bulk-insert cross references. Returns count inserted."""
    if not refs:
        return 0
    values = [
        {
            "source_spec_id":   r["source_spec"],
            "source_clause_id": r.get("source_clause"),
            "target_spec_id":   r["target_spec"],
            "target_clause_id": r.get("target_clause"),
            "context_snippet":  r.get("raw_text"),
        }
        for r in refs
    ]
    stmt = pg_insert(CrossRef).values(values).on_conflict_do_nothing(constraint='uq_cross_ref')
    await session.execute(stmt)
    await session.commit()
    logger.info("persist_cross_refs: %d refs stored (duplicates skipped)", len(values))
    return len(values)
